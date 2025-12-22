"""
Enhanced PIBT (EPIBT) + Flow Matching Planner

Based on: "Enhancing PIBT via multi-action operations" 
          Yukhnevich & Andreychuk, League of Robot Runners 2024 Winner
          https://expo25.leagueofrobotrunners.org/resources/No-Man-Sky.pdf

This implementation combines:
1. EPIBT's multi-action operations (length 3-5) for better collision resolution
2. Flow Matching trajectory generation for smooth, learned trajectory guidance
3. Priority inheritance with backtracking for decentralized coordination
4. Step-by-step planning (NOT full trajectory replanning)

Key EPIBT features:
- Multi-action operations: Instead of single steps, plans sequences of 3-5 actions
- Smart distance heuristic: (dist_to_goal + depth) with FRW tie-breaking
- Revisit limit (EPIBT_REVISIT_VALUE=3): Prevents infinite loops
- Priority inheritance: Agents can "push" lower-priority blocking agents

Algorithm per timestep:
1. Sort agents by priority (robot_power)
2. For each agent, call funcPIBT to propose an operation
3. funcPIBT resolves conflicts via priority inheritance (recursive)
4. All agents execute their moves simultaneously

Differences from PP/CBS:
- EPIBT is REACTIVE (one step at a time), not complete-path planning
- Conflicts resolved immediately via priority inheritance
- No "replanning" that could introduce new conflicts
- Scales to thousands of agents in milliseconds

FM Integration:
- Flow Matching provides initial trajectory segments for guidance
- Operations extracted from FM segments when available
- Falls back to simple goal-directed operations when needed
"""

import os
import time
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import numpy as np
from typing import Tuple, List, Optional, Dict, Set
from dataclasses import dataclass, field
from collections import defaultdict, deque

from mmf.common.experiments import TrialSuccessStatus
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes
from mmf.common.conflicts import VertexConflict, PointConflict, EdgeConflict, Conflict
from mmf.common.constraints import MultiPointConstraint
from mmf.common import densify_trajs, global_pad_paths, is_multi_agent_start_goal_states_valid
from mmf.config.mmf_params import MMFParams as params
from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner
from mmf.planners.multi_agent.cbs import SearchState  # For managing paths and conflicts

CYAN = '\033[96m'
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'


@dataclass
class DistTable:
    """Distance table for heuristic guidance in continuous space."""
    goal: torch.Tensor
    resolution: float
    bounds: torch.Tensor
    reference_task: object
    table: Dict[Tuple[int, int], float] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        goal_grid = self._to_grid(self.goal)
        self.table[goal_grid] = 0.0
    
    def get(self, position: torch.Tensor) -> float:
        """Get Euclidean distance heuristic."""
        grid_pos = self._to_grid(position)
        if grid_pos in self.table:
            return self.table[grid_pos]
        
        dist = torch.norm(position - self.goal).item()
        self.table[grid_pos] = dist
        return dist
    
    def _to_grid(self, pos: torch.Tensor) -> Tuple[int, int]:
        x = int((pos[0] - self.bounds[0, 0]) / self.resolution)
        y = int((pos[1] - self.bounds[1, 0]) / self.resolution)
        return (x, y)


@dataclass
class TrajectorySegment:
    """Flow Matching trajectory segment with metadata."""
    trajectory: torch.Tensor  # Full state trajectory (H, state_dim)
    positions: torch.Tensor   # Position-only trajectory (H, pos_dim)
    start_time: int           # Global timestep when segment starts
    end_time: int             # Global timestep when segment ends
    cost: float               # Segment cost (length/time)
    is_valid: bool = True     # Whether segment is collision-free


@dataclass
class Operation:
    """Multi-action operation (EPIBT-style) - sequence of positions and velocities."""
    positions: List[torch.Tensor]  # Sequence of positions to visit
    velocities: List[torch.Tensor] # Sequence of velocities
    length: int                    # Number of steps in operation
    cost: float                    # Operation cost (heuristic distance to goal)
    
    def get_final_position(self) -> torch.Tensor:
        """Get the final position of this operation."""
        return self.positions[-1] if self.positions else None
    
    def get_final_velocity(self) -> torch.Tensor:
        """Get the final velocity of this operation."""
        return self.velocities[-1] if self.velocities else None


@dataclass
class RobotState:
    """Extended robot state for hybrid PIBT+FM planning."""
    # Basic state
    position: torch.Tensor
    velocity: torch.Tensor
    goal: torch.Tensor
    
    # Planning state
    next_position: Optional[torch.Tensor] = None
    next_velocity: Optional[torch.Tensor] = None
    is_at_goal: bool = False
    is_planned: bool = False
    
    # EPIBT multi-action operations
    current_operation: Optional[Operation] = None
    operation_step: int = 0  # Current step within operation
    
    # Segment tracking (FM-specific)
    current_segment: Optional[TrajectorySegment] = None
    segment_index: int = 0  # Current position within segment
    segments_history: List[TrajectorySegment] = field(default_factory=list)
    
    # PIBT coordination
    priority: float = 0.0
    time_at_current_position: int = 0
    total_distance_traveled: float = 0.0
    
    # Constraint handling (CBS-style)
    constraints: List[MultiPointConstraint] = field(default_factory=list)
    num_replans: int = 0


class PIBT:
    """
    Hybrid PIBT + Flow Matching Planner
    
    Architecture:
    1. High-level: PIBT coordination (priority-based, decentralized)
    2. Low-level: Flow Matching trajectory generation
    3. Planning: Segment-based with constraint-aware replanning
    
    Inspired by:
    - PIBT: Priority inheritance and decentralized coordination
    - CBS+MMD: Constraint-based replanning with learned models
    - FM-PIBT: Continuous space planning with Flow Matching
    """
    
    def __init__(self,
                 low_level_planner_l: List,
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 **kwargs):
        
        # Core parameters
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l
        
        # Reference objects
        self.reference_robot = reference_robot or self.low_level_planner_l[0].robot
        self.reference_task = reference_task or self.low_level_planner_l[0].task
        self.tensor_args = self.low_level_planner_l[0].tensor_args
        self.results_dir = self.low_level_planner_l[0].results_dir

        # Validate start/goal states
        if not is_multi_agent_start_goal_states_valid(self.reference_robot,
                                                      self.reference_task,
                                                      self.start_state_pos_l,
                                                      self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')
        
        # Planning parameters
        self.max_timesteps = 1000
        self.goal_tolerance = params.robot_planar_disk_radius * 0.05
        self.segment_length = params.horizon  # Use full horizon (64 timesteps)
        # EPIBT: Only replan when segment is nearly exhausted (reduce FM calls)
        self.replan_threshold = max(8, params.horizon // 4)  # Replan when < 16 steps remaining
        self.max_replans_per_agent = 10  # Maximum replanning attempts
        
        # EPIBT parameters (from C++ implementation)
        self.epibt_depth = 4  # EPIBT_DEPTH_VALUE: operation depth
        self.epibt_revisit_limit = 3  # EPIBT_REVISIT_VALUE: max revisits per agent
        self.operation_lengths = [3, 4, 5]  # Multi-action operation lengths
        self.preferred_operation_length = 4  # Default operation length
        
        # EPIBT state tracking
        self.visited_counter = 1
        self.visited = [0] * self.num_agents
        self.visited_num = [0] * self.num_agents
        self.curr_visited = [0] * self.num_agents
        self.recursion_counter = 0
        self.inheritance_priority = 0.0
        
        # EPIBT scoring system
        self.cur_score = 0.0
        self.robot_power = [0.0] * self.num_agents
        self.smart_dist_dp = {}  # Cache: (agent_id, operation_idx) -> smart_distance
        
        # Environment bounds
        if hasattr(self.reference_task.env, 'limits'):
            limits = self.reference_task.env.limits
            self.env_bounds = torch.tensor([
                [limits[0, 0], limits[1, 0]],
                [limits[0, 1], limits[1, 1]]
            ], **self.tensor_args)
        else:
            self.env_bounds = torch.tensor([[-2, 2], [-2, 2]], **self.tensor_args)
        
        # Initialize distance tables
        self.dist_tables = []
        grid_resolution = params.robot_planar_disk_radius
        for i in range(self.num_agents):
            goal_pos = goal_l[i][:2].clone() if goal_l[i].shape[0] > 2 else goal_l[i].clone()
            dist_table = DistTable(
                goal=goal_pos,
                resolution=grid_resolution,
                bounds=self.env_bounds,
                reference_task=self.reference_task
            )
            self.dist_tables.append(dist_table)
        
        # Initialize robot states
        self.robot_states = []
        for i in range(self.num_agents):
            start_pos = start_l[i][:2].clone() if start_l[i].shape[0] > 2 else start_l[i].clone()
            goal_pos = goal_l[i][:2].clone() if goal_l[i].shape[0] > 2 else goal_l[i].clone()
            
            state = RobotState(
                position=start_pos,
                velocity=torch.zeros(2, **self.tensor_args),
                goal=goal_pos
            )
            
            # Initialize priority
            initial_dist = self.dist_tables[i].get(start_pos)
            state.priority = initial_dist
            
            # Check if starting at goal
            if torch.norm(start_pos - goal_pos).item() < self.goal_tolerance:
                print(f"{YELLOW}Agent {i} starts at goal{RESET}")
                state.is_at_goal = True
                state.priority = -1e6
            
            self.robot_states.append(state)
        
        # Initialize robot power based on priority (EPIBT style) - after robot_states is created
        self._initialize_robot_power()
        
        # Collision checking
        self.collision_margin = params.robot_planar_disk_radius * 2.0
        
        print(f"{GREEN}EPIBT+FM: {self.num_agents} agents, segment_length={self.segment_length}, operation_lengths={self.operation_lengths}, depth={self.epibt_depth}, revisit_limit={self.epibt_revisit_limit}{RESET}")
    
    def _initialize_robot_power(self):
        """Initialize robot power based on priority (EPIBT style)."""
        # Sort robots by priority
        order = list(range(self.num_agents))
        order.sort(key=lambda i: self.robot_states[i].priority)
        
        # Assign weights
        weight = [0] * self.num_agents
        for i, robot_idx in enumerate(order):
            weight[robot_idx] = i
        
        max_weight = self.num_agents + 1
        
        # Calculate power (higher priority = higher power)
        for r in range(self.num_agents):
            power = (max_weight - weight[r]) * 1.0 / max_weight
            if self.robot_states[r].is_at_goal:
                power = 0.0
            power = power * power  # Square for emphasis
            self.robot_power[r] = power
    
    def plan(self, runtime_limit=1000, **kwargs):
        """
        True EPIBT planning: Step-by-step coordination using funcPIBT.
        
        Based on "Enhancing PIBT via multi-action operations" (Yukhnevich & Andreychuk):
        - Plans ONE operation (3-5 steps) at a time, not full trajectories
        - Uses priority inheritance to resolve conflicts immediately
        - Conflicts cannot increase because they're resolved each step
        
        Process:
        1. Generate initial FM segments for each agent (guidance)
        2. Run EPIBT coordination step-by-step
        3. At each step: funcPIBT resolves conflicts via priority inheritance
        4. Build trajectories incrementally
        """
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        
        # Step 1: Generate initial FM segments for guidance (one-time FM calls)
        print(f"{CYAN}EPIBT: Generating initial FM segments for guidance...{RESET}")
        for i in range(self.num_agents):
            if not self.robot_states[i].is_at_goal:
                success = self._generate_segment(i, global_time=0)
                if not success:
                    print(f"{YELLOW}Warning: Could not generate segment for agent {i}{RESET}")
        
        # Step 2: Run EPIBT coordination step-by-step
        # Track full position history for each agent
        position_history = [[self.robot_states[i].position.clone()] for i in range(self.num_agents)]
        velocity_history = [[self.robot_states[i].velocity.clone()] for i in range(self.num_agents)]
        
        timestep = 0
        max_timesteps = self.segment_length * 2  # Allow extra time for complex scenarios
        
        # Track progress for early termination
        agents_at_goal_count = sum(1 for s in self.robot_states if s.is_at_goal)
        stall_counter = 0
        max_stall = 20  # Max steps without progress
        
        print(f"{CYAN}EPIBT: Starting step-by-step coordination...{RESET}")
        
        # Debug: Check initial segments
        for i in range(self.num_agents):
            seg = self.robot_states[i].current_segment
            if seg is not None:
                print(f"  Agent {i}: FM segment with {len(seg.positions)} positions")
            else:
                print(f"  Agent {i}: No FM segment!")
        
        while timestep < max_timesteps:
            # Check runtime limit
            if time.time() - start_time > runtime_limit:
                print(f"{YELLOW}EPIBT: Runtime limit reached at timestep {timestep}{RESET}")
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break
            
            # Check if all agents at goal
            current_at_goal = sum(1 for s in self.robot_states if s.is_at_goal)
            if current_at_goal == self.num_agents:
                print(f"{GREEN}EPIBT: All {self.num_agents} agents reached goal at timestep {timestep}{RESET}")
                success_status = TrialSuccessStatus.SUCCESS
                break
            
            # Check for progress (stall detection)
            if current_at_goal > agents_at_goal_count:
                agents_at_goal_count = current_at_goal
                stall_counter = 0
            else:
                stall_counter += 1
                if stall_counter >= max_stall:
                    print(f"{YELLOW}EPIBT: Stalled for {max_stall} steps, terminating{RESET}")
                    break
            
            # EPIBT step: coordinate all agents for this timestep
            # This uses funcPIBT with priority inheritance!
            self.step()
            
            # Record positions and velocities after step
            for i in range(self.num_agents):
                position_history[i].append(self.robot_states[i].position.clone())
                velocity_history[i].append(self.robot_states[i].velocity.clone())
            
            # Check for segment exhaustion and regenerate if needed
            self._check_and_replan(timestep + 1)
            
            # Progress logging with move count
            if timestep % 10 == 0 or timestep < 5:
                # Count how many agents actually moved
                moves_this_step = sum(1 for i in range(self.num_agents) 
                                     if len(position_history[i]) >= 2 and 
                                     torch.norm(position_history[i][-1] - position_history[i][-2]).item() > 1e-6)
                print(f"  Step {timestep}: {current_at_goal}/{self.num_agents} at goal, {moves_this_step} moved")
            
            timestep += 1
        
        # Step 3: Convert position/velocity history to trajectories
        print(f"{CYAN}EPIBT: Building final trajectories...{RESET}")
        planned_trajectories = []
        
        for i in range(self.num_agents):
            # Stack positions and velocities
            positions = torch.stack(position_history[i])  # [T, 2]
            velocities = torch.stack(velocity_history[i])  # [T, 2]
            
            # Combine into full state trajectory [T, 4]
            trajectory = torch.cat([positions, velocities], dim=-1)
            planned_trajectories.append(trajectory)
        
        # Pad all trajectories to same length
        planned_trajectories = global_pad_paths(planned_trajectories, self.start_time_l)
        
        # Count final collisions
        num_collisions = self._count_collisions(planned_trajectories)
        
        # Determine success status
        if success_status == TrialSuccessStatus.UNKNOWN:
            if num_collisions == 0:
                success_status = TrialSuccessStatus.SUCCESS
            else:
                success_status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
        
        planning_time = time.time() - start_time
        print(f"{GREEN}EPIBT Completed: {planning_time:.2f}s, {timestep} steps, "
              f"{agents_at_goal_count}/{self.num_agents} at goal, {num_collisions} collisions{RESET}")
        
        return planned_trajectories, timestep, success_status, num_collisions
    
    def get_conflicts(self, state: SearchState) -> List[Conflict]:
        """
        Find conflicts between paths (similar to PP/CBS).
        """
        best_path_l = [state.path_bl[i][ix_best_path_in_batch].squeeze(0) 
                      for i, ix_best_path_in_batch in enumerate(state.ix_best_path_in_batch_l)]
        
        # Pad paths to same length
        best_path_l = global_pad_paths(best_path_l, self.start_time_l)
        
        # Get positions
        paths_pos_l = [self.reference_robot.get_position(path) for path in best_path_l]
        if len(paths_pos_l) == 0:
            return []
        
        max_t = max([len(path) for path in paths_pos_l])
        conflicts = []
        
        # Check for edge conflicts (need densification)
        densification_factor = 2  # Always densify for edge conflict detection
        paths_pos_l_dense = densify_trajs(paths_pos_l, densification_factor)
        
        # Check collisions for all time steps at once
        paths_pos_b_dense = torch.stack(paths_pos_l_dense).permute(1, 0, 2)
        collisions_pairwise_b, collision_points_b = self.reference_robot.check_rr_collisions(paths_pos_b_dense)
        
        # Extract conflicts
        collision_indices = torch.nonzero(collisions_pairwise_b.int())
        for collision_index in collision_indices:
            t_dense, agent_id_a, agent_id_b = collision_index[0].item(), collision_index[1].item(), collision_index[2].item()
            if agent_id_a < agent_id_b:  # Only count each pair once
                t_dense, agent_id_a, agent_id_b = int(t_dense), int(agent_id_a), int(agent_id_b)
                t_global_from = t_dense // densification_factor
                t_global_to = (t_dense + densification_factor - 1) // densification_factor
                t_global_from, t_global_to = int(t_global_from), int(t_global_to)
                
                # Create vertex conflict if collision time is integral
                if t_global_from == t_global_to:
                    if t_global_from < len(paths_pos_l[agent_id_a]) and t_global_from < len(paths_pos_l[agent_id_b]):
                        conflicts.append(
                            VertexConflict([agent_id_a, agent_id_b],
                                         [
                                             paths_pos_l[agent_id_a][t_global_from],
                                             paths_pos_l[agent_id_b][t_global_from]
                                         ],
                                         t_global_from))
                
                # Create edge conflict if collision time is not integral
                if t_global_from != t_global_to:
                    if (t_global_from < len(paths_pos_l[agent_id_a]) and t_global_from < len(paths_pos_l[agent_id_b]) and
                        t_global_to < len(paths_pos_l[agent_id_a]) and t_global_to < len(paths_pos_l[agent_id_b])):
                        conflicts.append(
                            EdgeConflict([agent_id_a, agent_id_b],
                                        q_from_l=[
                                            paths_pos_l[agent_id_a][t_global_from],
                                            paths_pos_l[agent_id_b][t_global_from]
                                        ],
                                        q_to_l=[
                                            paths_pos_l[agent_id_a][t_global_to],
                                            paths_pos_l[agent_id_b][t_global_to]
                                        ],
                                        t_from=t_global_from,
                                        t_to=t_global_to))
        
        return conflicts
    
    def create_soft_constraints_from_other_agents_paths(self, state: SearchState, agent_id: int) -> List[MultiPointConstraint]:
        """
        Create soft constraints from other agents' paths (similar to PP/CBS).
        """
        if len(state.path_bl) == 0:
            return []
        
        agent_constraint_l = []
        q_l = []
        t_range_l = []
        radius_l = []
        num_agents_in_state = len(state.path_bl)
        
        for agent_id_other in range(num_agents_in_state):
            if agent_id_other != agent_id:
                best_path_other_agent = state.path_bl[agent_id_other][state.ix_best_path_in_batch_l[agent_id_other]].squeeze(0)
                best_path_pos_other_agent = self.reference_robot.get_position(best_path_other_agent)
                
                for t_other_agent in range(0, len(best_path_other_agent), 1):
                    t_agent = t_other_agent + self.start_time_l[agent_id_other] - self.start_time_l[agent_id]
                    
                    # Determine valid time range for this agent
                    if agent_id >= len(state.path_bl):
                        T_agent = len(best_path_other_agent) - 1
                    else:
                        T_agent = len(state.path_bl[agent_id][0]) - 1
                    
                    if 1 <= t_agent <= T_agent:
                        q_l.append(best_path_pos_other_agent[t_other_agent])
                        t_range_l.append((t_agent, t_agent + 1))
                        radius_l.append(params.vertex_constraint_radius)
        
        if len(q_l) > 0:
            soft_constraint = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
            soft_constraint.radius_l = radius_l
            soft_constraint.is_soft = True
            agent_constraint_l.append(soft_constraint)
        
        return agent_constraint_l
    
    def step(self) -> None:
        """
        EPIBT coordination step: assign next positions for all agents.
        
        This is the core EPIBT algorithm:
        1. Sort agents by priority (robot_power)
        2. Each agent calls funcPIBT to propose an operation
        3. funcPIBT uses priority inheritance to resolve conflicts
        4. All agents execute their moves simultaneously
        """
        
        # EPIBT: Increment visited counter for new iteration
        self.visited_counter += 1
        
        # Reset planning state for this step
        for state in self.robot_states:
            state.is_planned = False
            state.next_position = None
            state.next_velocity = None
        
        # Reset current visited tracking
        for i in range(self.num_agents):
            self.curr_visited[i] = 0
        
        # EPIBT: Sort agents by robot power (higher power = higher priority)
        agent_order = sorted(range(self.num_agents), 
                            key=lambda i: (self.robot_power[i], i), 
                            reverse=True)
        
        # Plan each agent with funcPIBT (EPIBT style)
        for i in agent_order:
            if not self.robot_states[i].is_planned and not self.robot_states[i].is_at_goal:
                # EPIBT: Only build if not already visited in this iteration
                if self.visited[i] != self.visited_counter:
                    # Set inheritance priority for this agent
                    self.inheritance_priority = self.robot_states[i].priority
                    self.recursion_counter = 0
                    
                    # Call funcPIBT to plan next move with priority inheritance
                    self.funcPIBT(i)
    
        # Execute moves simultaneously (EPIBT-style)
        moves_made = 0
        for i, state in enumerate(self.robot_states):
            if not state.is_at_goal:
                if state.next_position is not None:
                    # Update position
                    old_pos = state.position.clone()
                    state.position = state.next_position.clone()
                    if state.next_velocity is not None:
                        state.velocity = state.next_velocity.clone()
                    
                    # Track movement
                    move_dist = torch.norm(state.position - old_pos).item()
                    if move_dist > 1e-6:
                        moves_made += 1
                    state.total_distance_traveled += move_dist
                    
                    # Advance segment index if using segment
                    if state.current_segment is not None:
                        state.segment_index += 1
                    
                    # Advance operation step if using multi-action operation
                    if state.current_operation is not None:
                        state.operation_step += 1
                        
                        # Check if operation is complete
                        if state.operation_step >= state.current_operation.length:
                            state.current_operation = None
                            state.operation_step = 0
                
                # Check goal reached
                dist_to_goal = self.dist_tables[i].get(state.position)
                if dist_to_goal < self.goal_tolerance:
                    state.is_at_goal = True
                    state.velocity = torch.zeros(2, **self.tensor_args)
                    # Clear any ongoing operations
                    state.current_operation = None
                    state.operation_step = 0
                    state.current_segment = None
                    print(f"{GREEN}Agent {i} reached goal!{RESET}")
    
    def funcPIBT(self, agent_id: int, visited: Set[int] = None) -> bool:
        """
        Enhanced PIBT function with EPIBT-style logic.
        
        Based on "Enhancing PIBT via multi-action operations":
        - Uses multi-action operations (length 3-5) instead of single steps
        - Revisit limit (EPIBT_REVISIT_VALUE=3) prevents infinite loops
        - Priority inheritance with backtracking for conflict resolution
        - Smart distance-based operation selection with FRW tie-breaking
        
        Args:
            agent_id: Agent to plan for
            visited: Set of agents already in this call stack (for cycle detection)
            
        Returns:
            True if agent successfully planned a move, False otherwise
        """
        if visited is None:
            visited = set()
        
        # EPIBT revisit limit check - reset counter on new iteration
        if self.visited[agent_id] != self.visited_counter:
            self.visited_num[agent_id] = 0
        
        self.visited_num[agent_id] += 1
        self.visited[agent_id] = self.visited_counter
        self.curr_visited[agent_id] = self.visited_counter
        
        # Check revisit limit (EPIBT style) - prevents infinite recursion
        if self.visited_num[agent_id] > self.epibt_revisit_limit:
            return False
        
        # Cycle detection in current call stack
        if agent_id in visited:
            return False
        
        state = self.robot_states[agent_id]
        
        # Already planned or at goal - success
        if state.is_planned or state.is_at_goal:
            return True
        
        # EPIBT: Continue existing multi-action operation if one is in progress
        if state.current_operation is not None and state.operation_step < state.current_operation.length:
            # Use next position from existing operation
            next_pos = state.current_operation.positions[state.operation_step]
            next_vel = state.current_operation.velocities[state.operation_step]
            
            # Check if this position is still valid (no new conflicts)
            if self._is_valid_position(next_pos):
                conflicting = self._get_occupying_agent(next_pos, agent_id)
                if conflicting is None:
                    state.next_position = next_pos.clone()
                    state.next_velocity = next_vel.clone()
                    state.is_planned = True
                    return True
            # If not valid, fall through to get new operation
            state.current_operation = None
            state.operation_step = 0
        
        visited.add(agent_id)
        
        # Get candidate multi-action operations (sorted by smart distance)
        operations = self._get_candidates(agent_id)
        
        # Debug: show candidate count
        if self.visited_counter <= 2 and agent_id == 0:
            print(f"    Agent {agent_id}: {len(operations)} candidate operations")
        
        # Try each operation in order of smart distance (best first)
        for op_idx, operation in enumerate(operations):
            # Validate entire operation sequence (no environment collisions)
            if not self._is_valid_operation(agent_id, operation):
                if self.visited_counter <= 2 and agent_id == 0:
                    print(f"      Op {op_idx}: INVALID (env collision)")
                continue
            
            # Check for conflicts with other agents
            conflicting_agents = self._get_conflicting_agents(agent_id, operation)
            
            if self.visited_counter <= 2 and agent_id == 0:
                if conflicting_agents:
                    print(f"      Op {op_idx}: conflicts with agents {conflicting_agents}")
                else:
                    print(f"      Op {op_idx}: NO conflicts! Positions: {[p.tolist() for p in operation.positions[:2]]}")
            
            # Try to resolve conflicts through priority inheritance (EPIBT style)
            conflicts_resolved = True
            for other_agent_id in conflicting_agents:
                other_state = self.robot_states[other_agent_id]
                
                # If other agent is already planned or at goal, we can't move them
                if other_state.is_planned:
                    conflicts_resolved = False
                    break
                
                if other_state.is_at_goal:
                    # Agent at goal stays put - we need different operation
                    conflicts_resolved = False
                    break
                
                # EPIBT priority inheritance checks:
                # 1. Already being built in this iteration (cycle)
                if self.curr_visited[other_agent_id] == self.visited_counter:
                    conflicts_resolved = False
                    break
                
                # 2. Hit revisit limit
                if (self.visited[other_agent_id] == self.visited_counter and 
                    self.visited_num[other_agent_id] >= self.epibt_revisit_limit):
                    conflicts_resolved = False
                    break
                
                # 3. Priority inheritance: only push agents with HIGHER priority value
                #    (lower priority agents should yield to us)
                if other_state.priority <= self.inheritance_priority:
                    # Other agent has lower or equal priority - they should move for us
                    # Try to make them move via recursive funcPIBT
                    old_inheritance = self.inheritance_priority
                    self.inheritance_priority = other_state.priority  # Inherit their priority
                    
                    success = self.funcPIBT(other_agent_id, visited.copy())
                    
                    self.inheritance_priority = old_inheritance  # Restore
                    
                    if not success:
                        conflicts_resolved = False
                        break
                else:
                    # Other agent has higher priority - we should yield
                    conflicts_resolved = False
                    break
            
            if not conflicts_resolved:
                continue
            
            # Accept operation - store it for execution
            state.current_operation = operation
            state.operation_step = 0
            
            # Set next position/velocity to first step of operation
            if len(operation.positions) > 0:
                state.next_position = operation.positions[0].clone()
                state.next_velocity = operation.velocities[0].clone()
            else:
                state.next_position = state.position.clone()
                state.next_velocity = torch.zeros(2, **self.tensor_args)
            
            state.is_planned = True
            self.curr_visited[agent_id] = 0  # Clear - we're done building
            return True
        
        # All operations failed: stay in place (wait action)
        self.curr_visited[agent_id] = 0
        state.next_position = state.position.clone()
        state.next_velocity = torch.zeros(2, **self.tensor_args)
        state.is_planned = True
        state.time_at_current_position += 1  # Track waiting time
        return False
    
    def _get_smart_distance(self, agent_id: int, operation: Operation) -> float:
        """
        Calculate smart distance (EPIBT style).
        
        Primary metric: Progress toward goal (negative = good, positive = bad)
        Secondary: Tie-breaking with operation weight (Forward > Rotation > Wait)
        
        Lower is better.
        """
        state = self.robot_states[agent_id]
        
        if state.is_at_goal:
            return -1e6  # Already at goal - best possible
        
        # Current distance to goal
        current_dist = self.dist_tables[agent_id].get(state.position)
        
        # Distance to goal from final position of operation
        if len(operation.positions) > 0:
            final_pos = operation.positions[-1]
            final_dist = self.dist_tables[agent_id].get(final_pos)
        else:
            final_dist = current_dist
        
        # Progress = how much closer we get to goal (positive = good)
        progress = current_dist - final_dist
        
        # Check if goal is reached within operation - maximum progress
        for i, pos in enumerate(operation.positions):
            if torch.norm(pos - state.goal).item() < self.goal_tolerance:
                progress = current_dist  # Full progress to goal
                break
        
        # Smart distance: lower is better
        # - Negate progress (more progress = lower score)
        # - Subtract operation weight for tie-breaking
        operation_weight = self._get_operation_weight(operation)
        
        # Heavy penalty for no progress (wait)
        if progress < 0.01:  # Essentially no progress
            smart_dist = 1000.0 - operation_weight  # Very high = bad
        else:
            smart_dist = -progress * 100.0 - operation_weight  # Negative = good
        
        return smart_dist
    
    def _get_operation_weight(self, operation: Operation) -> float:
        """
        Calculate operation weight (EPIBT style).
        
        Tie-breaking: Forward > Rotation > Wait (FRW)
        Based on paper: "favors forward movement over rotation, and rotation over wait"
        
        Higher weight = better operation (for tie-breaking when distances are equal).
        """
        weight = 0.0
        
        # EPIBT tie-breaking: Forward > Rotation > Wait
        # Score each step: Forward=+10, Rotation=+0, Wait=-3
        # Later steps weighted more heavily
        for i, pos in enumerate(operation.positions):
            step_idx = len(operation.positions) - i  # Later steps weighted more
            
            if i > 0:
                # Check movement type
                movement = torch.norm(pos - operation.positions[i-1]).item()
                
                if movement > params.robot_planar_disk_radius * 0.1:
                    # Forward movement (F)
                    weight += step_idx * 10.0
                elif movement < params.robot_planar_disk_radius * 0.01:
                    # Wait (W) - penalize
                    weight -= step_idx * 3.0
                else:
                    # Rotation or small movement (R) - neutral
                    weight += step_idx * 0.0
        
        return weight
    
    def _get_candidates(self, agent_id: int) -> List[Operation]:
        """
        Get candidate multi-action operations for agent (EPIBT-style).
        
        Priority order:
        1. FM segment operations (obstacle-aware, learned trajectories)
        2. Simple operations toward goal (fast but may hit obstacles)
        3. Wait operation (last resort)
        
        Sorted by smart distance with FRW tie-breaking.
        """
        state = self.robot_states[agent_id]
        operations = []
        
        # Priority 1: Multi-action operations from FM segment (PREFERRED)
        # FM trajectories are obstacle-aware - they avoid the environment obstacles
        fm_ops_found = False
        if state.current_segment is not None:
            remaining_steps = len(state.current_segment.positions) - state.segment_index - 1
            if remaining_steps > 0:
                for op_length in self.operation_lengths:
                    operation = self._extract_operation_from_segment(agent_id, op_length)
                    if operation is not None and len(operation.positions) > 0:
                        operations.append(operation)
                        fm_ops_found = True
        
        # Priority 2: Simple operations toward goal (fallback)
        # Only use if no FM operations available, since these go in straight lines
        # and may hit obstacles
        if not fm_ops_found:
            for op_length in self.operation_lengths:
                simple_op = self._generate_simple_operation_toward_goal(agent_id, op_length)
                if simple_op is not None:
                    operations.append(simple_op)
        
        # Priority 3: Wait operation (last resort)
        wait_positions = [state.position.clone()]
        wait_velocities = [torch.zeros(2, **self.tensor_args)]
        wait_cost = self.dist_tables[agent_id].get(state.position) + 100.0  # Penalize waiting
        wait_op = Operation(
            positions=wait_positions,
            velocities=wait_velocities,
            length=1,
            cost=wait_cost
        )
        operations.append(wait_op)
        
        # Sort by smart distance (EPIBT style) - lower is better
        # Tie-breaking: Forward > Rotation > Wait (handled by operation weight)
        operations_with_smart_dist = []
        for op in operations:
            smart_dist = self._get_smart_distance(agent_id, op)
            operations_with_smart_dist.append((smart_dist, op))
        
        # Sort by smart distance, then by operation weight (for tie-breaking)
        operations_with_smart_dist.sort(key=lambda x: (x[0], -self._get_operation_weight(x[1])))
        operations = [op for _, op in operations_with_smart_dist]
        
        return operations
    
    def _generate_simple_operation_toward_goal(self, agent_id: int, op_length: int) -> Optional[Operation]:
        """
        Generate simple operation toward goal without Flow Matching (fast).
        
        Creates operations with forward movement toward goal, with possible
        rotations/wait for tie-breaking.
        """
        state = self.robot_states[agent_id]
        
        direction = state.goal - state.position
        dist_to_goal = torch.norm(direction).item()
        
        if dist_to_goal < self.goal_tolerance:
            return None
        
        positions = []
        velocities = []
        
        # Generate sequence toward goal
        max_step = params.robot_planar_disk_radius * 1.5
        unit_direction = direction / dist_to_goal
        
        current_pos = state.position.clone()
        for i in range(op_length):
            remaining_dist = dist_to_goal - torch.norm(current_pos - state.goal).item()
            
            if remaining_dist < self.goal_tolerance:
                # Reached goal - fill rest with waits
                positions.append(current_pos.clone())
                velocities.append(torch.zeros(2, **self.tensor_args))
            else:
                # Move toward goal
                step_size = min(max_step, remaining_dist)
                next_pos = current_pos + unit_direction * step_size
                positions.append(next_pos.clone())
                velocities.append(unit_direction * step_size * 5)
                current_pos = next_pos
        
        if len(positions) < 1:
            return None
        
        # Calculate cost
        final_pos = positions[-1]
        cost = self.dist_tables[agent_id].get(final_pos)
        
        return Operation(
            positions=positions,
            velocities=velocities,
            length=len(positions),
            cost=cost
        )
    
    def _extract_operation_from_segment(self, agent_id: int, op_length: int) -> Optional[Operation]:
        """
        Extract a multi-action operation from the current FM segment.
        
        IMPORTANT: We start from segment_index + 1 because segment_index points to
        the current position (where the agent IS), not where it should GO.
        """
        state = self.robot_states[agent_id]
        
        if state.current_segment is None:
            return None
        
        positions = []
        velocities = []
        
        # Start from segment_index + 1: the NEXT position to move to
        # segment_index points to current position, we want the next ones
        start_idx = state.segment_index + 1
        
        # Extract sequence of positions from segment
        for i in range(op_length):
            seg_idx = start_idx + i
            if seg_idx >= len(state.current_segment.positions):
                break
            
            positions.append(state.current_segment.positions[seg_idx].clone())
            
            # Get velocity if available
            if (state.current_segment.trajectory.shape[1] >= 4 and 
                seg_idx < len(state.current_segment.trajectory)):
                velocities.append(state.current_segment.trajectory[seg_idx, 2:4].clone())
            else:
                velocities.append(torch.zeros(2, **self.tensor_args))
        
        if len(positions) < 1:  # Need at least 1 position for operation
            return None
        
        # Calculate cost as distance to goal from final position
        final_pos = positions[-1]
        cost = self.dist_tables[agent_id].get(final_pos)
        
        return Operation(
            positions=positions,
            velocities=velocities,
            length=len(positions),
            cost=cost
        )
    
    def _generate_fallback_operation(self, agent_id: int, op_length: int) -> Optional[Operation]:
        """Generate a simple multi-step operation toward the goal."""
        state = self.robot_states[agent_id]
        
        direction = state.goal - state.position
        dist_to_goal = torch.norm(direction).item()
        
        if dist_to_goal < self.goal_tolerance:
            return None
        
        positions = []
        velocities = []
        
        # Generate sequence of positions toward goal
        max_step = params.robot_planar_disk_radius * 1.5  # Smaller steps for safety
        unit_direction = direction / dist_to_goal
        
        current_pos = state.position.clone()
        for i in range(op_length):
            step_size = min(max_step, dist_to_goal - i * max_step)
            if step_size <= 0:
                break
            
            next_pos = current_pos + unit_direction * step_size
            positions.append(next_pos.clone())
            velocities.append(unit_direction * step_size * 5)  # Simple velocity
            current_pos = next_pos
        
        if len(positions) < 2:
            return None
        
        # Calculate cost
        final_pos = positions[-1]
        cost = self.dist_tables[agent_id].get(final_pos)
        
        return Operation(
            positions=positions,
            velocities=velocities,
            length=len(positions),
            cost=cost
        )
    
    def _is_valid_operation(self, agent_id: int, operation: Operation) -> bool:
        """Validate entire operation sequence for environment collisions."""
        for position in operation.positions:
            if not self._is_valid_position(position):
                return False
        return True
    
    def _get_conflicting_agents(self, agent_id: int, operation: Operation) -> List[int]:
        """
        Find agents that conflict with this operation's IMMEDIATE next position.
        
        EPIBT is time-synchronized: at each step, all agents move simultaneously.
        We only check the FIRST position of the operation (next step) against:
        1. Other agents' CURRENT positions (they might stay)
        2. Other agents' NEXT positions (if already planned)
        
        We do NOT check future operation positions - those conflicts will be
        resolved in future steps via priority inheritance.
        """
        if len(operation.positions) == 0:
            return []
        
        conflicting_agents = set()
        
        # Only check the FIRST position - where agent will be NEXT step
        next_position = operation.positions[0]
        
        for i, other_state in enumerate(self.robot_states):
            if i == agent_id or other_state.is_at_goal:
                continue
            
            # Check 1: Does our next position conflict with their CURRENT position?
            # (They might stay in place)
            dist_to_current = torch.norm(next_position - other_state.position).item()
            if dist_to_current < self.collision_margin:
                conflicting_agents.add(i)
                continue
            
            # Check 2: Does our next position conflict with their NEXT position?
            # (If they've already planned their move)
            if other_state.next_position is not None:
                dist_to_next = torch.norm(next_position - other_state.next_position).item()
                if dist_to_next < self.collision_margin:
                    conflicting_agents.add(i)
                    continue
            
            # Check 3: Edge conflict (swap detection)
            # If we're moving to their position AND they're moving to ours
            if other_state.next_position is not None:
                state = self.robot_states[agent_id]
                their_next = other_state.next_position
                our_current = state.position
                their_current = other_state.position
                
                # Swap: we go to their current, they go to our current
                if (torch.norm(next_position - their_current).item() < self.collision_margin and
                    torch.norm(their_next - our_current).item() < self.collision_margin):
                    conflicting_agents.add(i)
        
        return list(conflicting_agents)
    
    def _generate_segment(self, agent_id: int, global_time: int, 
                          constraints: List[MultiPointConstraint] = None) -> bool:
        """
        Generate FM trajectory segment for agent.
        
        Note: PIBT doesn't use constraints - coordination is handled by priority
        inheritance in funcPIBT. This method just generates a trajectory from
        current position to goal.
        
        Args:
            agent_id: Agent to plan for
            global_time: Current global timestep
            constraints: Not used in PIBT (kept for compatibility)
            
        Returns:
            True if segment generated successfully
        """
        state = self.robot_states[agent_id]
        planner = self.low_level_planner_l[agent_id]
        
        try:
            # Prepare start/goal for planner
            start_state_pos = state.position.clone()
            goal_state_pos = state.goal.clone()
            
            # Update planner's stored start/goal states to allow replanning
            planner.start_state_pos = start_state_pos.clone()
            planner.goal_state_pos = goal_state_pos.clone()
            
            # Update hard conditions (required for Flow Matching)
            if hasattr(planner, 'dataset') and planner.dataset is not None:
                planner.hard_conds = planner.dataset.get_hard_conditions(
                    torch.vstack((start_state_pos, goal_state_pos)), 
                    normalize=True
                )
            
            # PIBT doesn't use constraints - coordination handled by priority inheritance
            # Call Flow Matching planner without constraints
            planner_output = planner(
                start_state_pos,
                goal_state_pos,
                constraints_l=None
            )
            
            # Extract best trajectory
            if planner_output.trajs_final_free_idxs.shape[0] == 0:
                print(f"{YELLOW}Agent {agent_id}: No valid trajectory found{RESET}")
                return False
            
            best_idx = planner_output.idx_best_traj
            best_traj = planner_output.trajs_final[best_idx]
            
            # Remove batch dimension if present
            if len(best_traj.shape) == 3:
                best_traj = best_traj.squeeze(0)
            
            # Limit segment length
            segment_traj = best_traj[:self.segment_length]
            
            # Extract positions
            segment_positions = segment_traj[:, :2] if segment_traj.shape[1] >= 2 else segment_traj
            
            # Create segment
            segment = TrajectorySegment(
                trajectory=segment_traj,
                positions=segment_positions,
                start_time=global_time,
                end_time=global_time + len(segment_positions),
                cost=len(segment_positions),
                is_valid=True
            )
            
            # Update state
            state.current_segment = segment
            state.segment_index = 0
            state.segments_history.append(segment)
            
            return True
        
        except Exception as e:
            print(f"{RED}Agent {agent_id}: Segment generation failed: {e}{RESET}")
        return False
    
    def _check_and_replan(self, global_time: int) -> None:
        """
        Check if agents need replanning and trigger it.
        
        EPIBT optimization: Only replan when segment is exhausted or nearly exhausted.
        This reduces expensive Flow Matching calls.
        """
        for i, state in enumerate(self.robot_states):
            if state.is_at_goal:
                continue
            
            # Only replan when segment is exhausted or nearly exhausted
            needs_replan = False
            
            if state.current_segment is None:
                # No segment - need to generate one
                needs_replan = True
            elif state.segment_index >= len(state.current_segment.positions) - self.replan_threshold:
                # Segment nearly exhausted - replan ahead of time
                needs_replan = True
            
            if needs_replan and state.num_replans < self.max_replans_per_agent:
                # Generate new segment using Flow Matching (expensive, but necessary)
                if self._generate_segment(i, global_time, constraints=None):
                    state.num_replans += 1
                else:
                    print(f"{YELLOW}Agent {i}: Replan failed (will use simple operations){RESET}")
    
    
    
    def _is_valid_position(self, position: torch.Tensor) -> bool:
        """Check if position is valid (environment collision-free)."""
        if self.reference_task is not None:
            state_full = torch.zeros(4, **self.tensor_args)
            state_full[:2] = position
            
            if hasattr(self.reference_task, 'compute_collision'):
                collision = self.reference_task.compute_collision(state_full.unsqueeze(0))
                if collision.any():
                    return False
        
        # Check bounds
        if position[0] < self.env_bounds[0, 0] or position[0] > self.env_bounds[0, 1]:
            return False
        if position[1] < self.env_bounds[1, 0] or position[1] > self.env_bounds[1, 1]:
            return False
        
        return True
    
    def _get_occupying_agent(self, position: torch.Tensor, agent_id: int) -> Optional[int]:
        """Check if another agent occupies position (vertex collision)."""
        for i, other_state in enumerate(self.robot_states):
            if i == agent_id or other_state.is_at_goal:
                continue
            
            # Check current position
            dist = torch.norm(position - other_state.position).item()
            if dist < self.collision_margin:
                return i
            
            # Also check next_position if already planned
            if other_state.next_position is not None:
                dist_next = torch.norm(position - other_state.next_position).item()
                if dist_next < self.collision_margin:
                    return i
        return None
    
    def _check_edge_collision(self, agent_id: int, candidate_pos: torch.Tensor) -> bool:
        """Check for edge collision (swap) - agents crossing paths."""
        state = self.robot_states[agent_id]
        
        for i, other_state in enumerate(self.robot_states):
            if i == agent_id or other_state.is_at_goal:
                continue
            
            # Check if we're swapping positions with another agent
            if other_state.next_position is not None:
                # Agent i moves from other_state.position to other_state.next_position
                # We move from state.position to candidate_pos
                # Check if paths cross (swap collision)
                dist_other_to_our_current = torch.norm(other_state.next_position - state.position).item()
                dist_us_to_other_current = torch.norm(candidate_pos - other_state.position).item()
                
                # If both distances are small, we're swapping positions
                if (dist_other_to_our_current < self.collision_margin and 
                    dist_us_to_other_current < self.collision_margin):
                    return True
                
                # Also check if paths are too close (edge collision)
                # Compute minimum distance between line segments
                seg1_start = state.position
                seg1_end = candidate_pos
                seg2_start = other_state.position
                seg2_end = other_state.next_position
                
                # Simple check: if segments are close, check minimum distance
                min_dist = self._min_distance_between_segments(seg1_start, seg1_end, seg2_start, seg2_end)
                if min_dist < self.collision_margin:
                    return True
        
        return False
    
    def _min_distance_between_segments(self, p1: torch.Tensor, p2: torch.Tensor, 
                                       p3: torch.Tensor, p4: torch.Tensor) -> float:
        """Compute minimum distance between two line segments."""
        # Vector from p1 to p2
        d1 = p2 - p1
        # Vector from p3 to p4
        d2 = p4 - p3
        # Vector from p1 to p3
        r = p1 - p3
        
        a = torch.dot(d1, d1).item()
        e = torch.dot(d2, d2).item()
        f = torch.dot(d2, r).item()
        
        # Check if segments are degenerate
        if a < 1e-6 and e < 1e-6:
            return torch.norm(p1 - p3).item()
        if a < 1e-6:
            # First segment is a point
            t = max(0.0, min(1.0, f / e))
            closest = p3 + t * d2
            return torch.norm(p1 - closest).item()
        if e < 1e-6:
            # Second segment is a point
            t = max(0.0, min(1.0, -torch.dot(d1, r).item() / a))
            closest = p1 + t * d1
            return torch.norm(closest - p3).item()
        
        c = torch.dot(d1, r).item()
        b = torch.dot(d1, d2).item()
        
        denom = a * e - b * b
        if abs(denom) < 1e-6:
            # Segments are parallel
            t0 = c / a
            t1 = (b + c) / a
            if t0 > t1:
                t0, t1 = t1, t0
            if t1 < 0 or t0 > 1:
                # Segments don't overlap
                dist1 = torch.norm(p1 - p3).item()
                dist2 = torch.norm(p1 - p4).item()
                dist3 = torch.norm(p2 - p3).item()
                dist4 = torch.norm(p2 - p4).item()
                return min(dist1, dist2, dist3, dist4)
            else:
                # Segments overlap
                return 0.0
        
        s = (b * f - c * e) / denom
        t = (a * f - b * c) / denom
        
        s = max(0.0, min(1.0, s))
        t = max(0.0, min(1.0, t))
        
        closest1 = p1 + s * d1
        closest2 = p3 + t * d2
        return torch.norm(closest1 - closest2).item()
    
    def _count_collisions(self, planned_trajectories: List[torch.Tensor]) -> int:
        """Count total collisions using MMD/visual approach (matches animation)."""
        if len(planned_trajectories) == 0 or self.reference_robot is None:
            return 0
        
        # Extract position trajectories
        paths_pos_l = [self.reference_robot.get_position(path) for path in planned_trajectories]
        
        if params.debug:
            # Compare CBS approach (densified) vs MMD approach (original)
            paths_pos_l_dense = densify_trajs(paths_pos_l, 2)
            paths_pos_b_dense = torch.stack(paths_pos_l_dense).permute(1, 0, 2)
            collisions_dense, _ = self.reference_robot.check_rr_collisions(paths_pos_b_dense)
            
            # MMD approach: use original trajectories (matches visual)
            paths_pos_b = torch.stack(paths_pos_l).permute(1, 0, 2)
            collisions_original, _ = self.reference_robot.check_rr_collisions(paths_pos_b)
            
            dense_count = collisions_dense.int().sum().item()
            original_count = collisions_original.int().sum().item()
            
            print(f"{YELLOW}Collision comparison: CBS/densified={dense_count}, MMD/visual={original_count}{RESET}")
            return original_count
        else:
            # Use MMD approach (matches visual animation)
            paths_pos_b = torch.stack(paths_pos_l).permute(1, 0, 2)
            collisions_pairwise_b, _ = self.reference_robot.check_rr_collisions(paths_pos_b)
            return collisions_pairwise_b.int().sum().item()
    
    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List[MultiPointConstraint] = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        """Render planned paths (same as original PIBT)."""
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        paths_l = [path.unsqueeze(0) for path in paths_l]
        
        if animation_duration is None or animation_duration == 0:
            fig, ax = create_fig_and_axes()
            for agent_id in range(self.num_agents):
                planner_visualizer.render_robot_trajectories(
                    fig=fig, ax=ax,
                    trajs=paths_l[agent_id],
                    start_state=self.start_state_pos_l[agent_id],
                    goal_state=self.goal_state_pos_l[agent_id],
                    colors=[self.agent_color_l[agent_id]],
                    constraints_l=constraints_l,
                    show_robot_in_image=show_robot_in_image
                )
            
            output_fpath = output_fpath or os.path.join(self.results_dir, 'pibt-fm-traj.png')
            if output_fpath[-4:] != '.png':
                output_fpath += '.png'
            print(f'Saving: file://{os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return
        
        output_fpath = output_fpath or os.path.join(self.results_dir, 'pibt-fm-traj.gif')
        print(f'Rendering: file://{os.path.abspath(output_fpath)}')
        planner_visualizer.animate_multi_robot_trajectories(
            trajs_l=paths_l,
            start_state_l=self.start_state_pos_l,
            goal_state_l=self.goal_state_pos_l,
            plot_trajs=plot_trajs,
            video_filepath=output_fpath,
            n_frames=max((2, paths_l[0].shape[1])) if n_frames is None else n_frames,
            anim_time=animation_duration,
            constraints=constraints_l,
            colors=self.agent_color_l
        )
