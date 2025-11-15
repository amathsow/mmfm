"""
Enhanced PIBT (EPIBT) + Flow Matching Planner

This implementation combines:
1. Enhanced PIBT's multi-action operations for better collision resolution
2. Flow Matching trajectory generation for smooth, learned trajectories  
3. Priority inheritance with backtracking for decentralized coordination
4. Continuous space handling via FM segments

Key features (based on "Enhancing PIBT via multi-action operations"):
- Multi-action operations (length 3-5) instead of single steps
- Better collision resolution in congested areas
- Enhanced priority inheritance for complex conflicts
- Integration with Flow Matching for continuous trajectory planning
- Maintains PIBT's scalability (thousands of agents in milliseconds)

Reference: https://expo25.leagueofrobotrunners.org/resources/No-Man-Sky.pdf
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
        self.max_timesteps = params.horizon * 2
        self.goal_tolerance = params.robot_planar_disk_radius * 0.5
        
        # Use shorter segments for more frequent PIBT replanning (better adaptation)
        self.segment_length = params.horizon // 2  # 32 timesteps (2 segments per horizon)
        self.replan_threshold = max(4, self.segment_length // 4)  # When to replan (8 timesteps)
        self.max_replans_per_agent = 10  # Maximum replanning attempts
        
        # EPIBT parameters
        self.operation_lengths = [3, 4, 5]  # Multi-action operation lengths
        self.preferred_operation_length = 4  # Default operation length
        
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
        
        # Collision checking
        self.collision_margin = params.robot_planar_disk_radius * 2.0
        
        print(f"{GREEN}EPIBT+FM: {self.num_agents} agents, segment_length={self.segment_length}, operation_lengths={self.operation_lengths}{RESET}")
    
    def plan(self, runtime_limit=1000, **kwargs):
        """Main planning loop combining PIBT coordination with FM trajectory generation."""
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        
        # Initialize: Generate initial segments for all agents
        print(f"{CYAN}Initializing trajectory segments...{RESET}")
        for i in range(self.num_agents):
            if not self.robot_states[i].is_at_goal:
                self._generate_segment(i, global_time=0)
        
        # Main planning loop
        full_trajectories = [[] for _ in range(self.num_agents)]
        global_timestep = 0
        
        while global_timestep < self.max_timesteps:
            if time.time() - start_time > runtime_limit:
                print(f"{YELLOW}Runtime limit at t={global_timestep}{RESET}")
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break
            
            # Check if replanning needed (approaching segment end or collision detected)
            self._check_and_replan(global_timestep)
            
            # PIBT step: coordinate next positions
            self.step()
            
            # Record states
            for i, state in enumerate(self.robot_states):
                full_state = torch.cat([state.position, state.velocity])
                full_trajectories[i].append(full_state)
            
            # Update priorities and check completion
            all_at_goal = True
            for i, state in enumerate(self.robot_states):
                if not state.is_at_goal:
                    all_at_goal = False
                    state.priority += 1
                else:
                    state.priority = state.priority - np.floor(state.priority)
            
            if all_at_goal:
                print(f"{GREEN}All agents reached goals at t={global_timestep}{RESET}")
                success_status = TrialSuccessStatus.SUCCESS
                break
            
            global_timestep += 1
        
        # Convert trajectories and pad to full horizon
        planned_trajectories = []
        for i in range(self.num_agents):
            if len(full_trajectories[i]) > 0:
                traj = torch.stack(full_trajectories[i])
                
                # Pad trajectory to full horizon if needed
                current_length = traj.shape[0]
                if current_length < params.horizon:
                    # Repeat final state for remaining timesteps
                    final_state = traj[-1].unsqueeze(0)  # Get last state
                    padding_needed = params.horizon - current_length
                    padding = final_state.repeat(padding_needed, 1)  # Repeat final state
                    traj = torch.cat([traj, padding], dim=0)  # Concatenate
                elif current_length > params.horizon:
                    # Truncate if somehow longer than horizon
                    traj = traj[:params.horizon]
            else:
                # Create trajectory with agent staying at start position
                traj = torch.zeros((params.horizon, 4), **self.tensor_args)
                traj[:, :2] = self.start_state_pos_l[i].unsqueeze(0).repeat(params.horizon, 1)
            
            planned_trajectories.append(traj)

        # Debug: Verify trajectory lengths
        if params.debug and len(planned_trajectories) > 0:
            traj_lengths = [traj.shape[0] for traj in planned_trajectories]
            print(f"{CYAN}Trajectory lengths: {traj_lengths} (expected: {params.horizon}){RESET}")

        if len(planned_trajectories) > 0:
            planned_trajectories = global_pad_paths(planned_trajectories, self.start_time_l)
        
        # Count collisions
        num_collisions = self._count_collisions(planned_trajectories)
        
        if success_status == TrialSuccessStatus.UNKNOWN:
            success_status = (TrialSuccessStatus.SUCCESS if num_collisions == 0 
                            else TrialSuccessStatus.FAIL_COLLISION_AGENTS)
        
        planning_time = time.time() - start_time
        print(f"{GREEN}Completed: {planning_time:.2f}s, {num_collisions} collisions{RESET}")
        
        # Print statistics
        total_replans = sum(state.num_replans for state in self.robot_states)
        print(f"{CYAN}Total replans: {total_replans}{RESET}")
        
        return planned_trajectories, 0, success_status, num_collisions
    
    def step(self) -> None:
        """PIBT coordination step: assign next positions for all agents."""
        
        # Reset planning state
        for state in self.robot_states:
            state.is_planned = False
            state.next_position = None
            state.next_velocity = None
        
        # Sort agents by priority (higher = earlier planning)
        agent_order = sorted(range(self.num_agents), 
                            key=lambda i: self.robot_states[i].priority, 
                            reverse=True)
        
        # Plan each agent with funcPIBT
        for i in agent_order:
            if not self.robot_states[i].is_planned and not self.robot_states[i].is_at_goal:
                self.funcPIBT(i)
    
        # Execute moves (EPIBT-style with multi-action operations)
        for i, state in enumerate(self.robot_states):
            if not state.is_at_goal:
                if state.next_position is not None:
                    # Update position
                    old_pos = state.position.clone()
                    state.position = state.next_position.clone()
                    if state.next_velocity is not None:
                        state.velocity = state.next_velocity.clone()
                    
                    # Update distance traveled
                    state.total_distance_traveled += torch.norm(state.position - old_pos).item()
                    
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
                    print(f"{GREEN}Agent {i} reached goal!{RESET}")
    
    def funcPIBT(self, agent_id: int, visited: Set[int] = None) -> bool:
        """
        Enhanced PIBT function with multi-action operations (EPIBT-style).
        
        Plans multi-step operations instead of single steps for better
        collision resolution in congested areas.
        """
        if visited is None:
            visited = set()
        
        if agent_id in visited:
            return False
        
        state = self.robot_states[agent_id]
        
        if state.is_planned or state.is_at_goal:
            return True
        
        visited.add(agent_id)
        
        # Get candidate multi-action operations
        operations = self._get_candidates(agent_id)
        
        # Try each operation
        for operation in operations:
            # Validate entire operation sequence
            if not self._is_valid_operation(agent_id, operation):
                continue
            
            # Check for conflicts with other agents
            conflicting_agents = self._get_conflicting_agents(agent_id, operation)
            
            # Try to resolve conflicts through priority inheritance
            conflicts_resolved = True
            for other_agent_id in conflicting_agents:
                other_state = self.robot_states[other_agent_id]
                
                if other_state.is_planned or other_state.is_at_goal:
                    conflicts_resolved = False
                    break
                
                # Priority inheritance - try to move conflicting agent
                if not self.funcPIBT(other_agent_id, visited):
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
            return True
        
        # Failed: stay in place
        state.next_position = state.position.clone()
        state.next_velocity = torch.zeros(2, **self.tensor_args)
        state.is_planned = True
        return False
    
    def _get_candidates(self, agent_id: int) -> List[Operation]:
        """
        Get candidate multi-action operations for agent (EPIBT-style).
        
        Priority order:
        1. Wait operation (stay in place)
        2. Operations from current FM segment (different lengths)
        3. Fallback: simple operation toward goal
        """
        state = self.robot_states[agent_id]
        operations = []
        
        # Operation 1: Wait operation (stay in place)
        wait_positions = [state.position.clone()]
        wait_velocities = [torch.zeros(2, **self.tensor_args)]
        wait_cost = self.dist_tables[agent_id].get(state.position)
        operations.append(Operation(
            positions=wait_positions,
            velocities=wait_velocities,
            length=1,
            cost=wait_cost
        ))
        
        # Operation 2: Multi-action operations from FM segment
        if state.current_segment is not None:
            for op_length in self.operation_lengths:
                operation = self._extract_operation_from_segment(agent_id, op_length)
                if operation is not None:
                    operations.append(operation)
        
        # Operation 3: Fallback - simple multi-step operation toward goal
        fallback_op = self._generate_fallback_operation(agent_id, self.preferred_operation_length)
        if fallback_op is not None:
            operations.append(fallback_op)
        
        # Sort by cost (distance to goal)
        operations = sorted(operations, key=lambda op: op.cost)
        
        return operations
    
    def _extract_operation_from_segment(self, agent_id: int, op_length: int) -> Optional[Operation]:
        """Extract a multi-action operation from the current FM segment."""
        state = self.robot_states[agent_id]
        
        if state.current_segment is None:
            return None
        
        positions = []
        velocities = []
        
        # Extract sequence of positions from segment
        for i in range(op_length):
            seg_idx = state.segment_index + i
            if seg_idx >= len(state.current_segment.positions):
                break
            
            positions.append(state.current_segment.positions[seg_idx].clone())
            
            # Get velocity if available
            if (state.current_segment.trajectory.shape[1] >= 4 and 
                seg_idx < len(state.current_segment.trajectory)):
                velocities.append(state.current_segment.trajectory[seg_idx, 2:4].clone())
            else:
                velocities.append(torch.zeros(2, **self.tensor_args))
        
        if len(positions) < 2:  # Need at least 2 positions for meaningful operation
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
        """Find agents that conflict with this operation sequence."""
        conflicting_agents = set()
        
        for position in operation.positions:
            # Check vertex conflicts (agents occupying same space)
            occupying_agent = self._get_occupying_agent(position, agent_id)
            if occupying_agent is not None:
                conflicting_agents.add(occupying_agent)
            
            # Check edge conflicts (crossing paths)
            for i, other_state in enumerate(self.robot_states):
                if i == agent_id or other_state.is_at_goal:
                    continue
                
                # Check if this position conflicts with other agent's planned operation
                if other_state.current_operation is not None:
                    for other_pos in other_state.current_operation.positions:
                        if torch.norm(position - other_pos).item() < self.collision_margin:
                            conflicting_agents.add(i)
                else:
                    # Check with other agent's current position
                    if torch.norm(position - other_state.position).item() < self.collision_margin:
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
        """Check if agents need replanning and trigger it."""
        for i, state in enumerate(self.robot_states):
            if state.is_at_goal:
                continue
            
            # Only replan when approaching segment end (let PIBT handle coordination)
            needs_replan = False
            
            if state.current_segment is None:
                needs_replan = True
            elif state.segment_index >= len(state.current_segment.positions) - self.replan_threshold:
                needs_replan = True
            
            if needs_replan and state.num_replans < self.max_replans_per_agent:
                # PIBT doesn't use constraints - coordination handled by priority inheritance
                if self._generate_segment(i, global_time, constraints=None):
                    state.num_replans += 1
                else:
                    print(f"{RED}Agent {i}: Replan failed{RESET}")
    
    
    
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
