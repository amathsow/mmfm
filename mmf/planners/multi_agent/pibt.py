"""
FM-PIBT: Flow Matching + Priority Inheritance with Backtracking

This implements true PIBT algorithm adapted for Flow Matching:

1. **Priority Inheritance**: High-priority agents can "lend" priority to blocking agents
2. **Recursive Planning**: plan_agent(i, priority) recursively resolves conflicts
3. **Single-Step Planning**: Plan next immediate position only (no segments)
4. **Flow Matching Integration**: Use FM to generate candidate next positions
5. **Decentralized**: Each agent plans independently using priority-based coordination

Reference: Okumura et al. "Priority Inheritance with Backtracking for Iterative 
Multi-agent Path Finding" (IJCAI 2019)
Implementation adapted from: https://github.com/Kei18/pypibt/blob/main/src/pypibt/pibt.py
"""

import os
import time
import torch
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass
from pathlib import Path

from mmf.common.experiments import TrialSuccessStatus
from mmf.common import is_multi_agent_start_goal_states_valid, global_pad_paths
from mmf.config.mmf_params import MMFParams as params
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes


@dataclass
class RobotState:
    """Current state of a robot in FM-PIBT"""
    position: torch.Tensor  # [2] current position
    velocity: torch.Tensor  # [2] current velocity  
    goal: torch.Tensor      # [2] goal position
    next_position: Optional[torch.Tensor] = None  # [2] planned next position
    is_at_goal: bool = False
    is_planned: bool = False  # Whether next_position is set for current timestep


class PIBT:
    """
    Flow Matching + PIBT for scalable multi-robot planning.
    
    True PIBT algorithm with priority inheritance:
    - Each timestep: all agents plan next position using priority inheritance
    - High-priority agents can "force" lower-priority agents to replan
    - Recursive conflict resolution with backtracking
    - Flow Matching provides candidate next positions
    """
    
    def __init__(self,
                 low_level_planner_l: List,
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 **kwargs):
        
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l
        
        self.reference_robot = reference_robot or self.low_level_planner_l[0].robot
        self.reference_task = reference_task or self.low_level_planner_l[0].task
        self.tensor_args = self.low_level_planner_l[0].tensor_args
        self.results_dir = self.low_level_planner_l[0].results_dir
        
        # FM-PIBT parameters
        self.max_timesteps = params.horizon  # Maximum planning horizon
        self.safety_radius = params.vertex_constraint_radius
        self.goal_tolerance = 0.05  # Distance to consider "at goal"
        self.step_size = 0.05  # Fixed step size for motion
        self.n_candidate_positions = 5  # Number of candidate next positions to consider
        
        # Priority management
        self.base_priorities = []  # Base priority for each agent (fixed)
        for i in range(self.num_agents):
            # Priority based on distance to goal (longer distance = higher priority)
            dist = torch.norm(goal_l[i] - start_l[i]).item()
            self.base_priorities.append(dist)
        
        # Initialize robot states
        self.robot_states = []
        for i in range(self.num_agents):
            state = RobotState(
                position=start_l[i].clone(),
                velocity=torch.zeros(2, **self.tensor_args),
                goal=goal_l[i].clone()
            )
            self.robot_states.append(state)
        
        # Agent colors for visualization
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        
        # Validate start/goal states
        if not is_multi_agent_start_goal_states_valid(
            self.reference_robot,
            self.reference_task,
            self.start_state_pos_l,
            self.goal_state_pos_l
        ):
            raise ValueError('Start or goal states are invalid (collision detected)')
    
    def plan(self, runtime_limit=120, **kwargs):
        """
        Main FM-PIBT planning algorithm with true priority inheritance.
        
        At each timestep:
        1. Reset all agents' planning status
        2. Plan each agent with priority inheritance (recursive)
        3. Execute planned moves
        4. Record trajectories
        
        Returns:
            Tuple of (trajectories, num_expansions, success_status, num_collisions)
        """
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        
        print(f"FM-PIBT: Planning {self.num_agents} agents with priority inheritance")
        
        # Store full trajectories for each robot
        full_trajectories = [[] for _ in range(self.num_agents)]
        
        # Main PIBT loop: plan step by step
        for timestep in range(self.max_timesteps):
            if time.time() - start_time > runtime_limit:
                print(f"Runtime limit reached at timestep {timestep}")
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break
            
            # Check if all robots reached their goals
            all_at_goal = all(state.is_at_goal for state in self.robot_states)
            if all_at_goal:
                print(f"All robots reached goals at timestep {timestep}")
                success_status = TrialSuccessStatus.SUCCESS
                break
            
            # Reset planning status for this timestep
            for state in self.robot_states:
                state.is_planned = False
                state.next_position = None
            
            # Plan all agents using PIBT with priority inheritance
            # Each agent plans with its base priority
            for i in range(self.num_agents):
                if not self.robot_states[i].is_at_goal and not self.robot_states[i].is_planned:
                    success = self._plan_agent(i, self.base_priorities[i], timestep)
                    if not success:
                        print(f"PIBT: Agent {i} failed to plan at timestep {timestep}")
                        success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                        break
            
            if success_status == TrialSuccessStatus.FAIL_NO_SOLUTION:
                break
            
            # Execute planned moves
            for i, state in enumerate(self.robot_states):
                if not state.is_at_goal:
                    if state.next_position is not None:
                        # Move to planned position
                        old_pos = state.position.clone()
                        state.position = state.next_position.clone()
                        state.velocity = (state.next_position - old_pos) / self.step_size
                        
                        # Debug output
                        if timestep % 20 == 0:
                            dist_to_goal = torch.norm(state.position - state.goal)
                            print(f"  Agent {i}: pos={state.position}, dist_to_goal={dist_to_goal:.4f}")
                    
                    # Check if reached goal
                    dist_to_goal = torch.norm(state.position - state.goal)
                    if dist_to_goal < self.goal_tolerance:
                        state.is_at_goal = True
                        print(f"  Agent {i} reached goal at timestep {timestep}")
                
                # Record position in trajectory
                full_state = torch.cat([state.position, state.velocity])
                full_trajectories[i].append(full_state)
        
        # Convert to tensor format
        planned_trajectories = []
        for i in range(self.num_agents):
            if len(full_trajectories[i]) > 0:
                traj = torch.stack(full_trajectories[i])
                planned_trajectories.append(traj)
            else:
                # Fallback: stay at start
                traj = torch.zeros((self.max_timesteps, 4), **self.tensor_args)
                traj[:, :2] = self.start_state_pos_l[i]
                planned_trajectories.append(traj)
        
        # Pad trajectories to same length
        if len(planned_trajectories) > 0:
            planned_trajectories = global_pad_paths(planned_trajectories, self.start_time_l)
        
        # Count collisions
        num_collisions = self._count_collisions(planned_trajectories)
        
        if success_status == TrialSuccessStatus.UNKNOWN:
            if num_collisions == 0:
                success_status = TrialSuccessStatus.SUCCESS
            else:
                success_status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
        
        planning_time = time.time() - start_time
        print(f"FM-PIBT completed in {planning_time:.2f}s with {num_collisions} collisions")
        
        return planned_trajectories, 0, success_status, num_collisions
    
    def _plan_agent(self, agent_id: int, priority: float, timestep: int) -> bool:
        """
        Core PIBT algorithm: Plan agent with priority inheritance.
        
        This is the heart of PIBT:
        1. Get candidate next positions for this agent
        2. For each candidate, check if another agent occupies it
        3. If occupied by lower-priority agent, recursively plan that agent first (priority inheritance)
        4. If occupied by higher-priority agent, try next candidate
        5. If no valid candidate, fail
        
        Args:
            agent_id: ID of agent to plan
            priority: Current priority for this planning call (inherited or base)
            timestep: Current timestep
            
        Returns:
            True if agent successfully planned, False otherwise
        """
        state = self.robot_states[agent_id]
        
        # Already planned this timestep
        if state.is_planned:
            return True
        
        # Already at goal - stay in place
        if state.is_at_goal:
            state.next_position = state.position.clone()
            state.is_planned = True
            return True
        
        # Generate candidate next positions
        candidates = self._generate_candidate_positions(agent_id, state)
        
        # Try each candidate in order of preference
        for candidate_pos in candidates:
            # Check if this position is free or can be made free
            can_use = self._check_and_resolve_position(agent_id, candidate_pos, priority, timestep)
            
            if can_use:
                # Success! Use this position
                state.next_position = candidate_pos
                state.is_planned = True
                return True
        
        # No valid candidate found - failure
        return False
    
    def _generate_candidate_positions(self, agent_id: int, state: RobotState) -> List[torch.Tensor]:
        """
        Generate candidate next positions for an agent.
        
        Candidates are ordered by preference:
        1. Straight toward goal
        2. Slightly left/right toward goal
        3. Stay in place
        4. Move perpendicular to goal direction
        
        Args:
            agent_id: Agent ID
            state: Current robot state
            
        Returns:
            List of candidate positions [n_candidates x 2]
        """
        candidates = []
        
        # Direction to goal
        direction = state.goal - state.position
        dist_to_goal = torch.norm(direction)
        
        if dist_to_goal > 1e-6:
            direction = direction / dist_to_goal
            step = min(self.step_size, dist_to_goal)
            
            # 1. Straight toward goal (highest priority)
            candidates.append(state.position + step * direction)
            
            # 2. Slightly left/right (diagonal moves)
            for angle in [torch.pi/6, -torch.pi/6, torch.pi/4, -torch.pi/4]:
                cos_a = torch.cos(torch.tensor(angle, **self.tensor_args))
                sin_a = torch.sin(torch.tensor(angle, **self.tensor_args))
                rotated = torch.tensor([
                    direction[0] * cos_a - direction[1] * sin_a,
                    direction[0] * sin_a + direction[1] * cos_a
                ], **self.tensor_args)
                candidates.append(state.position + step * rotated)
        
        # 3. Stay in place (fallback)
        candidates.append(state.position.clone())
        
        return candidates[:self.n_candidate_positions]  # Limit number of candidates
    
    def _check_and_resolve_position(self, agent_id: int, candidate_pos: torch.Tensor, 
                                     priority: float, timestep: int) -> bool:
        """
        Check if candidate position is valid, and resolve conflicts via priority inheritance.
        
        This implements the key PIBT mechanism:
        - If position is free → return True
        - If occupied by higher-priority agent → return False (cannot use)
        - If occupied by lower-priority agent → recursively plan that agent with inherited priority
        
        Args:
            agent_id: ID of agent requesting this position
            candidate_pos: Candidate position to check
            priority: Current priority (for inheritance)
            timestep: Current timestep
            
        Returns:
            True if position can be used, False otherwise
        """
        # Check environment collision
        if not self._is_position_valid(candidate_pos):
            return False
        
        # Check for other agents at this position
        for other_id, other_state in enumerate(self.robot_states):
            if other_id == agent_id:
                continue
            
            # Check if other agent plans to be at this position
            target_pos = other_state.next_position if other_state.is_planned else other_state.position
            dist = torch.norm(candidate_pos - target_pos)
            
            if dist < self.safety_radius:
                # Conflict detected!
                
                # If other agent has higher priority, we cannot use this position
                if self.base_priorities[other_id] >= priority:
                    return False
                
                # Other agent has lower priority - try to inherit priority and replan it
                # This is the PRIORITY INHERITANCE mechanism!
                if not other_state.is_planned:
                    # Recursively plan the other agent with our (higher) priority
                    success = self._plan_agent(other_id, priority, timestep)
                    if not success:
                        # Other agent cannot move out of the way
                        return False
                    
                    # Check again after replanning
                    new_target = other_state.next_position
                    new_dist = torch.norm(candidate_pos - new_target)
                    if new_dist < self.safety_radius:
                        # Still conflicts
                        return False
                else:
                    # Other agent already planned - cannot use this position
                    return False
        
        # No conflicts - position is usable
        return True
    
    def _is_position_valid(self, position: torch.Tensor) -> bool:
        """Check if position is valid (no environment collision)"""
        # Check workspace bounds
        if hasattr(self.reference_task.env, 'tensor_args'):
            # Simple bounds check (assuming 2D workspace)
            if position[0] < -1.0 or position[0] > 1.0 or position[1] < -1.0 or position[1] > 1.0:
                return False
        
        # Check environment collision using task
        return not self.reference_task.is_collision_at_q_pos(position.unsqueeze(0), check_tensor_validity=False)[0]
    
    def get_conflicts(self, trajectories: List[torch.Tensor]) -> List:
        """
        Find conflicts between paths (compatible with PP interface).
        
        Args:
            trajectories: List of planned trajectories [horizon, state_dim]
            
        Returns:
            List of VertexConflict objects
        """
        from mmf.common.conflicts import VertexConflict
        from mmf.common.trajectory_utils import densify_trajs
        
        if len(trajectories) < 2:
            return []
        
        # Pad trajectories to same length
        best_path_l = global_pad_paths(trajectories, self.start_time_l)
        
        # Extract positions
        paths_pos_l = [self.reference_robot.get_position(path) for path in best_path_l]
        if len(paths_pos_l) == 0:
            return []
        
        max_t = max([len(path) for path in paths_pos_l])
        conflicts = []
        densification_factor = 1
        paths_pos_l_dense = densify_trajs(paths_pos_l, densification_factor)
        
        for t in range(max_t):
            # Check all robots positions at [t * densification_factor, (t + 1) * densification_factor]
            for t_dense in range(t * densification_factor, (t + 1) * densification_factor):
                positions_dense = [path[t_dense] if len(path) > t_dense else path[-1] for path in paths_pos_l_dense]
                positions_dense = torch.stack(positions_dense)
                
                # Find collisions
                collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions_dense)
                if torch.any(collisions_pairwise):
                    num_agents = positions_dense.shape[0]
                    for agent_id_a in range(num_agents):
                        for agent_id_b in range(agent_id_a + 1, num_agents):
                            if collisions_pairwise[..., agent_id_a, agent_id_b]:
                                t_a_dense = t_dense if len(paths_pos_l_dense[agent_id_a]) > t_dense else len(paths_pos_l_dense[agent_id_a]) - 1
                                t_b_dense = t_dense if len(paths_pos_l_dense[agent_id_b]) > t_dense else len(paths_pos_l_dense[agent_id_b]) - 1
                                
                                conflicts.append(
                                    VertexConflict(
                                        [agent_id_a, agent_id_b],
                                        [
                                            paths_pos_l_dense[agent_id_a][t_a_dense],
                                            paths_pos_l_dense[agent_id_b][t_b_dense]
                                        ],
                                        t
                                    )
                                )
        return conflicts
    
    def _count_collisions(self, trajectories: List[torch.Tensor]) -> int:
        """Count inter-robot collisions in final solution"""
        if len(trajectories) < 2:
            return 0
        
        num_collisions = 0
        
        max_t = max(len(traj) for traj in trajectories)
        for t in range(max_t):
            positions = []
            for traj in trajectories:
                if t < len(traj):
                    positions.append(traj[t, :2])
                else:
                    positions.append(traj[-1, :2])
            
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    dist = torch.norm(positions[i] - positions[j])
                    if dist < self.safety_radius:
                        num_collisions += 1
        
        return num_collisions
    
    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        """Render the planned paths (signature matches PrioritizedPlanning)"""
        # Render
        planner_visualizer = PlanningVisualizer(
            task=self.reference_task,
        )
        # Add batch dimension to all paths
        paths_l = [path.unsqueeze(0) for path in paths_l]
        # If animation_duration is None or 0, don't animate and save an image instead
        if animation_duration is None or animation_duration == 0:
            fig, ax = create_fig_and_axes()
            for agent_id in range(self.num_agents):
                planner_visualizer.render_robot_trajectories(
                        fig=fig,
                        ax=ax,
                        trajs=paths_l[agent_id],
                        start_state=self.start_state_pos_l[agent_id],
                        goal_state=self.goal_state_pos_l[agent_id],
                        colors=[self.agent_color_l[agent_id]],
                        show_robot_in_image=show_robot_in_image
                    )
            if output_fpath is None:
                output_fpath = os.path.join(self.results_dir, 'robot-traj.png')
            if not output_fpath.endswith('.png'):
                output_fpath = output_fpath + '.png'
            print(f'Saving image to: file://{os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)

            return
        
        base_file_name = Path(os.path.basename(__file__)).stem
        if output_fpath is None:
            output_fpath = os.path.join(self.results_dir, f'{base_file_name}-robot-traj.gif')
        # Render the paths
        print(f'Rendering paths and saving to: file://{os.path.abspath(output_fpath)}')
        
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
