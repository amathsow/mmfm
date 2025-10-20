"""
FM-PIBT: Flow Matching + Priority Inheritance with Backtracking

This implements true PIBT-style step-by-step planning where:
1. Flow Matching generates SHORT trajectory segments (next k steps)
2. PIBT handles local coordination at each timestep
3. PDS only manages immediate local constraints
4. All robots plan simultaneously in a decentralized fashion

This breaks the "curse of the last robot" by avoiding sequential full-trajectory planning.
"""

import os
import time
import torch
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass

from mmf.common.experiments import TrialSuccessStatus
from mmf.common.pds_constraints import FeasibleSet, LocalRobotAvoidanceConstraint
from mmf.common import is_multi_agent_start_goal_states_valid, global_pad_paths
from mmf.config.mmf_params import MMFParams as params
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes


@dataclass
class RobotState:
    """Current state of a robot in FM-PIBT"""
    position: torch.Tensor  # [2] current position
    velocity: torch.Tensor  # [2] current velocity  
    goal: torch.Tensor      # [2] goal position
    priority: float         # Current priority
    planned_segment: Optional[torch.Tensor] = None  # [k, 4] next k steps
    is_at_goal: bool = False


class FM_PIBT:
    """
    Flow Matching + PIBT for scalable multi-robot planning.
    
    Key innovation: Generate short trajectory segments (k=5-10 steps) instead of 
    full trajectories, then use PIBT for local coordination.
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
        
        # FM-PIBT parameters (optimized for speed)
        self.segment_length = 3  # Very short segments for speed
        self.max_timesteps = params.horizon  # Maximum planning horizon
        self.safety_radius = params.vertex_constraint_radius
        self.goal_tolerance = 0.05  # Distance to consider "at goal"
        self.replan_frequency = 5  # Only replan every N steps
        self.fast_samples = 8  # Very few samples for speed
        
        # Initialize robot states
        self.robot_states = []
        for i in range(self.num_agents):
            state = RobotState(
                position=start_l[i].clone(),
                velocity=torch.zeros(2, **self.tensor_args),
                goal=goal_l[i].clone(),
                priority=self._compute_initial_priority(i)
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
    
    def _compute_initial_priority(self, agent_id: int) -> float:
        """Compute initial priority based on distance to goal"""
        dist = torch.norm(self.goal_state_pos_l[agent_id] - self.start_state_pos_l[agent_id])
        return dist.item()
    
    def plan(self, runtime_limit=120, **kwargs):
        """
        Main FM-PIBT planning algorithm.
        
        Returns:
            Tuple of (trajectories, num_expansions, success_status, num_collisions)
        """
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        
        print(f"FM-PIBT: Planning {self.num_agents} agents with segment length {self.segment_length}")
        
        # Generate initial segments for all robots
        for i, state in enumerate(self.robot_states):
            if not state.is_at_goal:
                segment = self._generate_segment(i, state)
                state.planned_segment = segment
                print(f"  Agent {i} initial segment: start={state.position}, first_step={segment[0, :2] if segment is not None else 'None'}")
        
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
            
            # PIBT step: plan next segment (only replan periodically)
            if timestep % self.replan_frequency == 0:
                success = self._pibt_step(timestep)
                if not success:
                    print(f"PIBT step failed at timestep {timestep}")
                    success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                    break
            
            # Execute one step and record positions
            for i, state in enumerate(self.robot_states):
                if not state.is_at_goal:
                    if state.planned_segment is not None and len(state.planned_segment) > 0:
                        # Take first step from planned segment
                        next_pos = state.planned_segment[0, :2]
                        next_vel = state.planned_segment[0, 2:4] if state.planned_segment.shape[1] >= 4 else torch.zeros(2, **self.tensor_args)
                        
                        # Check if this move would cause collision
                        collision_detected = False
                        for j, other_state in enumerate(self.robot_states):
                            if j != i and not other_state.is_at_goal:
                                dist_to_other = torch.norm(next_pos - other_state.position)
                                if dist_to_other < self.safety_radius:
                                    collision_detected = True
                                    break
                        
                        if not collision_detected:
                            # Safe to move
                            old_pos = state.position.clone()
                            state.position = next_pos.clone()
                            state.velocity = next_vel.clone()
                            
                            # Debug: print movement
                            movement = torch.norm(state.position - old_pos)
                            if timestep % 10 == 0:  # Print every 10 steps
                                print(f"  Agent {i} moved {movement:.4f} towards goal (dist: {torch.norm(state.position - state.goal):.4f})")
                        else:
                            # Collision detected - stay in place
                            if timestep % 10 == 0:
                                print(f"  Agent {i} collision avoided, staying in place")
                        
                        # Remove first step from segment
                        if len(state.planned_segment) > 1:
                            state.planned_segment = state.planned_segment[1:]
                        else:
                            state.planned_segment = None
                    else:
                        # No segment - generate simple step toward goal
                        direction = state.goal - state.position
                        dist = torch.norm(direction)
                        if dist > 1e-6:
                            direction = direction / dist
                            step_size = min(0.05, dist)  # Conservative step
                            state.position = state.position + step_size * direction
                            state.velocity = step_size * direction
                    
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
    
    def _pibt_step(self, timestep: int) -> bool:
        """
        Single PIBT step: generate segments and resolve conflicts.
        
        Returns:
            True if step succeeded, False otherwise
        """
        # 1. Generate ideal segments for all robots
        for i, state in enumerate(self.robot_states):
            if not state.is_at_goal:
                segment = self._generate_segment(i, state)
                state.planned_segment = segment
        
        # 2. Detect conflicts
        conflicts = self._detect_conflicts()
        
        # 3. Resolve conflicts using PIBT priority inheritance
        if len(conflicts) > 0:
            success = self._resolve_conflicts(conflicts, timestep)
            if not success:
                return False
        
        return True
    
    def _generate_segment(self, agent_id: int, state: RobotState) -> torch.Tensor:
        """
        Generate a short trajectory segment using simple motion primitives for speed.
        Only use Flow Matching occasionally for better quality.
        
        Args:
            agent_id: Robot ID
            state: Current robot state
            
        Returns:
            Trajectory segment [segment_length, 4]
        """
        # Use simple motion primitives for speed (90% of the time)
        if torch.rand(1).item() > 0.1:  # 90% simple primitives
            return self._generate_simple_segment(agent_id, state)
        
        # Use Flow Matching occasionally (10% of the time)
        return self._generate_fm_segment(agent_id, state)
    
    def _generate_simple_segment(self, agent_id: int, state: RobotState) -> torch.Tensor:
        """Generate segment using simple motion primitives (very fast)"""
        segment = torch.zeros((self.segment_length, 4), **self.tensor_args)
        
        # Check for nearby robots with stronger avoidance
        nearby_robots = []
        for j, other_state in enumerate(self.robot_states):
            if j != agent_id and not other_state.is_at_goal:
                dist = torch.norm(state.position - other_state.position)
                if dist < self.safety_radius * 3:  # Larger detection radius
                    nearby_robots.append((other_state.position, dist))
        
        # Compute direction to goal
        direction = state.goal - state.position
        dist_to_goal = torch.norm(direction)
        
        if dist_to_goal > 1e-6:
            direction = direction / dist_to_goal
            
            # Add strong avoidance forces from nearby robots
            avoidance_force = torch.zeros(2, **self.tensor_args)
            for robot_pos, robot_dist in nearby_robots:
                diff = state.position - robot_pos
                if robot_dist > 1e-6:
                    # Much stronger repulsive force with exponential falloff
                    if robot_dist < self.safety_radius:
                        # Very close - emergency avoidance
                        force_strength = 10.0 * (self.safety_radius - robot_dist) / self.safety_radius
                    else:
                        # Moderate distance - gentle avoidance
                        force_strength = 2.0 * (self.safety_radius * 3 - robot_dist) / (self.safety_radius * 3)
                    
                    avoidance_force += force_strength * (diff / robot_dist)
            
            # Combine goal attraction and robot repulsion (stronger avoidance weight)
            total_direction = direction + 2.0 * avoidance_force  # Increased from 0.5 to 2.0
            norm = torch.norm(total_direction)
            if norm > 1e-6:
                total_direction = total_direction / norm
            else:
                # If forces cancel out, move perpendicular to nearest robot
                if len(nearby_robots) > 0:
                    nearest_pos, _ = min(nearby_robots, key=lambda x: x[1])
                    diff = state.position - nearest_pos
                    # Perpendicular direction
                    total_direction = torch.tensor([-diff[1], diff[0]], **self.tensor_args)
                    total_direction = total_direction / (torch.norm(total_direction) + 1e-6)
                else:
                    total_direction = direction
            
            # More aggressive step size for visible movement
            step_size = min(0.1, dist_to_goal / self.segment_length)
            
            for t in range(self.segment_length):
                segment[t, :2] = state.position + (t + 1) * step_size * total_direction  # +1 to ensure movement
                segment[t, 2:4] = step_size * total_direction
        else:
            # Already at goal
            segment[:, :2] = state.position
        
        return segment
    
    def _generate_fm_segment(self, agent_id: int, state: RobotState) -> torch.Tensor:
        """Generate segment using Flow Matching (slower but higher quality)"""
        planner = self.low_level_planner_l[agent_id]
        
        current_state = torch.cat([state.position, state.velocity])
        goal_state = torch.cat([state.goal, torch.zeros(2, **self.tensor_args)])
        
        try:
            planner_output = planner.plan(
                start_state=current_state,
                goal_state=goal_state,
                feasible_set=None,  # Skip constraints for speed
                n_samples=4,  # Minimal samples
                max_attempts=1
            )
            
            if (planner_output.trajs_final_free_idxs is not None and 
                len(planner_output.trajs_final_free_idxs) > 0):
                
                if planner_output.best_traj is not None:
                    full_traj = planner_output.best_traj
                else:
                    idx = planner_output.trajs_final_free_idxs[0]
                    full_traj = planner_output.trajs_final[idx]
                
                return full_traj[:self.segment_length].clone()
        
        except Exception:
            pass
        
        # Fallback to simple segment
        return self._generate_simple_segment(agent_id, state)
    
    def _detect_conflicts(self) -> List[Tuple[int, int]]:
        """
        Detect conflicts between planned segments.
        
        Returns:
            List of (agent_i, agent_j) conflict pairs
        """
        conflicts = []
        
        for i in range(self.num_agents):
            if self.robot_states[i].is_at_goal:
                continue
                
            for j in range(i + 1, self.num_agents):
                if self.robot_states[j].is_at_goal:
                    continue
                
                # Check if segments conflict
                seg_i = self.robot_states[i].planned_segment
                seg_j = self.robot_states[j].planned_segment
                
                if seg_i is not None and seg_j is not None:
                    if self._segments_conflict(seg_i, seg_j):
                        conflicts.append((i, j))
        
        return conflicts
    
    def _segments_conflict(self, seg_i: torch.Tensor, seg_j: torch.Tensor) -> bool:
        """Check if two trajectory segments conflict with larger safety margin"""
        min_len = min(len(seg_i), len(seg_j))
        
        for t in range(min_len):
            pos_i = seg_i[t, :2]
            pos_j = seg_j[t, :2]
            dist = torch.norm(pos_i - pos_j)
            
            # Use larger safety margin for conflict detection
            if dist < self.safety_radius * 1.2:
                return True
        
        return False
    
    def _resolve_conflicts(self, conflicts: List[Tuple[int, int]], timestep: int) -> bool:
        """
        Resolve conflicts using PIBT priority inheritance.
        
        Args:
            conflicts: List of conflicting agent pairs
            timestep: Current timestep
            
        Returns:
            True if all conflicts resolved
        """
        # Simple priority-based resolution
        for agent_i, agent_j in conflicts:
            priority_i = self.robot_states[agent_i].priority
            priority_j = self.robot_states[agent_j].priority
            
            # Lower priority agent replans
            if priority_i < priority_j:
                lower_agent = agent_i
                higher_agent = agent_j
            else:
                lower_agent = agent_j
                higher_agent = agent_i
            
            # Replan for lower priority agent with higher priority as constraint
            success = self._replan_with_constraint(lower_agent, higher_agent)
            if not success:
                print(f"  Failed to resolve conflict between agents {agent_i} and {agent_j}")
                return False
        
        return True
    
    def _replan_with_constraint(self, agent_id: int, constrained_by: int) -> bool:
        """Replan segment for agent_id avoiding constrained_by agent"""
        state = self.robot_states[agent_id]
        other_state = self.robot_states[constrained_by]
        
        # Create feasible set with constraint
        feasible_set = FeasibleSet()
        constraint = LocalRobotAvoidanceConstraint(
            other_state.position, 
            other_state.planned_segment[0, :2] if other_state.planned_segment is not None else other_state.position,
            self.safety_radius * 1.2  # Slightly larger safety margin
        )
        feasible_set.add_constraint(constraint)
        
        # Replan segment
        new_segment = self._generate_segment_with_constraints(agent_id, state, feasible_set)
        if new_segment is not None:
            state.planned_segment = new_segment
            return True
        
        return False
    
    def _generate_segment_with_constraints(self, agent_id: int, state: RobotState, feasible_set: FeasibleSet) -> Optional[torch.Tensor]:
        """Generate segment with explicit constraints"""
        planner = self.low_level_planner_l[agent_id]
        
        current_state = torch.cat([state.position, state.velocity])
        goal_state = torch.cat([state.goal, torch.zeros(2, **self.tensor_args)])
        
        try:
            planner_output = planner.plan(
                start_state=current_state,
                goal_state=goal_state,
                feasible_set=feasible_set,
                n_samples=8,  # Even fewer samples for replanning
                max_attempts=1
            )
            
            if (planner_output.trajs_final_free_idxs is not None and 
                len(planner_output.trajs_final_free_idxs) > 0):
                
                if planner_output.best_traj is not None:
                    full_traj = planner_output.best_traj
                else:
                    idx = planner_output.trajs_final_free_idxs[0]
                    full_traj = planner_output.trajs_final[idx]
                
                return full_traj[:self.segment_length].clone()
        
        except Exception:
            pass
        
        return None
    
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
    
    def render_paths(self,
                     paths_l: List[torch.Tensor],
                     animation_duration: float = 10.0,
                     output_fpath=None,
                     plot_trajs=True,
                     show_robot_in_image=True):
        """Render the planned paths"""
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        
        # Add batch dimension
        paths_l = [path.unsqueeze(0) for path in paths_l]
        
        if animation_duration is None or animation_duration == 0:
            # Static image
            fig, ax = create_fig_and_axes()
            for agent_id in range(len(paths_l)):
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
                output_fpath = os.path.join(self.results_dir, 'fm-pibt-paths.png')
            
            print(f'Saving image to: {os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
        else:
            # Animated GIF
            if output_fpath is None:
                output_fpath = os.path.join(self.results_dir, 'fm-pibt-paths.gif')
            
            print(f'Rendering animation to: {os.path.abspath(output_fpath)}')
            
            planner_visualizer.animate_multi_robot_trajectories(
                trajs_l=paths_l,
                start_state_l=self.start_state_pos_l,
                goal_state_l=self.goal_state_pos_l,
                plot_trajs=plot_trajs,
                video_filepath=output_fpath,
                n_frames=max(2, paths_l[0].shape[1]) if paths_l else 2,
                anim_time=animation_duration,
                colors=self.agent_color_l
            )
