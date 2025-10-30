"""
FM-PIBT: Fast Version with Optimizations

Key speed improvements:
1. Longer segments (less replanning)
2. Fewer FM samples
3. Faster ODE solver
4. Conditional replanning only when needed
5. Reuse segments when possible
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
from mmf.common.constraints import MultiPointConstraint
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes


@dataclass
class RobotState:
    """Current state of a robot in FM-PIBT"""
    position: torch.Tensor
    velocity: torch.Tensor
    goal: torch.Tensor
    next_position: Optional[torch.Tensor] = None
    next_velocity: Optional[torch.Tensor] = None
    is_at_goal: bool = False
    is_planned: bool = False
    fm_segment: Optional[torch.Tensor] = None
    segment_index: int = 0


class PIBT:
    """
    Fast FM-PIBT Implementation
    
    Speed optimizations:
    - Plan longer segments (30 steps instead of 10)
    - Use fewer samples (3 instead of 8)
    - Use faster solver (euler instead of rkf45)
    - Only replan when actually needed
    - Cache and reuse segments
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
        
        # ========================================
        # SPEED OPTIMIZATIONS - Key parameters
        # ========================================
        self.segment_length = 30  # LONGER segments = less replanning (was 10)
        self.replan_threshold = 8  # Replan later (was 3)
        self.n_fm_samples = 3  # FEWER samples = faster (was 8 in old code)
        self.use_fast_solver = True  # Use euler instead of rkf45
        
        self.max_timesteps = params.horizon  # Limit planning to the model's horizon
        self.safety_radius = params.vertex_constraint_radius
        self.goal_tolerance = 0.05
        
        # Priority management
        self.base_priorities = []
        for i in range(self.num_agents):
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
        
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        
        if not is_multi_agent_start_goal_states_valid(
            self.reference_robot,
            self.reference_task,
            self.start_state_pos_l,
            self.goal_state_pos_l
        ):
            raise ValueError('Start or goal states are invalid')
        
        print(f"Fast FM-PIBT: {self.num_agents} agents, seg_len={self.segment_length}, samples={self.n_fm_samples}")
    
    def plan(self, runtime_limit=120, **kwargs):
        """Fast planning with minimal FM calls"""
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        
        print(f"FM-PIBT: Planning {self.num_agents} agents")
        
        # Generate initial segments ONCE
        print("Generating initial FM segments...")
        initial_gen_time = time.time()
        for i in range(self.num_agents):
            self._generate_fm_segment_fast(i, [])
        print(f"  Initial generation: {time.time() - initial_gen_time:.2f}s")
        
        full_trajectories = [[] for _ in range(self.num_agents)]
        num_replans = [0] * self.num_agents
        
        # Main loop
        for timestep in range(self.max_timesteps):
            if time.time() - start_time > runtime_limit:
                print(f"Runtime limit at timestep {timestep}")
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break
            
            # Check completion
            all_at_goal = all(state.is_at_goal for state in self.robot_states)
            if all_at_goal:
                print(f"Success at timestep {timestep}")
                success_status = TrialSuccessStatus.SUCCESS
                break
            
            has_conflict = self._check_imminent_conflicts()
            
            if has_conflict:
                # Use PIBT coordination
                for state in self.robot_states:
                    state.is_planned = False
                    state.next_position = None
                
                for i in range(self.num_agents):
                    if not self.robot_states[i].is_at_goal and not self.robot_states[i].is_planned:
                        success = self._plan_agent_fast(i, self.base_priorities[i], timestep)
                        if not success:
                            print(f"Agent {i} failed at t={timestep}")
                            success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                            break
                
                if success_status == TrialSuccessStatus.FAIL_NO_SOLUTION:
                    break
            else:
                # No conflict: just follow segments directly
                for i, state in enumerate(self.robot_states):
                    if not state.is_at_goal and state.fm_segment is not None:
                        if state.segment_index < len(state.fm_segment):
                            state.next_position = state.fm_segment[state.segment_index, :2]
                            state.next_velocity = state.fm_segment[state.segment_index, 2:]
            
            # Execute moves
            for i, state in enumerate(self.robot_states):
                if not state.is_at_goal:
                    if state.next_position is not None:
                        state.position = state.next_position.clone()
                        if state.next_velocity is not None:
                            state.velocity = state.next_velocity.clone()
                        
                        if state.fm_segment is not None:
                            state.segment_index += 1
                    
                    # Check goal
                    if torch.norm(state.position - state.goal) < self.goal_tolerance:
                        state.is_at_goal = True
                        print(f"  Agent {i} reached goal at t={timestep}")
                    
                    # Check if need replan (only when almost done with segment)
                    if state.fm_segment is not None:
                        steps_left = len(state.fm_segment) - state.segment_index
                        if steps_left <= self.replan_threshold and not state.is_at_goal:
                            self._generate_fm_segment_fast(i, []) # PIBT handles conflicts, no constraints needed
                            num_replans[i] += 1
                
                full_state = torch.cat([state.position, state.velocity])
                full_trajectories[i].append(full_state)
            
            if timestep % 50 == 0:
                num_at_goal = sum(s.is_at_goal for s in self.robot_states)
                print(f"  t={timestep}: {num_at_goal}/{self.num_agents} at goal, replans={sum(num_replans)}")
        
        # Convert trajectories
        planned_trajectories = []
        for i in range(self.num_agents):
            if len(full_trajectories[i]) > 0:
                traj = torch.stack(full_trajectories[i])
            else:
                # This happens if an agent never moved (e.g., already at goal)
                traj = torch.zeros((1, 4), **self.tensor_args)
                traj[0, :2] = self.start_state_pos_l[i]
            planned_trajectories.append(traj)

        if len(planned_trajectories) > 0:
            planned_trajectories = global_pad_paths(planned_trajectories, self.start_time_l)
        
        num_collisions = self._count_collisions(planned_trajectories)
        
        if success_status == TrialSuccessStatus.UNKNOWN:
            success_status = (TrialSuccessStatus.SUCCESS if num_collisions == 0 
                            else TrialSuccessStatus.FAIL_COLLISION_AGENTS)
        
        planning_time = time.time() - start_time
        print(f"Completed in {planning_time:.2f}s, {sum(num_replans)} total replans, {num_collisions} collisions")
        
        return planned_trajectories, 0, success_status, num_collisions
    
    def _generate_fm_segment_fast(self, agent_id: int, constraints_l: List):
        """
        FAST FM segment generation with optimizations
        """
        state = self.robot_states[agent_id]
        if state.is_at_goal:
            return
        
        fm_planner = self.low_level_planner_l[agent_id]
        
        # Update start/goal
        fm_planner.start_state_pos = state.position.clone()
        fm_planner.goal_state_pos = state.goal.clone()
        
        # Update hard conditions
        start_state = torch.cat([state.position, state.velocity])
        goal_state = torch.cat([state.goal, torch.zeros(2, **self.tensor_args)])
        mini_traj = torch.stack([start_state, goal_state])
        hard_conds = fm_planner.dataset.get_hard_conditions(
            mini_traj,
            normalize=True
        )
        fm_planner.hard_conds = hard_conds
        
        try:
            # ==========================================
            # SPEED OPTIMIZATION: Direct model call
            # ==========================================
            
            # Add constraints if provided
            if len(constraints_l) > 0:
                cost_constraints_l = []
                from mp_baselines.planners.costs.cost_functions import CostConstraint
                for c in constraints_l:
                    cost_constraints_l.append(
                        CostConstraint(
                            fm_planner.robot,
                            self.segment_length,  # Use our segment length, not full horizon
                            q_l=c.get_q_l(),
                            traj_range_l=c.get_t_range_l(),
                            radius_l=c.radius_l,
                            is_soft=c.is_soft,
                            tensor_args=self.tensor_args
                        )
                    )
                fm_planner.guide.add_extra_costs(
                    cost_constraints_l,
                    [fm_planner.weight_grad_cost_constraints] * len(cost_constraints_l)
                )
            
            # Fast inference with minimal samples
            with torch.no_grad():
                trajs_normalized = fm_planner.model.run_inference(
                    context=None,
                    hard_conds=hard_conds,
                    n_samples=self.n_fm_samples,
                    horizon=fm_planner.n_support_points,  # FIX: Use the planner's n_support_points
                    return_chain=False,
                    sampling_method='euler' if self.use_fast_solver else 'rkf45',
                )
            
            # Clean up constraints
            if len(constraints_l) > 0:
                fm_planner.guide.reset_extra_costs()
            
            # Unnormalize
            trajs = fm_planner.dataset.unnormalize_trajectories(trajs_normalized)
            
            # Pick best collision-free trajectory
            trajs_free, trajs_free_idxs, _, _, _ = fm_planner.task.get_trajs_collision_and_free(
                trajs, return_indices=True
            )
            
            if trajs_free is not None and len(trajs_free) > 0:
                best_traj = trajs_free[0]  # Just take first free traj (don't compute costs)
            else:
                best_traj = trajs[0]  # Use first traj even if collision
            
            state.fm_segment = best_traj
            state.segment_index = 0
            
        except Exception as e:
            print(f"FM error for agent {agent_id}: {e}")
            state.fm_segment = self._create_fallback_segment(agent_id)
            state.segment_index = 0
    
    def _check_imminent_conflicts(self) -> bool:
        """Quick check if any agents will collide in next few steps"""
        lookahead = 3
        
        for i in range(self.num_agents):
            if self.robot_states[i].is_at_goal or self.robot_states[i].fm_segment is None:
                continue
            
            state_i = self.robot_states[i]
            idx_i = state_i.segment_index
            
            for j in range(i + 1, self.num_agents):
                if self.robot_states[j].is_at_goal or self.robot_states[j].fm_segment is None:
                    continue
                
                state_j = self.robot_states[j]
                idx_j = state_j.segment_index
                
                # Check next few steps
                for k in range(lookahead):
                    if idx_i + k >= len(state_i.fm_segment) or idx_j + k >= len(state_j.fm_segment):
                        break
                    
                    pos_i = state_i.fm_segment[idx_i + k, :2]
                    pos_j = state_j.fm_segment[idx_j + k, :2]
                    
                    if torch.norm(pos_i - pos_j) < self.safety_radius:
                        return True
        
        return False
    
    def _plan_agent_fast(self, agent_id: int, priority: float, timestep: int) -> bool:
        """Simplified PIBT - just follow segment or replan"""
        state = self.robot_states[agent_id]
        
        if state.is_planned or state.is_at_goal:
            return True
        
        # Try to follow current segment
        if state.fm_segment is not None and state.segment_index < len(state.fm_segment):
            candidate_pos = state.fm_segment[state.segment_index, :2]
            
            if self._check_position_conflicts(agent_id, candidate_pos, priority):
                state.next_position = candidate_pos
                state.next_velocity = state.fm_segment[state.segment_index, 2:]
                state.is_planned = True
                return True
        
        # Need to replan with constraints
        self._generate_fm_segment_fast(agent_id, []) # PIBT handles conflicts, no constraints needed
        
        if state.fm_segment is not None and len(state.fm_segment) > 0:
            state.next_position = state.fm_segment[0, :2]
            state.next_velocity = state.fm_segment[0, 2:]
            state.segment_index = 0
            state.is_planned = True
            return True
        
        return False
    
    def _check_position_conflicts(self, agent_id: int, candidate_pos: torch.Tensor, 
                                   priority: float) -> bool:
        """Quick conflict check without recursive resolution"""
        # Environment check
        state = torch.cat([candidate_pos, torch.zeros(2, **self.tensor_args)])
        if self.reference_task.compute_collision(state.unsqueeze(0))[0] != 0:
            return False
        
        # Check other agents
        for other_id, other_state in enumerate(self.robot_states):
            if other_id == agent_id or other_state.is_at_goal:
                continue
            
            # Check next position or current position
            if other_state.next_position is not None:
                target_pos = other_state.next_position
            elif other_state.fm_segment is not None and other_state.segment_index < len(other_state.fm_segment):
                target_pos = other_state.fm_segment[other_state.segment_index, :2]
            else:
                target_pos = other_state.position
            
            if torch.norm(candidate_pos - target_pos) < self.safety_radius:
                return False
        
        return True
    
    def _create_fallback_segment(self, agent_id: int) -> torch.Tensor:
        """Simple straight-line fallback"""
        state = self.robot_states[agent_id]
        direction = state.goal - state.position
        dist = torch.norm(direction)
        
        if dist > 1e-6:
            direction = direction / dist
        else:
            direction = torch.zeros(2, **self.tensor_args)
        
        segment = []
        step_size = 0.05
        for i in range(self.segment_length):
            pos = state.position + direction * step_size * i
            vel = direction * step_size
            segment.append(torch.cat([pos, vel]))
        
        return torch.stack(segment)
    
    def _count_collisions(self, trajectories: List[torch.Tensor]) -> int:
        """Count collisions in solution"""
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
                    if torch.norm(positions[i] - positions[j]) < self.safety_radius:
                        num_collisions += 1
        
        return num_collisions
    
    def get_conflicts(self, trajectories: List[torch.Tensor]) -> List:
        """Find conflicts (for compatibility)"""
        from mmf.common.conflicts import VertexConflict
        from mmf.common.trajectory_utils import densify_trajs
        
        if len(trajectories) < 2:
            return []
        
        best_path_l = global_pad_paths(trajectories, self.start_time_l)
        paths_pos_l = [self.reference_robot.get_position(path) for path in best_path_l]
        
        if len(paths_pos_l) == 0:
            return []
        
        max_t = max([len(path) for path in paths_pos_l])
        conflicts = []
        paths_pos_l_dense = densify_trajs(paths_pos_l, 1)
        
        for t in range(max_t):
            positions_dense = [path[t] if len(path) > t else path[-1] 
                              for path in paths_pos_l_dense]
            positions_dense = torch.stack(positions_dense)
            
            collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions_dense)
            if torch.any(collisions_pairwise):
                num_agents = positions_dense.shape[0]
                for agent_id_a in range(num_agents):
                    for agent_id_b in range(agent_id_a + 1, num_agents):
                        if collisions_pairwise[..., agent_id_a, agent_id_b]:
                            t_a_dense = t if len(paths_pos_l_dense[agent_id_a]) > t else len(paths_pos_l_dense[agent_id_a]) - 1
                            t_b_dense = t if len(paths_pos_l_dense[agent_id_b]) > t else len(paths_pos_l_dense[agent_id_b]) - 1
                            
                            conflicts.append(
                                VertexConflict(
                                    [agent_id_a, agent_id_b],
                                    [paths_pos_l_dense[agent_id_a][t_a_dense],
                                     paths_pos_l_dense[agent_id_b][t_b_dense]],
                                    t
                                )
                            )
        return conflicts
    
    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, 
                     plot_trajs=True, show_robot_in_image=True):
        """Render paths"""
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
                        show_robot_in_image=show_robot_in_image
                    )
            if output_fpath is None:
                output_fpath = os.path.join(self.results_dir, 'robot-traj.png')
            if not output_fpath.endswith('.png'):
                output_fpath = output_fpath + '.png'
            print(f'Saving to: file://{os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return
        
        base_file_name = Path(os.path.basename(__file__)).stem
        if output_fpath is None:
            output_fpath = os.path.join(self.results_dir, f'{base_file_name}-robot-traj.gif')
        
        print(f'Rendering to: file://{os.path.abspath(output_fpath)}')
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

