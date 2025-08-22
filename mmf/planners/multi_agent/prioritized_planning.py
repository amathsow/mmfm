"""
Prioritized Planning (PP) with MMF+PP continuous constraint field integration
(Updated: adds plan_mmf_pp and a toggle in plan())

License: MIT (c) 2024 Yorai Shaoul
"""
# Standard imports.
import os
import time
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import numpy as np
from typing import Tuple, List, Optional
from enum import Enum
import concurrent.futures

from mmf.common.experiments import TrialSuccessStatus
# Project imports.
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes
from mmf.common.conflicts import VertexConflict, Conflict, PointConflict, EdgeConflict
from mmf.common.constraints import MultiPointConstraint, EdgeConstraint, VertexConstraint
from mmf.common.experiences import PathExperience, PathBatchExperience
from mmf.common.pretty_print import *
from mmf.common import densify_trajs, smooth_trajs, is_multi_agent_start_goal_states_valid, global_pad_paths
from mmf.config.mmf_params import MMFParams as params
from mmf.planners.multi_agent.cbs import SearchState  # Holding multi-agent paths and constraints information.
from mmf.planners.single_agent.flow_matching_planner import (
    FlowMatchingPlanner,
    FlowMatchingPlannerWithConstraints,  # NEW: constraint-aware variant
)

# Terminal colors
CYAN = '\033[96m'
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'


class PrioritizedPlanning:
    """
    Prioritized Planning (PP) algorithm with MMF+PP option.
    """
    def __init__(self, low_level_planner_l,
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 **kwargs):

        # Some parameters:
        self.low_level_choose_path_from_batch_strategy = params.low_level_choose_path_from_batch_strategy
        # Set the low level planners.
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        if start_time_l is None:
            start_time_l = [0] * self.num_agents
        self.start_time_l = start_time_l

        # Keep a reference robot for collision checking in a group of robots.
        if reference_robot is None:
            print(CYAN + 'Using the first robot in the low level planner list as the reference robot.' + RESET)
            self.reference_robot = self.low_level_planner_l[0].robot
        else:
            self.reference_robot = reference_robot
        if reference_task is None:
            print(CYAN + 'Using the first task in the low level planner list as the reference task.' + RESET)
            self.reference_task = self.low_level_planner_l[0].task
        else:
            self.reference_task = reference_task
        self.tensor_args = self.low_level_planner_l[0].tensor_args
        self.results_dir = self.low_level_planner_l[0].results_dir
        # Check for collisions between robots, and between robots and obstacles, in their start and goal states.
        if not is_multi_agent_start_goal_states_valid(self.reference_robot,
                                                      self.reference_task,
                                                      self.start_state_pos_l,
                                                      self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List[MultiPointConstraint] = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        # Render
        planner_visualizer = PlanningVisualizer(
            task=self.reference_task,
        )

        # Add batch dimension to all paths.
        paths_l = [path.unsqueeze(0) for path in paths_l]

        # If animation_duration is None or 0, don't animate and save an image instead.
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
        # Render the paths.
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

    # ---------------------------
    # Classic PP (unchanged API)
    # ---------------------------
    def plan(self, runtime_limit=1000, use_mmf_pp: bool = True):
        """
        Plan a path from start to goal. If use_mmf_pp=True, run continuous MMF+PP,
        otherwise fall back to classic discrete PP.
        """
        if use_mmf_pp:
            return self.plan_mmf_pp(runtime_limit=runtime_limit)

        startt = time.time()
        success_status = TrialSuccessStatus.UNKNOWN

        # Empty root node.
        root = SearchState([], [])
        for i in range(len(self.low_level_planner_l)):
            constraint_l = self.create_soft_constraints_from_other_agents_paths(root, agent_id=i)
            for c in constraint_l:
                # Make the constraints hard. This makes their collection act as a priority constraint.
                c.is_soft = False
                # Clip to range.
                c.t_range_l = [(max(0, min(t_range[0], params.horizon - 1)),
                                min(params.horizon - 1, t_range[1]))
                               for t_range in c.t_range_l]

            planner_output = self.low_level_planner_l[i](self.start_state_pos_l[i],
                                                         self.goal_state_pos_l[i],
                                                         constraints_l=constraint_l)
            if planner_output.trajs_final_free_idxs.shape[0] == 0:
                success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                break

            ix_best_traj = planner_output.idx_best_traj
            # Update the root node.
            root.path_bl.append(planner_output.trajs_final)
            root.ix_best_path_in_batch_l.append(ix_best_traj)
            root.conflict_l = self.get_conflicts(root)
            # Check if this agent i should use another path that has fewer conflicts.
            for ix_traj in planner_output.trajs_final_free_idxs:
                temp_state = root.get_copy()
                temp_state.ix_best_path_in_batch_l[i] = ix_traj
                conflict_l = self.get_conflicts(temp_state)
                if root.conflict_l is None:
                    root.ix_best_path_in_batch_l[i] = ix_traj
                    root.conflict_l = conflict_l
                if len(conflict_l) < len(root.conflict_l):
                    print(f'Found a path with fewer conflicts: {len(conflict_l)} < {len(root.conflict_l)}')
                    root.ix_best_path_in_batch_l[i] = ix_traj
                    root.conflict_l = conflict_l

            # Check if the runtime limit has been reached.
            if time.time() - startt > runtime_limit:
                print('Runtime limit reached.')
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break

        # Extract the best path from the batch.
        best_path_l = [root.path_bl[i][ix_best_path_in_batch].squeeze(0) for i, ix_best_path_in_batch in
                       enumerate(root.ix_best_path_in_batch_l)]
        # Check for conflicts.
        conflict_l = self.get_conflicts(root)
        print(RED + 'Conflicts root node:', len(conflict_l), RESET)
        if success_status == TrialSuccessStatus.UNKNOWN:
            if len(conflict_l) > 0:
                success_status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
            else:
                success_status = TrialSuccessStatus.SUCCESS

        # Global pad before returning.
        best_path_l = global_pad_paths(best_path_l, self.start_time_l)
        # Return the best path, the CT nodes expanded (0), success status, and num collisions in output.
        return best_path_l, 0, success_status, len(conflict_l)

    def create_soft_constraints_from_other_agents_paths(self, state: SearchState, agent_id: int) -> List[MultiPointConstraint]:
        """
        Create soft constraints from the paths of other agents.
        """
        if len(state.path_bl) == 0:
            return []

        agent_constraint_l = []  # The output list of soft constraints.
        q_l = []
        t_range_l = []
        radius_l = []
        num_agents_in_state = len(state.path_bl)
        for agent_id_other in range(num_agents_in_state):
            if agent_id_other != agent_id:
                best_path_other_agent = \
                    state.path_bl[agent_id_other][state.ix_best_path_in_batch_l[agent_id_other]].squeeze(0)
                best_path_pos_other_agent = self.reference_robot.get_position(best_path_other_agent)
                for t_other_agent in range(0, len(best_path_other_agent), 1):
                    t_agent = t_other_agent + self.start_time_l[agent_id_other] - self.start_time_l[agent_id]
                    # The last timestep index for this agent is the length of its path - 1.
                    if agent_id >= len(state.path_bl):
                        T_agent = len(best_path_other_agent) - 1
                    else:
                        T_agent = len(state.path_bl[agent_id][0]) - 1

                    if 1 <= t_agent <= T_agent:
                        q_l.append(best_path_pos_other_agent[t_other_agent])
                        t_range_l.append((t_agent, t_agent + 1))
                        # Use continuous guidance field radius: larger for smooth repulsion
                        robot_radius = getattr(params, 'robot_planar_disk_radius', 0.05)
                        collision_radius = 2 * robot_radius  # r_i + r_j
                        guidance_radius = collision_radius * 2.0
                        radius_l.append(guidance_radius)

        if len(q_l) > 0:
            soft_constraint = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
            soft_constraint.radius_l = radius_l
            soft_constraint.is_soft = True
            # Continuous-field metadata for downstream use
            soft_constraint.constraint_type = 'inter_robot_continuous'
            soft_constraint.lambda_dyn = 3.0
            agent_constraint_l.append(soft_constraint)
        return agent_constraint_l

    def create_continuous_guidance_constraints(self, planned_paths: List[torch.Tensor], 
                                               current_agent_id: int) -> List[MultiPointConstraint]:
        """
        Create continuous-space inter-robot collision constraints for MMF+PP.
        """
        if len(planned_paths) == 0:
            return []

        def _ensure_pos(path):
            return path[..., :2] if path.shape[-1] >= 2 else path

        q_l = []
        t_range_l = []
        radius_l = []
        
        # Robot collision parameters
        robot_radius = getattr(params, 'robot_planar_disk_radius', 0.05)
        collision_radius = 2 * robot_radius
        guidance_radius = collision_radius * 3.0  # Wider influence
        lambda_dyn = 4.0  # Guidance strength metadata
        
        # Higher-priority agents only
        for other_agent_id in range(current_agent_id):
            if other_agent_id >= len(planned_paths):
                continue
            pos_other = _ensure_pos(planned_paths[other_agent_id])
            T_other = pos_other.shape[0]
            for t_other in range(0, T_other, 2):
                t_agent = t_other + self.start_time_l[other_agent_id] - self.start_time_l[current_agent_id]
                if 0 <= t_agent < params.horizon:
                    q_l.append(pos_other[t_other])
                    t_start = max(0, t_agent - 3)
                    t_end = min(params.horizon - 1, t_agent + 4)
                    t_range_l.append((t_start, t_end))
                    radius_l.append(guidance_radius)

        if len(q_l) == 0:
            return []
            
        c = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
        c.radius_l = radius_l
        c.is_soft = True
        c.constraint_type = 'inter_robot_continuous'
        c.lambda_dyn = lambda_dyn
        c.agent_id = current_agent_id
        c.source_agent_id = 'mixed'
        print(f"Created continuous guidance field with {len(q_l)} points for agent {current_agent_id}")
        return [c]

    # ------------------------------------------
    # MMF+PP: continuous constraint field route
    # ------------------------------------------
    def plan_mmf_pp(self, runtime_limit=1000, **kwargs):
        """
        True MMF+PP: Multi-robot motion planning with constraint vector fields integrated
        during inference via a dynamic guide. No post-hoc filtering.
        """
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        planned_trajectories: List[torch.Tensor] = []
        
        # Hyperparameters (overridable via kwargs)
        lambda_repulsion_base = float(kwargs.get('lambda_repulsion_base', 2.0))
        lambda_goal_attraction = float(kwargs.get('lambda_goal_attraction', 0.1))
        priority_lambda_multiplier = float(kwargs.get('priority_lambda_multiplier', 0.5))
        influence_radius_multiplier = float(kwargs.get('influence_radius_multiplier', 4.0))
        constraint_epsilon = float(kwargs.get('constraint_epsilon', 1e-4))
        use_priority_scaling = bool(kwargs.get('use_priority_scaling', True))
        constraint_integration_method = kwargs.get('constraint_integration_method', 'rkf45')
        
        print(CYAN + "Starting True MMF+PP with constraint vector fields..." + RESET)
        print(f"  - Base λ_repulsion: {lambda_repulsion_base}, λ_goal: {lambda_goal_attraction}")
        print(f"  - Priority scaling: {priority_lambda_multiplier} per agent")
        print(f"  - Influence radius multiplier: {influence_radius_multiplier}x")
        
        for agent_id in range(self.num_agents):
            if time.time() - start_time > runtime_limit:
                print(RED + "Runtime limit reached." + RESET)
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break

            print(CYAN + f"Planning agent {agent_id} with vector field constraints..." + RESET)
            planner = self.low_level_planner_l[agent_id]

            # Ensure constraint-aware planner
            if not isinstance(planner, FlowMatchingPlannerWithConstraints):
                device_str = str(planner.device) if hasattr(planner, 'device') and hasattr(planner.device, 'type') else getattr(planner, 'device', 'cuda')
                planner = FlowMatchingPlannerWithConstraints(
                    model_dir=planner.model_dir,
                    device=device_str,
                    tensor_args=planner.tensor_args,
                    use_guidance=getattr(planner, 'use_guidance', True),
                    guide_scale=getattr(planner, 'guide_scale', 5.0),
                    collision_guide_scale=getattr(planner, 'collision_guide_scale', None),
                    n_flow_steps=getattr(planner, 'n_flow_steps', 25),
                    n_guide_steps=getattr(planner, 'n_guide_steps', 2),
                    start_guide_fraction=getattr(planner, 'start_guide_fraction', 0.7),
                    sampling_method=constraint_integration_method,
                    env=getattr(planner, 'env', None),
                    robot=getattr(planner, 'robot', None),
                    task=getattr(planner, 'task', None),
                    debug=getattr(planner, 'debug', False),
                    results_dir=getattr(planner, 'results_dir', None),
                )
                self.low_level_planner_l[agent_id] = planner

            # Configure field hyperparameters per priority
            if hasattr(planner, 'constraint_field'):
                if use_priority_scaling:
                    planner.constraint_field.lambda_repulsion = lambda_repulsion_base * (1.0 + agent_id * priority_lambda_multiplier)
                else:
                    planner.constraint_field.lambda_repulsion = lambda_repulsion_base
                planner.constraint_field.lambda_goal = lambda_goal_attraction
                planner.constraint_field.epsilon = constraint_epsilon
                robot_radius = getattr(params, 'robot_planar_disk_radius', 0.05)
                planner.constraint_field.influence_radius = robot_radius * influence_radius_multiplier
                print(f"  - λ_repulsion={planner.constraint_field.lambda_repulsion:.2f}, λ_goal={planner.constraint_field.lambda_goal:.2f}, R_inf={planner.constraint_field.influence_radius:.3f}")

            # Higher-priority agents act as dynamic obstacles
            other_trajs = [p.detach() for p in planned_trajectories]

            # Run constraint-aware inference
            out = planner.integrate_with_constraints(
                start_state=self.start_state_pos_l[agent_id],
                goal_state=self.goal_state_pos_l[agent_id],
                other_agent_trajectories=other_trajs,
                method=constraint_integration_method,
            )

            if (out.trajs_final is None) or (len(out.trajs_final) == 0):
                print(RED + f"Planning failed for agent {agent_id}" + RESET)
                success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                break

            best_idx = out.idx_best_traj if out.idx_best_traj is not None else 0
            best_trajectory = out.trajs_final[best_idx].detach()
            planned_trajectories.append(best_trajectory)
            print(GREEN + f"Agent {agent_id} planned successfully." + RESET)

        # Final status + conflict check
        if success_status == TrialSuccessStatus.UNKNOWN:
            conflicts = self._check_continuous_conflicts(planned_trajectories)
            print((RED if len(conflicts) else GREEN) + f"Final vector field conflicts: {len(conflicts)}" + RESET)
            success_status = TrialSuccessStatus.SUCCESS if len(conflicts) == 0 else TrialSuccessStatus.FAIL_COLLISION_AGENTS

        # Pad and return
        if planned_trajectories:
            planned_trajectories = global_pad_paths(planned_trajectories, self.start_time_l)
        
        num_conflicts = len(self._check_continuous_conflicts(planned_trajectories)) if planned_trajectories else 0
        planning_time = time.time() - start_time
        print(GREEN + f"True MMF+PP completed in {planning_time:.2f}s" + RESET)
        print("  - Constraint vector fields applied during inference (dynamic guide)")
        return planned_trajectories, 0, success_status, num_conflicts

    def _check_continuous_conflicts(self, trajectories: List[torch.Tensor]) -> List[Conflict]:
        """
        Check for conflicts in continuous space using robot collision detection.
        """
        if not trajectories:
            return []
        
        padded_paths = global_pad_paths(trajectories, self.start_time_l)
        paths_pos = [self.reference_robot.get_position(path) for path in padded_paths]
        
        conflicts = []
        max_t = max(len(path) for path in paths_pos)
        
        for t in range(max_t):
            positions = []
            for path in paths_pos:
                idx = min(t, len(path) - 1)
                positions.append(path[idx])
            positions = torch.stack(positions)
            
            # Check robot-robot collisions
            collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions)
            if torch.any(collisions_pairwise):
                num_agents = positions.shape[0]
                for a in range(num_agents):
                    for b in range(a + 1, num_agents):
                        if collisions_pairwise[..., a, b]:
                            conflicts.append(
                                VertexConflict([a, b], [positions[a], positions[b]], t)
                            )
        return conflicts

    def get_conflicts(self, state: SearchState) -> List[Conflict]:
        """
        Find conflicts between paths (classic discrete PP).
        """
        best_path_l = [state.path_bl[i][ix_best_path_in_batch].squeeze(0) for i, ix_best_path_in_batch in
                       enumerate(state.ix_best_path_in_batch_l)]
        best_path_l = global_pad_paths(best_path_l, self.start_time_l)

        paths_pos_l = [self.reference_robot.get_position(path) for path in best_path_l]
        if len(paths_pos_l) == 0:
            return []
        max_t = max([len(path) for path in paths_pos_l])
        conflicts = []
        densification_factor = 1
        paths_pos_l_dense = densify_trajs(paths_pos_l, densification_factor)
        for t in range(max_t):
            for t_dense in range(t * densification_factor, (t + 1) * densification_factor):
                positions_dense = [path[t_dense] if len(path) > t_dense else path[-1] for path in paths_pos_l_dense]
                positions_dense = torch.stack(positions_dense)  # ..., n_robots, q_dim
                collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions_dense)
                if torch.any(collisions_pairwise):
                    num_agents = positions_dense.shape[0]
                    for agent_id_a in range(num_agents):
                        for agent_id_b in range(agent_id_a + 1, num_agents):
                            if collisions_pairwise[..., agent_id_a, agent_id_b]:
                                t_a = t if len(paths_pos_l[agent_id_a]) > t else len(paths_pos_l[agent_id_a]) - 1
                                t_a_dense = t_dense if len(paths_pos_l_dense[agent_id_a]) > t_dense else len(paths_pos_l_dense[agent_id_a]) - 1
                                t_b = t if len(paths_pos_l[agent_id_b]) > t else len(paths_pos_l[agent_id_b]) - 1
                                t_b_dense = t_dense if len(paths_pos_l_dense[agent_id_b]) > t_dense else len(paths_pos_l_dense[agent_id_b]) - 1
                                conflicts.append(
                                    VertexConflict([agent_id_a, agent_id_b],
                                                   [
                                                       paths_pos_l_dense[agent_id_a][t_a_dense],
                                                       paths_pos_l_dense[agent_id_b][t_b_dense]
                                                   ],
                                                   t))
        return conflicts
