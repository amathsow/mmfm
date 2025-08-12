"""
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
# Standard imports
import os
import time
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import torch

from mmd.common.experiments import TrialSuccessStatus
from mmd.common.pretty_print import *
from mmd.common import global_pad_paths, densify_trajs, is_multi_agent_start_goal_states_valid
from mmd.common.constraints import MultiPointConstraint
from mmd.common.conflicts import Conflict
from mmd.config import MMDParams as params
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes


class PIBT:
    """
    Priority Inheritance with Backtracking (PIBT) style planner adapted to continuous trajectories.

    This implementation follows the spirit of PIBT by:
    - precomputing each agent's candidate trajectory independently
    - resolving per-timestep conflicts by a priority ordering with inheritance
    - allowing wait moves when conflicts cannot be resolved locally

    Reference inspiration: `pypibt` (MIT) [Kei18/pypibt].
    """

    def __init__(self,
                 low_level_planner_l,
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 **kwargs):
        # Config and inputs
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        self.start_time_l = [0] * self.num_agents if start_time_l is None else start_time_l

        # References used for collision checking and rendering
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
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))

        # Validate start/goal states
        if not is_multi_agent_start_goal_states_valid(self.reference_robot,
                                                      self.reference_task,
                                                      self.start_state_pos_l,
                                                      self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List[MultiPointConstraint] = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        # Add batch dimension to all paths.
        paths_l = [path.unsqueeze(0) for path in paths_l]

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

    def plan(self, runtime_limit=1000):
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN

        # Step 1: get independent candidate trajectories for all agents
        path_candidates = []  # list of tensors (H, q_dim)
        for i in range(self.num_agents):
            planner_output = self.low_level_planner_l[i](
                self.start_state_pos_l[i],
                self.goal_state_pos_l[i],
                constraints_l=None
            )
            if planner_output.trajs_final_free_idxs.shape[0] == 0:
                print(RED + f'Agent {i}: no path found for PIBT root.' + RESET)
                success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                break
            best_idx = planner_output.idx_best_traj
            best_traj = planner_output.trajs_final[best_idx].squeeze(0)  # (H, q_dim)
            path_candidates.append(best_traj)
            if time.time() - start_time > runtime_limit:
                print('Runtime limit reached in PIBT root creation.')
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break

        if success_status != TrialSuccessStatus.UNKNOWN:
            # Return whatever we have; pad to start times for consistency
            best_path_l = [t for t in path_candidates]
            best_path_l = global_pad_paths(best_path_l, self.start_time_l)
            conflicts_l = self._get_conflicts_from_paths(best_path_l)
            return best_path_l, 0, success_status, len(conflicts_l)

        # Step 2: per-timestep coordination with priority inheritance
        H = max([traj.shape[0] for traj in path_candidates])
        q_dim = path_candidates[0].shape[-1]

        # Initialize current indices based on start times; before start, agents "wait" at t=0 state
        current_indices = [0 for _ in range(self.num_agents)]
        out_paths = [torch.zeros((H, q_dim), **self.tensor_args) for _ in range(self.num_agents)]

        # Pre-fill t=0 with the first state of each candidate (respecting start times)
        for i in range(self.num_agents):
            out_paths[i][0] = path_candidates[i][0]

        # Utility: compute distance-to-goal for priority
        def distance_to_goal(i: int, idx: int) -> float:
            pos = self.reference_robot.get_position(path_candidates[i][idx].unsqueeze(0)).squeeze(0)
            goal_pos = self.goal_state_pos_l[i]
            return torch.norm(pos - goal_pos).item()

        # Plan step-by-step
        for t in range(1, H):
            planned_state = [None] * self.num_agents
            planned_next_idx = current_indices.copy()

            # Freeze agents that have not started yet
            for i in range(self.num_agents):
                if t < self.start_time_l[i]:
                    planned_state[i] = path_candidates[i][0]
                    planned_next_idx[i] = 0

            # Build priority order by decreasing urgency (shorter distance-to-goal first)
            priorities = list(range(self.num_agents))
            priorities.sort(key=lambda i: distance_to_goal(i, current_indices[i]))

            # Positions already reserved at time t (tensor list of pos vectors)
            reserved_pos = []  # list of (ws_dim) tensors
            for i in range(self.num_agents):
                if planned_state[i] is not None:
                    reserved_pos.append(self.reference_robot.get_position(planned_state[i].unsqueeze(0)).squeeze(0))

            # Recursive planner with priority inheritance
            def plan_move(agent_id: int, recursion_stack: set) -> bool:
                if agent_id in recursion_stack:
                    return False  # backtrack
                recursion_stack = set(recursion_stack)
                recursion_stack.add(agent_id)

                # If frozen (not started), do nothing
                if t < self.start_time_l[agent_id]:
                    return True

                # Desired next index/state (cap at last)
                desired_idx = min(current_indices[agent_id] + 1, path_candidates[agent_id].shape[0] - 1)
                desired_state = path_candidates[agent_id][desired_idx]
                desired_pos = self.reference_robot.get_position(desired_state.unsqueeze(0)).squeeze(0)

                # Check collision with already planned states at t
                if len(reserved_pos) > 0:
                    # Stack positions for collision check
                    all_pos = torch.stack(reserved_pos + [desired_pos])  # (k+1, ws_dim)
                    collisions_pairwise, _ = self.reference_robot.check_rr_collisions(all_pos)
                    if torch.any(collisions_pairwise[..., -1, :-1]):
                        # Try to inherit priority from the conflicting agent(s)
                        conflicting_indices = torch.nonzero(collisions_pairwise[-1, :-1]).flatten().tolist()
                        for conf_idx in conflicting_indices:
                            # Find which agent owns this reserved position
                            owner_agent = None
                            counter = 0
                            for j in range(self.num_agents):
                                if planned_state[j] is not None:
                                    if counter == conf_idx:
                                        owner_agent = j
                                        break
                                    counter += 1
                            if owner_agent is not None:
                                if not plan_move(owner_agent, recursion_stack):
                                    # Inheritance failed; try wait
                                    desired_idx = current_indices[agent_id]
                                    desired_state = path_candidates[agent_id][desired_idx]
                                    desired_pos = self.reference_robot.get_position(desired_state.unsqueeze(0)).squeeze(0)
                                    all_pos_wait = torch.stack(reserved_pos + [desired_pos])
                                    collisions_wait, _ = self.reference_robot.check_rr_collisions(all_pos_wait)
                                    if torch.any(collisions_wait[..., -1, :-1]):
                                        return False
                                    planned_state[agent_id] = desired_state
                                    planned_next_idx[agent_id] = desired_idx
                                    reserved_pos.append(desired_pos)
                                    return True
                        # After trying inheritance, re-evaluate desired move
                        all_pos2 = torch.stack(reserved_pos + [desired_pos])
                        collisions_pairwise2, _ = self.reference_robot.check_rr_collisions(all_pos2)
                        if torch.any(collisions_pairwise2[..., -1, :-1]):
                            # Still colliding -> wait
                            desired_idx = current_indices[agent_id]
                            desired_state = path_candidates[agent_id][desired_idx]
                            desired_pos = self.reference_robot.get_position(desired_state.unsqueeze(0)).squeeze(0)

                planned_state[agent_id] = desired_state
                planned_next_idx[agent_id] = desired_idx
                reserved_pos.append(desired_pos)
                return True

            # Iterate in priority order
            for i in priorities:
                if planned_state[i] is None:
                    ok = plan_move(i, set())
                    if not ok:
                        # Fallback: wait
                        planned_state[i] = path_candidates[i][current_indices[i]]
                        planned_next_idx[i] = current_indices[i]
                        reserved_pos.append(self.reference_robot.get_position(planned_state[i].unsqueeze(0)).squeeze(0))

            # Commit this timestep
            for i in range(self.num_agents):
                out_paths[i][t] = planned_state[i]
            current_indices = planned_next_idx

            if time.time() - start_time > runtime_limit:
                print('Runtime limit reached during PIBT planning.')
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break

        # Fill any remaining timesteps if interrupted
        for i in range(self.num_agents):
            last_valid = (t if 't' in locals() else H - 1)
            for k in range(last_valid + 1, H):
                out_paths[i][k] = out_paths[i][last_valid]

        # Evaluate conflicts on the produced plan
        best_path_l = out_paths
        best_path_l = global_pad_paths(best_path_l, self.start_time_l)
        conflict_l = self._get_conflicts_from_paths(best_path_l)

        if success_status == TrialSuccessStatus.UNKNOWN:
            success_status = (TrialSuccessStatus.SUCCESS if len(conflict_l) == 0
                              else TrialSuccessStatus.FAIL_COLLISION_AGENTS)

        return best_path_l, 0, success_status, len(conflict_l)

    def _get_conflicts_from_paths(self, best_path_l: List[torch.Tensor]) -> List[Conflict]:
        # Get positions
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
                positions_dense = torch.stack(positions_dense)
                collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions_dense)
                if torch.any(collisions_pairwise):
                    # Do not construct Conflict objects in detail; count only
                    conflicts.append(t)
        return conflicts 