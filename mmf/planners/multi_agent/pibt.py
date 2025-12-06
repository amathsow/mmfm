"""
DMRFS: Decoupled Multi-Resolution Flow Sampling for Large-Scale MRMP

This implementation follows the DMRFS framework which leverages Flow Matching (FM) 
for deterministic, efficient trajectory generation, and introduces Time-Warping 
Optimization for scalable, high-fidelity coordination.

Key Innovation: Decouples geometric path planning from temporal coordination.

Algorithm Overview:
1. Phase 1: Geometric Prior Generation - Generate FM trajectories for all agents
2. Phase 2: Temporal Coordination (T-Warp-Opt) - Adjust timing via time-warping functions
3. Phase 3: Execution - Apply warped trajectories

Reference: DMRFS paper formulation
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
from mmf.planners.multi_agent.cbs import SearchState

CYAN = '\033[96m'
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'


@dataclass
class TimeWarpFunction:
    """
    Time-warping function w_i(t): [0, H] -> [0, H]
    
    Represents the temporal coordination for a single agent.
    w'(t) = 0: robot stops (waits)
    w'(t) = 1: nominal speed
    w'(t) > 1: robot speeds up (up to v_max)
    """
    # Discretized warping values: w[t] = warped time at physical time t
    warp_values: torch.Tensor  # Shape: [H]
    # Derivative (speed modifier): w'[t] = speed at time t
    warp_derivatives: torch.Tensor  # Shape: [H]
    
    @classmethod
    def identity(cls, horizon: int, tensor_args: dict):
        """Create identity warp (no time modification)."""
        warp_values = torch.arange(horizon, dtype=tensor_args['dtype'], device=tensor_args['device']).float()
        warp_derivatives = torch.ones(horizon, **tensor_args)
        return cls(warp_values=warp_values, warp_derivatives=warp_derivatives)
    
    def apply(self, trajectory: torch.Tensor) -> torch.Tensor:
        """
        Apply time-warping to a trajectory with linear interpolation.
        
        τ_final(t) = τ_init(w(t))
        
        Args:
            trajectory: Original trajectory [H, state_dim]
        Returns:
            Warped trajectory [H, state_dim]
        """
        H = trajectory.shape[0]
        state_dim = trajectory.shape[1]
        warped_trajectory = torch.zeros_like(trajectory)
        
        for t in range(H):
            # Get warped time (can be fractional)
            warped_t = self.warp_values[t].item()
            warped_t = max(0.0, min(warped_t, H - 1.0))
            
            # Linear interpolation between trajectory points
            t_low = int(warped_t)
            t_high = min(t_low + 1, H - 1)
            alpha = warped_t - t_low
            
            # Interpolate position
            warped_trajectory[t, :2] = (1 - alpha) * trajectory[t_low, :2] + alpha * trajectory[t_high, :2]
            
            # Set velocity based on warp derivative (0 = stopped, 1 = normal)
            if state_dim >= 4:
                if self.warp_derivatives[t] > 0.01:  # Moving
                    warped_trajectory[t, 2:] = trajectory[t_low, 2:] * self.warp_derivatives[t]
                else:  # Stopped
                    warped_trajectory[t, 2:] = 0.0
        
        return warped_trajectory


class PIBT:
    """
    DMRFS: Decoupled Multi-Resolution Flow Sampling
    
    Architecture:
    1. Phase 1: Geometric Prior Generation - FM-based trajectory generation
    2. Phase 2: Temporal Coordination (T-Warp-Opt) - Time-warping optimization
    3. Phase 3: Execution - Apply warped trajectories
    
    This decouples the difficult geometric path planning from temporal coordination,
    leading to superior speed and scalability compared to MMD.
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
        self.low_level_choose_path_from_batch_strategy = params.low_level_choose_path_from_batch_strategy
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        
        if start_time_l is None:
            start_time_l = [0] * self.num_agents
        else:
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
        
        # DMRFS parameters
        self.horizon = params.horizon
        # Collision margin for T-Warp-Opt conflict detection
        # Should be >= actual collision threshold (2*radius = 0.10) for safety
        self.collision_margin = params.robot_planar_disk_radius * 2.6  # 0.13
        self.v_max = params.robot_planar_disk_radius * 10.0  # Maximum velocity
        
        # T-Warp-Opt parameters
        self.warp_iterations = 10  # Optimization iterations
        self.warp_step_size = 0.1  # Gradient step size
        
        print(f"{CYAN}DMRFS: {self.num_agents} agents, horizon={self.horizon}, collision_margin={self.collision_margin:.3f}{RESET}")
    
    def plan(self, runtime_limit=1000, **kwargs):
        """
        DMRFS Planning Algorithm
        
        Algorithm:
        1. Phase 1: Geometric Prior Generation - Generate FM paths for all agents
        2. Phase 2: Temporal Coordination (T-Warp-Opt) - Solve time-warping optimization
        3. Phase 3: Apply warping to get final collision-free trajectories
        """
        print(f"{CYAN}DMRFS: Starting planning for {self.num_agents} agents{RESET}")
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        
        # ================================================================
        # Phase 1: Geometric Prior Generation (FM-based)
        # ================================================================
        print(f"Phase 1: Generating FM geometric priors for all agents...")
        
        initial_trajectories = {}  # τ_init for each agent
        root = SearchState([], [])  # For compatibility with CBS/PP interface
        planner_outputs = {}  # Store all outputs for batch selection
        
        for agent_id in range(self.num_agents):
            # Generate FM trajectory without constraints
            planner_output = self.low_level_planner_l[agent_id](
                self.start_state_pos_l[agent_id],
                self.goal_state_pos_l[agent_id],
                constraints_l=[],
                **kwargs
            )
            
            if planner_output.trajs_final_free_idxs.shape[0] == 0:
                print(f"{RED}Agent {agent_id}: Failed to find valid FM path{RESET}")
                success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                break
            
            planner_outputs[agent_id] = planner_output
            
            # Initially use planner's best trajectory
            best_idx = planner_output.idx_best_traj
            best_traj = planner_output.trajs_final[best_idx]
            
            if len(best_traj.shape) == 3:
                best_traj = best_traj.squeeze(0)
            
            initial_trajectories[agent_id] = best_traj
            
            # Store in SearchState for compatibility
            root.path_bl.append(planner_output.trajs_final)
            root.ix_best_path_in_batch_l.append(best_idx)
            
            if time.time() - start_time > runtime_limit:
                print(f"{YELLOW}Runtime limit reached in Phase 1{RESET}")
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break
        
        if success_status in [TrialSuccessStatus.FAIL_NO_SOLUTION, TrialSuccessStatus.FAIL_RUNTIME_LIMIT]:
            # Return empty paths on failure
            return self._create_empty_paths(), 0, success_status, 0
        
        # ================================================================
        # Phase 1b: Use planner's BEST COST trajectory (not least conflicts)
        # This ensures we get optimal geometric paths and let T-Warp-Opt 
        # handle conflicts via temporal coordination (TRUE DMRFS behavior)
        # ================================================================
        # Note: We already use planner_output.idx_best_traj above, 
        # so no additional selection needed. T-Warp-Opt will resolve conflicts.
        
        print(f"  Generated {len(initial_trajectories)} FM priors in {time.time() - start_time:.2f}s")
        
        # ================================================================
        # Phase 2: Temporal Coordination (T-Warp-Opt)
        # ================================================================
        print(f"Phase 2: T-Warp-Opt - Identifying conflicts and computing time-warping...")
        
        # Identify conflict zones
        conflicts = self._identify_conflict_zones(initial_trajectories)
        print(f"  Identified {len(conflicts)} conflict zones")
        
        # Initialize time-warping functions (identity)
        warp_functions = {
            agent_id: TimeWarpFunction.identity(self.horizon, self.tensor_args)
            for agent_id in range(self.num_agents)
        }
        
        if conflicts:
            # Solve T-Warp-Opt
            warp_functions = self._solve_twarp_opt(initial_trajectories, conflicts, warp_functions)
        
        # ================================================================
        # Phase 3: Apply Warping and Generate Final Trajectories
        # ================================================================
        print(f"Phase 3: Applying time-warping to generate final trajectories...")
        
        final_trajectories = {}
        for agent_id in range(self.num_agents):
            τ_init = initial_trajectories[agent_id]
            w = warp_functions[agent_id]
            τ_final = w.apply(τ_init)
            final_trajectories[agent_id] = τ_final
        
        # Convert to list format
        planned_trajectories = [final_trajectories[i] for i in range(self.num_agents)]
        
        # Pad paths to same length
        planned_trajectories = global_pad_paths(planned_trajectories, self.start_time_l)
        
        # Count collisions
        num_collisions = self._count_collisions(planned_trajectories)
        
        # Determine success status
        if num_collisions == 0:
            success_status = TrialSuccessStatus.SUCCESS
            print(f"{GREEN}DMRFS: Collision-free solution found!{RESET}")
        else:
            success_status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
            print(f"{RED}DMRFS: {num_collisions} collisions remain after T-Warp-Opt{RESET}")
        
        planning_time = time.time() - start_time
        print(f"{GREEN}DMRFS Completed: {planning_time:.2f}s, {num_collisions} collisions{RESET}")
        
        return planned_trajectories, len(conflicts), success_status, num_collisions
    
    def _get_conflicts(self, planned_trajectories: List[torch.Tensor]) -> List[Conflict]:
        """
        Find conflicts between paths (Exact implementation from PP/CBS).
        """
        # Pad the paths to make them all the same length. Different agents may have different start times.
        # planned_trajectories are already padded in DMRFS, but good to be safe/consistent
        best_path_l = global_pad_paths(planned_trajectories, self.start_time_l)

        # Get the positions of all robots at all times.
        paths_pos_l = [self.reference_robot.get_position(path) for path in best_path_l]
        # Return empty if no paths.
        if len(paths_pos_l) == 0:
            return []
        max_t = max([len(path) for path in paths_pos_l])  # This should be the same for all agents.
        
        # Find conflicts.
        conflicts = []
        # Use densification factor from params if available, else 1
        densification_factor = getattr(params, 'factor_num_interpolated_points_for_collision', 1.0)
        densification_factor = int(max(1, densification_factor))
        
        paths_pos_l_dense = densify_trajs(paths_pos_l, densification_factor)
        
        for t in range(max_t):
            # Check all robot positions at [t * densification_factor, (t + 1) * densification_factor].
            for t_dense in range(t * densification_factor, (t + 1) * densification_factor):
                # Note(yorai): the last iteration will likely only have the last state in the path repeated. This is ok.
                positions_dense = [path[t_dense] if len(path) > t_dense else path[-1] for path in paths_pos_l_dense]
                positions_dense = torch.stack(positions_dense)  # ..., n_robots, q_dim
                
                # Find conflicts.
                collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions_dense)
                
                if torch.any(collisions_pairwise):
                    # This node may only have paths from a (contiguous) subset of agents.
                    num_agents = positions_dense.shape[0]
                    for agent_id_a in range(num_agents):
                        for agent_id_b in range(agent_id_a + 1, num_agents):
                            if collisions_pairwise[..., agent_id_a, agent_id_b]:
                                t_a = t if len(paths_pos_l[agent_id_a]) > t else len(paths_pos_l[agent_id_a]) - 1
                                t_a_dense = t_dense if len(paths_pos_l_dense[agent_id_a]) > t_dense else len(paths_pos_l_dense[agent_id_a]) - 1
                                t_b = t if len(paths_pos_l[agent_id_b]) > t else len(paths_pos_l[agent_id_b]) - 1
                                t_b_dense = t_dense if len(paths_pos_l_dense[agent_id_b]) > t_dense else len(paths_pos_l_dense[agent_id_b]) - 1
                                
                                # We set the conflict to happen at the beginning of the interpolated time interval,
                                # but use the interpolated states.
                                conflicts.append(
                                    VertexConflict([agent_id_a, agent_id_b],
                                                   [
                                                       paths_pos_l_dense[agent_id_a][t_a_dense],
                                                       paths_pos_l_dense[agent_id_b][t_b_dense]
                                                   ],
                                                   t))
        return conflicts

    def _identify_conflict_zones(self, trajectories: Dict) -> List[Dict]:
        """
        Identify pairwise space-time conflicts using robust _get_conflicts logic.
        Converts VertexConflict objects to time intervals for T-Warp-Opt.
        """
        # Convert dict to list for _get_conflicts
        planned_trajectories = [trajectories[i] for i in range(self.num_agents)]
        
        # Get conflicts using robust checking
        vertex_conflicts = self._get_conflicts(planned_trajectories)
        
        # Group conflicts by agent pair
        conflict_groups = defaultdict(list)
        for c in vertex_conflicts:
            agent_a, agent_b = sorted(c.agent_ids)
            conflict_groups[(agent_a, agent_b)].append(c.t)
            
        # Convert to time intervals
        conflicts = []
        for (agent_a, agent_b), times in conflict_groups.items():
            if not times:
                continue
                
            times.sort()
            # Group consecutive times into intervals
            current_start = times[0]
            current_end = times[0]
            
            for t in times[1:]:
                if t == current_end + 1:
                    current_end = t
                else:
                    conflicts.append({
                        'agents': (agent_a, agent_b),
                        'times': list(range(current_start, current_end + 1)),
                        'start_time': current_start,
                        'end_time': current_end
                    })
                    current_start = t
                    current_end = t
            
            # Add last interval
            conflicts.append({
                'agents': (agent_a, agent_b),
                'times': list(range(current_start, current_end + 1)),
                'start_time': current_start,
                'end_time': current_end
            })
            
        return conflicts
    
    def _solve_twarp_opt(self, trajectories: Dict, conflicts: List[Dict], 
                        warp_functions: Dict) -> Dict:
        """
        Solve the Time-Warping Optimization problem using Sequential Priority Ordering.
        
        Strategy: Process agents in priority order (like PP/CBS)
        - Sort agents by priority (shorter path = higher priority)  
        - Agent 0 (highest priority): keeps original trajectory
        - Agent 1: delayed to avoid conflicts with Agent 0
        - Agent 2: delayed to avoid conflicts with Agents 0 and 1
        - etc.
        
        This ensures monotonic conflict resolution.
        """
        print(f"  Running T-Warp-Opt (Sequential Priority Ordering)...")
        
        # Sort agents by priority (shorter path = higher priority = processed first)
        agent_priorities = []
        for agent_id in trajectories.keys():
            start = self.start_state_pos_l[agent_id][:2]
            goal = self.goal_state_pos_l[agent_id][:2]
            dist = torch.norm(goal - start).item()
            agent_priorities.append((dist, agent_id))
        
        # Sort: shorter distance = higher priority = earlier in list
        agent_priorities.sort(key=lambda x: x[0])
        priority_order = [agent_id for _, agent_id in agent_priorities]
        
        print(f"    Priority order: {priority_order}")
        
        # Process agents in priority order
        for idx, agent_id in enumerate(priority_order):
            if idx == 0:
                # Highest priority agent keeps original trajectory
                continue
            
            # Get higher priority agents we must avoid
            higher_priority_agents = priority_order[:idx]
            
            # Iteratively delay this agent until no conflicts with higher priority agents
            max_delay_iterations = 100
            for delay_iter in range(max_delay_iterations):
                # Get current warped trajectory for this agent
                warped_traj = warp_functions[agent_id].apply(trajectories[agent_id])
                
                # Find earliest conflict with any higher priority agent
                earliest_conflict = None
                earliest_time = float('inf')
                
                for hp_agent in higher_priority_agents:
                    hp_traj = warp_functions[hp_agent].apply(trajectories[hp_agent])
                    
                    # Check each timestep
                    H = min(warped_traj.shape[0], hp_traj.shape[0])
                    for t in range(H):
                        dist = torch.norm(warped_traj[t, :2] - hp_traj[t, :2]).item()
                        if dist < self.collision_margin and t < earliest_time:
                            earliest_time = t
                            # Find conflict duration
                            conflict_end = t
                            for t2 in range(t, H):
                                if torch.norm(warped_traj[t2, :2] - hp_traj[t2, :2]).item() < self.collision_margin:
                                    conflict_end = t2
                                else:
                                    break
                            earliest_conflict = {
                                'agents': (hp_agent, agent_id),
                                'start_time': t,
                                'end_time': conflict_end
                            }
                            break  # Found conflict with this agent, move to next
                
                if earliest_conflict is None:
                    # No conflicts with higher priority agents
                    break
                
                # Apply delay to resolve this conflict
                self._apply_delay(agent_id, earliest_conflict, warp_functions, trajectories)
            
            # Report status for this agent
            remaining = self._count_conflicts_for_agent(agent_id, higher_priority_agents, 
                                                         trajectories, warp_functions)
            if remaining > 0:
                print(f"    Agent {agent_id}: {remaining} conflicts remain (max delay iterations reached)")
        
        # Final conflict count
        remaining_conflicts = self._get_remaining_conflicts(trajectories, warp_functions)
        print(f"    Final: {len(remaining_conflicts)} conflict zones remaining")
        
        return warp_functions
    
    def _count_conflicts_for_agent(self, agent_id: int, other_agents: List[int],
                                    trajectories: Dict, warp_functions: Dict) -> int:
        """Count conflicts between agent_id and other agents."""
        warped_traj = warp_functions[agent_id].apply(trajectories[agent_id])
        conflict_count = 0
        
        for other_id in other_agents:
            other_traj = warp_functions[other_id].apply(trajectories[other_id])
            H = min(warped_traj.shape[0], other_traj.shape[0])
            for t in range(H):
                if torch.norm(warped_traj[t, :2] - other_traj[t, :2]).item() < self.collision_margin:
                    conflict_count += 1
        
        return conflict_count
    
    def _get_remaining_conflicts(self, trajectories: Dict, warp_functions: Dict) -> List[Dict]:
        """Check for conflicts after applying current warp functions."""
        # Apply warping to get current trajectories
        warped_trajectories = {}
        for agent_id, τ_init in trajectories.items():
            warped_trajectories[agent_id] = warp_functions[agent_id].apply(τ_init)
        
        # Identify remaining conflicts
        return self._identify_conflict_zones(warped_trajectories)
    
    def _apply_delay(self, agent_id: int, conflict: Dict, 
                     warp_functions: Dict, trajectories: Dict):
        """
        Apply slowdown to an agent's trajectory to avoid a conflict.
        
        Strategy: Update the warp function incrementally.
        We modify the derivative (speed) at the conflict interval and re-integrate 
        to get the new warp values. This ensures consistency.
        """
        warp = warp_functions[agent_id]
        conflict_start = conflict['start_time']
        conflict_end = conflict['end_time']
        
        # Slowdown parameters
        slow_factor = 0.1  # 10% speed
        
        # We only modify the derivative (speed profile)
        new_warp_derivatives = warp.warp_derivatives.clone()
        
        # Apply slowdown in the conflict zone
        # We take the minimum of current speed and slow_factor to ensure we don't speed up
        for t in range(conflict_start, min(conflict_end + 1, self.horizon)):
            new_warp_derivatives[t] = min(new_warp_derivatives[t].item(), slow_factor)
            
        # Re-integrate to get warp values (geometric time)
        new_warp_values = torch.zeros_like(warp.warp_values)
        current_val = 0.0
        
        for t in range(self.horizon):
            if t > 0:
                current_val += new_warp_derivatives[t].item()
            new_warp_values[t] = min(current_val, self.horizon - 1.0)
            
        warp_functions[agent_id] = TimeWarpFunction(
            warp_values=new_warp_values,
            warp_derivatives=new_warp_derivatives
        )
    
    def _count_collisions(self, planned_trajectories: List[torch.Tensor]) -> int:
        """Count total collisions using robust _get_conflicts."""
        conflicts = self._get_conflicts(planned_trajectories)
        return len(conflicts)
    
    def _create_empty_paths(self) -> List[torch.Tensor]:
        """Create empty paths for failure cases."""
        paths = []
        for i in range(self.num_agents):
            traj = torch.zeros((self.horizon, 4), **self.tensor_args)
            traj[:, :2] = self.start_state_pos_l[i][:2].unsqueeze(0).repeat(self.horizon, 1)
            paths.append(traj)
        return paths
    
    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List[MultiPointConstraint] = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        """Render planned paths for visualization."""
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        paths_l = [path.unsqueeze(0) for path in paths_l]
        
        # If animation_duration is None or 0, save static image instead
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
            
            output_fpath = output_fpath or os.path.join(self.results_dir, 'dmrfs-traj.png')
            if not output_fpath.endswith('.png'):
                output_fpath += '.png'
            print(f'Saving DMRFS trajectory image to: file://{os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return
        
        # Render animated trajectories
        output_fpath = output_fpath or os.path.join(self.results_dir, 'dmrfs-traj.gif')
        print(f'Rendering DMRFS animated trajectories to: file://{os.path.abspath(output_fpath)}')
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
