"""
MIT License

Copyright (c) 2024 Yorai Shaoul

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

# Terminal colors
CYAN = '\033[96m'
RED = '\033[91m'
RESET = '\033[0m'


class TimeToCollisionCalculator:
    """
    Calculate Time-to-Collision (TTC) between robot trajectories and create conflict resolution tubes.
    """
    
    def __init__(self, robot_radius: float = 0.05, safety_margin: float = 0.01):
        self.robot_radius = robot_radius
        self.safety_margin = safety_margin
        self.collision_threshold = 2 * robot_radius + safety_margin
        
    def calculate_ttc_for_pair(self, traj1: torch.Tensor, traj2: torch.Tensor, 
                              start_time1: int = 0, start_time2: int = 0) -> List[dict]:
        """
        Calculate time-to-collision between two trajectories using quadratic equation.
        
        Args:
            traj1, traj2: Position trajectories (H, 2)
            start_time1, start_time2: Start times for each trajectory
            
        Returns:
            List of collision events with timing information
        """
        collisions = []
        
        # Convert to numpy for computation
        traj1_np = traj1.cpu().numpy()
        traj2_np = traj2.cpu().numpy()
        
        # Check each segment pair for collision
        for i in range(len(traj1_np) - 1):
            for j in range(len(traj2_np) - 1):
                # Get segment endpoints
                p1_start = traj1_np[i]
                p1_end = traj1_np[i + 1]
                p2_start = traj2_np[j]
                p2_end = traj2_np[j + 1]
                
                # Calculate time windows for segments
                t1_start = start_time1 + i
                t1_end = start_time1 + i + 1
                t2_start = start_time2 + j
                t2_end = start_time2 + j + 1
                
                # Check if time windows overlap
                overlap_start = max(t1_start, t2_start)
                overlap_end = min(t1_end, t2_end)
                if overlap_start >= overlap_end:
                    continue
                
                # Calculate collision using quadratic equation
                collision_info = self._solve_collision_quadratic(
                    p1_start, p1_end, p2_start, p2_end,
                    overlap_start, overlap_end
                )
                
                if collision_info is not None:
                    collisions.append({
                        'collision_time': collision_info['time'],
                        'collision_position': collision_info['position'],
                        'segment_indices': [i, j],
                        'separation_distance': collision_info['distance']
                    })
        
        return collisions
    
    def _solve_collision_quadratic(self, p1_start, p1_end, p2_start, p2_end, 
                                  t_start, t_end):
        """
        Solve quadratic equation to find collision time between two linear segments.
        
        For trajectories: pos_i(t) = start_i + (t - t_start) * (end_i - start_i)
        Distance squared: d²(t) = |pos_1(t) - pos_2(t)|²
        Collision when: d²(t) ≤ collision_threshold²
        """
        # Normalize time to [0, 1] for segment
        dt = t_end - t_start
        if dt <= 0:
            return None
        
        # Velocity vectors
        v1 = (p1_end - p1_start) / dt
        v2 = (p2_end - p2_start) / dt
        
        # Initial position difference and relative velocity
        dp = p1_start - p2_start
        dv = v1 - v2
        
        # Quadratic coefficients for distance squared: d²(t) = a*t² + b*t + c
        a = np.dot(dv, dv)
        b = 2 * np.dot(dp, dv)
        c = np.dot(dp, dp)
        
        collision_threshold_sq = self.collision_threshold ** 2
        
        # If relative velocity is very small, check constant distance
        if abs(a) < 1e-10:
            if c <= collision_threshold_sq:
                # Collision throughout the segment
                collision_time = t_start + dt / 2
                collision_pos = (p1_start + p1_end) / 2
                return {
                    'time': collision_time,
                    'position': collision_pos,
                    'distance': np.sqrt(c)
                }
            return None
        
        # Solve quadratic equation: a*t² + b*t + (c - threshold²) = 0
        discriminant = b**2 - 4*a*(c - collision_threshold_sq)
        
        if discriminant < 0:
            return None  # No collision
        
        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2*a)
        t2 = (-b + sqrt_disc) / (2*a)
        
        # Find earliest collision time within segment
        valid_times = []
        for t_norm in [t1, t2]:
            if 0 <= t_norm <= dt:
                collision_time = t_start + t_norm
                if t_start <= collision_time <= t_end:
                    valid_times.append((collision_time, t_norm))
        
        if not valid_times:
            return None
        
        # Return earliest collision
        collision_time, t_norm = min(valid_times)
        
        # Calculate collision position (midpoint between robots at collision time)
        pos1_at_collision = p1_start + (t_norm / dt) * (p1_end - p1_start)
        pos2_at_collision = p2_start + (t_norm / dt) * (p2_end - p2_start)
        collision_pos = (pos1_at_collision + pos2_at_collision) / 2
        
        distance = np.linalg.norm(pos1_at_collision - pos2_at_collision)
        
        return {
            'time': collision_time,
            'position': collision_pos,
            'distance': distance
        }
    
    def create_conflict_resolution_tube(self, collision_info: dict, 
                                      higher_priority_traj: torch.Tensor,
                                      tube_duration: float = 2.0) -> MultiPointConstraint:
        """
        Create a spatio-temporal tube constraint around the collision area.
        
        Args:
            collision_info: Collision information from TTC calculation
            higher_priority_traj: Trajectory of higher-priority agent
            tube_duration: Duration of the tube constraint
            
        Returns:
            MultiPointConstraint representing the tube
        """
        collision_time = collision_info['collision_time']
        collision_pos = torch.tensor(collision_info['collision_position'])
        
        # Create tube around collision area
        tube_start_time = max(0, collision_time - tube_duration/2)
        tube_end_time = collision_time + tube_duration/2
        
        # Sample points along higher-priority trajectory during tube period
        q_l = []
        t_range_l = []
        radius_l = []
        
        # Sample at regular intervals within the tube duration
        n_samples = max(3, int(tube_duration))
        for i in range(n_samples):
            t = tube_start_time + i * (tube_end_time - tube_start_time) / (n_samples - 1)
            
            # Interpolate position on higher-priority trajectory
            traj_idx = min(int(t), len(higher_priority_traj) - 1)
            if traj_idx < len(higher_priority_traj) - 1:
                alpha = t - int(t)
                pos = (1 - alpha) * higher_priority_traj[traj_idx] + alpha * higher_priority_traj[traj_idx + 1]
            else:
                pos = higher_priority_traj[traj_idx]
            
            q_l.append(pos)
            t_range_l.append((max(0, int(t)), min(params.horizon - 1, int(t) + 1)))
            # Use larger radius for tube to ensure avoidance
            radius_l.append(self.collision_threshold * 1.5)
        
        # Create constraint
        constraint = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
        constraint.radius_l = radius_l
        constraint.is_soft = False  # Hard constraint for safety
        
        return constraint


class PrioritizedPlanning:
    """
    Multi-robot Motion Planning with Flow Matching and Prioritized Planning (MMF+PP) algorithm.
    
    This algorithm uses a Prioritized Planning approach where each robot is planned for sequentially
    using flow matching models instead of traditional low-level planners.
    
    Algorithm:
    1. Initialize empty list of planned trajectories: τ_planned = []
    2. For i from 1 to n (the prioritized order):
       - Generate dynamic obstacle constraints based on τ_planned
       - Use flow matching model f_i^θ to generate trajectory τ_i
       - Append τ_i to τ_planned
    3. Return τ_planned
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
        # Set the low level planners (flow matching models).
        self.flow_matching_models_l = low_level_planner_l  # For MMF+PP, these are flow matching models
        
        # Detect if using OT flow matching
        self.is_ot_flow = False
        if hasattr(low_level_planner_l[0], 'is_ot_model'):
            self.is_ot_flow = low_level_planner_l[0].is_ot_model
            if self.is_ot_flow:
                print(CYAN + 'MMF+PP detected OT Flow Matching - using optimized parameters' + RESET)
        
        self.num_agents = len(start_l)
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l
        # Keep a reference robot for collision checking in a group of robots.
        if reference_robot is None:
            print(CYAN + 'Using the first robot in the low level planner list as the reference robot.' + RESET)
            self.reference_robot = low_level_planner_l[0].robot
        else:
            self.reference_robot = reference_robot
        if reference_task is None:
            print(CYAN + 'Using the first task in the low level planner list as the reference task.' + RESET)
            self.reference_task = low_level_planner_l[0].task
        else:
            self.reference_task = reference_task
        self.tensor_args = low_level_planner_l[0].tensor_args
        self.results_dir = low_level_planner_l[0].results_dir
        # Check for collisions between robots, and between robots and obstacles, in their start and goal states.
        if not is_multi_agent_start_goal_states_valid(self.reference_robot,
                                                      self.reference_task,
                                                      self.start_state_pos_l,
                                                      self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')
        
        # Use same robot parameters as MMD
        robot_radius = getattr(self.reference_robot, 'radius', params.robot_planar_disk_radius)
        print(f'Robot radius: {robot_radius}')
        print(f'Vertex constraint radius: {params.vertex_constraint_radius}')
        
        # Initialize Time-to-Collision calculator
        self.ttc_calculator = TimeToCollisionCalculator(
            robot_radius=robot_radius,
            safety_margin=0.01
        )
        print(f'TTC collision threshold: {self.ttc_calculator.collision_threshold}')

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
            # n_frames=pos_trajs_iters[-1].shape[1],
            anim_time=animation_duration,
            constraints=constraints_l,
            colors=self.agent_color_l
        )
    

    

    


    def plan(self, runtime_limit=1000, max_iterations=5):
        """
        MMF+PP with Time-to-Collision (TTC) based conflict resolution.
        
        This implements iterative re-planning with tube-based constraints:
        1. Initial planning for all agents without constraints
        2. Calculate TTC for all agent pairs
        3. Create conflict resolution tubes 
        4. Re-plan agents with conflicts using tube constraints
        5. Repeat until no conflicts or max iterations
        """
        startt = time.time()
        success_status = TrialSuccessStatus.UNKNOWN

        # Store planned trajectories for each agent
        planned_trajectories = [None] * self.num_agents
        
        print(f"Starting MMF+PP planning for {self.num_agents} agents...")
        
        # Phase 1: Initial planning for all agents without constraints
        print("Phase 1: Initial planning without constraints...")
        for i in range(self.num_agents):
            planner_output = self.flow_matching_models_l[i](
                self.start_state_pos_l[i],
                self.goal_state_pos_l[i],
                constraints_l=[]
            )
            
            if planner_output.trajs_final.shape[0] == 0:
                success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                break
                
            planned_trajectories[i] = planner_output.trajs_final[0].squeeze(0)
            print(f"  Agent {i}: Initial trajectory planned")
        
        if success_status == TrialSuccessStatus.FAIL_NO_SOLUTION:
            return [], 0, success_status, 0
        
        # Phase 2: Iterative conflict resolution using TTC
        print("Phase 2: TTC-based conflict resolution...")
        iteration = 0
        
        while iteration < max_iterations:
            # Calculate TTC conflicts for all agent pairs
            conflicts = self.calculate_ttc_conflicts(planned_trajectories)
            
            if len(conflicts) == 0:
                print(f"  Iteration {iteration}: No conflicts found!")
                success_status = TrialSuccessStatus.SUCCESS
                break
                
            print(f"  Iteration {iteration}: Found {len(conflicts)} TTC conflicts")
            
            # Select agent to re-plan (agent with most conflicts or lowest priority)
            agent_to_replan = self.select_agent_for_replan(conflicts)
            print(f"  Re-planning agent {agent_to_replan}")
            
            # Create tube constraints for the selected agent
            tube_constraints = self.create_tube_constraints_for_agent(
                conflicts, agent_to_replan, planned_trajectories
            )
            
            # Re-plan the selected agent with tube constraints
            planner_output = self.flow_matching_models_l[agent_to_replan](
                self.start_state_pos_l[agent_to_replan],
                self.goal_state_pos_l[agent_to_replan],
                constraints_l=tube_constraints
            )
            
            if planner_output.trajs_final.shape[0] == 0:
                print(f"  Agent {agent_to_replan}: Re-planning failed!")
                success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                break
                
            # Update trajectory
            planned_trajectories[agent_to_replan] = planner_output.trajs_final[0].squeeze(0)
            print(f"  Agent {agent_to_replan}: Re-planned successfully")
            
            iteration += 1
            
            # Check runtime limit
            if time.time() - startt > runtime_limit:
                print('Runtime limit reached during conflict resolution.')
                success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break
        
        if iteration >= max_iterations and success_status == TrialSuccessStatus.UNKNOWN:
            print(f"Max iterations ({max_iterations}) reached")
            # Final conflict check
            final_conflicts = self.calculate_ttc_conflicts(planned_trajectories)
            if len(final_conflicts) > 0:
                success_status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
            else:
                success_status = TrialSuccessStatus.SUCCESS

        # Final results
        final_conflicts = self.calculate_ttc_conflicts(planned_trajectories)
        print(RED + f'Final TTC conflicts: {len(final_conflicts)}', RESET)
        
        # Global pad before returning
        best_path_l = global_pad_paths(planned_trajectories, self.start_time_l)
        return best_path_l, 0, success_status, len(final_conflicts)

    def create_soft_constraints_from_other_agents_paths(self, state: SearchState, agent_id: int) -> List[MultiPointConstraint]:
        """
        Create soft constraints from the paths of other agents.
        
        For MMF+PP: Flow matching models directly integrate constraints during generation,
        so we create constraints from higher-priority agents' paths.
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
                # For MMF+PP, each agent generates a single path (index 0)
                best_path_other_agent = state.path_bl[agent_id_other][0].squeeze(0)
                best_path_pos_other_agent = self.reference_robot.get_position(best_path_other_agent)
                
                for t_other_agent in range(0, len(best_path_other_agent), 1):
                    t_agent = t_other_agent + self.start_time_l[agent_id_other] - self.start_time_l[agent_id]
                    # The last timestep index for this agent is the length of its path - 1.
                    # If it does not have a path stored, then create constraints for all timesteps
                    # in the path of the other agent (starting from zero).
                    T_agent = len(state.path_bl[agent_id_other][0]) - 1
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


    def get_conflicts(self, state: SearchState) -> List[Conflict]:
        """
        Find conflicts between paths using time to collision (TTC).
        """
        from mmf.utils.collision import check_trajectory_collision
        
        # Get a list of best paths from the search state. Each path is shape (H, q_dim).
        best_path_l = [state.path_bl[i][ix_best_path_in_batch].squeeze(0) for i, ix_best_path_in_batch in
                       enumerate(state.ix_best_path_in_batch_l)]
        # Pad the paths to make them all the same length. Different agents may have different start times, accommodate that.
        best_path_l = global_pad_paths(best_path_l, self.start_time_l)

        # Get the positions of all robots
        paths_pos_l = [self.reference_robot.get_position(path) for path in best_path_l]
            
        # Return empty if no paths.
        if len(paths_pos_l) == 0:
            return []

        # Combined radius for collision detection
        combined_radius = 2 * self.reference_robot.radius + params.vertex_constraint_radius
        conflicts = []
        
        # Check each pair of agents
        for agent_id_a in range(len(paths_pos_l)):
            for agent_id_b in range(agent_id_a + 1, len(paths_pos_l)):
                # Check for collision between trajectories
                collision_info = check_trajectory_collision(
                    paths_pos_l[agent_id_a],
                    paths_pos_l[agent_id_b],
                    min_separation=combined_radius,
                    start_time1=self.start_time_l[agent_id_a],
                    start_time2=self.start_time_l[agent_id_b]
                )
                
                if collision_info is not None:
                    collision_pos_a, collision_pos_b = collision_info['points']
                    conflicts.append(
                        VertexConflict(
                            [agent_id_a, agent_id_b],
                            [collision_pos_a, collision_pos_b],
                            collision_info['time']
                        )
                    )
        
        return conflicts

    def calculate_ttc_conflicts(self, trajectories: List[torch.Tensor]) -> List[dict]:
        """
        Calculate Time-to-Collision conflicts for all agent pairs.
        """
        conflicts = []
        
        if not trajectories or any(traj is None for traj in trajectories):
            return conflicts
        
        # Get position trajectories
        pos_trajectories = [self.reference_robot.get_position(traj) for traj in trajectories]
        
        # Check all pairs
        for agent_a in range(len(pos_trajectories)):
            for agent_b in range(agent_a + 1, len(pos_trajectories)):
                # Calculate TTC for this pair
                pair_conflicts = self.ttc_calculator.calculate_ttc_for_pair(
                    pos_trajectories[agent_a],
                    pos_trajectories[agent_b],
                    self.start_time_l[agent_a],
                    self.start_time_l[agent_b]
                )
                
                # Add agent IDs to conflicts
                for conflict in pair_conflicts:
                    conflict['agent_ids'] = [agent_a, agent_b]
                    conflicts.append(conflict)
        
        return conflicts
    
    def select_agent_for_replan(self, conflicts: List[dict]) -> int:
        """
        Select which agent should be re-planned based on conflicts.
        """
        if not conflicts:
            return 0
        
        # Count conflicts per agent
        agent_conflict_count = {}
        for conflict in conflicts:
            for agent_id in conflict['agent_ids']:
                agent_conflict_count[agent_id] = agent_conflict_count.get(agent_id, 0) + 1
        
        # Select agent with most conflicts, preferring higher-index (lower-priority) agents
        max_conflicts = max(agent_conflict_count.values())
        candidates = [agent for agent, count in agent_conflict_count.items() if count == max_conflicts]
        
        # Among candidates with equal conflicts, choose the one with highest index (lowest priority)
        return max(candidates)
    
    def create_tube_constraints_for_agent(self, conflicts: List[dict], agent_id: int, 
                                        trajectories: List[torch.Tensor]) -> List[MultiPointConstraint]:
        """
        Create tube constraints for a specific agent based on its conflicts.
        """
        constraints = []
        
        # Find conflicts involving this agent
        agent_conflicts = [c for c in conflicts if agent_id in c['agent_ids']]
        
        for conflict in agent_conflicts:
            # Get the other agent in the conflict (higher priority)
            other_agent_id = conflict['agent_ids'][0] if conflict['agent_ids'][1] == agent_id else conflict['agent_ids'][1]
            
            # Only create constraints from higher-priority agents (lower indices)
            if other_agent_id < agent_id:
                # Get position trajectory of higher-priority agent
                other_traj_pos = self.reference_robot.get_position(trajectories[other_agent_id])
                
                # Create tube constraint
                tube_constraint = self.ttc_calculator.create_conflict_resolution_tube(
                    conflict, other_traj_pos, tube_duration=3.0
                )
                constraints.append(tube_constraint)
                
                print(f"    Created tube constraint for agent {agent_id} to avoid agent {other_agent_id}")
        
        return constraints

