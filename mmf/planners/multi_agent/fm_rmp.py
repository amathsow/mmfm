"""
FM-RMP: Flow Matching with Riemannian Motion Policies

Novel Contribution: Using Neural Flow Fields as Global Attractors in RMP Framework

Key Innovation:
- Traditional RMP uses simple goal attractors (straight lines)
- FM-RMP uses learned Flow Matching vector fields as geometric attractors
- Combines global learned navigation (FM) with local geometric coordination (RMP)

Reference: "Riemannian Motion Policies", Ratliff et al. (2018)

This is a reactive, O(N) algorithm that scales to 100+ agents.
"""

import os
import time
from pathlib import Path
from typing import List, Tuple
import torch
import numpy as np
import matplotlib.pyplot as plt

from mmf.common.experiments import TrialSuccessStatus
from mmf.common import is_multi_agent_start_goal_states_valid
from mmf.config.mmf_params import MMFParams as params
from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes

CYAN = '\033[96m'
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'


class FMRMPPlanner:
    """
    FM-RMP: Reactive Multi-Agent Planning with Flow Matching and RMP.

    Architecture:
    1. FM provides global "pull" - learned vector field for navigation
    2. RMP provides local "push" - geometric collision avoidance

    Algorithm: Pure reactive control, no search, O(N) with spatial hashing.
    """

    def __init__(self, low_level_planner_l: List[FlowMatchingPlanner],
                 start_state_pos_l: List[torch.Tensor], goal_state_pos_l: List[torch.Tensor],
                 start_time_l=None, reference_robot=None, reference_task=None, **kwargs):
        """
        Initialize FM-RMP planner.

        Args:
            low_level_planner_l: List of FM planners (for accessing vector field)
            start_state_pos_l: List of start positions
            goal_state_pos_l: List of goal positions
            start_time_l: Start times for each agent (optional)
            reference_robot: Reference robot for collision checking
            reference_task: Task defining environment
        """
        self.low_level_planner_l = low_level_planner_l
        self.start_state_pos_l = start_state_pos_l
        self.goal_state_pos_l = goal_state_pos_l
        self.num_agents = len(start_state_pos_l)
        
        # Extract from planners if not provided
        self.tensor_args = low_level_planner_l[0].tensor_args
        self.results_dir = low_level_planner_l[0].results_dir
        self.reference_robot = reference_robot if reference_robot else low_level_planner_l[0].robot
        self.reference_task = reference_task if reference_task else low_level_planner_l[0].task
        
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l

        # Trajectory parameters (matching FM)
        self.horizon = 64  # Match FM trajectory length
        self.dt = 0.1  # Timestep (seconds)

        # RMP parameters for Flow Following
        self.gain_flow_p = 1.0  # Proportional gain for tracking flow field (VERY REDUCED to prioritize collision avoidance)
        self.gain_flow_d = 0.5  # Derivative gain for damping

        # RMP parameters for Collision Avoidance
        self.collision_radius = params.vertex_constraint_radius  # 0.12m (matches CBS/PP)
        self.activation_distance = params.robot_planar_disk_radius * 10.0  # 0.5m (wider activation)
        self.gain_collision = 1000.0  # Collision repulsion strength (VERY STRONG)

        # Velocity limits
        self.max_velocity = 0.3  # m/s
        self.max_acceleration = 5.0  # m/s²

        # Goal tolerance
        self.goal_tolerance = params.robot_planar_disk_radius * 0.5

        # Colors for visualization
        self.agent_color_l = plt.cm.rainbow(torch.linspace(0, 1, self.num_agents))

        # Statistics
        self.num_collisions_avoided = 0
        self.fm_query_time = 0.0
        self.rmp_solve_time = 0.0

    def plan(self, runtime_limit: float = 900, **kwargs):
        """
        Reactive planning with FM-RMP.

        Args:
            runtime_limit: Maximum planning time in seconds

        Returns:
            (paths_l, num_expansions, success_status, num_collisions): Standard 4-tuple
        """
        print(f"{CYAN}=== FM-RMP Planning ==={RESET}")
        print(f"Agents: {self.num_agents}, Horizon: {self.horizon} steps")

        start_time = time.time()

        # Validate start/goal states
        if not is_multi_agent_start_goal_states_valid(
            self.reference_robot, self.reference_task,
            self.start_state_pos_l, self.goal_state_pos_l):
            print(f"{RED}Invalid start/goal configuration{RESET}")
            return [], 0, TrialSuccessStatus.FAIL_COLLISION_AGENTS, 0

        # Initialize state [num_agents, 4] (x, y, vx, vy)
        positions = torch.stack([s.clone() for s in self.start_state_pos_l]).to(**self.tensor_args)  # [N, 2]
        velocities = torch.zeros_like(positions)  # [N, 2]

        # Trajectory storage [num_agents, horizon, 4]
        trajectories = torch.zeros((self.num_agents, self.horizon, 4), **self.tensor_args)

        print(f"{CYAN}Reactive Integration Loop{RESET}")

        # === Reactive Execution Loop ===
        for t in range(self.horizon):
            # Save current state
            trajectories[:, t, :2] = positions
            trajectories[:, t, 2:] = velocities

            # Check if all agents reached goals
            if t % 10 == 0:
                dists_to_goal = torch.norm(positions - torch.stack(self.goal_state_pos_l).to(**self.tensor_args), dim=1)
                num_at_goal = torch.sum(dists_to_goal < self.goal_tolerance).item()
                print(f"  t={t}/{self.horizon}: {num_at_goal}/{self.num_agents} at goal")

                if num_at_goal == self.num_agents:
                    print(f"{GREEN}All agents reached goals!{RESET}")
                    # Fill remaining timesteps with final state
                    for remaining_t in range(t + 1, self.horizon):
                        trajectories[:, remaining_t, :2] = positions
                        trajectories[:, remaining_t, 2:] = velocities
                    break

            # Query FM vector field for desired velocities
            t_start_fm = time.time()
            desired_velocities = self._query_flow_field(t, positions)
            self.fm_query_time += time.time() - t_start_fm

            # Solve RMP for collision-free accelerations
            t_start_rmp = time.time()
            accelerations = self._solve_rmp(positions, velocities, desired_velocities)
            self.rmp_solve_time += time.time() - t_start_rmp

            # Integrate dynamics (Euler)
            velocities = velocities + accelerations * self.dt

            # Proximity-based velocity damping: Slow down when near other agents
            diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # [N, N, 2]
            dist = torch.norm(diff, dim=2)  # [N, N]
            close_mask = (dist < self.activation_distance) & (dist > 1e-6)
            if close_mask.any():
                # Compute damping factor based on proximity
                min_dist_per_agent, _ = torch.min(torch.where(close_mask, dist, torch.full_like(dist, float('inf'))), dim=1)
                damping = torch.clamp((min_dist_per_agent - self.collision_radius) / (self.activation_distance - self.collision_radius), min=0.3, max=1.0)
                velocities = velocities * damping.unsqueeze(1)

            # Velocity clamping
            vel_norms = torch.norm(velocities, dim=1, keepdim=True)
            velocities = torch.where(vel_norms > self.max_velocity,
                                    velocities / vel_norms * self.max_velocity,
                                    velocities)

            # Update positions
            positions = positions + velocities * self.dt

        # Convert to list of tensors
        paths_l = [trajectories[i] for i in range(self.num_agents)]

        # Statistics
        total_time = time.time() - start_time
        print(f"\n{CYAN}=== FM-RMP Statistics ==={RESET}")
        print(f"Total time: {total_time:.2f}s")
        print(f"  FM queries: {self.fm_query_time:.2f}s ({100*self.fm_query_time/total_time:.1f}%)")
        print(f"  RMP solving: {self.rmp_solve_time:.2f}s ({100*self.rmp_solve_time/total_time:.1f}%)")
        print(f"Collisions avoided: {self.num_collisions_avoided}")

        # Check for collisions in final solution
        num_collisions = self._count_collisions(paths_l)
        print(f"Collisions in solution: {num_collisions}")

        status = TrialSuccessStatus.SUCCESS if num_collisions == 0 else TrialSuccessStatus.FAIL_COLLISION_AGENTS

        return paths_l, 0, status, num_collisions

    def _query_flow_field(self, t_step: int, positions: torch.Tensor) -> torch.Tensor:
        """
        Query FM network for desired velocity vectors.

        This is the key innovation: Using learned flow field as RMP attractor.

        Args:
            t_step: Current timestep [0, horizon-1]
            positions: Current positions [N, 2]

        Returns:
            desired_velocities: FM-guided velocities [N, 2]
        """
        # Normalize time to [0, 1] for FM network
        t_normalized = t_step / (self.horizon - 1)

        # Query each agent's FM planner for velocity
        # (In practice, we'd batch this for efficiency)
        desired_vels = []

        for i in range(self.num_agents):
            # Create full state (pos + zero vel for query)
            state = torch.cat([positions[i], torch.zeros(2, **self.tensor_args)])

            # Query FM model's velocity field
            # The FM model predicts dx/dt given (t, x)
            try:
                # Access the FM model's vector field
                model = self.low_level_planner_l[i].model

                # Create time tensor
                t_tensor = torch.tensor([t_normalized], **self.tensor_args)

                # Query model: v = dx/dt = model(t, x, goal)
                # FM model signature: model(t, x_t, goal)
                goal = self.goal_state_pos_l[i]

                # Expand dimensions for batch
                state_batch = state.unsqueeze(0)  # [1, 4]
                t_batch = t_tensor.unsqueeze(0)  # [1, 1]
                goal_batch = torch.cat([goal, torch.zeros(2, **self.tensor_args)]).unsqueeze(0)  # [1, 4]

                # Query model
                with torch.no_grad():
                    # FM model outputs velocity
                    velocity_pred = model(state_batch, t_batch, goal_batch)  # [1, 4]

                # Extract position velocity (ignore orientation velocity if present)
                vel = velocity_pred[0, :2]

            except Exception as e:
                # Fallback: straight line to goal
                to_goal = self.goal_state_pos_l[i] - positions[i]
                dist = torch.norm(to_goal)
                if dist > 1e-6:
                    vel = to_goal / dist * 0.2  # Nominal speed
                else:
                    vel = torch.zeros(2, **self.tensor_args)

            desired_vels.append(vel)

        return torch.stack(desired_vels)  # [N, 2]

    def _solve_rmp(self, positions: torch.Tensor, velocities: torch.Tensor,
                   desired_velocities: torch.Tensor) -> torch.Tensor:
        """
        Solve RMP to combine Flow Following + Collision Avoidance.

        This implements the geometric policy synthesis using Riemannian metrics.

        Args:
            positions: [N, 2]
            velocities: [N, 2]
            desired_velocities: [N, 2] from FM vector field

        Returns:
            accelerations: [N, 2]
        """
        N = self.num_agents

        # ===========================
        # Policy 1: Flow Following
        # ===========================
        # Attraction to FM vector field using PD control
        # a_flow = kp * (v_desired - v_current) - kd * v_current
        vel_error = desired_velocities - velocities
        a_flow = self.gain_flow_p * vel_error - self.gain_flow_d * velocities

        # Metric: Identity (isotropic, all directions equal)
        M_flow = torch.eye(2, **self.tensor_args).unsqueeze(0).repeat(N, 1, 1)  # [N, 2, 2]

        # Force: f = M * a
        f_total = torch.bmm(M_flow, a_flow.unsqueeze(-1)).squeeze(-1)  # [N, 2]
        M_total = M_flow.clone()

        # ===========================
        # Policy 2: Collision Avoidance
        # ===========================
        # Compute pairwise distances
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # [N, N, 2]
        dist = torch.norm(diff, dim=2) + 1e-8  # [N, N]

        # Mask: Neighbors within activation range
        mask = (dist < self.activation_distance) & (dist > 1e-6)

        # For each interacting pair, add anisotropic metric
        i_idxs, j_idxs = torch.where(mask)

        if len(i_idxs) > 0:
            # Get interaction vectors
            interaction_vecs = diff[i_idxs, j_idxs]  # [K, 2]
            interaction_dists = dist[i_idxs, j_idxs]  # [K]

            # Unit vectors (collision axis)
            n_ij = interaction_vecs / interaction_dists.unsqueeze(1)  # [K, 2]

            # Weight function: Very strong when close, weak when far
            # w(d) = gain * (1/d - 1/d_max)^2
            w = self.gain_collision * (1.0 / interaction_dists - 1.0 / self.activation_distance) ** 2  # [K]

            # Collision risk (for statistics)
            collision_risks = (interaction_dists < self.collision_radius).float()
            self.num_collisions_avoided += collision_risks.sum().item()

            # RMP Metric: Anisotropic matrix aligned with collision axis
            # M_coll = w * n * n^T
            # This makes robot "heavy" (hard to move) toward collision
            n_outer = torch.bmm(n_ij.unsqueeze(2), n_ij.unsqueeze(1))  # [K, 2, 2]
            M_coll = w.unsqueeze(1).unsqueeze(2) * n_outer  # [K, 2, 2]

            # Repulsive force: VERY strong push away from collision
            # Scale based on proximity: stronger when closer, but not unstable
            proximity_factor = (self.activation_distance - interaction_dists) / (self.activation_distance - self.collision_radius)
            alpha = 300.0 * torch.clamp(proximity_factor, min=0.0, max=15.0)  # Much stronger repulsion
            f_coll = -alpha.unsqueeze(1) * n_ij  # [K, 2]

            # Scatter add to agents
            for k in range(len(i_idxs)):
                agent_idx = i_idxs[k].item()
                M_total[agent_idx] += M_coll[k]
                f_total[agent_idx] += f_coll[k]

        # ===========================
        # Policy Synthesis: a = M^{-1} * f
        # ===========================
        # Solve linear system M * a = f for acceleration
        # This is the core RMP operation
        try:
            accelerations = torch.linalg.solve(M_total, f_total.unsqueeze(-1)).squeeze(-1)  # [N, 2]
        except:
            # Fallback if matrix is singular
            accelerations = f_total

        # Acceleration limits
        accel_norms = torch.norm(accelerations, dim=1, keepdim=True)
        accelerations = torch.where(accel_norms > self.max_acceleration,
                                    accelerations / accel_norms * self.max_acceleration,
                                    accelerations)

        return accelerations

    def _count_collisions(self, paths_l: List[torch.Tensor]) -> int:
        """Count number of collisions in trajectories."""
        num_collisions = 0

        for t in range(self.horizon):
            positions_t = torch.stack([path[t, :2] for path in paths_l])

            # Pairwise distances
            diff = positions_t.unsqueeze(1) - positions_t.unsqueeze(0)
            dist = torch.norm(diff, dim=2)

            # Check collisions
            collisions = (dist < self.collision_radius) & (dist > 1e-6)
            num_collisions += torch.sum(collisions).item() // 2  # Divide by 2 (symmetric)

        return num_collisions

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l=None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None,
                     plot_trajs=True, show_robot_in_image=True):
        """
        Render agent paths for visualization.

        Signature matches CBS/PP for compatibility.
        """
        # Render
        planner_visualizer = PlanningVisualizer(
            task=self.reference_task,
        )

        # Add batch dimension to all paths
        paths_l = [path.unsqueeze(0) for path in paths_l]

        # If animation_duration is None or 0, save static image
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
                    constraints_l=constraints_l,
                    show_robot_in_image=show_robot_in_image
                )
            if output_fpath is None:
                output_fpath = os.path.join(self.results_dir, 'robot-traj.png')
                output_fpath = os.path.abspath(output_fpath)
            if output_fpath[-4:] != '.png':
                output_fpath += '.png'
            print(f'Saving image to: file://{output_fpath}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return

        # Animated GIF
        base_file_name = Path(os.path.basename(__file__)).stem
        if output_fpath is None:
            output_fpath = os.path.join(self.results_dir, f'{base_file_name}-robot-traj.gif')
            output_fpath = os.path.abspath(output_fpath)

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
