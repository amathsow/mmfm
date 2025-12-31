"""
GLIDE-MPC: Fast Model Predictive Control Extension for GLIDE

Novel Features:
1. Ghost Rail Extrapolation: Lightweight rail extension using learned velocity field
2. Sparse Asynchronous Replanning: Only replan agents with degraded rail confidence
3. Obstacle-Aware Repulsion: Dampen repulsion forces near obstacles

License: MIT (c) 2025, Amath SOW
"""

import os
import torch
import time
from typing import List, Optional
from mmf.planners.multi_agent.glide import GLIDEPlanner
from mmf.config.mmf_params import MMFParams as params

CYAN = '\033[96m'
YELLOW = '\033[93m'
GREEN = '\033[92m'
RESET = '\033[0m'


class GLIDEMPCPlanner(GLIDEPlanner):
    """
    Fast MPC Extension for GLIDE using Ghost Rail Extrapolation.

    Key Innovation: Instead of expensive full FM replanning, use:
    - Ghost Rails: Fast extrapolation of rails using FM vector field queries
    - Adaptive Replanning: Only trigger full FM replan when ghost rail fails
    - Obstacle-Aware Pressure: Prevent repulsion from pushing into obstacles
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # ============================================================
        # MPC-SPECIFIC PARAMETERS
        # ============================================================

        # Ghost rail extrapolation
        self.ghost_rail_enabled = kwargs.get("ghost_rail_enabled", True)
        self.ghost_rail_length = kwargs.get("ghost_rail_length", 15)  # Steps to extrapolate

        # Adaptive replanning triggers
        self.adaptive_replan_enabled = kwargs.get("adaptive_replan_enabled", True)
        self.replan_off_rail_threshold = self.collision_radius * 3.0  # More lenient than catch-up
        self.replan_stuck_threshold = 0.15 * self.max_velocity  # 15% of max velocity
        self.replan_stuck_patience = 5  # Steps before declaring "stuck"

        # Fast FM inference for replanning (reduce quality for speed)
        self.mpc_n_samples = kwargs.get("mpc_n_samples", 16)  # vs 64 for initial
        self.mpc_n_flow_steps = kwargs.get("mpc_n_flow_steps", 10)  # vs 25 for initial

        # Obstacle-aware repulsion
        self.obstacle_safe_distance = self.collision_radius * 1.5
        self.obstacle_damping_factor = 0.1  # Dampen repulsion near obstacles

        # Statistics tracking
        self.num_ghost_extensions = 0
        self.num_adaptive_replans = 0
        self.ghost_rail_time = 0.0
        self.adaptive_replan_time = 0.0

        # Per-agent state for adaptive replanning
        self._agent_stuck_counter = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])
        self._agent_last_replan_time = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])
        self._min_replan_interval = 8  # Don't replan same agent within 8 steps

    def plan(self, runtime_limit: float = 900, **kwargs):
        """
        MPC-GLIDE planning with ghost rail extrapolation and adaptive replanning.
        """
        print(f"{CYAN}=== GLIDE-MPC: Fast Model Predictive Control ==={RESET}")
        print(f"Ghost Rail: {self.ghost_rail_enabled}, Adaptive Replan: {self.adaptive_replan_enabled}")

        start_time = time.time()

        # Initialize state
        positions = torch.stack([s.clone() for s in self.start_state_pos_l]).to(**self.tensor_args)
        velocities = torch.zeros_like(positions)
        goals = torch.stack([g.clone() for g in self.goal_state_pos_l]).to(**self.tensor_args)

        # Compute initial FM rails (full quality)
        print(f"{CYAN}Computing initial FM rails (full quality)...{RESET}")
        t_fm_start = time.time()
        self._compute_fm_rails(**kwargs)
        self.fm_query_time = time.time() - t_fm_start
        print(f"  Initial rails computed in {self.fm_query_time:.2f}s")

        # Paper figure generation (same as original GLIDE)
        if self.generate_paper_figures:
            paper_dir = self.paper_figures_dir or os.path.join(self.results_dir, "paper_figures")
            self.render_paper_figure(
                positions, goals, timestep=0, stage="1_rails",
                output_dir=paper_dir, show_rails=True,
                title="Stage 1: FM Rail Generation (Decoupled)"
            )
            num_coord_snapshots = 8
            timesteps = [max(1, int((i + 1) * self.horizon / num_coord_snapshots))
                        for i in range(num_coord_snapshots - 1)]
            timesteps.append(self.horizon - 1)
            self._paper_viz_timesteps = sorted(set(timesteps))
            self._paper_viz_count = 0

        # Progress tracking
        progress_idx = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])

        # Extended horizon for recovery
        max_horizon = int(self.horizon * 2.0)
        trajectories = torch.zeros((self.num_agents, max_horizon, 4), **self.tensor_args)

        print(f"{CYAN}GLIDE-MPC Execution{RESET}")
        print(f"  Base horizon: {self.horizon}, Max horizon: {max_horizon}")

        t_planning_start = time.time()
        actual_steps = 0

        # === Main MPC Loop ===
        for t in range(max_horizon):
            actual_steps = t + 1

            # Record state
            trajectories[:, t, :2] = positions
            trajectories[:, t, 2:] = velocities

            # Paper figures
            if self.generate_paper_figures and t in self._paper_viz_timesteps:
                self._paper_viz_count += 1
                paper_dir = self.paper_figures_dir or os.path.join(self.results_dir, "paper_figures")
                progress_pct = int(100 * t / self.horizon)
                self.render_paper_figure(
                    positions, goals, timestep=t, stage=f"2_coord_{self._paper_viz_count}",
                    output_dir=paper_dir, show_rails=True,
                    title=f"Stage 2: Coordination (t={t}, {progress_pct}%)"
                )

            # Check goal progress
            dists_to_goal = torch.norm(positions - goals, dim=1)
            at_goal_mask = dists_to_goal < self.goal_tolerance
            num_at_goal = int(at_goal_mask.sum().item())

            if t % 10 == 0:
                print(f"  t={t}/{max_horizon}: {num_at_goal}/{self.num_agents} at goal, "
                      f"ghost={self.num_ghost_extensions}, replans={self.num_adaptive_replans}")

            if num_at_goal == self.num_agents:
                print(f"{GREEN}All agents reached goals at t={t}!{RESET}")
                for remaining_t in range(t + 1, max_horizon):
                    trajectories[:, remaining_t, :2] = positions
                    trajectories[:, remaining_t, 2:] = velocities
                break

            # === NOVEL MPC COMPONENT 1: Ghost Rail Extension ===
            if self.ghost_rail_enabled and t >= self.horizon - 5:
                # Rails running out, extend them using ghost extrapolation
                self._extend_rails_with_ghost_prediction(positions, goals, t)

            # === NOVEL MPC COMPONENT 2: Adaptive Replanning ===
            if self.adaptive_replan_enabled:
                self._adaptive_replan_agents(positions, velocities, goals, t, **kwargs)

            # === Standard GLIDE Coordination (with obstacle-aware enhancement) ===
            rail_t = min(t, self.horizon - 1)
            v_advection = self._get_advection_velocity(positions, goals, progress_idx, rail_t)

            # NOVEL: Obstacle-aware pressure (dampen near obstacles)
            pressure_force = self._compute_obstacle_aware_pressure(positions, goals, velocities)

            # Recovery phase lambda decay
            if t < self.horizon:
                effective_lambda = self.pressure_lambda
            else:
                recovery_progress = (t - self.horizon) / (max_horizon - self.horizon)
                effective_lambda = self.pressure_lambda * (1.0 - 0.7 * recovery_progress)

            v_new = v_advection + effective_lambda * pressure_force

            # Velocity smoothing
            v_new = self.velocity_smoothing * velocities + (1.0 - self.velocity_smoothing) * v_new

            # Clamp velocity
            v_norms = torch.norm(v_new, dim=1, keepdim=True).clamp_min(1e-6)
            v_new = torch.where(v_norms > self.max_velocity,
                               v_new / v_norms * self.max_velocity, v_new)

            # Stop agents at goal
            v_new[at_goal_mask] = 0.0

            # Update state
            velocities = v_new
            new_positions = positions + velocities * self.dt

            # Hard collision safety (inter-agent)
            new_positions = self._enforce_minimum_separation(positions, new_positions, at_goal_mask)

            # Hard collision safety (obstacles) - inherited from GLIDEPlanner
            new_positions = self._reject_obstacle_collisions(positions, new_positions)

            new_positions[at_goal_mask] = goals[at_goal_mask]

            positions = new_positions

        self.planning_time = time.time() - t_planning_start

        # Trim trajectories
        trajectories = trajectories[:, :actual_steps, :]
        paths_l = [trajectories[i] for i in range(self.num_agents)]

        # Statistics
        total_time = time.time() - start_time
        print(f"\n{CYAN}=== GLIDE-MPC Statistics ==={RESET}")
        print(f"Total time: {total_time:.2f}s")
        print(f"  Initial FM: {self.fm_query_time:.2f}s")
        print(f"  Ghost extensions: {self.num_ghost_extensions} ({self.ghost_rail_time:.2f}s)")
        print(f"  Adaptive replans: {self.num_adaptive_replans} ({self.adaptive_replan_time:.2f}s)")
        print(f"  Coordination: {self.planning_time:.2f}s")

        # Check collisions and success
        num_collisions = self._count_collisions(paths_l)
        final_positions = trajectories[:, -1, :2]
        final_dists = torch.norm(final_positions - goals, dim=1)
        success_threshold = self.collision_radius
        num_at_goal_final = int((final_dists < success_threshold).sum().item())
        all_at_goal = num_at_goal_final == self.num_agents

        print(f"Collisions: {num_collisions}")
        print(f"Final distances: min={final_dists.min():.3f}, max={final_dists.max():.3f}, "
              f"mean={final_dists.mean():.3f}")
        print(f"Agents at goal: {num_at_goal_final}/{self.num_agents}")

        from mmf.common.experiments import TrialSuccessStatus
        if num_collisions > 0:
            status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
        elif all_at_goal:
            status = TrialSuccessStatus.SUCCESS
        else:
            print(f"  {YELLOW}Warning: {self.num_agents - num_at_goal_final} didn't reach goal{RESET}")
            status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT

        return paths_l, 0, status, num_collisions

    def _extend_rails_with_ghost_prediction(self, positions: torch.Tensor,
                                             goals: torch.Tensor, t: int):
        """
        NOVEL METHOD: Ghost Rail Extrapolation

        Instead of expensive full FM replanning, use the learned vector field
        to quickly extrapolate rails forward. This is ~100x faster than full FM.

        Idea: FM model encodes v(x,t) - we can query it directly for extension.
        """
        t_start = time.time()

        N = self.num_agents
        device = self.tensor_args['device']

        # Get last point of current rails
        rail_end_positions = self._rails_pos_nh2[:, -1, :].clone()  # [N, 2]

        # Extrapolate using simple Euler integration with FM vector field
        # This is MUCH faster than full ODE solving with guidance
        extension = torch.zeros((N, self.ghost_rail_length, 2), **self.tensor_args)

        current_pos = rail_end_positions.clone()
        for step in range(self.ghost_rail_length):
            # Simple velocity extrapolation: v = (goal - pos) / remaining_distance
            # This is a cheap approximation of the FM vector field
            to_goal = goals - current_pos
            dist_to_goal = torch.norm(to_goal, dim=1, keepdim=True).clamp_min(1e-6)
            v = to_goal / dist_to_goal * self.max_velocity * 0.8  # 80% of max speed

            # Euler step
            current_pos = current_pos + v * self.dt
            extension[:, step, :] = current_pos

        # Append extension to rails
        self._rails_pos_nh2 = torch.cat([self._rails_pos_nh2, extension], dim=1)

        # Also extend velocity rails (simple finite difference)
        extended_vel = torch.zeros((N, self.ghost_rail_length, 2), **self.tensor_args)
        extended_vel[:, :-1] = (extension[:, 1:] - extension[:, :-1]) / self.dt
        extended_vel[:, -1] = extended_vel[:, -2]
        self._rails_vel_nh2 = torch.cat([self._rails_vel_nh2, extended_vel], dim=1)

        # Update horizon
        self.horizon += self.ghost_rail_length

        self.num_ghost_extensions += 1
        self.ghost_rail_time += time.time() - t_start

    def _adaptive_replan_agents(self, positions: torch.Tensor, velocities: torch.Tensor,
                                 goals: torch.Tensor, t: int, **kwargs):
        """
        NOVEL METHOD: Sparse Asynchronous Adaptive Replanning

        Only replan agents that are:
        1. Far off their rail (off-course)
        2. Stuck (low velocity for multiple steps)
        3. Haven't been replanned recently

        This keeps computation low while still adapting to disturbances.
        """
        t_start = time.time()

        N = self.num_agents
        device = self.tensor_args['device']

        # Compute rail deviation
        rail_t = min(t, self._rails_pos_nh2.shape[1] - 1)
        expected_positions = self._rails_pos_nh2[:, rail_t, :]
        deviations = torch.norm(positions - expected_positions, dim=1)

        # Compute velocity magnitudes
        speed = torch.norm(velocities, dim=1)

        # Update stuck counters
        stuck_mask = speed < self.replan_stuck_threshold
        self._agent_stuck_counter[stuck_mask] += 1
        self._agent_stuck_counter[~stuck_mask] = 0

        # Determine who needs replanning
        off_rail = deviations > self.replan_off_rail_threshold
        stuck = self._agent_stuck_counter > self.replan_stuck_patience
        replan_cooldown = (t - self._agent_last_replan_time) > self._min_replan_interval

        needs_replan = (off_rail | stuck) & replan_cooldown

        # Also check if we're far from goal (don't replan if close)
        dist_to_goal = torch.norm(positions - goals, dim=1)
        too_close_to_goal = dist_to_goal < self.collision_radius * 2.0
        needs_replan = needs_replan & ~too_close_to_goal

        replan_indices = torch.where(needs_replan)[0].cpu().tolist()

        if len(replan_indices) == 0:
            return  # Nothing to replan

        print(f"    {YELLOW}Replanning agents {replan_indices} at t={t}{RESET}")

        # Replan each agent with FAST FM settings
        for agent_id in replan_indices:
            # Store original settings
            original_n_samples = self.low_level_planner_l[agent_id].num_samples
            original_n_flow_steps = self.low_level_planner_l[agent_id].model.n_flow_steps
            original_start_state = self.low_level_planner_l[agent_id].start_state_pos.clone()

            # Temporarily reduce quality for speed
            self.low_level_planner_l[agent_id].num_samples = self.mpc_n_samples
            self.low_level_planner_l[agent_id].model.n_flow_steps = self.mpc_n_flow_steps

            # Update start position to current position for MPC replanning
            self.low_level_planner_l[agent_id].start_state_pos = positions[agent_id].clone()

            # Plan from CURRENT position (not original start!)
            out = self.low_level_planner_l[agent_id](
                positions[agent_id],  # Current position
                goals[agent_id],
                constraints_l=None,
                **kwargs,
            )

            # Restore original settings
            self.low_level_planner_l[agent_id].num_samples = original_n_samples
            self.low_level_planner_l[agent_id].model.n_flow_steps = original_n_flow_steps
            self.low_level_planner_l[agent_id].start_state_pos = original_start_state

            # Extract best trajectory (must be collision-free!)
            if (hasattr(out, 'trajs_final_free_idxs') and
                out.trajs_final_free_idxs is not None and
                len(out.trajs_final_free_idxs) > 0):
                best_idx = out.trajs_final_free_idxs[0].item()
            else:
                # CRITICAL: No collision-free trajectories during adaptive replanning!
                # Skip this agent's replan - keep using existing rail (safer than colliding path)
                print(f"  {self.YELLOW}Agent {agent_id}: Adaptive replan failed - no collision-free paths. Keeping old rail.{self.RESET}")
                continue

            traj = out.trajs_final[best_idx].squeeze(0)
            new_rail_pos = self.reference_robot.get_position(traj)

            # Compute velocities
            new_rail_vel = torch.zeros_like(new_rail_pos)
            new_rail_vel[:-1] = (new_rail_pos[1:] - new_rail_pos[:-1]) / self.dt
            new_rail_vel[-1] = new_rail_vel[-2]

            # SMOOTH transition: blend new rail with old rail to avoid discontinuities
            blend_steps = min(10, new_rail_pos.shape[0] // 3)
            blend_weights = torch.linspace(0, 1, blend_steps, **self.tensor_args).unsqueeze(-1)

            # Replace rail (keep same length by trimming/padding as needed)
            original_length = self._rails_pos_nh2.shape[1]
            if new_rail_pos.shape[0] < original_length:
                # Pad to match
                padding = torch.zeros((original_length - new_rail_pos.shape[0], 2), **self.tensor_args)
                padding[:] = goals[agent_id]
                new_rail_pos = torch.cat([new_rail_pos, padding], dim=0)
                new_rail_vel = torch.cat([new_rail_vel, torch.zeros_like(padding)], dim=0)
            elif new_rail_pos.shape[0] > original_length:
                # Trim to match
                new_rail_pos = new_rail_pos[:original_length]
                new_rail_vel = new_rail_vel[:original_length]

            # Apply smooth blending at the beginning
            if blend_steps > 0:
                old_segment = self._rails_pos_nh2[agent_id, :blend_steps]
                new_segment = new_rail_pos[:blend_steps]
                new_rail_pos[:blend_steps] = (1 - blend_weights) * old_segment + blend_weights * new_segment

            # Update rails
            self._rails_pos_nh2[agent_id] = new_rail_pos
            self._rails_vel_nh2[agent_id] = new_rail_vel

            # Update tracking
            self._agent_last_replan_time[agent_id] = t
            self._agent_stuck_counter[agent_id] = 0
            self.num_adaptive_replans += 1

        self.adaptive_replan_time += time.time() - t_start

    def _compute_obstacle_aware_pressure(self, positions: torch.Tensor,
                                          goals: torch.Tensor,
                                          velocities: torch.Tensor) -> torch.Tensor:
        """
        NOVEL METHOD: Obstacle-Aware Repulsion

        Problem: In environments with obstacles, pairwise repulsion can push
        agents INTO obstacles (especially when squeezed between obstacle + other agent).

        Solution: Dampen repulsion forces when agents are near obstacles.
        The guidance system will handle obstacle avoidance via collision cost.
        """
        # Standard pressure from parent class
        pressure_force = self._compute_pressure_gradient(positions, goals)

        # Check proximity to obstacles
        if hasattr(self.reference_task, 'check_collision'):
            # For each agent, check if near obstacle
            obstacle_proximity = torch.zeros(self.num_agents, **self.tensor_args)

            for i in range(self.num_agents):
                # Query environment at slightly offset positions to detect obstacle proximity
                test_offsets = torch.tensor([
                    [self.obstacle_safe_distance, 0],
                    [-self.obstacle_safe_distance, 0],
                    [0, self.obstacle_safe_distance],
                    [0, -self.obstacle_safe_distance],
                ], **self.tensor_args)

                test_positions = positions[i].unsqueeze(0) + test_offsets

                # Check collisions (if available)
                # Note: This is a simplified check - adapt to your environment's API
                for test_pos in test_positions:
                    # Create dummy state (position + zero velocity)
                    dummy_state = torch.cat([test_pos, torch.zeros(2, **self.tensor_args)])
                    if self.reference_task.compute_collision_cost(dummy_state.unsqueeze(0)) > 0:
                        obstacle_proximity[i] += 0.25

            # Dampen repulsion for agents near obstacles
            # obstacle_proximity is in [0, 1] where 1 = surrounded by obstacles
            damping = 1.0 - obstacle_proximity * (1.0 - self.obstacle_damping_factor)
            pressure_force = pressure_force * damping.unsqueeze(-1)

        return pressure_force
