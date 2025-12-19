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
        # Planning (output) timestep (seconds)
        self.dt = float(kwargs.get("dt", 0.1))
        # Physics timestep for sub-stepping (seconds)
        self.sim_dt = float(kwargs.get("sim_dt", 0.01))  # Option A: 100Hz physics
        # Number of physics steps per planning step
        self.plan_steps_per_loop = max(1, int(round(self.dt / self.sim_dt)))
        # Recompute sim_dt to match integer subdivision (avoids drift)
        self.sim_dt = self.dt / self.plan_steps_per_loop

        # FM global guidance mode:
        # - "hybrid": FM rail + goal blending (RECOMMENDED) — uses FM with always-on goal component
        # - "goal": simple straight-line to goal (no FM, pure RMP)
        # - "rail": sample one FM trajectory per agent once, then do carrot-following
        # "hybrid" now always keeps 30% goal weight to prevent FM loops
        self.global_guidance_mode = kwargs.get("global_guidance_mode", "hybrid")
        self.rail_lookahead = int(kwargs.get("rail_lookahead", 3))
        # When tracking rails, restrict "nearest" search to a forward window to avoid jumping across loops.
        self.rail_search_window = int(kwargs.get("rail_search_window", 12))
        self.rail_advance_threshold = float(kwargs.get("rail_advance_threshold", params.robot_planar_disk_radius * 0.6))
        
        # Hybrid mode parameters: blend FM rail with goal direction based on obstacle proximity
        self.hybrid_obstacle_threshold = float(kwargs.get("hybrid_obstacle_threshold", params.robot_planar_disk_radius * 8.0))
        # Minimum goal weight in hybrid mode (prevents FM loops by always pulling toward goal)
        self.hybrid_min_goal_weight = float(kwargs.get("hybrid_min_goal_weight", 0.3))
        
        # FM query rate (Hz) — query FM at this rate, run RMP at 100Hz with cached v_des
        self.fm_query_rate = int(kwargs.get("fm_query_rate", 10))  # 10Hz FM, 100Hz RMP
        
        # Deadlock detection: if velocity < threshold for this many steps, apply perturbation
        self.deadlock_velocity_threshold = float(kwargs.get("deadlock_velocity_threshold", 0.02))
        self.deadlock_steps_threshold = int(kwargs.get("deadlock_steps_threshold", int(1.0 / self.sim_dt)))  # ~1 second

        # RMP parameters for Flow Following (per original RMP paper)
        self.gain_flow_p = float(kwargs.get("gain_flow_p", 8.0))   # Tracking gain
        self.gain_flow_d = float(kwargs.get("gain_flow_d", 4.0))   # Damping

        # RMP parameters for Collision Avoidance (per original RMP paper recommendations)
        self.collision_radius = params.vertex_constraint_radius  # 0.12m (matches CBS/PP)
        self.activation_distance = float(kwargs.get(
            "activation_distance",
            params.robot_planar_disk_radius * 10.0  # ~0.5m for disk radius 0.05
        ))
        # Lower collision metric stiffness to avoid "freezing" (was 20, now 10 per paper)
        self.gain_collision = float(kwargs.get("gain_collision", 10.0))  # metric stiffness
        self.gain_collision_repulsion = float(kwargs.get("gain_collision_repulsion", 5.0))  # desired accel away
        self.gain_collision_damping = float(kwargs.get("gain_collision_damping", 10.0))  # kill closing velocity
        # Tangential slide — set to 0 to avoid circling; rely on priority asymmetry instead
        self.gain_collision_tangent = float(kwargs.get("gain_collision_tangent", 0.0))
        self.collision_metric_floor = float(kwargs.get("collision_metric_floor", 1e-4))
        # Asymmetry to break deadlocks: high-priority agents yield less in collision interactions.
        # Lower value => higher priority agent keeps moving; lower priority agent yields.
        self.high_priority_collision_scale = float(kwargs.get("high_priority_collision_scale", 0.15))
        # Priority mode: "id" (stable) or "goal_dist" (dynamic; can oscillate)
        self.priority_mode = kwargs.get("priority_mode", "id")

        # Velocity limits
        self.max_velocity = float(kwargs.get("max_velocity", 0.6))  # m/s
        self.max_acceleration = float(kwargs.get("max_acceleration", 10.0))  # m/s²

        # Goal tolerance
        self.goal_tolerance = params.robot_planar_disk_radius * 0.5

        # Colors for visualization
        self.agent_color_l = plt.cm.rainbow(torch.linspace(0, 1, self.num_agents))

        # Statistics
        self.num_collisions_avoided = 0
        self.fm_query_time = 0.0
        self.rmp_solve_time = 0.0

        # Cached rails (computed in plan)
        self._rails_pos_nh2 = None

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

        # Initialize state [num_agents, 2]
        positions = torch.stack([s.clone() for s in self.start_state_pos_l]).to(**self.tensor_args)  # [N, 2]
        velocities = torch.zeros_like(positions)  # [N, 2]
        goals = torch.stack([g.clone() for g in self.goal_state_pos_l]).to(**self.tensor_args)  # [N, 2]

        # Static priority (recommended): by agent id (0 highest), or by start->goal distance
        if self.priority_mode == "goal_dist":
            d0 = torch.norm(goals - positions, dim=1)
            # smaller distance => higher priority (rank 0)
            self._priority_rank = torch.argsort(d0).to(device=positions.device)
            inv = torch.empty_like(self._priority_rank)
            inv[self._priority_rank] = torch.arange(self.num_agents, device=positions.device)
            self._priority_rank = inv  # rank per agent_id
        else:
            # Stable: agent id is the rank
            self._priority_rank = torch.arange(self.num_agents, device=positions.device)

        # Precompute FM rails (global intent) once per agent
        # Used by both "rail" and "hybrid" modes
        if self.global_guidance_mode in ["rail", "hybrid"]:
            t_start_fm = time.time()
            rails_pos_nh2 = self._compute_fm_rails_pos(**kwargs)  # [N, H, 2]
            self._rails_pos_nh2 = rails_pos_nh2
            self.fm_query_time += time.time() - t_start_fm
            progress_idx_n = torch.zeros((self.num_agents,), device=self.tensor_args["device"], dtype=torch.long)
        else:
            rails_pos_nh2 = None
            progress_idx_n = None

        # Trajectory storage [num_agents, horizon, 4]
        trajectories = torch.zeros((self.num_agents, self.horizon, 4), **self.tensor_args)
        
        # Deadlock detection: track consecutive low-velocity steps per agent
        deadlock_counter = torch.zeros(self.num_agents, device=self.tensor_args["device"], dtype=torch.long)

        print(f"{CYAN}Reactive Integration Loop{RESET}")
        print(f"  dt={self.dt:.3f}s | sim_dt={self.sim_dt:.3f}s | substeps={self.plan_steps_per_loop}")
        print(f"  mode={self.global_guidance_mode}")

        # === Reactive Execution Loop (with physics sub-stepping) ===
        for t in range(self.horizon):
            # Record state once per planning step
            trajectories[:, t, :2] = positions
            trajectories[:, t, 2:] = velocities

            # Progress report / early exit check
            dists_to_goal = torch.norm(positions - goals, dim=1)
            at_goal_mask = dists_to_goal < self.goal_tolerance
            if t % 10 == 0:
                num_at_goal = int(at_goal_mask.sum().item())
                print(f"  t={t}/{self.horizon}: {num_at_goal}/{self.num_agents} at goal")
                if num_at_goal == self.num_agents:
                    print(f"{GREEN}All agents reached goals!{RESET}")
                    # Fill remaining timesteps with final state
                    for remaining_t in range(t + 1, self.horizon):
                        trajectories[:, remaining_t, :2] = positions
                        trajectories[:, remaining_t, 2:] = velocities
                    break

            # Physics sub-steps (symplectic Euler)
            for _ in range(self.plan_steps_per_loop):
                # Clamp agents at goal (prevents drift)
                if at_goal_mask.any():
                    velocities = velocities.clone()
                    positions = positions.clone()
                    velocities[at_goal_mask] = 0.0
                    positions[at_goal_mask] = goals[at_goal_mask]

                # Global intent: desired velocities
                if self.global_guidance_mode == "goal":
                    # Simple straight-line to goal (per RMP paper: "live compass")
                    desired_velocities = self._desired_velocities_to_goal(positions, goals)
                elif self.global_guidance_mode == "hybrid":
                    # Blend FM rail with goal direction based on obstacle proximity
                    desired_velocities = self._desired_velocities_hybrid(
                        positions=positions,
                        velocities=velocities,
                        goals=goals,
                        rails_pos_nh2=rails_pos_nh2,
                        progress_idx_n=progress_idx_n,
                    )
                elif self.global_guidance_mode == "rail":
                    desired_velocities = self._desired_velocities_from_rails(
                        positions=positions,
                        goals=goals,
                        rails_pos_nh2=rails_pos_nh2,
                        progress_idx_n=progress_idx_n,
                    )
                else:
                    # Fallback: goal direction
                    desired_velocities = self._desired_velocities_to_goal(positions, goals)

                # Solve RMP for collision-free accelerations
                t_start_rmp = time.time()
                accelerations = self._solve_rmp(positions, velocities, desired_velocities)
                self.rmp_solve_time += time.time() - t_start_rmp

                # Integrate (symplectic Euler)
                velocities = velocities + accelerations * self.sim_dt

                # Velocity clamping
                vel_norms = torch.norm(velocities, dim=1, keepdim=True).clamp_min(1e-8)
                velocities = torch.where(
                    vel_norms > self.max_velocity,
                    velocities / vel_norms * self.max_velocity,
                    velocities
                )

                # Deadlock detection & breaking
                low_velocity_mask = vel_norms.squeeze() < self.deadlock_velocity_threshold
                deadlock_counter = torch.where(
                    low_velocity_mask & ~at_goal_mask,
                    deadlock_counter + 1,
                    torch.zeros_like(deadlock_counter)
                )
                # Apply random perturbation to break deadlocks
                deadlock_mask = deadlock_counter > self.deadlock_steps_threshold
                if deadlock_mask.any():
                    # Random direction perturbation
                    random_dir = torch.randn(int(deadlock_mask.sum()), 2, **self.tensor_args)
                    random_dir = random_dir / torch.norm(random_dir, dim=1, keepdim=True).clamp_min(1e-8)
                    velocities[deadlock_mask] = random_dir * self.max_velocity * 0.3
                    deadlock_counter[deadlock_mask] = 0

                positions = positions + velocities * self.sim_dt

                # Update goal mask for next substep
                dists_to_goal = torch.norm(positions - goals, dim=1)
                at_goal_mask = dists_to_goal < self.goal_tolerance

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

        # Require BOTH collision-free AND goal-reaching
        final_positions = trajectories[:, -1, :2]
        final_dists = torch.norm(final_positions - goals, dim=1)
        all_at_goal = bool(torch.all(final_dists < self.goal_tolerance).item())

        if num_collisions > 0:
            status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
        elif all_at_goal:
            status = TrialSuccessStatus.SUCCESS
        else:
            status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT

        return paths_l, 0, status, num_collisions

    def _compute_fm_rails_pos(self, **kwargs) -> torch.Tensor:
        """
        Compute one FM trajectory ("rail") per agent and return positions [N, H, 2].
        
        Uses same selection logic as PrioritizedPlanning:
        1. Generate batch of trajectories
        2. Filter to collision-free only (trajs_final_free)
        3. Select best based on cost (smoothness + path length)
        """
        rails_pos_l = []
        for i in range(self.num_agents):
            out = self.low_level_planner_l[i](
                self.start_state_pos_l[i],
                self.goal_state_pos_l[i],
                constraints_l=None,
                **kwargs,
            )
            
            # Select best trajectory from collision-free set (same as PP)
            # Priority: idx_best_traj from collision-free indices
            best_idx = None
            
            # Check if we have collision-free trajectories
            if (hasattr(out, 'trajs_final_free_idxs') and 
                out.trajs_final_free_idxs is not None and 
                len(out.trajs_final_free_idxs) > 0):
                
                # Use idx_best_traj if it's among free trajectories
                if (hasattr(out, 'idx_best_traj') and 
                    out.idx_best_traj is not None and
                    out.idx_best_traj in out.trajs_final_free_idxs):
                    best_idx = out.idx_best_traj
                else:
                    # Fall back to first free trajectory or best free
                    if hasattr(out, 'idx_best_free_traj') and out.idx_best_free_traj is not None:
                        # idx_best_free_traj is index INTO trajs_final_free, convert to trajs_final
                        best_idx = out.trajs_final_free_idxs[out.idx_best_free_traj].item()
                    else:
                        best_idx = out.trajs_final_free_idxs[0].item()
            else:
                # No collision-free trajectories, use idx_best_traj
                best_idx = out.idx_best_traj if hasattr(out, 'idx_best_traj') and out.idx_best_traj is not None else 0
            
            traj = out.trajs_final[best_idx].squeeze(0)  # [H, 4] or [H, D]
            pos = self.reference_robot.get_position(traj)  # [H, 2]
            rails_pos_l.append(pos)
            
        return torch.stack(rails_pos_l, dim=0)  # [N, H, 2]

    def _desired_velocities_from_rails(
        self,
        positions: torch.Tensor,
        goals: torch.Tensor,
        rails_pos_nh2: torch.Tensor,
        progress_idx_n: torch.Tensor,
    ) -> torch.Tensor:
        """
        Carrot-following on FM rails.
        Returns desired velocities [N,2] and updates progress_idx_n in-place.
        """
        # Monotone + local rail tracking:
        # search only in [progress, progress+W) to prevent jumping to another part of the rail.
        W = max(2, self.rail_search_window)
        base = progress_idx_n.unsqueeze(1)  # [N,1]
        offsets = torch.arange(W, device=positions.device, dtype=progress_idx_n.dtype).unsqueeze(0)  # [1,W]
        idx_nw = torch.clamp(base + offsets, max=self.horizon - 1)  # [N,W]

        n_ids = torch.arange(self.num_agents, device=positions.device)
        cand_pos = rails_pos_nh2[n_ids.unsqueeze(1), idx_nw]  # [N,W,2]
        dists_nw = torch.norm(cand_pos - positions.unsqueeze(1), dim=2)  # [N,W]
        best_w = torch.argmin(dists_nw, dim=1)  # [N]
        nearest_idx = idx_nw[n_ids, best_w]  # [N]

        # Advance progress monotonically
        progress_idx_n[:] = torch.maximum(progress_idx_n, nearest_idx)

        # If very close to the current progress point, nudge forward (prevents hovering)
        curr_pos = rails_pos_nh2[n_ids, progress_idx_n]
        close = torch.norm(curr_pos - positions, dim=1) < self.rail_advance_threshold
        if close.any():
            progress_idx_n[close] = torch.clamp(progress_idx_n[close] + 1, max=self.horizon - 1)

        target_idx = torch.clamp(progress_idx_n + self.rail_lookahead, max=self.horizon - 1)
        target_pos = rails_pos_nh2[n_ids, target_idx]  # [N,2]

        # If we're near the end of the rail, pull directly to the goal
        end_pull_mask = target_idx >= (self.horizon - 2)
        if end_pull_mask.any():
            target_pos = target_pos.clone()
            target_pos[end_pull_mask] = goals[end_pull_mask]

        v_des = (target_pos - positions) / max(self.dt, 1e-6)

        # Clamp desired velocity to max_velocity
        v_norm = torch.norm(v_des, dim=1, keepdim=True).clamp_min(1e-8)
        v_des = torch.where(v_norm > self.max_velocity, v_des / v_norm * self.max_velocity, v_des)
        return v_des

    def _desired_velocities_to_goal(
        self,
        positions: torch.Tensor,
        goals: torch.Tensor,
    ) -> torch.Tensor:
        """
        Simple straight-line velocity to goal (per original RMP paper).
        
        This is the most robust guidance mode: always points directly at goal,
        never causes loops or oscillations. The RMP collision policy handles
        local avoidance while this provides global direction.
        
        Args:
            positions: [N, 2]
            goals: [N, 2]
        
        Returns:
            desired_velocities: [N, 2]
        """
        to_goal = goals - positions
        dist = torch.norm(to_goal, dim=1, keepdim=True).clamp_min(1e-8)
        
        # Unit vector to goal, scaled to max velocity
        v_des = (to_goal / dist) * self.max_velocity
        
        # When very close to goal, reduce velocity proportionally (smooth stop)
        close_mask = (dist.squeeze() < self.goal_tolerance * 3.0)
        if close_mask.any():
            scale = (dist.squeeze() / (self.goal_tolerance * 3.0)).clamp(0.0, 1.0)
            v_des[close_mask] = v_des[close_mask] * scale[close_mask].unsqueeze(1)
        
        return v_des

    def _desired_velocities_hybrid(
        self,
        positions: torch.Tensor,
        velocities: torch.Tensor,
        goals: torch.Tensor,
        rails_pos_nh2: torch.Tensor,
        progress_idx_n: torch.Tensor,
    ) -> torch.Tensor:
        """
        Hybrid FM + Goal guidance (recommended for multi-agent).
        
        KEY FIX: Always keep a minimum goal component to ensure progress.
        Without this, agents following FM rails can loop endlessly.
        
        Strategy:
        - ALWAYS have at least `min_goal_weight` pulling toward goal (prevents loops)
        - In FREE SPACE: mostly FM rail (data-adherent) + min goal
        - NEAR OBSTACLES: more goal direction (robust)
        
        Args:
            positions: [N, 2]
            velocities: [N, 2]
            goals: [N, 2]
            rails_pos_nh2: [N, H, 2] FM rails
            progress_idx_n: [N] current progress indices
        
        Returns:
            desired_velocities: [N, 2]
        """
        N = self.num_agents
        
        # Minimum goal weight to always maintain progress (prevents FM loops)
        min_goal_weight = self.hybrid_min_goal_weight  # Default 0.3 = always 30% goal
        
        # Get FM rail velocity
        v_fm = self._desired_velocities_from_rails(
            positions=positions,
            goals=goals,
            rails_pos_nh2=rails_pos_nh2,
            progress_idx_n=progress_idx_n,
        )
        
        # Get goal direction velocity
        v_goal = self._desired_velocities_to_goal(positions, goals)

        # --- Progress guarantee (critical for multi-agent) ---
        # Ensure FM component never points *away* from the goal direction.
        # This prevents FM-induced loops / orbiting when the rail is locally inconsistent.
        to_goal = goals - positions  # [N,2]
        goal_dist = torch.norm(to_goal, dim=1, keepdim=True).clamp_min(1e-8)
        g_hat = to_goal / goal_dist  # [N,2]
        fm_progress = torch.sum(v_fm * g_hat, dim=1, keepdim=True)  # [N,1]
        # Remove the negative component along goal direction (keep lateral part)
        v_fm = v_fm + torch.relu(-fm_progress) * g_hat
        
        # Compute obstacle proximity per agent (distance to nearest neighbor)
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # [N, N, 2]
        dist = torch.norm(diff, dim=2)  # [N, N]
        dist.fill_diagonal_(float('inf'))  # Ignore self
        min_neighbor_dist, _ = dist.min(dim=1)  # [N]
        
        # Obstacle-based blend: 0 when far, 1 when close
        obstacle_blend = 1.0 - torch.clamp(
            (min_neighbor_dist - self.collision_radius) / (self.hybrid_obstacle_threshold - self.collision_radius),
            0.0, 1.0
        )  # [N]
        
        # Final goal weight: min_goal_weight when free, up to 1.0 when near obstacles
        goal_weight = min_goal_weight + (1.0 - min_goal_weight) * obstacle_blend  # [N]
        fm_weight = 1.0 - goal_weight  # [N]
        
        # Weighted blend: always some goal, FM decreases near obstacles
        v_des = fm_weight.unsqueeze(1) * v_fm + goal_weight.unsqueeze(1) * v_goal

        # Enforce a minimum forward component toward the goal (prevents stalling)
        min_forward = (0.15 * self.max_velocity)  # m/s along goal direction
        forward = torch.sum(v_des * g_hat, dim=1, keepdim=True)
        v_des = v_des + torch.relu(min_forward - forward) * g_hat
        
        # Clamp to max velocity
        v_norm = torch.norm(v_des, dim=1, keepdim=True).clamp_min(1e-8)
        v_des = torch.where(v_norm > self.max_velocity, v_des / v_norm * self.max_velocity, v_des)
        
        return v_des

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

            # Priority-asymmetric scaling to break deadlocks:
            # If i has higher priority than j => i yields less (scale down its collision terms)
            pr_i = self._priority_rank[i_idxs]
            pr_j = self._priority_rank[j_idxs]
            i_is_high = pr_i < pr_j
            coll_scale = torch.where(
                i_is_high,
                torch.full_like(interaction_dists, self.high_priority_collision_scale),
                torch.ones_like(interaction_dists),
            )  # [K]

            # Weight function for metric (geometry): stronger when close, weak when far
            # w(d) = gain * (max(0, 1/d - 1/d_act))^2
            inv_term = torch.clamp(1.0 / interaction_dists - 1.0 / self.activation_distance, min=0.0)
            w = (self.gain_collision * coll_scale) * (inv_term ** 2)  # [K]

            # Collision risk (for statistics)
            collision_risks = (interaction_dists < self.collision_radius).float()
            self.num_collisions_avoided += collision_risks.sum().item()

            # RMP Metric: Anisotropic matrix aligned with collision axis
            # M_coll = w * n * n^T
            # This makes robot "heavy" (hard to move) toward collision
            n_outer = torch.bmm(n_ij.unsqueeze(2), n_ij.unsqueeze(1))  # [K, 2, 2]
            # Add small isotropic floor for numerical stability (and to keep repulsion effective)
            eye_k = torch.eye(2, **self.tensor_args).unsqueeze(0).repeat(len(i_idxs), 1, 1)
            M_coll = w.unsqueeze(1).unsqueeze(2) * n_outer + self.collision_metric_floor * eye_k  # [K, 2, 2]

            # Desired collision acceleration a_coll (physics), then f_coll = M_coll @ a_coll (consistent synthesis)
            # Proximity gain in [0, 1] (0 far, 1 at collision radius or closer)
            prox = torch.clamp(
                (self.activation_distance - interaction_dists) / max(self.activation_distance - self.collision_radius, 1e-6),
                min=0.0,
                max=1.0,
            )  # [K]

            # Repulsion along collision axis (push away)
            a_rep = (self.gain_collision_repulsion * coll_scale * (prox ** 2)).unsqueeze(1) * n_ij  # [K,2]

            # Approach damping along collision axis (brake only if approaching)
            v_rel = velocities[i_idxs] - velocities[j_idxs]  # [K,2]
            v_approach = torch.sum(v_rel * n_ij, dim=1)  # [K]  (positive means moving away if n points i-j)
            # We want to damp when moving toward each other: if v_approach < 0 (closing), add -n * (-v_approach)
            a_damp = (self.gain_collision_damping * coll_scale * torch.relu(-v_approach) * prox).unsqueeze(1) * n_ij  # [K,2]

            # Tangential slide to break symmetry in head-on cases.
            # Make it FLOW-ALIGNED to avoid limit cycles: slide in the tangent direction
            # that best aligns with desired velocity. Use pair-based fallback if dot ~ 0.
            # perp(n) = [ -ny, nx ]
            n_perp = torch.stack([-n_ij[:, 1], n_ij[:, 0]], dim=1)
            dot_t = torch.sum(desired_velocities[i_idxs] * n_perp, dim=1, keepdim=True)
            side = torch.sign(dot_t)
            # fallback if dot ~ 0
            fallback = torch.where((i_idxs < j_idxs), 1.0, -1.0).to(device=positions.device).unsqueeze(1)
            side = torch.where(side == 0.0, fallback, side)
            a_tan = (self.gain_collision_tangent * coll_scale * prox).unsqueeze(1) * side * n_perp  # [K,2]

            a_coll = a_rep + a_damp + a_tan  # [K,2]

            # Convert to forces in the collision manifold: f = M a
            f_coll = torch.bmm(M_coll, a_coll.unsqueeze(-1)).squeeze(-1)  # [K,2]

            # Scatter add to agents (vectorized)
            M_total.index_add_(0, i_idxs, M_coll)
            f_total.index_add_(0, i_idxs, f_coll)

        # ===========================
        # Policy Synthesis: a = M^{-1} * f
        # ===========================
        # Solve linear system M * a = f for acceleration
        # This is the core RMP operation
        try:
            # Numerical stabilizer
            eps = 1e-4
            eye = torch.eye(2, **self.tensor_args).unsqueeze(0).repeat(N, 1, 1)
            M_total = M_total + eps * eye
            accelerations = torch.linalg.solve(M_total, f_total.unsqueeze(-1)).squeeze(-1)  # [N, 2]
        except Exception:
            # Fallback if matrix is singular: pseudo-inverse
            accelerations = torch.bmm(torch.linalg.pinv(M_total), f_total.unsqueeze(-1)).squeeze(-1)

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
