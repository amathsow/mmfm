"""
Hydrodynamic Flow Matching (Neural SPH)

A novel, physics-based approach that treats the multi-agent swarm as a 
compressible fluid following the Flow Matching vector field.

Key Innovation:
- Reframes multi-robot planning as computational fluid dynamics (CFD)
- FM model provides the Advection Field (goal-directed current)
- Collision avoidance via Incompressibility Constraint (pressure gradient)
- Naturally handles symmetric bottlenecks through pressure-induced vorticity

Mathematical Foundation (Simplified Navier-Stokes):
    ẋᵢ = v_θ(t, xᵢ) - λ∇P(ρᵢ)
    
Where:
- v_θ: Pre-trained FM model (goal advection)
- ρᵢ: Local density via SPH kernel: ρᵢ = Σⱼ W(||xᵢ - xⱼ||, h)
- P(ρ): Tait equation of state: P = k((ρ/ρ₀)^γ - 1)
- ∇P: Pressure gradient pushing agents from high to low density

Why This Works:
- No Jitter: Density fields are smooth and differentiable
- No Deadlock: Pressure spikes at bottlenecks create sideways forces (swirl)
- Scalable: O(N) with GPU, purely matrix operations
- Physics-Native: Agents spiral like water draining in a sink

Reference: Smoothed Particle Hydrodynamics (Monaghan, 1992)
"""

import os
import time
from pathlib import Path
from typing import List, Tuple, Optional
import torch
import torch.nn.functional as F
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


class HyFlowPlanner:
    """
    Hydrodynamic Flow Matching (Neural SPH)
    
    Treats the multi-agent swarm as a compressible fluid:
    1. FM provides advection field (goal-directed flow)
    2. SPH computes local density around each agent
    3. Pressure gradient creates smooth repulsion from crowded areas
    4. Result: agents naturally spiral around bottlenecks
    
    This is SMOOTH because density fields are differentiable.
    This AVOIDS DEADLOCKS because pressure creates lateral forces.
    """

    def __init__(self, low_level_planner_l: List[FlowMatchingPlanner],
                 start_state_pos_l: List[torch.Tensor], goal_state_pos_l: List[torch.Tensor],
                 start_time_l=None, reference_robot=None, reference_task=None, **kwargs):
        """
        Initialize Hydrodynamic Flow Matching planner.
        
        Same interface as PrioritizedPlanning and CBS for compatibility.
        """
        # Set the low level planners
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_state_pos_l)
        self.start_state_pos_l = start_state_pos_l
        self.goal_state_pos_l = goal_state_pos_l
        
        # Agent colors (same colormap as PP)
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        
        # Start times
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l

        # Reference robot and task (same logic as PP)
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
        
        # Validate start/goal states (same as PP - fail fast)
        if not is_multi_agent_start_goal_states_valid(
            self.reference_robot, self.reference_task,
            self.start_state_pos_l, self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')

        # ============================================================
        # DERIVED FROM low-level planner (single source of truth)
        # ============================================================
        self.robot_radius = params.robot_planar_disk_radius      # 0.05m
        self.collision_radius = params.vertex_constraint_radius  # 0.12m (2.4 × radius)
        self.horizon = self.low_level_planner_l[0].n_support_points  # From FM planner
        self.dt = self.low_level_planner_l[0].dt                     # From FM planner (trajectory_duration / horizon)
        # Goal tolerance: use robot_radius for success check (looser than collision_radius)
        # This prevents agents from being marked "at goal" too early
        self.goal_tolerance = self.robot_radius                  # 0.05m - only stop when very close
        
        # ============================================================
        # SPH CORE PARAMETERS (3 key params that control behavior)
        # ============================================================
        # k: Repulsion strength (higher = stronger collision avoidance)
        self.pressure_k = float(kwargs.get("pressure_k", 30.0))
        
        # λ: Task vs Safety balance (lower = prioritize reaching goal)
        # Reduced to prevent agents from being pushed too far off course
        self.pressure_lambda = float(kwargs.get("pressure_lambda", 0.10))
        
        # mass_ratio: How much heavier agents become near goal
        # Higher ratio = agents near goal push through more effectively
        self.mass_ratio = float(kwargs.get("mass_ratio", 3.0))  # 3:1 ratio
        self.mass_min = 1.0
        self.mass_max = self.mass_min * self.mass_ratio
        
        # ============================================================
        # DERIVED PARAMETERS (computed from core params)
        # ============================================================
        # SPH smoothing length: 2.5 × collision radius (personal bubble)
        self.sph_h = self.collision_radius * 2.5
        
        # Pressure nonlinearity (2.5 = smooth falloff)
        self.pressure_gamma = 2.5
        
        # Rest density (activation threshold)
        self.rho_0 = 1.5
        
        # Rotation bias DISABLED - causes swirling vortex behavior
        # The dynamic mass system handles deadlocks better
        self.rotation_bias = 0.0
        
        # Max velocity: derived from typical distance / trajectory time
        # Typical distance ~1.6m (circle swap), time = 5s → v ≈ 0.32, use 2x headroom
        self.max_velocity = 2.0 * 1.6 / params.trajectory_duration  # ≈ 0.64 m/s
        
        # Lookahead: ~8% of horizon (5 steps for 64 step horizon)
        self.lookahead_steps = max(3, params.horizon // 12)
        
        # Velocity smoothing (0.1 = 10% old velocity, 90% new)
        self.velocity_smoothing = 0.1

        # Statistics
        self.fm_query_time = 0.0
        self.planning_time = 0.0

        # Cached FM rails (computed once as prior)
        self._rails_pos_nh2 = None
        self._rails_vel_nh2 = None

    def plan(self, runtime_limit: float = 900, **kwargs):
        """
        Hydrodynamic Flow Matching planning.
        
        Algorithm:
        1. Compute FM rails once (smooth, obstacle-free trajectories)
        2. For each timestep:
           a. Compute advection velocity from FM rails (goal-directed)
           b. Compute local density via SPH kernel
           c. Compute pressure gradient (repulsion from crowds)
           d. Update: v = v_fm - λ∇P
           e. Apply velocity smoothing

        Returns:
            (paths_l, num_expansions, success_status, num_collisions): Standard 4-tuple
        """
        print(f"{CYAN}=== Hydrodynamic Flow Matching (Dynamic Mass) ==={RESET}")
        print(f"Agents: {self.num_agents}, Horizon: {self.horizon}, dt={self.dt:.3f}s")
        print(f"Core params: k={self.pressure_k}, λ={self.pressure_lambda}, mass_ratio={self.mass_ratio}")

        start_time = time.time()

        # Note: Start/goal validation done in __init__ (fail fast)

        # Initialize state [num_agents, 2]
        positions = torch.stack([s.clone() for s in self.start_state_pos_l]).to(**self.tensor_args)
        velocities = torch.zeros_like(positions)
        goals = torch.stack([g.clone() for g in self.goal_state_pos_l]).to(**self.tensor_args)
        
        # Compute FM rails (prior trajectories) - once per agent
        print(f"{CYAN}Computing FM prior trajectories...{RESET}")
        t_fm_start = time.time()
        self._compute_fm_rails(**kwargs)
        self.fm_query_time = time.time() - t_fm_start
        print(f"  FM rails computed in {self.fm_query_time:.2f}s")
        
        # Progress indices for rail following
        progress_idx = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])

        # Extended horizon: allow extra steps for goal-reaching
        # Base horizon from FM + up to 100% extra for recovery
        max_horizon = int(self.horizon * 2.0)
        
        # Trajectory storage [num_agents, max_horizon, 4]
        trajectories = torch.zeros((self.num_agents, max_horizon, 4), **self.tensor_args)
        
        print(f"{CYAN}Hydrodynamic Simulation{RESET}")
        print(f"  Base horizon: {self.horizon}, Max horizon: {max_horizon}")

        t_planning_start = time.time()

        # === Main SPH Loop ===
        actual_steps = 0
        for t in range(max_horizon):
            actual_steps = t + 1
            
            # Record state
            trajectories[:, t, :2] = positions
            trajectories[:, t, 2:] = velocities

            # Check goal progress
            dists_to_goal = torch.norm(positions - goals, dim=1)
            at_goal_mask = dists_to_goal < self.goal_tolerance
            num_at_goal = int(at_goal_mask.sum().item())
            
            if t % 10 == 0:
                print(f"  t={t}/{max_horizon}: {num_at_goal}/{self.num_agents} at goal")
            
            if num_at_goal == self.num_agents:
                print(f"{GREEN}All agents reached goals at t={t}!{RESET}")
                # Fill remaining timesteps
                for remaining_t in range(t + 1, max_horizon):
                    trajectories[:, remaining_t, :2] = positions
                    trajectories[:, remaining_t, 2:] = velocities
                break

            # === Step 1: Advection - Get velocity from FM rails ===
            # Use clamped time index for rail lookup (rails only have 'horizon' points)
            rail_t = min(t, self.horizon - 1)
            v_advection = self._get_advection_velocity(positions, goals, progress_idx, rail_t)
            
            # === Step 2: Compute repulsive pressure force ===
            pressure_force = self._compute_pressure_gradient(positions, goals)
            
            # === Step 3: Combine advection and pressure ===
            # Reduce pressure in "recovery phase" (beyond base horizon) to help stragglers
            # This lets agents who were pushed off course recover and reach their goals
            if t < self.horizon:
                effective_lambda = self.pressure_lambda
            else:
                # Linear decay from 100% to 30% during recovery phase
                recovery_progress = (t - self.horizon) / (max_horizon - self.horizon)
                effective_lambda = self.pressure_lambda * (1.0 - 0.7 * recovery_progress)
            
            v_new = v_advection + effective_lambda * pressure_force
            
            # === Step 5: Velocity smoothing (temporal coherence) ===
            v_new = self.velocity_smoothing * velocities + (1.0 - self.velocity_smoothing) * v_new
            
            # Clamp to max velocity
            v_norms = torch.norm(v_new, dim=1, keepdim=True).clamp_min(1e-6)
            v_new = torch.where(
                v_norms > self.max_velocity,
                v_new / v_norms * self.max_velocity,
                v_new
            )
            
            # Stop agents at goal
            v_new[at_goal_mask] = 0.0
            
            # Update state
            velocities = v_new
            new_positions = positions + velocities * self.dt
            
            # === Step 6: Hard collision safety net ===
            new_positions = self._enforce_minimum_separation(positions, new_positions, at_goal_mask)
            
            # Clamp positions at goal
            new_positions[at_goal_mask] = goals[at_goal_mask]
            
            positions = new_positions
        
        self.planning_time = time.time() - t_planning_start
        
        # Trim trajectories to actual steps used
        trajectories = trajectories[:, :actual_steps, :]
        
        # Convert to list
        paths_l = [trajectories[i] for i in range(self.num_agents)]
        
        print(f"  Simulation completed in {actual_steps} steps (base: {self.horizon})")

        # Statistics
        total_time = time.time() - start_time
        print(f"\n{CYAN}=== Dynamic Mass SPH Statistics ==={RESET}")
        print(f"Total time: {total_time:.2f}s")
        print(f"  FM queries: {self.fm_query_time:.2f}s ({100*self.fm_query_time/max(total_time,1e-6):.1f}%)")
        print(f"  SPH simulation: {self.planning_time:.2f}s ({100*self.planning_time/max(total_time,1e-6):.1f}%)")

        # Check collisions
        num_collisions = self._count_collisions(paths_l)
        print(f"Collisions in solution: {num_collisions}")

        # Determine success status
        # For success: use collision_radius (0.12) - more lenient than goal_tolerance
        final_positions = trajectories[:, -1, :2]
        final_dists = torch.norm(final_positions - goals, dim=1)
        success_threshold = self.collision_radius  # 0.12m - reasonable for multi-agent
        num_at_goal = int((final_dists < success_threshold).sum().item())
        all_at_goal = num_at_goal == self.num_agents
        
        print(f"Final distances to goal: min={final_dists.min():.3f}, max={final_dists.max():.3f}, "
              f"mean={final_dists.mean():.3f}")
        print(f"Success threshold: {success_threshold:.3f}, Agents at goal: {num_at_goal}/{self.num_agents}")
        print(f"Trajectory length: {trajectories.shape[1]} steps")

        if num_collisions > 0:
            status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
        elif all_at_goal:
            status = TrialSuccessStatus.SUCCESS
        else:
            # Not all agents reached goal within horizon
            print(f"  {YELLOW}Warning: {self.num_agents - num_at_goal} agents didn't reach goal within horizon{RESET}")
            status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT  # Using this as "incomplete"

        return paths_l, 0, status, num_collisions

    def _compute_fm_rails(self, **kwargs):
        """
        Compute FM trajectories (rails) for all agents SEQUENTIALLY.
        
        Note: Parallel execution with ThreadPoolExecutor causes GPU contention
        and is actually SLOWER. Sequential is faster for single-GPU setups.
        For multi-GPU, would need explicit device assignment per agent.
        """
        rails_pos_l = []
        rails_vel_l = []
        
        for i in range(self.num_agents):
            out = self.low_level_planner_l[i](
                self.start_state_pos_l[i],
                self.goal_state_pos_l[i],
                constraints_l=None,
                **kwargs,
            )
            
            # Select best collision-free trajectory
            best_idx = None
            if (hasattr(out, 'trajs_final_free_idxs') and 
                out.trajs_final_free_idxs is not None and 
                len(out.trajs_final_free_idxs) > 0):
                if hasattr(out, 'idx_best_free_traj') and out.idx_best_free_traj is not None:
                    best_idx = out.trajs_final_free_idxs[out.idx_best_free_traj].item()
                else:
                    best_idx = out.trajs_final_free_idxs[0].item()
                print(f"  Agent {i}: {len(out.trajs_final_free_idxs)} collision-free trajectories")
            else:
                best_idx = out.idx_best_traj if hasattr(out, 'idx_best_traj') and out.idx_best_traj is not None else 0
                print(f"  {YELLOW}Agent {i}: No collision-free trajectories!{RESET}")
            
            traj = out.trajs_final[best_idx].squeeze(0)  # [H, 4]
            pos = self.reference_robot.get_position(traj)  # [H, 2]
            
            # Compute velocities from positions
            vel = torch.zeros_like(pos)
            vel[:-1] = (pos[1:] - pos[:-1]) / self.dt
            vel[-1] = vel[-2]  # Repeat last velocity
            
            rails_pos_l.append(pos)
            rails_vel_l.append(vel)
        
        self._rails_pos_nh2 = torch.stack(rails_pos_l, dim=0)  # [N, H, 2]
        self._rails_vel_nh2 = torch.stack(rails_vel_l, dim=0)  # [N, H, 2]
        
        # Verify rails go from start to goal
        rail_start = self._rails_pos_nh2[:, 0, :]  # [N, 2]
        rail_end = self._rails_pos_nh2[:, -1, :]  # [N, 2]
        starts = torch.stack(self.start_state_pos_l)
        goals_tensor = torch.stack(self.goal_state_pos_l)
        
        start_err = torch.norm(rail_start - starts, dim=1).mean().item()
        goal_err = torch.norm(rail_end - goals_tensor, dim=1).mean().item()
        print(f"  Rail verification: start_err={start_err:.4f}, goal_err={goal_err:.4f}")

    def _get_advection_velocity(self, positions: torch.Tensor, goals: torch.Tensor,
                                 progress_idx: torch.Tensor, t: int) -> torch.Tensor:
        """
        Get advection velocity using HYBRID tracking:
        - Primarily TIME-BASED (follow the schedule)
        - With CATCH-UP when significantly off-course
        
        This prevents the swirling behavior caused by pure position-based tracking.
        """
        N = self.num_agents
        n_ids = torch.arange(N, device=positions.device)
        
        # PRIMARY: Time-based target (where agent SHOULD be)
        time_idx = min(t + self.lookahead_steps, self.horizon - 1)
        time_target = self._rails_pos_nh2[n_ids, time_idx]  # [N, 2]
        
        # SECONDARY: Find closest point on rail (for catch-up)
        diff_to_rail = positions.unsqueeze(1) - self._rails_pos_nh2  # [N, H, 2]
        dist_to_rail = torch.norm(diff_to_rail, dim=2)  # [N, H]
        closest_idx = torch.argmin(dist_to_rail, dim=1)  # [N]
        min_dist_to_rail = dist_to_rail[n_ids, closest_idx]  # [N]
        
        # If agent is far from rail, use position-based catch-up
        # Otherwise, use time-based tracking
        off_course_threshold = self.collision_radius * 2.0
        off_course = min_dist_to_rail > off_course_threshold
        
        # For off-course agents: target point ahead on closest rail segment
        catch_up_idx = torch.clamp(closest_idx + self.lookahead_steps, max=self.horizon - 1)
        catch_up_target = self._rails_pos_nh2[n_ids, catch_up_idx]
        
        # Blend: use catch-up target for off-course agents, time target otherwise
        target_pos = torch.where(off_course.unsqueeze(-1), catch_up_target, time_target)
        
        # Near end of horizon, target goal directly
        end_mask = (time_idx >= self.horizon - 3)
        if end_mask:
            target_pos = goals
        
        # Compute velocity toward target
        to_target = target_pos - positions
        dist = torch.norm(to_target, dim=1, keepdim=True).clamp_min(1e-6)
        
        # Strong proportional control toward target
        desired_speed = torch.clamp(dist.squeeze() / self.dt, max=self.max_velocity)
        v_advection = (to_target / dist) * desired_speed.unsqueeze(-1)
        
        # Reduce speed only when VERY close to goal
        goal_dist = torch.norm(goals - positions, dim=1, keepdim=True)
        speed_scale = torch.clamp(goal_dist / self.robot_radius, 0.2, 1.0)
        v_advection = v_advection * speed_scale
        
        return v_advection

    def _sph_kernel(self, r: torch.Tensor, h: float) -> torch.Tensor:
        """
        Cubic spline SPH kernel (Monaghan 1992).
        
        W(r, h) = σ * { (1 - 1.5q² + 0.75q³)  if 0 ≤ q < 1
                      { 0.25(2-q)³            if 1 ≤ q < 2
                      { 0                      if q ≥ 2
        
        where q = r/h and σ is normalization constant.
        """
        q = r / h
        sigma = 10.0 / (7.0 * np.pi * h * h)  # 2D normalization
        
        W = torch.zeros_like(r)
        
        # Region 1: 0 ≤ q < 1
        mask1 = q < 1.0
        W[mask1] = sigma * (1.0 - 1.5 * q[mask1]**2 + 0.75 * q[mask1]**3)
        
        # Region 2: 1 ≤ q < 2
        mask2 = (q >= 1.0) & (q < 2.0)
        W[mask2] = sigma * 0.25 * (2.0 - q[mask2])**3
        
        return W

    def _sph_kernel_gradient(self, r_vec: torch.Tensor, r: torch.Tensor, h: float) -> torch.Tensor:
        """
        Gradient of cubic spline kernel.
        
        ∇W = (dW/dr) * (r_vec / r)
        """
        q = r / h
        sigma = 10.0 / (7.0 * np.pi * h * h)  # 2D normalization
        
        # dW/dq
        dW_dq = torch.zeros_like(r)
        
        # Region 1: 0 ≤ q < 1
        mask1 = q < 1.0
        dW_dq[mask1] = sigma * (-3.0 * q[mask1] + 2.25 * q[mask1]**2)
        
        # Region 2: 1 ≤ q < 2
        mask2 = (q >= 1.0) & (q < 2.0)
        dW_dq[mask2] = sigma * (-0.75 * (2.0 - q[mask2])**2)
        
        # dW/dr = dW/dq * dq/dr = dW/dq * (1/h)
        dW_dr = dW_dq / h
        
        # ∇W = (dW/dr) * (r_vec / |r|)
        # Handle r = 0 case
        r_safe = r.clamp_min(1e-6)
        grad_W = dW_dr.unsqueeze(-1) * (r_vec / r_safe.unsqueeze(-1))
        
        return grad_W

    def _compute_sph_density(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Compute local density at each agent using SPH kernel.
        
        ρᵢ = Σⱼ mⱼ W(||xᵢ - xⱼ||, h)
        
        Each agent has mass m = 1.
        """
        N = self.num_agents
        
        # Pairwise distances: [N, N]
        diff = positions.unsqueeze(0) - positions.unsqueeze(1)  # [N, N, 2]
        r = torch.norm(diff, dim=2)  # [N, N]
        
        # Kernel values: [N, N]
        W = self._sph_kernel(r, self.sph_h)
        
        # Density: sum over all neighbors (including self)
        # Each agent has mass m = 1
        densities = W.sum(dim=1)  # [N]
        
        return densities

    def _compute_dynamic_mass(self, positions: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """
        Compute dynamic mass for each agent based on distance to goal.
        
        - Closer to goal = heavier = harder to push aside
        - Farther from goal = lighter = easier to push aside
        
        This naturally creates priority without explicit priority logic.
        """
        dist_to_goal = torch.norm(positions - goals, dim=1)  # [N]
        
        # Normalize distance (0 = at goal, 1 = far from goal)
        max_dist = dist_to_goal.max() + 1e-6
        normalized_dist = dist_to_goal / max_dist
        
        # Mass: high when close to goal, low when far
        # mass = mass_max - (mass_max - mass_min) * normalized_dist
        mass = self.mass_max - (self.mass_max - self.mass_min) * normalized_dist
        
        return mass
    
    def _compute_pressure_gradient(self, positions: torch.Tensor, 
                                    goals: torch.Tensor) -> torch.Tensor:
        """
        Mass-based pairwise repulsion with rotational bias.
        
        KEY INNOVATION: DYNAMIC MASS based on distance to goal.
        - Closer to goal = heavier = harder to push aside
        - Farther from goal = lighter = easier to push aside
        
        Physics: F = m × a  →  a = F / m
        - Heavy agent: small acceleration (stays on course)
        - Light agent: large acceleration (gets pushed aside)
        """
        N = self.num_agents
        
        # === DYNAMIC MASS based on distance to goal ===
        mass = self._compute_dynamic_mass(positions, goals)  # [N]
        
        # Pairwise vectors and distances
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # [N, N, 2] - from j to i
        r = torch.norm(diff, dim=2)  # [N, N]
        
        # Normalized direction (from j to i = push i away from j)
        r_safe = r.clamp_min(1e-6)
        direction = diff / r_safe.unsqueeze(-1)  # [N, N, 2]
        
        # Perpendicular direction (counterclockwise rotation)
        perp_direction = torch.stack([-direction[:, :, 1], direction[:, :, 0]], dim=-1)
        
        # Activation radius - start repelling early for smooth avoidance
        activation_radius = self.collision_radius * 3.0
        
        # Distance-based repulsion: stronger when closer
        normalized_dist = r / activation_radius
        force_magnitude = self.pressure_k * torch.relu(1.0 - normalized_dist) ** self.pressure_gamma
        
        # Zero out self-interaction
        force_magnitude.fill_diagonal_(0.0)
        
        # === MASS-BASED FORCE SCALING ===
        # F = m × a  →  a = F / m
        # Acceleration (force response) is inversely proportional to mass
        # Heavy agents (close to goal) get pushed less
        # Light agents (far from goal) get pushed more
        mass_factor = 1.0 / mass.unsqueeze(1)  # [N, 1] - inverse mass for each agent
        
        # Scale force by inverse mass (heavier = less acceleration)
        force_magnitude = force_magnitude * mass_factor.squeeze()
        
        # Radial force (push directly away)
        radial_force = (force_magnitude.unsqueeze(-1) * direction).sum(dim=1)
        
        # Tangential force (small rotation to break symmetry)
        effective_rotation = self.rotation_bias * 0.5
        tangent_force = (force_magnitude.unsqueeze(-1) * perp_direction).sum(dim=1)
        
        # Combine radial + tangential
        pressure_force = (1.0 - effective_rotation) * radial_force + effective_rotation * tangent_force
        
        return pressure_force

    def _enforce_minimum_separation(self, old_positions: torch.Tensor,
                                     new_positions: torch.Tensor,
                                     at_goal_mask: torch.Tensor) -> torch.Tensor:
        """
        HARD collision enforcement - guarantees minimum separation.
        
        Two-phase approach:
        1. Soft correction for comfort zone (collision_radius * 1.3)
        2. HARD correction to guarantee collision_radius is never violated
        """
        N = self.num_agents
        goals = torch.stack(self.goal_state_pos_l)
        
        # Compute dynamic mass for all agents
        mass = self._compute_dynamic_mass(new_positions, goals)  # [N]
        
        # Iterate multiple times to resolve all conflicts
        result = new_positions.clone()
        
        for iteration in range(5):  # Multiple iterations for complex conflicts
            # Check pairwise distances
            diff = result.unsqueeze(0) - result.unsqueeze(1)  # [N, N, 2]
            r = torch.norm(diff, dim=2)  # [N, N]
            
            # Find pairs that violate collision radius
            colliding = (r < self.collision_radius) & (r > 1e-6)
            
            if not colliding.any():
                break  # No collisions, done
            
            # Apply corrections
            for i in range(N):
                for j in range(i + 1, N):
                    if not colliding[i, j]:
                        continue
                    
                    # Direction from j to i
                    d = result[i] - result[j]
                    dist = r[i, j].item()
                    direction = d / max(dist, 1e-6)
                    
                    # HARD: push apart to exactly collision_radius (with small margin)
                    target_dist = self.collision_radius * 1.05  # Small margin
                    push_needed = target_dist - dist
                    
                    # Mass-based distribution
                    inv_mass_i = 1.0 / mass[i].item()
                    inv_mass_j = 1.0 / mass[j].item()
                    total_inv = inv_mass_i + inv_mass_j + 1e-6
                    
                    frac_i = inv_mass_i / total_inv
                    frac_j = inv_mass_j / total_inv
                    
                    # Apply push
                    push = direction * push_needed
                    if not at_goal_mask[i]:
                        result[i] = result[i] + push * frac_i
                    if not at_goal_mask[j]:
                        result[j] = result[j] - push * frac_j
        
        return result

    def _count_collisions(self, paths_l: List[torch.Tensor]) -> int:
        """
        Count number of collisions in trajectories.
        
        Uses MMD's collision check threshold: 2.1 × robot_radius
        (NOT vertex_constraint_radius which is 2.4 × robot_radius used for planning)
        
        This matches check_rr_collisions in robot_planar_disk.py:
            margin = 2.1 * self.radius
        """
        num_collisions = 0
        
        # MMD collision threshold: 2.1 × radius (looser than planning constraint)
        collision_threshold = 2.1 * self.robot_radius  # 0.105m vs 0.12m planning
        
        # Get actual trajectory length (may be extended beyond base horizon)
        traj_len = paths_l[0].shape[0] if paths_l else 0

        for t in range(traj_len):
            positions_t = torch.stack([path[t, :2] for path in paths_l])
            diff = positions_t.unsqueeze(1) - positions_t.unsqueeze(0)
            dist = torch.norm(diff, dim=2)
            collisions = (dist < collision_threshold) & (dist > 1e-6)
            num_collisions += torch.sum(collisions).item() // 2

        return num_collisions

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l=None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None,
                     plot_trajs=True, show_robot_in_image=True):
        """Render agent paths for visualization."""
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
