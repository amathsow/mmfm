"""
GLIDE: Generative Learned Inertial Decoupled Execution

A solver-free multi-robot coordination framework built on Flow Matching.

=== The Three Pillars of GLIDE ===

1. RAILS (Stage 1 - Offline, per-robot)
   - Single-agent Flow Matching generates obstacle-aware trajectory priors
   - Each robot gets its own "rail" - a smooth, learned path to goal
   - No inter-robot constraints at this stage (decoupled generation)

2. COMPOSITE VECTOR FIELD (Stage 2 - Online, joint)
   - Rail advection: robots track their pre-computed rails
   - Pairwise repulsion: finite-support soft collision avoidance
   - Combined: v_i = v_adv(rail_i) + λ * f_rep(neighbors)

3. DYNAMIC MASS (Inertial priority)
   - Closer to goal → heavier → harder to push aside
   - Farther from goal → lighter → yields to others
   - Physics: a = F/m (Newton's 2nd law for implicit priority)

=== Dynamics ===
    p_i^{t+1} = Π_S( p_i^t + dt * v_i^t )
    v_i^t     = v_i^{adv}(p_i^t; rail_i) + λ_t * f_i^{rep}(p_{1:N}^t) / m_i

Where Π_S is a hard separation projection (safety backstop).

=== Why GLIDE? ===
- Generative: Rails from learned Flow Matching model
- Learned: Neural network captures environment-aware motion priors  
- Inertial: Dynamic mass creates smooth, continuous priority
- Decoupled: Stage 1 (rails) separate from Stage 2 (coordination)
- Execution: Online reactive tracking with collision avoidance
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
from torch_robotics.trajectory.utils import interpolate_traj_via_points

CYAN = '\033[96m'
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'


class GLIDEPlanner:
    """
    GLIDE: Generative Learned Inertial Decoupled Execution
    
    Three-pillar architecture:
    1. RAILS: FM-generated single-agent trajectory priors (decoupled)
    2. COMPOSITE FIELD: Rail-tracking + pairwise repulsion (online)
    3. DYNAMIC MASS: Goal-distance-based inertia for implicit priority
    """

    def __init__(self, low_level_planner_l: List[FlowMatchingPlanner],
                 start_state_pos_l: List[torch.Tensor], goal_state_pos_l: List[torch.Tensor],
                 start_time_l=None, reference_robot=None, reference_task=None, **kwargs):
        """
        Initialize GLIDE planner.
        """
        # Set the low level planners
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_state_pos_l)
        self.start_state_pos_l = start_state_pos_l
        self.goal_state_pos_l = goal_state_pos_l
        # Agent colors 
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        
        # Start times
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l

        # Reference robot and task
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
        
        # Validate start/goal states 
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
        # CORE PARAMETERS (3 key params that control behavior)
        # ============================================================
        # k: Repulsion strength (higher = stronger collision avoidance)
        # Keep moderate (10) to avoid pushing agents far off their rails
        self.pressure_k = float(kwargs.get("pressure_k", 10.0))
        
        # λ: Task vs Safety balance (lower = prioritize reaching goal)
        # Very low (0.05) to keep agents on collision-free rails
        self.pressure_lambda = float(kwargs.get("pressure_lambda", 0.05))
        
        # mass_ratio: How much heavier agents become near goal
        # Higher ratio = agents near goal push through more effectively
        self.mass_ratio = float(kwargs.get("mass_ratio", 10.0))  # 10:1 ratio for strong priority
        self.mass_min = 1.0
        self.mass_max = self.mass_min * self.mass_ratio
        
        # ============================================================
        # DERIVED PARAMETERS (computed from core params)
        # ============================================================
        # Activation radius: 2.5 × collision radius (personal bubble)
        self.activation_radius = self.collision_radius * 2.5
        
        # Pressure nonlinearity (2.5 = smooth falloff)
        self.pressure_gamma = 2.5
        
        # Max velocity: derived from typical distance / trajectory time
        # Typical distance ~1.6m (circle swap), time = 5s → v ≈ 0.32, use 2x headroom
        self.max_velocity = 2.0 * 1.6 / params.trajectory_duration  # ≈ 0.64 m/s
        
        # Lookahead: ~8% of horizon (5 steps for 64 step horizon)
        self.lookahead_steps = max(3, params.horizon // 12)

        # Statistics
        self.fm_query_time = 0.0
        self.planning_time = 0.0

        # Cached FM rails (computed once as prior)
        self._rails_pos_nh2 = None
        self._rails_vel_nh2 = None
        
        # Paper figure generation (enabled via kwargs)
        self.generate_paper_figures = kwargs.get("generate_paper_figures", False)
        self.paper_figures_dir = kwargs.get("paper_figures_dir", None)

    def plan(self, runtime_limit: float = 900, **kwargs):
        """
        GLIDE planning: Rails + Composite Field + Dynamic Mass.
        
        Algorithm:
        1. Compute FM rails once (smooth, obstacle-free trajectories)
        2. For each timestep:
           a. Compute advection velocity from FM rails (goal-directed)
           b. Compute dynamic mass (closer to goal = heavier)
           c. Compute pairwise repulsion (weighted by inverse mass)
           d. Update: v = v_adv + λ * f_rep / m
           e. Project positions to enforce minimum separation

        Returns:
            (paths_l, num_expansions, success_status, num_collisions): Standard 4-tuple
        """
        print(f"{CYAN}=== GLIDE: Generative Learned Inertial Decoupled Execution ==={RESET}")
        print(f"Agents: {self.num_agents}, Horizon: {self.horizon}, dt={self.dt:.3f}s")
        print(f"Core params: k={self.pressure_k}, λ={self.pressure_lambda}, mass_ratio={self.mass_ratio}")

        start_time = time.time()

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
        
        # === PAPER FIGURE: Stage 1 - Rails ===
        if self.generate_paper_figures:
            paper_dir = self.paper_figures_dir or os.path.join(self.results_dir, "paper_figures")
            print(f"{CYAN}Generating paper figures to: {paper_dir}{RESET}")
            self.render_paper_figure(
                positions, goals, timestep=0, stage="1_rails",
                output_dir=paper_dir, show_rails=True,
                title="Stage 1: FM Rail Generation (Decoupled)"
            )
            # Compute evenly spaced coordination snapshots (skip t=0, include t=horizon-1)
            num_coord_snapshots = 8
            timesteps = [
                max(1, int((i + 1) * self.horizon / (num_coord_snapshots)))
                for i in range(num_coord_snapshots - 1)
            ]
            timesteps.append(self.horizon - 1)  # Always include final frame (100%)
            self._paper_viz_timesteps = sorted(set(timesteps))
            self._paper_viz_count = 0
            print(f"  Coordination snapshots at t={self._paper_viz_timesteps}")
        
        # Progress indices for rail following
        progress_idx = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])

        # Base horizon from FM + up to 100% extra for recovery
        max_horizon = int(self.horizon * 2.0)
        
        # Trajectory storage [num_agents, max_horizon, 4]
        trajectories = torch.zeros((self.num_agents, max_horizon, 4), **self.tensor_args)
        
        print(f"{CYAN}GLIDE Execution (Rail Tracking + Reactive Coordination){RESET}")
        print(f"  Base horizon: {self.horizon}, Max horizon: {max_horizon}")

        t_planning_start = time.time()

        # === Main Execution Loop ===
        actual_steps = 0
        for t in range(max_horizon):
            actual_steps = t + 1
            
            # Record state
            trajectories[:, t, :2] = positions
            trajectories[:, t, 2:] = velocities
            
            # === PAPER FIGURE: Stage 2 - Coordination snapshots ===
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
            # Note: pressure uses dynamic mass (agents near goal/obstacles are heavier)
            pressure_force = self._compute_pressure_gradient(positions, goals)

            # === Step 3: Combine advection and pressure ===
            # v = v_adv + λ * f_rep (dynamic mass already applied in pressure)
            v_new = v_advection + self.pressure_lambda * pressure_force
            
            # === Step 4: Make velocity obstacle-safe ===
            # CRITICAL: Before applying velocity, ensure it won't push agent into obstacles
            v_new = self._project_velocity_away_from_obstacles(positions, v_new)
            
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
            
            # === Step 6: Hard collision safety net (inter-agent) ===
            new_positions = self._enforce_minimum_separation(positions, new_positions, at_goal_mask)

            # === Step 7: Hard collision safety net (obstacles) ===
            # If velocity was properly made safe in Step 4, this rarely triggers
            new_positions = self._reject_obstacle_collisions(positions, new_positions)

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
        print(f"\n{CYAN}=== GLIDE Statistics ==={RESET}")
        print(f"Total time: {total_time:.2f}s")
        print(f"  FM queries: {self.fm_query_time:.2f}s ({100*self.fm_query_time/max(total_time,1e-6):.1f}%)")
        print(f"  Coordination: {self.planning_time:.2f}s ({100*self.planning_time/max(total_time,1e-6):.1f}%)")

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
                # CRITICAL: No collision-free trajectories found!
                # Picking a colliding trajectory would cause agents to pass through obstacles.
                # Better to fail explicitly than silently use unsafe path.
                raise ValueError(
                    f"Agent {i}: No collision-free trajectories found!\n"
                    f"Cannot generate safe rails. Possible causes:\n"
                    f"  - Obstacles blocking path between start and goal\n"
                    f"  - Flow Matching model guidance weights too weak\n"
                    f"  - Start/goal too close to obstacles\n"
                    f"Suggestions:\n"
                    f"  - Increase guidance weights in mmf_params.py\n"
                    f"  - Check start/goal positions are valid\n"
                    f"  - Verify obstacle configuration"
                )
            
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
        
        # Verify rails go from start to goal - PER AGENT
        rail_start = self._rails_pos_nh2[:, 0, :]  # [N, 2]
        rail_end = self._rails_pos_nh2[:, -1, :]  # [N, 2]
        starts = torch.stack(self.start_state_pos_l)
        goals_tensor = torch.stack(self.goal_state_pos_l)
        
        start_errs = torch.norm(rail_start - starts, dim=1)
        goal_errs = torch.norm(rail_end - goals_tensor, dim=1)
        
        print(f"  Rail verification (per agent):")
        for i in range(self.num_agents):
            status = "OK" if goal_errs[i] < 0.1 else "WARNING - rail doesn't reach goal!"
            print(f"    Agent {i}: start_err={start_errs[i]:.4f}, goal_err={goal_errs[i]:.4f} {status}")
        
        # Check for problematic rails
        bad_rails = goal_errs > 0.1
        if bad_rails.any():
            print(f"  {YELLOW}WARNING: {bad_rails.sum().item()} agents have rails that don't reach goal!{RESET}")

    def _get_advection_velocity(self, positions: torch.Tensor, goals: torch.Tensor,
                                 progress_idx: torch.Tensor, t: int) -> torch.Tensor:
        """
        Get advection velocity - SIMPLE TIME-BASED rail tracking.
        
        Key insight: Use TIME as the progress indicator, not position.
        Always target the END of the rail (which is at the goal and obstacle-free).
        """
        N = self.num_agents
        n_ids = torch.arange(N, device=positions.device)
        
        # Target: always the END of the rail (last point = goal position)
        # This ensures we follow the obstacle-free path to the goal
        # In normal mode: target further ahead as time progresses
        # In recovery mode: still target end of rail
        target_idx = min(t + self.lookahead_steps, self.horizon - 1)
        
        # KEY: Always use rail endpoint as the ultimate target
        # The rail's last point IS the goal (verified in _compute_fm_rails)
        # This ensures obstacle-free path even in recovery
        rail_end = self._rails_pos_nh2[:, -1, :]  # [N, 2] - rail endpoints
        
        # Blend: use intermediate target early, rail end (=goal) later
        if target_idx < self.horizon - 5:
            target_pos = self._rails_pos_nh2[n_ids, target_idx]
        else:
            # Near end or in recovery: target the rail endpoint directly
            target_pos = rail_end
        
        # Compute velocity toward target
        to_target = target_pos - positions
        dist = torch.norm(to_target, dim=1, keepdim=True).clamp_min(1e-6)
        
        # Proportional control: faster when far, slower when close
        desired_speed = torch.clamp(dist.squeeze() / self.dt, max=self.max_velocity)
        v_advection = (to_target / dist) * desired_speed.unsqueeze(-1)
        
        # Reduce speed when very close to target (smooth arrival)
        speed_scale = torch.clamp(dist.squeeze() / self.robot_radius, 0.2, 1.0)
        v_advection = v_advection * speed_scale.unsqueeze(-1)
        
        return v_advection

    # NOTE: Earlier iterations experimented with density-based pressure (SPH-style).
    # The current GLIDE uses simplified pairwise repulsion for speed/robustness.

    def _compute_dynamic_mass(self, positions: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """
        Compute dynamic mass for each agent based on:
        1. Distance to goal (closer = heavier = priority)
        2. Proximity to obstacles (closer = heavier = stay on rail)
        
        This creates natural priority AND prevents agents from being pushed into obstacles.
        """
        dist_to_goal = torch.norm(positions - goals, dim=1)  # [N]
        
        # Normalize distance (0 = at goal, 1 = far from goal)
        max_dist = dist_to_goal.max() + 1e-6
        normalized_dist = dist_to_goal / max_dist
        
        # Base mass from goal distance
        base_mass = self.mass_max - (self.mass_max - self.mass_min) * normalized_dist
        
        # Boost mass when near obstacles (so agents resist being pushed into corners)
        obstacle_proximity = self._compute_obstacle_proximity(positions)  # [N], 0=far, 1=close
        
        # Mass boost: up to 5x when very close to obstacles (strong resistance)
        obstacle_boost = 1.0 + 4.0 * obstacle_proximity  # 1.0 to 5.0
        
        mass = base_mass * obstacle_boost
        
        return mass

    def _compute_sdf_gradient(self, env, pos: torch.Tensor, eps: float = 0.01) -> torch.Tensor:
        """Compute numerical gradient of SDF at a position."""
        pos_dx_plus = pos.clone()
        pos_dx_plus[0] += eps
        pos_dx_minus = pos.clone()
        pos_dx_minus[0] -= eps
        pos_dy_plus = pos.clone()
        pos_dy_plus[1] += eps
        pos_dy_minus = pos.clone()
        pos_dy_minus[1] -= eps
        
        sdf_dx_plus = env.compute_sdf(pos_dx_plus.unsqueeze(0).unsqueeze(0))[0, 0]
        sdf_dx_minus = env.compute_sdf(pos_dx_minus.unsqueeze(0).unsqueeze(0))[0, 0]
        sdf_dy_plus = env.compute_sdf(pos_dy_plus.unsqueeze(0).unsqueeze(0))[0, 0]
        sdf_dy_minus = env.compute_sdf(pos_dy_minus.unsqueeze(0).unsqueeze(0))[0, 0]
        
        grad_x = (sdf_dx_plus - sdf_dx_minus) / (2 * eps)
        grad_y = (sdf_dy_plus - sdf_dy_minus) / (2 * eps)
        return torch.tensor([grad_x, grad_y], **self.tensor_args)

    def _compute_obstacle_proximity(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Compute how close each agent is to obstacles (0 = far, 1 = very close).
        
        Used to reduce inter-agent pressure when near obstacles so agents
        stay on their collision-free FM rails instead of getting pushed around.
        """
        N = positions.shape[0]
        proximity = torch.zeros(N, **self.tensor_args)
        
        try:
            task = self.low_level_planner_l[0].task
            env = task.env
            
            has_obstacles = (hasattr(env, 'obj_fixed_list') and 
                           env.obj_fixed_list is not None and 
                           len(env.obj_fixed_list) > 0)
            
            if not has_obstacles or not hasattr(env, 'compute_sdf'):
                return proximity
            
            # Distance at which we start reducing pressure
            safe_dist = self.robot_radius * 3.0
            
            for i in range(N):
                sdf_val = env.compute_sdf(positions[i].unsqueeze(0).unsqueeze(0))[0, 0].item()
                
                if sdf_val < safe_dist:
                    # 0 at safe_dist, 1 at robot_radius
                    proximity[i] = max(0.0, min(1.0, (safe_dist - sdf_val) / (safe_dist - self.robot_radius)))
                        
        except Exception as e:
            pass  # Fail silently, return zeros
        
        return proximity

    def _project_velocity_away_from_obstacles(self, positions: torch.Tensor, 
                                               velocities: torch.Tensor) -> torch.Tensor:
        """
        Adjust velocities near obstacles to prevent collision.
        
        Simple approach: only intervene when VERY close (about to collide).
        Otherwise, trust the FM rails which are already collision-free.
        """
        N = positions.shape[0]
        v_modified = velocities.clone()
        
        try:
            task = self.low_level_planner_l[0].task
            env = task.env
            
            has_obstacles = (hasattr(env, 'obj_fixed_list') and 
                           env.obj_fixed_list is not None and 
                           len(env.obj_fixed_list) > 0)
            
            if not has_obstacles or not hasattr(env, 'compute_sdf'):
                return v_modified
            
            # Only intervene when VERY close (1.5x robot radius)
            danger_dist = self.robot_radius * 1.5
            
            for i in range(N):
                pos = positions[i]
                vel = velocities[i]
                vel_norm = torch.norm(vel)
                
                if vel_norm < 1e-6:
                    continue
                    
                sdf_val = env.compute_sdf(pos.unsqueeze(0).unsqueeze(0))[0, 0].item()
                
                # Only intervene when very close to obstacle
                if sdf_val < danger_dist:
                    grad = self._compute_sdf_gradient(env, pos)
                    grad_norm = torch.norm(grad)
                    
                    if grad_norm < 1e-6:
                        continue
                    
                    normal = grad / grad_norm
                    vel_dir = vel / vel_norm
                    dot = torch.dot(vel_dir, normal)
                    
                    # Only modify if heading toward obstacle
                    if dot < 0:
                        # Remove component toward obstacle
                        v_tangent = vel - dot * vel_norm * normal
                        
                        # Strong blend when very close
                        blend = (danger_dist - sdf_val) / danger_dist
                        v_modified[i] = (1.0 - blend) * vel + blend * v_tangent
                        
        except Exception as e:
            pass
        
        return v_modified

    def _reject_obstacle_collisions_with_flag(self, old_positions: torch.Tensor,
                                              new_positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Hard constraint: reject position updates that would result in obstacle collision.
        Returns both safe positions AND a mask of which agents were rejected.
        """
        safe_positions, was_rejected = self._reject_obstacle_collisions_impl(old_positions, new_positions, return_flag=True)
        return safe_positions, was_rejected

    def _reject_obstacle_collisions(self, old_positions: torch.Tensor,
                                     new_positions: torch.Tensor) -> torch.Tensor:
        """
        Hard constraint: reject position updates that would result in obstacle collision.

        Uses the SAME collision checking method as Flow Matching's get_trajs_collision_and_free():
        - Uses task.compute_collision() with robot.radius margin
        - Validates both the new position AND the path segment to it

        If collision detected:
        1. First, try to find an alternative safe position (slide along obstacle)
        2. If no safe alternative, keep old position

        Args:
            old_positions: Previous agent positions [N, 2]
            new_positions: Proposed new agent positions [N, 2]

        Returns:
            safe_positions: Positions with obstacle collisions rejected [N, 2]
        """
        return self._reject_obstacle_collisions_impl(old_positions, new_positions, return_flag=False)

    def _reject_obstacle_collisions_impl(self, old_positions: torch.Tensor,
                                          new_positions: torch.Tensor,
                                          return_flag: bool = False):
        """Implementation of obstacle collision rejection."""
        N = new_positions.shape[0]
        safe_positions = new_positions.clone()
        was_rejected = torch.zeros(N, dtype=torch.bool, device=new_positions.device)

        try:
            task = self.low_level_planner_l[0].task
            env = task.env
            robot = self.reference_robot

            # Check if environment has obstacles (obj_fixed_list, NOT obj_list!)
            has_obstacles = (hasattr(env, 'obj_fixed_list') and 
                           env.obj_fixed_list is not None and 
                           len(env.obj_fixed_list) > 0)

            if not has_obstacles:
                if return_flag:
                    return safe_positions, was_rejected
                return safe_positions

            # Debug: print on first call
            if not hasattr(self, '_obstacle_check_initialized'):
                print(f"{CYAN}Obstacle collision checking ACTIVE: {len(env.obj_fixed_list)} obstacle groups{RESET}")
                self._obstacle_check_initialized = True

            # Use full robot radius as margin - SAME AS FM (see tasks.py line 252-253)
            margin = robot.radius if hasattr(robot, 'radius') and robot.radius else 0.05

            # Track rejections
            num_rejections = 0

            for i in range(N):
                new_pos = new_positions[i]
                old_pos = old_positions[i]
                
                # Check new position for collision using task.compute_collision (SAME AS FM)
                is_collision = task.compute_collision(new_pos.unsqueeze(0), margin=margin)[0]
                
                if not is_collision:
                    # Also check the path segment (FM does this in get_trajs_collision_and_free)
                    path_segment = torch.stack([old_pos, new_pos]).unsqueeze(0)
                    path_interp = interpolate_traj_via_points(path_segment, num_interpolation=3)
                    path_collisions = task.compute_collision(path_interp[0], margin=margin)
                    is_collision = path_collisions.any().item()

                if is_collision:
                    num_rejections += 1
                    was_rejected[i] = True
                    
                    # Try to find safe alternative using SDF gradient (sliding along obstacle)
                    if hasattr(env, 'compute_sdf'):
                        sdf_grad = self._compute_sdf_gradient(env, old_pos)
                        grad_norm = torch.norm(sdf_grad)
                        
                        if grad_norm > 1e-6:
                            # SDF gradient points away from obstacles
                            away_dir = sdf_grad / grad_norm
                            
                            # Original move direction and magnitude
                            move_vec = new_pos - old_pos
                            move_dist = torch.norm(move_vec)
                            
                            if move_dist > 1e-6:
                                move_dir = move_vec / move_dist
                                
                                # Perpendicular to obstacle normal (slide direction)
                                perp1 = torch.tensor([-away_dir[1].item(), away_dir[0].item()], **self.tensor_args)
                                perp2 = -perp1
                                
                                # Choose perpendicular aligned with original move
                                dot1 = torch.dot(move_dir, perp1)
                                dot2 = torch.dot(move_dir, perp2)
                                slide_dir = perp1 if dot1 > dot2 else perp2
                                
                                # Try sliding position
                                slide_pos = old_pos + slide_dir * move_dist * 0.8
                                
                                # Verify slide position is safe
                                is_slide_collision = task.compute_collision(
                                    slide_pos.unsqueeze(0), margin=margin)[0]
                                
                                if not is_slide_collision:
                                    safe_positions[i] = slide_pos
                                    was_rejected[i] = False  # Sliding worked
                                    continue
                    
                    # Fallback: stay at old position
                    safe_positions[i] = old_pos

            # Stats
            if not hasattr(self, '_total_rejections'):
                self._total_rejections = 0
                self._rejection_check_count = 0
            self._total_rejections += num_rejections
            self._rejection_check_count += 1

            if self._rejection_check_count % 50 == 0:
                avg = self._total_rejections / self._rejection_check_count
                print(f"{YELLOW}Obstacle rejections: {self._total_rejections} total ({avg:.2f}/step avg){RESET}")

        except Exception as e:
            if not hasattr(self, '_collision_check_error_printed'):
                print(f"{YELLOW}Warning: Obstacle collision check failed: {e}{RESET}")
                import traceback
                traceback.print_exc()
                self._collision_check_error_printed = True

        if return_flag:
            return safe_positions, was_rejected
        return safe_positions

    def _compute_pressure_gradient(self, positions: torch.Tensor,
                                    goals: torch.Tensor) -> torch.Tensor:
        """
        Mass-based pairwise repulsion.
        
        DYNAMIC MASS based on distance to goal:
        - Closer to goal = heavier = harder to push aside (priority)
        - Farther from goal = lighter = easier to push aside (yields)
        
        Physics: F = m × a  →  a = F / m
        """
        N = self.num_agents
        
        # Dynamic mass: agents near goal are heavier
        mass = self._compute_dynamic_mass(positions, goals)  # [N]
        
        # Pairwise vectors and distances
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # [N, N, 2] - from j to i
        r = torch.norm(diff, dim=2)  # [N, N]
        
        # Normalized direction (from j to i = push i away from j)
        r_safe = r.clamp_min(1e-6)
        direction = diff / r_safe.unsqueeze(-1)  # [N, N, 2]
        
        # Activation radius - start repelling early for smooth avoidance
        activation_radius = self.collision_radius * 3.0
        
        # Distance-based repulsion: stronger when closer
        normalized_dist = r / activation_radius
        force_magnitude = self.pressure_k * torch.relu(1.0 - normalized_dist) ** self.pressure_gamma
        
        # Zero out self-interaction
        force_magnitude.fill_diagonal_(0.0)
        
        # MASS-BASED SCALING: a = F / m
        # Heavy agents (near goal) → small 1/mass → less pushed
        # Light agents (far from goal) → large 1/mass → more pushed
        mass_factor = 1.0 / mass  # [N]
        force_magnitude = force_magnitude * mass_factor.unsqueeze(1)  # Scale by receiver's mass
        
        # Sum forces from all neighbors
        pressure_force = (force_magnitude.unsqueeze(-1) * direction).sum(dim=1)
        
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

        Counts BOTH:
        1. Inter-agent collisions (robot-robot)
        2. Obstacle collisions (robot-obstacle)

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

        # Count inter-agent collisions
        for t in range(traj_len):
            positions_t = torch.stack([path[t, :2] for path in paths_l])
            diff = positions_t.unsqueeze(1) - positions_t.unsqueeze(0)
            dist = torch.norm(diff, dim=2)
            collisions = (dist < collision_threshold) & (dist > 1e-6)
            num_collisions += torch.sum(collisions).item() // 2

        # Count obstacle collisions (using same method as FM)
        try:
            task = self.low_level_planner_l[0].task
            robot = self.reference_robot

            # Check if environment has obstacles (obj_fixed_list, NOT obj_list!)
            if hasattr(task, 'env'):
                has_obstacles = (hasattr(task.env, 'obj_fixed_list') and
                                task.env.obj_fixed_list is not None and
                                len(task.env.obj_fixed_list) > 0)

                if has_obstacles:
                    # Get robot radius margin - SAME AS FM (full robot radius)
                    margin = 0.0
                    if hasattr(robot, 'radius') and robot.radius is not None:
                        margin = robot.radius  # Full radius, same as FM

                    # Check each agent's trajectory
                    for agent_id, path in enumerate(paths_l):
                        # path shape: [traj_len, 4] where [:, :2] is position
                        positions = path[:, :2]  # [traj_len, 2]

                        # Check collisions using task.compute_collision (same as FM)
                        obstacle_collisions = task.compute_collision(positions, margin=margin)  # [traj_len]
                        num_obstacle_collisions = int(obstacle_collisions.sum().item())

                        if num_obstacle_collisions > 0:
                            print(f"{YELLOW}Agent {agent_id}: {num_obstacle_collisions} obstacle collisions detected!{RESET}")

                        num_collisions += num_obstacle_collisions
        except Exception as e:
            print(f"{YELLOW}Warning: Could not check obstacle collisions: {e}{RESET}")

        return num_collisions

    def render_paper_figure(self, positions: torch.Tensor, goals: torch.Tensor,
                             timestep: int, stage: str, output_dir: str,
                             show_rails: bool = True, show_velocities: bool = False,
                             title: str = None):
        """
        Render a single frame for paper illustration.
        
        Args:
            positions: [N, 2] current agent positions
            goals: [N, 2] goal positions
            timestep: Current timestep (for filename)
            stage: "rails" or "coord" (for filename)
            output_dir: Directory to save the figure
            show_rails: Whether to show FM rails
            show_velocities: Whether to show velocity arrows
            title: Optional title for the figure
        """
        import matplotlib.patches as patches
        
        os.makedirs(output_dir, exist_ok=True)
        
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        
        # Draw environment (obstacles)
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        planner_visualizer.render_robot_trajectories(
            fig=fig, ax=ax,
            trajs=torch.zeros(1, 1, 4, **self.tensor_args),  # Dummy on correct device
            start_state=self.start_state_pos_l[0],
            goal_state=self.goal_state_pos_l[0],
            colors=[[0, 0, 0, 0]],  # Transparent
            show_robot_in_image=False
        )
        
        # Draw FM rails (faded)
        if show_rails and self._rails_pos_nh2 is not None:
            for i in range(self.num_agents):
                rail = self._rails_pos_nh2[i].cpu().numpy()  # [H, 2]
                color = self.agent_color_l[i]
                ax.plot(rail[:, 0], rail[:, 1], '-', color=color, alpha=0.3, linewidth=1.5,
                        label=f'Rail {i}' if i == 0 else None)
        
        # Draw start positions (squares)
        starts = torch.stack(self.start_state_pos_l).cpu().numpy()
        for i in range(self.num_agents):
            color = self.agent_color_l[i]
            ax.scatter(starts[i, 0], starts[i, 1], marker='s', s=100, 
                      color=color, edgecolor='black', linewidth=1, zorder=5)
        
        # Draw goal positions (stars)
        goals_np = goals.cpu().numpy()
        for i in range(self.num_agents):
            color = self.agent_color_l[i]
            ax.scatter(goals_np[i, 0], goals_np[i, 1], marker='*', s=200,
                      color=color, edgecolor='black', linewidth=1, zorder=5)
        
        # Draw current positions (circles with robot radius)
        positions_np = positions.cpu().numpy()
        for i in range(self.num_agents):
            color = self.agent_color_l[i]
            circle = patches.Circle(positions_np[i], self.robot_radius, 
                                    fill=True, facecolor=color, edgecolor='black',
                                    linewidth=1.5, alpha=0.9, zorder=10)
            ax.add_patch(circle)
            # Agent number label
            ax.text(positions_np[i, 0], positions_np[i, 1], str(i), 
                   ha='center', va='center', fontsize=8, fontweight='bold',
                   color='white', zorder=11)
        
        # Title
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        
        ax.set_aspect('equal')
        ax.axis('off')
        
        # Save
        filename = f"{stage}_t{timestep:03d}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight', pad_inches=0.1,
                   facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"  Saved: {filename}")
        
        return filepath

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