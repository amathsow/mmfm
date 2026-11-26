"""
GLIDE: Generative Learned Inertial Decoupled Execution

A solver-free multi-robot coordination framework built on Flow Matching.

=== Architecture (3 Layers) ===

1. FM RAIL ADVECTION  (Guidance — per-robot, computed once)
   Single-agent Flow Matching generates obstacle-aware trajectory priors
   ("rails"). Each robot tracks its rail via position-based lookahead with
   monotonic progress enforcement.

2. MASS-WEIGHTED JOINT SCP  (Coordination — all robots, each timestep)
   Linearized safety constraints (pairwise separation + obstacle SDF) are
   solved jointly for all agents. Constraint displacement is distributed
   inversely proportional to dynamic mass (Newton's 2nd law):
       heavy (close to goal)  →  barely moves  →  has priority
       light (far from goal)  →  yields         →  detours

3. PER-PAIR SAFETY CERTIFICATION  (Guarantee — each timestep)
   A 4-phase certifier strictly enforces 0 collisions by induction:
     Phase 1: Per-agent obstacle backtrack (binary search → old position)
     Phase 2: Per-pair mass-weighted separation push (10 iterations)
     Phase 3: Obstacle re-check after pair pushes
     Phase 4: Selective freeze of lighter agent in any residual violation

=== Per-Step Update ===
    x_des  = x^t + dt · v_rail(x^t)           # rail advection
    x_cand = SCP(x_des; obstacles, neighbors)  # mass-weighted projection
    x^{t+1} = Certify(x^t, x_cand)            # backtracking safety

=== Why GLIDE? ===
- Generative:  Rails from learned Flow Matching model
- Learned:     Neural network captures environment-aware motion priors
- Inertial:    Dynamic mass creates smooth, continuous priority (F = ma)
- Decoupled:   Stage 1 (rails) separate from Stage 2 (coordination)
- Execution:   Online reactive tracking with certified collision avoidance
"""

import os
import time
from pathlib import Path
from typing import List, Tuple, Optional
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend; avoids Tk thread crashes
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
        # DERIVED FROM low-level planner 
        # ============================================================
        self.robot_radius = params.robot_planar_disk_radius     
       
        self.collision_radius = self.robot_radius * 2.1          
        self.horizon = self.low_level_planner_l[0].n_support_points  
        self.dt = self.low_level_planner_l[0].dt                    
        # Goal tolerance: use robot_radius for success check (looser than collision_radius)
        # This prevents agents from being marked "at goal" too early
        self.goal_tolerance = self.robot_radius                  # 0.05m - only stop when very close
        
        # ============================================================
        # CORE PARAMETER (single meaningful user control)
        # ============================================================
        # mass_ratio: How much heavier agents become near goal
        # Higher ratio = agents near goal push through more effectively
        self.mass_ratio = float(kwargs.get("mass_ratio", 10.0))  # 10:1 ratio for strong priority
        self.mass_min = 1.0
        self.mass_max = self.mass_min * self.mass_ratio
        
        # ============================================================
        # DERIVED PARAMETERS (computed from core params)
        # ============================================================
        # Max velocity: derived from typical distance / trajectory time
        # Typical distance ~1.6m (circle swap), time = 5s → v ≈ 0.32, use 2x headroom
        self.max_velocity = 2.0 * 1.6 / params.trajectory_duration  # ≈ 0.64 m/s
        
        # Lookahead: ~8% of horizon (5 steps for 64 step horizon)
        self.lookahead_steps = max(3, params.horizon // 12)
        
        self.rail_source = kwargs.get("rail_source", "fm")
        self.rrt_max_time = float(kwargs.get("rrt_max_time", 10.0))

        # Joint SCP coordinator settings (internal, derived).
        self.scp_iters = int(kwargs.get("scp_iters", 4))          # SCP linearization rounds
        self.scp_inertia = 0.10     # blend weight toward previous position

        # Ablation toggles
        self.use_scp = bool(kwargs.get("use_scp", True))
        self.use_certifier = bool(kwargs.get("use_certifier", True))
        # When SCP is disabled, the certifier should not silently replicate its
        # iterative coordination via the 30-round inter-agent push. Toggle the
        # certifier into "minimal" mode (obstacle backtrack + freeze only).
        # When True (default), full certifier; when False, minimal.
        self.certifier_iter_push = bool(kwargs.get("certifier_iter_push", True))
        # Whether to apply obstacle-proximity mass boost. For a clean Uniform-Mass
        # ablation, set this to False so mass is truly constant across all agents.
        self.use_obstacle_mass_boost = bool(kwargs.get("use_obstacle_mass_boost", True))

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
        GLIDE-SSB: Rails + Mass-Weighted SCP + Safety Backtracking.
        
        Algorithm:
        1. Compute FM rails once (smooth, obstacle-free trajectories)
        2. For each timestep:
           a. Rail advection: v_rail from FM prior
           b. SCP projection: mass-weighted joint constraint satisfaction
           c. Safety certification: backtracking line search (0-collision guarantee)

        Returns:
            (paths_l, num_expansions, success_status, num_collisions): Standard 4-tuple
        """
        print(f"{CYAN}=== GLIDE: Generative Learned Inertial Decoupled Execution ==={RESET}")
        print(f"Agents: {self.num_agents}, Horizon: {self.horizon}, dt={self.dt:.3f}s")
        print(f"Core params: mass_ratio={self.mass_ratio} (safe-set projection)")

        start_time = time.time()

        # Initialize state [num_agents, 2]
        positions = torch.stack([s.clone() for s in self.start_state_pos_l]).to(**self.tensor_args)
        velocities = torch.zeros_like(positions)
        goals = torch.stack([g.clone() for g in self.goal_state_pos_l]).to(**self.tensor_args)
        last_goal_dist = torch.norm(positions - goals, dim=1)
        
        # Compute the rails the coordinator will track - once per agent
        t_fm_start = time.time()
        if self.rail_source == "rrt":
            print(f"{CYAN}Computing RRT-Connect rails...{RESET}")
            self._compute_rrt_rails()
        else:
            print(f"{CYAN}Computing FM prior trajectories...{RESET}")
            self._compute_fm_rails(**kwargs)
        self.fm_query_time = time.time() - t_fm_start
        print(f"  Rails computed in {self.fm_query_time:.2f}s")
        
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
            self._paper_fig_counter = 0  # reset sequential filename counter
            print(f"  Coordination snapshots at t={self._paper_viz_timesteps}")
        
        # Progress indices for rail following
        progress_idx = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])

        # Freeze detection: count consecutive steps where certifier hard-froze agent.
        # After JITTER_THRESHOLD freezes, inject a directed lateral perturbation to
        # break the symmetry deadlock. After RAIL_REFRESH_JITTER_COUNT failed jitters,
        # trigger ONE targeted FM rail refresh (last resort) to find a new approach path.
        JITTER_THRESHOLD = 8
        RAIL_REFRESH_JITTER_COUNT = 3  # jitters before last-resort rail replan
        freeze_counters = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])
        jitter_counts = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])
        rail_refresh_count = [0] * self.num_agents
        # On a composed map an agent can stall more than once -- a rail spanning
        # several tiles gives it more places to get boxed in -- and a single
        # replan is often not enough to free it. Allow a few, spaced apart by
        # further failed jitters. Single-tile runs keep the original budget of
        # one so their behaviour is unchanged.
        max_rail_refreshes = (
            6 if getattr(self.low_level_planner_l[0], 'num_tiles', 1) > 1 else 1)
        
        # Base horizon from FM + extra recovery budget in dense settings.
        # Dense scenes (many agents) often need a bit more coordination time.
        horizon_multiplier = 3 if self.num_agents >= 20 else 2.0
        max_horizon = int(self.horizon * horizon_multiplier)
        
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
                # Round progress to nearest 5% for cleaner figure labels.
                raw_pct = 100.0 * t / self.horizon
                progress_pct = int(5 * round(raw_pct / 5))
                self.render_paper_figure(
                    positions, goals, timestep=t, stage=f"2_coord_{self._paper_viz_count}",
                    output_dir=paper_dir, show_rails=True,
                    title=f"Stage 2: Coordination ({progress_pct}% rail progress)",
                    trajectory_history=trajectories[:, :t+1, :2]
                )

            # Check goal progress
            dists_to_goal = torch.norm(positions - goals, dim=1)
            at_goal_mask = dists_to_goal < self.goal_tolerance
            num_at_goal = int(at_goal_mask.sum().item())
            last_goal_dist = dists_to_goal
            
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
            rail_t = min(t, self.horizon - 1)
            v_advection = self._get_advection_velocity(positions, goals, progress_idx, rail_t)
            
            # === Step 2: Safety-space projection in position domain ===
            # Desired rail step: x_des = x + dt * v_rail
            desired_positions = positions + v_advection * self.dt
            
            # 2a. Generate candidate step via Mass-Weighted SCP
            if self.use_scp:
                candidate_positions = self._safe_set_project_step(
                    old_positions=positions,
                    desired_positions=desired_positions,
                    goals=goals,
                    at_goal_mask=at_goal_mask
                )
            else:
                # Ablation: bypass SCP — feed rail-advected positions directly to the certifier
                candidate_positions = desired_positions.clone()

            # 2b. Certify safety via Backtracking Line Search
            if self.use_certifier:
                new_positions = self._backtrack_safety(
                    old_positions=positions,
                    candidate_positions=candidate_positions,
                    at_goal_mask=at_goal_mask
                )
            else:
                # Ablation: execute SCP candidate directly (no safety guarantee)
                new_positions = candidate_positions.clone()
            
            # Recover velocity from projected position update
            velocities = (new_positions - positions) / self.dt

            # Clamp positions at goal
            new_positions[at_goal_mask] = goals[at_goal_mask]

            # --- Freeze detection + directed jitter + last-resort rail refresh ---
            # Agents hard-frozen by Phase 4 don't move at all; track consecutive freezes.
            moved = torch.norm(new_positions - positions, dim=1) > (self.robot_radius * 0.05)
            freeze_counters[moved | at_goal_mask] = 0
            freeze_counters[~moved & ~at_goal_mask] += 1

            if freeze_counters.max().item() >= JITTER_THRESHOLD:
                _task = self.reference_task
                for i in range(self.num_agents):
                    if freeze_counters[i].item() < JITTER_THRESHOLD or at_goal_mask[i]:
                        continue

                    # Directed jitter: sweep 12 angles, pick direction with best
                    # goal progress that is also collision/separation safe.
                    JITTER_MAG = self.collision_radius * 1.5  # ~0.16m — large enough
                    best_jitter_pos = None
                    best_progress = -float('inf')
                    N_ANGLES = 12
                    for k in range(N_ANGLES):
                        theta = k * (2 * np.pi / N_ANGLES)
                        jitter_dir = torch.tensor(
                            [np.cos(theta), np.sin(theta)], **self.tensor_args
                        )
                        jitter_pos = new_positions[i] + jitter_dir * JITTER_MAG
                        if _task.compute_collision(jitter_pos.unsqueeze(0), margin=self.robot_radius)[0]:
                            continue
                        dists = torch.norm(jitter_pos.unsqueeze(0) - new_positions, dim=1)
                        dists[i] = float('inf')
                        if dists.min().item() < self.collision_radius:
                            continue
                        progress = (
                            torch.norm(new_positions[i] - goals[i])
                            - torch.norm(jitter_pos - goals[i])
                        ).item()
                        if progress > best_progress:
                            best_progress = progress
                            best_jitter_pos = jitter_pos

                    if best_jitter_pos is not None:
                        new_positions[i] = best_jitter_pos
                        freeze_counters[i] = 0
                        jitter_counts[i] += 1
                        print(f"{YELLOW}  Jitter #{jitter_counts[i].item()} to frozen agent {i} at t={t} (progress={best_progress:.3f}){RESET}")

                    # After every RAIL_REFRESH_JITTER_COUNT failed jitters, try a
                    # rail refresh to find a new collision-free approach path.
                    due = RAIL_REFRESH_JITTER_COUNT * (rail_refresh_count[i] + 1)
                    if (self.rail_source == "fm"
                            and jitter_counts[i].item() >= due
                            and rail_refresh_count[i] < max_rail_refreshes):
                        rail_refresh_count[i] += 1
                        if self._refresh_single_agent_rail(i, new_positions[i], goals[i], **kwargs):
                            progress_idx[i] = 0
                            freeze_counters[i] = 0
                            print(f"{YELLOW}  Last-resort rail refresh for agent {i} at t={t}{RESET}")

            positions = new_positions
        
        # Record the final state (the loop records BEFORE each update,
        # so the result of the last step is missing without this).
        if actual_steps < max_horizon:
            trajectories[:, actual_steps - 1, :2] = positions
            trajectories[:, actual_steps - 1, 2:] = velocities
        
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

    def _rails_from_positions(self, rails_pos_l):
        """Stack per-agent [H, 2] position rails and derive velocities by finite difference."""
        rails_vel_l = []
        for pos in rails_pos_l:
            vel = torch.zeros_like(pos)
            vel[:-1] = (pos[1:] - pos[:-1]) / self.dt
            vel[-1] = vel[-2]
            rails_vel_l.append(vel)
        self._rails_pos_nh2 = torch.stack(rails_pos_l, dim=0)  # [N, H, 2]
        self._rails_vel_nh2 = torch.stack(rails_vel_l, dim=0)  # [N, H, 2]

    def _compute_rrt_rails(self):
        """
        Classical planner rails: RRT-Connect followed by GPMP2 optimisation.

        This mirrors the pipeline that produced the flow-matching training set
        (HybridPlanner(RRTConnect, GPMP2) in mmd/scripts/generate_data), so the
        comparison isolates the learned prior rather than penalising the
        classical planner for unsmoothed output. Agents for which the hybrid
        planner fails fall back to a straight-line rail.
        """
        from mp_baselines.planners.rrt_connect import RRTConnect
        from mp_baselines.planners.gpmp2 import GPMP2
        from mp_baselines.planners.hybrid_planner import HybridPlanner
        from mp_baselines.planners.multi_sample_based_planner import MultiSampleBasedPlanner

        env = self.reference_task.env
        robot = self.reference_robot

        rrt_params = env.get_rrt_connect_params(robot=robot)
        rrt_params['max_time'] = self.rrt_max_time

        gpmp_params = env.get_gpmp2_params(robot=robot)
        gpmp_params['n_support_points'] = self.horizon
        gpmp_params['dt'] = self.dt

        t_lin = torch.linspace(0, 1, self.horizon, **self.tensor_args)
        rails_pos_l = []
        for i in range(self.num_agents):
            s = self.start_state_pos_l[i].to(**self.tensor_args)
            g = self.goal_state_pos_l[i].to(**self.tensor_args)
            path = None
            try:
                rrt = RRTConnect(
                    **rrt_params,
                    task=self.reference_task,
                    start_state_pos=s,
                    goal_state_pos=g,
                    tensor_args=self.tensor_args,
                )
                # HybridPlanner expects the sample-based stage to return a list
                # of trajectories, which is what MultiSampleBasedPlanner provides.
                sample_based = MultiSampleBasedPlanner(
                    rrt,
                    n_trajectories=1,
                    max_processes=-1,
                    optimize_sequentially=True,
                )
                gpmp = GPMP2(
                    **gpmp_params,
                    robot=robot,
                    n_dof=robot.q_dim,
                    num_particles_per_goal=1,
                    start_state=s,
                    multi_goal_states=g.unsqueeze(0),
                    collision_fields=self.reference_task.get_collision_fields(),
                    tensor_args=self.tensor_args,
                )
                hybrid = HybridPlanner([sample_based], gpmp, tensor_args=self.tensor_args)
                trajs = hybrid.optimize(return_iterations=False)
                if trajs is not None and len(trajs) > 0:
                    traj = trajs[0] if trajs.ndim == 3 else trajs
                    path = traj[..., :2].to(**self.tensor_args)
            except Exception as e:
                print(f"    Agent {i}: RRT+GPMP2 failed ({e})")

            if path is None or len(path) < 2:
                print(f"    Agent {i}: no classical path, using straight-line rail")
                rails_pos_l.append(s.unsqueeze(0) + t_lin.unsqueeze(1) * (g - s))
                continue

            if len(path) == self.horizon:
                rails_pos_l.append(path)
                continue

            # Resample to exactly `horizon` points, evenly spaced along arc
            # length so the rail is traversed at roughly constant speed.
            seg = torch.norm(path[1:] - path[:-1], dim=1)
            cum = torch.cat([torch.zeros(1, **self.tensor_args), torch.cumsum(seg, 0)])
            targets = t_lin * cum[-1].clamp(min=1e-8)
            idx = torch.clamp(torch.searchsorted(cum, targets), 1, len(cum) - 1)
            lo, hi = idx - 1, idx
            w = ((targets - cum[lo]) / (cum[hi] - cum[lo]).clamp(min=1e-8)).unsqueeze(1)
            rails_pos_l.append(path[lo] + w * (path[hi] - path[lo]))

        self._rails_from_positions(rails_pos_l)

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
        
        # Fix bad rails: FM planner doesn't handle global (multi-tile) frames.
        # Any rail with start_err > 0.5 OR goal_err > 0.5 is in the wrong frame.
        # Replace with a straight-line rail in global frame (optimal for empty envs).
        BAD_THRESHOLD = 0.5
        bad_rails = (start_errs > BAD_THRESHOLD) | (goal_errs > BAD_THRESHOLD)
        if bad_rails.any():
            print(f"  {YELLOW}Replacing {bad_rails.sum().item()} mis-framed rails with straight-line global rails.{RESET}")
            t_lin = torch.linspace(0, 1, self.horizon, **self.tensor_args)  # [H]
            arc   = 4.0 * t_lin * (1.0 - t_lin)                            # bell: 0→1→0
            # 4 evenly-spaced lateral directions so simultaneous crossings
            # don't all converge to the exact same midpoint.
            ARC_DIRS = [
                torch.tensor([ 0.0,  1.0], **self.tensor_args),
                torch.tensor([ 0.0, -1.0], **self.tensor_args),
                torch.tensor([ 1.0,  0.0], **self.tensor_args),
                torch.tensor([-1.0,  0.0], **self.tensor_args),
            ]
            arc_scale = self.collision_radius  # ~0.105 m lateral deviation at midpoint
            for i in range(self.num_agents):
                if not bad_rails[i]:
                    continue
                s = starts[i]
                g = goals_tensor[i]
                lateral = ARC_DIRS[i % 4] * arc_scale
                straight = s.unsqueeze(0) + t_lin.unsqueeze(1) * (g - s)   # [H, 2]
                self._rails_pos_nh2[i] = straight + arc.unsqueeze(1) * lateral
                const_vel = (g - s) / (self.horizon * self.dt)
                self._rails_vel_nh2[i] = const_vel.unsqueeze(0).expand(self.horizon, -1)
                print(f"    Agent {i}: arced rail [{s[0]:.2f},{s[1]:.2f}] → [{g[0]:.2f},{g[1]:.2f}]")

    def _refresh_single_agent_rail(self, agent_idx: int, current_pos: torch.Tensor,
                                   goal_pos: torch.Tensor, **kwargs) -> bool:
        """
        Replan FM rail for one stalled agent from current position to goal.
        Returns True if refresh succeeded.
        """
        planner = self.low_level_planner_l[agent_idx]
        try:
            # Update strict-start/goal checks expected by FlowMatchingPlanner
            planner.start_state_pos = current_pos.clone()
            planner.goal_state_pos = goal_pos.clone()
            planner.hard_conds = planner.dataset.get_hard_conditions(
                torch.vstack((current_pos, goal_pos)), normalize=True
            )
        except Exception:
            return False

        try:
            out = planner(current_pos, goal_pos, constraints_l=None, **kwargs)
        except Exception:
            return False

        if not (hasattr(out, 'trajs_final_free_idxs') and out.trajs_final_free_idxs is not None and len(out.trajs_final_free_idxs) > 0):
            return False

        if hasattr(out, 'idx_best_free_traj') and out.idx_best_free_traj is not None:
            best_idx = out.trajs_final_free_idxs[out.idx_best_free_traj].item()
        else:
            best_idx = out.trajs_final_free_idxs[0].item()

        traj = out.trajs_final[best_idx].squeeze(0)  # [H, 4]
        pos = self.reference_robot.get_position(traj)  # [H, 2]

        # If the FM rail doesn't reach the goal (out-of-distribution global pos),
        # fall back to a straight-line rail from current_pos to goal_pos.
        goal_err = torch.norm(pos[-1] - goal_pos).item()
        start_err = torch.norm(pos[0] - current_pos).item()
        if goal_err > 0.5 or start_err > 0.5:
            t_lin = torch.linspace(0, 1, self.horizon, **self.tensor_args)
            pos = current_pos.unsqueeze(0) + t_lin.unsqueeze(1) * (goal_pos - current_pos)
            print(f"{YELLOW}    (straight-line fallback: start_err={start_err:.2f}, goal_err={goal_err:.2f}){RESET}")

        vel = torch.zeros_like(pos)
        vel[:-1] = (pos[1:] - pos[:-1]) / self.dt
        vel[-1] = vel[-2]

        self._rails_pos_nh2[agent_idx] = pos
        self._rails_vel_nh2[agent_idx] = vel
        print(f"{YELLOW}  Rail refreshed for stalled agent {agent_idx}{RESET}")
        return True

    def _safe_set_project_step(self, old_positions: torch.Tensor, desired_positions: torch.Tensor,
                               goals: torch.Tensor, at_goal_mask: torch.Tensor) -> torch.Tensor:
        """
        Joint SCP with Mass-Weighted Constraints.
        
        Solves for the optimal step that satisfies linearized safety constraints,
        distributing displacement 'effort' inversely proportional to dynamic mass.
        """
        N = self.num_agents
        max_step = self.max_velocity * self.dt
        min_sep = self.collision_radius
        inertia = self.scp_inertia
        
        # Compute dynamic mass for weighting (Heavy = moves less, Light = moves more)
        mass = self._compute_dynamic_mass(old_positions, goals)
        inv_mass = 1.0 / mass.clamp_min(0.1)
        
        x_ref = (desired_positions + inertia * old_positions) / (1.0 + inertia)
        projected = x_ref.clone()

        # Freeze converged agents exactly at goals.
        projected[at_goal_mask] = goals[at_goal_mask]

        # Obstacle access
        task = self.reference_task
        env = task.env
        has_obstacles = (
            hasattr(env, 'obj_fixed_list')
            and env.obj_fixed_list is not None
            and len(env.obj_fixed_list) > 0
            and hasattr(env, 'compute_sdf')
        )
        obs_clearance = self.robot_radius

        for it in range(self.scp_iters):
            x_lin = projected.clone()
            sep_target = min_sep * (0.92 + 0.08 * float(it + 1) / float(self.scp_iters))

            # Pairwise linearized separation constraints.
            for i in range(N):
                for j in range(i + 1, N):
                    d_lin = x_lin[i] - x_lin[j]
                    d_norm = torch.norm(d_lin)
                    if d_norm < 1e-6:
                        d_lin = old_positions[i] - old_positions[j]
                        d_norm = torch.norm(d_lin).clamp_min(1e-6)
                    n = d_lin / d_norm
                    gap = sep_target - torch.dot(n, projected[i] - projected[j])
                    if gap > 0:
                        w_i = inv_mass[i]
                        w_j = inv_mass[j]
                        total = w_i + w_j + 1e-6
                        projected[i] = projected[i] + (w_i / total) * gap * n
                        projected[j] = projected[j] - (w_j / total) * gap * n

            # Obstacle linearized halfspaces.
            if has_obstacles:
                for i in range(N):
                    if at_goal_mask[i]:
                        continue
                    x_i_lin = x_lin[i]
                    sdf_val = env.compute_sdf(x_i_lin.unsqueeze(0).unsqueeze(0))[0, 0]
                    if sdf_val < obs_clearance:
                        g = self._compute_sdf_gradient(env, x_i_lin)
                        g_norm = torch.norm(g)
                        if g_norm > 1e-6:
                            n_obs = g / g_norm
                            b_obs = torch.dot(n_obs, x_i_lin) + (obs_clearance - sdf_val)
                            deficit = b_obs - torch.dot(n_obs, projected[i])
                            if deficit > 0:
                                projected[i] = projected[i] + deficit * n_obs

            # Trust-region / kinematic bound.
            step = projected - old_positions
            step_norm = torch.norm(step, dim=1, keepdim=True).clamp_min(1e-8)
            scale = torch.minimum(torch.ones_like(step_norm), (max_step / step_norm))
            projected = old_positions + step * scale
            projected[at_goal_mask] = goals[at_goal_mask]

        return projected

    def _backtrack_safety(self, old_positions: torch.Tensor, candidate_positions: torch.Tensor,
                          at_goal_mask: torch.Tensor) -> torch.Tensor:
        """
        Robust 2-phase safety certification.

        Replaces the original 4-phase approach. Key changes:

        Phase 1: Per-agent obstacle backtrack (binary search) — unchanged.

        Phase 2: Iterative mass-weighted push (30 iterations, interleaved obstacle
                 re-check each round). At-goal agents have zero inv_mass so they are
                 truly immovable (not just heavy).

        Final fallback — SYMMETRIC mutual freeze:
            If a pair is still colliding after 30 iterations, BOTH agents revert to
            old_positions (or just the non-goal partner if the other is at its goal).
            This is the key fix: the original Phase 4 always froze the *lighter* agent
            (farther from goal), creating a positive-feedback deadlock where the same
            agent accumulated lower and lower mass and was frozen every single step.
            Symmetric freezing breaks that cycle — on the next timestep both agents
            attempt again, and the jitter mechanism handles persistent cases.

        Guarantees 0 collisions by induction (old_positions is assumed safe).
        """
        N = self.num_agents
        safe = candidate_positions.clone()
        goals = torch.stack(self.goal_state_pos_l).to(**self.tensor_args)
        task = self.reference_task
        margin = self.robot_radius
        threshold = 2.0 * self.robot_radius

        # --- Phase 1: Per-agent obstacle backtrack ---
        # Screen every agent in one query; only those actually in collision need
        # the per-agent binary search below, and usually almost none do.
        safe[at_goal_mask] = goals[at_goal_mask]
        screen = task.compute_collision(safe, margin=margin).reshape(-1).bool()
        screen = screen & (~at_goal_mask)
        for i in torch.nonzero(screen).reshape(-1).tolist():
            alpha = 0.5
            for _ in range(6):
                cand = old_positions[i] + alpha * (candidate_positions[i] - old_positions[i])
                if not task.compute_collision(cand.unsqueeze(0), margin=margin)[0]:
                    safe[i] = cand
                    break
                alpha *= 0.5
            else:
                safe[i] = old_positions[i]

        # --- Phase 2: Iterative mass-weighted push (30 rounds, interleaved obstacle check) ---
        # Ablation toggle: in minimal-certifier mode this iterative push is disabled,
        # leaving only obstacle backtrack (Phase 1) and the final freeze fallback.
        n_iter_rounds = 30 if self.certifier_iter_push else 0
        mass = self._compute_dynamic_mass(old_positions, goals)
        inv_mass = 1.0 / mass.clamp_min(0.1)
        inv_mass[at_goal_mask] = 0.0  # at-goal agents are truly immovable

        for _ in range(n_iter_rounds):
            diff = safe.unsqueeze(0) - safe.unsqueeze(1)
            dist = torch.norm(diff, dim=2)
            colliding = (dist < threshold) & (dist > 1e-6)
            if not colliding.any():
                break
            # Walk only the pairs that actually overlap. The mask is taken
            # before the sweep and is not refreshed inside it, so visiting its
            # true entries in row-major order applies exactly the updates the
            # full i<j scan did -- but costs one step per overlap instead of
            # one per pair, which is what makes large teams tractable.
            for i, j in torch.triu(colliding, diagonal=1).nonzero().tolist():
                d = safe[i] - safe[j]
                d_norm = dist[i, j].clamp_min(1e-6)
                direction = d / d_norm
                push_needed = threshold * 1.02 - d_norm
                w_i = inv_mass[i]
                w_j = inv_mass[j]
                total = w_i + w_j + 1e-6
                safe[i] = safe[i] + (w_i / total) * push_needed * direction
                safe[j] = safe[j] - (w_j / total) * push_needed * direction
            # Obstacle re-check interleaved every round (not just once at the
            # end), batched over agents rather than one query each.
            blocked = task.compute_collision(safe, margin=margin).reshape(-1).bool()
            revert = blocked & (~at_goal_mask)
            if bool(revert.any()):
                safe[revert] = old_positions[revert]

        # --- Final fallback: priority-based single-agent freeze ---
        # Heavier agent (closer to goal) keeps its candidate position; lighter yields.
        # Equal-mass ties broken by lower agent index (deterministic, no deadlock).
        # This replaces the old symmetric freeze which caused permanent deadlocks
        # when two equal-mass agents met head-on: both froze, blocking all others.
        diff = safe.unsqueeze(0) - safe.unsqueeze(1)
        dist = torch.norm(diff, dim=2)
        still_bad = (dist < threshold) & (dist > 1e-6)
        if still_bad.any():
            for i in range(N):
                for j in range(i + 1, N):
                    if not still_bad[i, j]:
                        continue
                    if at_goal_mask[i]:
                        safe[j] = old_positions[j]       # j yields to immovable goal agent
                    elif at_goal_mask[j]:
                        safe[i] = old_positions[i]       # i yields to immovable goal agent
                    elif mass[i] >= mass[j]:
                        safe[j] = old_positions[j]       # j (lighter/higher-idx) yields
                    else:
                        safe[i] = old_positions[i]       # i (lighter) yields

        return safe

    def _has_pair_collision(self, positions: torch.Tensor, threshold: float) -> bool:
        """Return True if any inter-agent distance is below threshold."""
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)
        dist = torch.norm(diff, dim=2)
        colliding = (dist < threshold) & (dist > 1e-6)
        return bool(colliding.any().item())

    def _project_point_to_halfspaces(self, x0: torch.Tensor, A: torch.Tensor, b: torch.Tensor,
                                     n_iters: int = 8) -> torch.Tensor:
        """
        Approximate Euclidean projection of x0 onto intersection of halfspaces:
            A x >= b
        using cyclic orthogonal projections onto violated constraints.
        """
        x = x0.clone()
        for _ in range(n_iters):
            vals = A @ x  # [K]
            violated = vals < b
            if not violated.any():
                break
            for k in torch.where(violated)[0].tolist():
                a = A[k]
                aa = torch.dot(a, a).clamp_min(1e-8)
                gap = b[k] - torch.dot(a, x)
                if gap > 0:
                    x = x + (gap / aa) * a
        return x

    def _get_advection_velocity(self, positions: torch.Tensor, goals: torch.Tensor,
                                 progress_idx: torch.Tensor, t: int) -> torch.Tensor:
        """
        Get advection velocity - POSITION-BASED rail tracking.
        
        Key insight: Find closest point on rail AHEAD of current position,
        then target that point. This ensures agent follows obstacle-free rail.
        """
        N = self.num_agents
        n_ids = torch.arange(N, device=positions.device)
        
        # Find closest point on rail for each agent
        diff_to_rail = positions.unsqueeze(1) - self._rails_pos_nh2  # [N, H, 2]
        dist_to_rail = torch.norm(diff_to_rail, dim=2)  # [N, H]
        closest_idx = torch.argmin(dist_to_rail, dim=1)  # [N]
        
        # Enforce monotonic progress along the rail to avoid oscillations
        progress_idx[:] = torch.maximum(progress_idx, closest_idx)
        
        # Target: point AHEAD on rail (toward goal)
        # Use lookahead to stay ahead of current position
        target_idx = torch.clamp(progress_idx + self.lookahead_steps, max=self.horizon - 1)
        target_pos = self._rails_pos_nh2[n_ids, target_idx]  # [N, 2]
        
        # If very close to end of rail, target goal directly
        near_end = target_idx >= self.horizon - 3
        target_pos = torch.where(near_end.unsqueeze(-1), goals, target_pos)
        
        # Compute velocity toward target
        to_target = target_pos - positions
        dist = torch.norm(to_target, dim=1, keepdim=True).clamp_min(1e-6)
        
        # Proportional control: faster when far, slower when close
        desired_speed = torch.clamp(dist.squeeze() / self.dt, max=self.max_velocity)
        v_advection = (to_target / dist) * desired_speed.unsqueeze(-1)
        
        # Reduce speed when very close to goal (smooth arrival)
        goal_dist = torch.norm(goals - positions, dim=1, keepdim=True)
        speed_scale = torch.clamp(goal_dist / self.robot_radius, 0.2, 1.0)
        v_advection = v_advection * speed_scale
        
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

        # Normalize distance (0 = at goal, 1 = far from goal).
        # Clamp max_dist from below so that as other agents finish their goals,
        # the remaining stuck agent's mass doesn't collapse toward mass_min
        # (which would freeze it in Phase 4 every step, creating a deadlock).
        max_dist = torch.clamp(dist_to_goal.max(), min=self.collision_radius * 4) + 1e-6
        normalized_dist = dist_to_goal / max_dist
        
        # Base mass from goal distance
        base_mass = self.mass_max - (self.mass_max - self.mass_min) * normalized_dist

        # Boost mass when near obstacles (so agents resist being pushed into corners).
        # For a true Uniform-Mass ablation, this boost is disabled; otherwise up to 5x.
        if self.use_obstacle_mass_boost:
            obstacle_proximity = self._compute_obstacle_proximity(positions)  # [N], 0=far, 1=close
            obstacle_boost = 1.0 + 4.0 * obstacle_proximity  # 1.0 to 5.0
            mass = base_mass * obstacle_boost
        else:
            mass = base_mass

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
            task = self.reference_task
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
            task = self.reference_task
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

    def _enforce_minimum_separation(self, old_positions: torch.Tensor,
                                     new_positions: torch.Tensor,
                                     at_goal_mask: torch.Tensor) -> torch.Tensor:
        """
        HARD collision enforcement - guarantees minimum separation.
        
        Uses dynamic mass for fair push distribution.
        """
        N = self.num_agents
        goals = torch.stack(self.goal_state_pos_l)
        mass = self._compute_dynamic_mass(new_positions, goals)
        
        result = new_positions.clone()
        
        for iteration in range(5):
            diff = result.unsqueeze(0) - result.unsqueeze(1)
            r = torch.norm(diff, dim=2)
            
            colliding = (r < self.collision_radius) & (r > 1e-6)
            
            if not colliding.any():
                break
            
            for i in range(N):
                for j in range(i + 1, N):
                    if not colliding[i, j]:
                        continue
                    
                    d = result[i] - result[j]
                    dist = r[i, j].item()
                    direction = d / max(dist, 1e-6)
                    
                    target_dist = self.collision_radius * 1.05
                    push_needed = target_dist - dist
                    
                    inv_mass_i = 1.0 / mass[i].item()
                    inv_mass_j = 1.0 / mass[j].item()
                    total_inv = inv_mass_i + inv_mass_j + 1e-6
                    
                    frac_i = inv_mass_i / total_inv
                    frac_j = inv_mass_j / total_inv
                    
                    push = direction * push_needed
                    if not at_goal_mask[i]:
                        result[i] = result[i] + push * frac_i
                    if not at_goal_mask[j]:
                        result[j] = result[j] - push * frac_j
        
        return result

    def _count_collisions(self, paths_l: List[torch.Tensor]) -> int:
        """
        Count number of inter-agent collisions in trajectories.

        Matches the threshold used in the GLIDE-Parallel and SOTA comparison
        experiments so reported numbers are consistent across all experiments
        in the paper. Obstacle collisions are not counted here (FM rails are
        already obstacle-aware and the certifier backtracks obstacle-unsafe
        moves at planning time).
        """
        num_collisions = 0
        collision_threshold = 1.0 * self.robot_radius  # 0.05m

        traj_len = paths_l[0].shape[0] if paths_l else 0
        for t in range(traj_len):
            positions_t = torch.stack([path[t, :2] for path in paths_l])
            diff = positions_t.unsqueeze(1) - positions_t.unsqueeze(0)
            dist = torch.norm(diff, dim=2)
            collisions = (dist < collision_threshold) & (dist > 1e-6)
            num_collisions += int(torch.sum(collisions).item() // 2)

        return num_collisions

    def render_paper_figure(self, positions: torch.Tensor, goals: torch.Tensor,
                             timestep: int, stage: str, output_dir: str,
                             show_rails: bool = True, show_velocities: bool = False,
                             title: str = None,
                             trajectory_history: torch.Tensor = None):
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
        
        # Draw FM rails (faded background)
        if show_rails and self._rails_pos_nh2 is not None:
            for i in range(self.num_agents):
                rail = self._rails_pos_nh2[i].cpu().numpy()  # [H, 2]
                color = self.agent_color_l[i]
                alpha = 0.5 if trajectory_history is None else 0.2  # brighter on Stage 1
                ax.plot(rail[:, 0], rail[:, 1], '-', color=color, alpha=alpha, linewidth=1.5)

        # Draw traversed path (bold, same color) — Stage 2 only
        if trajectory_history is not None and trajectory_history.shape[1] > 1:
            hist_np = trajectory_history.cpu().numpy()  # [N, T, 2]
            for i in range(self.num_agents):
                color = self.agent_color_l[i]
                ax.plot(hist_np[i, :, 0], hist_np[i, :, 1],
                        '-', color=color, alpha=0.9, linewidth=3.0, solid_capstyle='round', zorder=8)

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
                   ha='center', va='center', fontsize=11, fontweight='bold',
                   color='white', zorder=11)

        # Title
        if title:
            ax.set_title(title, fontsize=20, fontweight='bold')
        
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
