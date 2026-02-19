"""
GLIDE-MPC: True Model Predictive Control for Multi-Agent Coordination

Mathematical Formulation:
========================
At each timestep t, for agent i:
1. Construct Dynamic SDF: Ψ(t)(x) = min(ψ_static(x), ψ_dynamic(x; P_{-i}))
2. Compute Collision Cost: J_coll(τ) = Σ ReLU(d_safe - Ψ(t)(z_k))  
3. Generate trajectory with guidance: τ ← τ - η∇_τ J_coll(τ)
4. Execute ONE step: p_i^{t+1} = p_i^t + v_i* × Δt
5. Repeat with updated neighbor positions

Key Innovation: DYNAMIC MASS PRIORITIZATION
- Agents closer to goal have HIGHER mass
- Higher mass → LARGER effective obstacle radius
- Others must yield more space to high-priority agents

This creates implicit right-of-way without explicit coordination rules.

License: MIT (c) 2025, Amath SOW
"""

import os
import time
import torch
import numpy as np
from typing import List, Optional, Tuple
from pathlib import Path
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


class GLIDEMPCPlanner:
    """
    TRUE GLIDE-MPC: Single-stage continuous replanning with dynamic obstacles.
    
    Unlike two-stage GLIDE (rails + coordination), this uses:
    - Neighbors as dynamic obstacles in the SDF
    - Continuous replanning at each timestep
    - Dynamic mass determines effective obstacle radius
    - Frozen world assumption for short planning horizons
    """

    def __init__(self, low_level_planner_l: List[FlowMatchingPlanner],
                 start_state_pos_l: List[torch.Tensor], goal_state_pos_l: List[torch.Tensor],
                 start_time_l=None, reference_robot=None, reference_task=None, **kwargs):
        """Initialize GLIDE-MPC planner."""
        
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_state_pos_l)
        self.start_state_pos_l = start_state_pos_l
        self.goal_state_pos_l = goal_state_pos_l
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l

        if reference_robot is None:
            self.reference_robot = self.low_level_planner_l[0].robot
        else:
            self.reference_robot = reference_robot
        if reference_task is None:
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
        # CORE PARAMETERS
        # ============================================================
        self.robot_radius = params.robot_planar_disk_radius      # 0.05m
        self.collision_radius = self.robot_radius * 2.4          # r_c = 2.4r
        self.horizon = self.low_level_planner_l[0].n_support_points
        self.dt = self.low_level_planner_l[0].dt
        self.goal_tolerance = self.robot_radius
        
        # MPC-specific parameters
        self.mpc_horizon = kwargs.get("mpc_horizon", 16)  # Short planning horizon
        # Lazy / adaptive complexity
        self.lazy_distance_threshold = kwargs.get("lazy_distance_threshold", 3.0)
        self.lazy_replan_jitter = kwargs.get("lazy_replan_jitter", 2)  # randomize replan timing to load-balance
        
        # Use fast MPC mode if enabled (10x faster)
        use_fast_mpc_mode = getattr(params, "use_fast_mpc_mode", False)
        if use_fast_mpc_mode:
            fast_replan_interval = getattr(params, "fast_mpc_replan_interval", 2)
            fast_n_samples = getattr(params, "fast_mpc_n_samples", 64)
            fast_n_flow_steps = getattr(params, "fast_mpc_n_flow_steps", 16)
            fast_n_guide_steps = getattr(params, "fast_mpc_n_guide_steps", 4)
            self.replan_interval = kwargs.get("replan_interval", fast_replan_interval)
            # Override planner settings for speed
            for planner in self.low_level_planner_l:
                planner.n_samples = fast_n_samples
                planner.model.n_flow_steps = fast_n_flow_steps
                planner.n_guide_steps = fast_n_guide_steps
            print(f"{GREEN}FAST MPC MODE: n_samples={fast_n_samples}, "
                  f"n_flow_steps={fast_n_flow_steps}, "
                  f"n_guide_steps={fast_n_guide_steps}, "
                  f"replan_interval={self.replan_interval}{RESET}")
        else:
            self.replan_interval = kwargs.get("replan_interval", 4)  # Steps between replans
        
        # Dynamic mass for priority (mass_ratio determines priority strength)
        self.mass_ratio = float(kwargs.get("mass_ratio", 10.0))
        self.mass_min = 1.0
        self.mass_max = self.mass_min * self.mass_ratio
        
        # Effective radius scaling: R_eff = R_base × (1 + priority_scale × normalized_mass)
        # Higher mass → larger obstacle radius → others avoid more
        self.priority_radius_scale = float(kwargs.get("priority_radius_scale", 1.0))
        
        # Safety margins
        self.safety_margin = self.collision_radius  # d_safe in collision cost
        self.neighbor_buffer = self.robot_radius * 0.5  # Extra buffer ε
        
        # Max velocity
        self.max_velocity = 2.0 * 1.6 / params.trajectory_duration
        
        # Statistics
        self.fm_query_time = 0.0
        self.planning_time = 0.0
        self.num_replans = 0
        
        # Paper figure generation
        self.generate_paper_figures = kwargs.get("generate_paper_figures", False)
        self.paper_figures_dir = kwargs.get("paper_figures_dir", None)

    def plan(self, runtime_limit: float = 900, **kwargs):
        """
        TRUE GLIDE-MPC: Continuous replanning with neighbors as dynamic obstacles.
        
        Algorithm:
        1. For each agent i at each replan step:
           a. Compute dynamic mass (priority) for all agents
           b. Construct dynamic SDF: neighbors become obstacles with mass-weighted radii
           c. Run FM generation with guidance against this dynamic SDF
           d. Execute short trajectory segment
        2. Repeat until all agents reach goals
        """
        print(f"{CYAN}=== GLIDE-MPC: True Model Predictive Control ==={RESET}")
        print(f"Agents: {self.num_agents}, MPC Horizon: {self.mpc_horizon}, Replan Interval: {self.replan_interval}")
        print(f"Priority radius scale: {self.priority_radius_scale}")

        start_time = time.time()

        # Initialize state
        positions = torch.stack([s.clone() for s in self.start_state_pos_l]).to(**self.tensor_args)
        velocities = torch.zeros_like(positions)
        goals = torch.stack([g.clone() for g in self.goal_state_pos_l]).to(**self.tensor_args)
        
        # Max execution steps
        max_steps = int(self.horizon * 3.0)
        
        # Trajectory storage
        trajectories = torch.zeros((self.num_agents, max_steps, 4), **self.tensor_args)
        
        # Current planned trajectories for each agent (updated on replan)
        planned_trajs = [None] * self.num_agents
        traj_indices = torch.zeros(self.num_agents, dtype=torch.long, device=self.tensor_args["device"])
        
        print(f"{CYAN}GLIDE-MPC Execution{RESET}")
        print(f"  Max steps: {max_steps}")

        t_planning_start = time.time()
        actual_steps = 0

        # === Main MPC Loop ===
        for t in range(max_steps):
            actual_steps = t + 1
            
            # Record state
            trajectories[:, t, :2] = positions
            trajectories[:, t, 2:] = velocities
            
            # Check goal progress
            dists_to_goal = torch.norm(positions - goals, dim=1)
            at_goal_mask = dists_to_goal < self.goal_tolerance
            num_at_goal = int(at_goal_mask.sum().item())
            
            if t % 10 == 0:
                print(f"  t={t}/{max_steps}: {num_at_goal}/{self.num_agents} at goal, replans={self.num_replans}")
            
            if num_at_goal == self.num_agents:
                print(f"{GREEN}All agents reached goals at t={t}!{RESET}")
                for remaining_t in range(t + 1, max_steps):
                    trajectories[:, remaining_t, :2] = positions
                    trajectories[:, remaining_t, 2:] = velocities
                break

            # === MPC REPLAN: Periodic with jitter (load balancing) ===
            jitter = 0
            if self.lazy_replan_jitter > 0:
                jitter = torch.randint(0, self.lazy_replan_jitter + 1, (1,), device=positions.device).item()
            should_replan = ((t + jitter) % self.replan_interval == 0)
            
            if should_replan:
                # Compute dynamic mass for priority
                mass = self._compute_dynamic_mass(positions, goals)
                # Interaction mask: agents far from others skip heavy planning
                with torch.no_grad():
                    diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # [N,N,2]
                    dist = torch.norm(diff, dim=2) + torch.eye(self.num_agents, device=positions.device) * 1e6
                    min_dist, _ = dist.min(dim=1)
                    lazy_mask = min_dist > self.lazy_distance_threshold
                
                # Replan each agent (treating others as dynamic obstacles)
                for i in range(self.num_agents):
                    if at_goal_mask[i]:
                        continue  # Don't replan agents at goal
                    if lazy_mask[i]:
                        # Skip heavy planning; fall back to direct-to-goal controller
                        planned_trajs[i] = None
                        traj_indices[i] = 0
                        continue
                    
                    # Build neighbor obstacle constraints
                    neighbor_constraints = self._build_neighbor_constraints(
                        positions, goals, mass, agent_idx=i
                    )
                    
                    # Run FM with neighbor constraints
                    planned_trajs[i] = self._plan_single_agent_mpc(
                        agent_idx=i,
                        current_pos=positions[i],
                        goal_pos=goals[i],
                        neighbor_constraints=neighbor_constraints,
                        **kwargs
                    )
                    traj_indices[i] = 0
                    self.num_replans += 1

            # === Execute: Extract velocity from planned trajectory ===
            new_velocities = torch.zeros_like(velocities)
            
            for i in range(self.num_agents):
                if at_goal_mask[i]:
                    new_velocities[i] = 0.0
                    continue
                
                if planned_trajs[i] is not None:
                    traj = planned_trajs[i]
                    idx = min(traj_indices[i].item(), traj.shape[0] - 2)
                    
                    # Velocity from trajectory difference
                    v = (traj[idx + 1, :2] - traj[idx, :2]) / self.dt
                    new_velocities[i] = v
                    traj_indices[i] += 1
                else:
                    # Fallback: direct to goal
                    to_goal = goals[i] - positions[i]
                    dist = torch.norm(to_goal).clamp_min(1e-6)
                    new_velocities[i] = to_goal / dist * self.max_velocity * 0.5

            # Clamp velocities
            v_norms = torch.norm(new_velocities, dim=1, keepdim=True).clamp_min(1e-6)
            new_velocities = torch.where(
                v_norms > self.max_velocity,
                new_velocities / v_norms * self.max_velocity,
                new_velocities
            )
            
            velocities = new_velocities
            new_positions = positions + velocities * self.dt
            
            # === Hard Safety: Enforce minimum separation ===
            new_positions = self._enforce_minimum_separation(positions, new_positions, at_goal_mask, goals)
            
            # === Hard Safety: Obstacle rejection ===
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
        print(f"  FM queries: {self.fm_query_time:.2f}s")
        print(f"  Total replans: {self.num_replans}")
        print(f"  Coordination: {self.planning_time:.2f}s")

        # Check results
        num_collisions = self._count_collisions(paths_l)
        final_positions = trajectories[:, -1, :2]
        final_dists = torch.norm(final_positions - goals, dim=1)
        success_threshold = self.collision_radius
        num_at_goal_final = int((final_dists < success_threshold).sum().item())
        all_at_goal = num_at_goal_final == self.num_agents
        
        print(f"Collisions: {num_collisions}")
        print(f"Final distances: min={final_dists.min():.3f}, max={final_dists.max():.3f}")
        print(f"Agents at goal: {num_at_goal_final}/{self.num_agents}")

        if num_collisions > 0:
            status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
        elif all_at_goal:
            status = TrialSuccessStatus.SUCCESS
        else:
            status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT

        return paths_l, 0, status, num_collisions

    def _compute_dynamic_mass(self, positions: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """
        Compute dynamic mass for priority.
        Closer to goal → higher mass → larger effective obstacle radius.
        """
        dist_to_goal = torch.norm(positions - goals, dim=1)
        max_dist = dist_to_goal.max() + 1e-6
        normalized_dist = dist_to_goal / max_dist
        
        # Exponential mass: closer to goal = heavier
        k = 4.0
        exp_factor = torch.exp(-k * normalized_dist)
        mass = self.mass_min + (self.mass_max - self.mass_min) * exp_factor
        
        return mass

    def _build_neighbor_constraints(self, positions: torch.Tensor, goals: torch.Tensor,
                                     mass: torch.Tensor, agent_idx: int) -> List:
        """
        Build neighbor constraints for agent i.
        
        OPTIMIZED: Combines ALL neighbors into ONE constraint for batch processing.
        
        Each neighbor j becomes a point obstacle with effective radius:
        R_eff_j = 2R + ε + priority_scale × (mass_j / mass_max)
        
        Higher mass neighbors → larger radius → agent i avoids them more.
        """
        from mmf.common.constraints import MultiPointConstraint
        
        N = positions.shape[0]
        
        # Collect all neighbor positions and radii
        q_l = []
        t_range_l = []
        radius_l = []
        
        for j in range(N):
            if j == agent_idx:
                continue
            
            # Mass-weighted effective radius
            mass_factor = mass[j].item() / self.mass_max
            effective_radius = (2 * self.robot_radius + self.neighbor_buffer + 
                               self.priority_radius_scale * self.robot_radius * mass_factor)
            
            q_l.append(positions[j].clone())
            t_range_l.append((0, self.mpc_horizon - 1))
            radius_l.append(effective_radius)
        
        # Create SINGLE combined constraint (enables batch collision checking)
        if q_l:
            combined_constraint = MultiPointConstraint(
                q_l=q_l,
                t_range_l=t_range_l,
                radius_l=radius_l,
                is_soft=False
            )
            return [combined_constraint]  # Single constraint instead of N-1
        
        return []

    def _plan_single_agent_mpc(self, agent_idx: int, current_pos: torch.Tensor,
                                goal_pos: torch.Tensor, neighbor_constraints: List,
                                **kwargs) -> torch.Tensor:
        """
        Plan short trajectory for single agent with neighbor constraints.
        
        The FM guidance will push trajectory away from neighbor positions,
        effectively treating them as circular obstacles.
        """
        t_start = time.time()
        
        planner = self.low_level_planner_l[agent_idx]
        
        # Run FM with constraints (neighbors as obstacles)
        try:
            # Update planner hard conditions for dynamic MPC start/goal
            planner.start_state_pos = current_pos.clone()
            planner.goal_state_pos = goal_pos.clone()
            planner.hard_conds = planner.dataset.get_hard_conditions(
                torch.vstack((current_pos, goal_pos)), normalize=True
            )
            out = planner(
                current_pos,
                goal_pos,
                constraints_l=neighbor_constraints if len(neighbor_constraints) > 0 else None,
                **kwargs,
            )
            
            # Select best collision-free trajectory
            if (hasattr(out, 'trajs_final_free_idxs') and 
                out.trajs_final_free_idxs is not None and 
                len(out.trajs_final_free_idxs) > 0):
                if hasattr(out, 'idx_best_free_traj') and out.idx_best_free_traj is not None:
                    best_idx = out.trajs_final_free_idxs[out.idx_best_free_traj].item()
                else:
                    best_idx = out.trajs_final_free_idxs[0].item()
                
                traj = out.trajs_final[best_idx].squeeze(0)
            else:
                # No collision-free trajectory - use best available
                traj = out.trajs_final[0].squeeze(0)
                
        except Exception as e:
            print(f"{RED}Agent {agent_idx} planning failed: {e}{RESET}")
            raise  # Don't silently fail - FM planning should always work
        
        self.fm_query_time += time.time() - t_start
        return traj

    def _enforce_minimum_separation(self, old_positions: torch.Tensor,
                                     new_positions: torch.Tensor,
                                     at_goal_mask: torch.Tensor,
                                     goals: torch.Tensor) -> torch.Tensor:
        """Hard collision enforcement with dynamic mass priority."""
        N = self.num_agents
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
                    
                    # Mass-based distribution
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

    def _reject_obstacle_collisions(self, old_positions: torch.Tensor,
                                     new_positions: torch.Tensor) -> torch.Tensor:
        """Reject moves that collide with static obstacles."""
        N = new_positions.shape[0]
        safe_positions = new_positions.clone()
        
        try:
            task = self.low_level_planner_l[0].task
            env = task.env
            robot = self.reference_robot
            
            has_obstacles = (hasattr(env, 'obj_fixed_list') and 
                           env.obj_fixed_list is not None and 
                           len(env.obj_fixed_list) > 0)
            
            if not has_obstacles:
                return safe_positions
            
            margin = robot.radius if hasattr(robot, 'radius') else 0.05
            
            for i in range(N):
                is_collision = task.compute_collision(new_positions[i].unsqueeze(0), margin=margin)[0]
                if is_collision:
                    safe_positions[i] = old_positions[i]
                    
        except Exception:
            pass
        
        return safe_positions

    def _count_collisions(self, paths_l: List[torch.Tensor]) -> int:
        """Count inter-agent collisions."""
        num_collisions = 0
        collision_threshold = 2.0 * self.robot_radius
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
            if output_fpath[-4:] != '.png':
                output_fpath += '.png'
            print(f'Saving image to: file://{output_fpath}')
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
