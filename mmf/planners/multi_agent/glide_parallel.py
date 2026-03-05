"""
GLIDE-Parallel: Vectorized coordination for large N.

Extends GLIDEPlanner with PyTorch-vectorized pairwise operations that replace
O(N²) Python loops with O(1) tensor ops (triu_indices + scatter_add).

=== What changes vs GLIDEPlanner ===

1. _safe_set_project_step  — SCP pairwise loop → vectorized (Jacobi-style)
   Old: for i in range(N): for j in range(i+1, N): ...  [O(N²) Python iters]
   New: triu_indices + scatter_add                       [1 PyTorch call]
   Trade-off: Jacobi (parallel update) vs Gauss-Seidel (sequential) → compensated
   by doubling scp_iters (8 instead of 4).

2. _backtrack_safety Phase 2  — push loop → vectorized
   Old: for i,j in colliding pairs: ...                 [O(N²) Python iters/round]
   New: triu_indices on colliding mask + scatter_add     [1 PyTorch call/round]

3. _compute_obstacle_proximity  — N individual SDF calls → 1 batched call
   Old: for i in range(N): env.compute_sdf(pos[i])
   New: env.compute_sdf(positions.unsqueeze(1))[:, 0]

4. _backtrack_safety Phase 1  — N individual collision checks → 1 batched check

FM rail computation remains sequential: single-GPU batching the ODE integration
across agents requires refactoring FlowMatchingPlanner (future work).

=== Scaling estimate ===

N=25:  Coordination ~57s → ~15-20s expected (Jacobi SCP + vectorized backtrack)
N=50:  Coordination ~228s → ~30-40s expected (near-linear in N vs quadratic)
"""

import torch
from typing import List
from .glide import GLIDEPlanner, CYAN, YELLOW, RESET


class GLIDEParallelPlanner(GLIDEPlanner):
    """
    GLIDE with vectorized (Jacobi-style) coordination loops.
    Drop-in replacement for GLIDEPlanner; faster for N >= 15.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # More SCP iterations to compensate for Jacobi vs Gauss-Seidel convergence
        self.scp_iters = int(kwargs.get('scp_iters_parallel', 8))
        print(f"{CYAN}[GLIDE-Parallel] scp_iters={self.scp_iters} (vectorized Jacobi){RESET}")

    # ------------------------------------------------------------------
    # 1. Vectorized SCP projection
    # ------------------------------------------------------------------
    def _safe_set_project_step(self, old_positions: torch.Tensor,
                               desired_positions: torch.Tensor,
                               goals: torch.Tensor,
                               at_goal_mask: torch.Tensor) -> torch.Tensor:
        """
        Vectorized Joint SCP with Mass-Weighted Constraints.

        Replaces O(N²) Python pairwise loop with triu_indices + scatter_add.
        Update style: Jacobi (all corrections computed from same snapshot x_lin),
        compensated by using scp_iters=8 instead of 4.
        """
        N = self.num_agents
        dev = old_positions.device
        max_step = self.max_velocity * self.dt
        min_sep = self.collision_radius
        inertia = self.scp_inertia

        mass = self._compute_dynamic_mass(old_positions, goals)
        inv_mass = 1.0 / mass.clamp_min(0.1)

        x_ref = (desired_positions + inertia * old_positions) / (1.0 + inertia)
        projected = x_ref.clone()
        projected[at_goal_mask] = goals[at_goal_mask]

        # Precompute pair indices once (upper triangle, N*(N-1)/2 pairs)
        i_idx, j_idx = torch.triu_indices(N, N, offset=1, device=dev)  # [M]
        w_i = inv_mass[i_idx]   # [M]
        w_j = inv_mass[j_idx]   # [M]

        # Obstacle access
        task = self.low_level_planner_l[0].task
        env = task.env
        has_obstacles = (
            hasattr(env, 'obj_fixed_list') and env.obj_fixed_list is not None
            and len(env.obj_fixed_list) > 0 and hasattr(env, 'compute_sdf')
        )
        obs_clearance = self.robot_radius

        for it in range(self.scp_iters):
            x_lin = projected.clone()  # linearization snapshot
            sep_target = min_sep * (0.92 + 0.08 * float(it + 1) / float(self.scp_iters))

            # --- Vectorized pairwise separation constraints ---
            diff_lin = x_lin[i_idx] - x_lin[j_idx]           # [M, 2]
            norms = diff_lin.norm(dim=1, keepdim=True).clamp_min(1e-6)
            n_hat = diff_lin / norms                           # [M, 2] unit separation

            # Gap using current projected positions (Jacobi: same snapshot for all pairs)
            proj_diff = projected[i_idx] - projected[j_idx]   # [M, 2]
            gaps = (sep_target - (n_hat * proj_diff).sum(dim=1)).clamp_min(0)  # [M]

            total = w_i + w_j + 1e-6
            corr_i =  (w_i / total * gaps).unsqueeze(1) * n_hat   # [M, 2]
            corr_j = -(w_j / total * gaps).unsqueeze(1) * n_hat   # [M, 2]

            i_exp = i_idx.unsqueeze(1).expand(-1, 2)
            j_exp = j_idx.unsqueeze(1).expand(-1, 2)
            projected.scatter_add_(0, i_exp, corr_i)
            projected.scatter_add_(0, j_exp, corr_j)

            # --- Obstacle halfspaces (batched SDF query) ---
            if has_obstacles:
                active_mask = ~at_goal_mask  # [N]
                if active_mask.any():
                    # Batch SDF: [N, 1, 2] → [N, 1] → [N]
                    sdf_vals = env.compute_sdf(x_lin.unsqueeze(1))[:, 0]  # [N]
                    needs_push = active_mask & (sdf_vals < obs_clearance)  # [N]
                    for idx in torch.where(needs_push)[0].tolist():
                        g = self._compute_sdf_gradient(env, x_lin[idx])
                        g_norm = g.norm()
                        if g_norm > 1e-6:
                            n_obs = g / g_norm
                            b_obs = (n_obs * x_lin[idx]).sum() + (obs_clearance - sdf_vals[idx])
                            deficit = b_obs - (n_obs * projected[idx]).sum()
                            if deficit > 0:
                                projected[idx] = projected[idx] + deficit * n_obs

            # Trust-region / kinematic bound
            step = projected - old_positions
            step_norm = step.norm(dim=1, keepdim=True).clamp_min(1e-8)
            scale = (max_step / step_norm).clamp_max(1.0)
            projected = old_positions + step * scale
            projected[at_goal_mask] = goals[at_goal_mask]

        return projected

    # ------------------------------------------------------------------
    # 2. Vectorized backtracking safety
    # ------------------------------------------------------------------
    def _backtrack_safety(self, old_positions: torch.Tensor,
                          candidate_positions: torch.Tensor,
                          at_goal_mask: torch.Tensor) -> torch.Tensor:
        """
        Vectorized 2-phase safety certification.

        Phase 1: batched obstacle collision check + binary search (same logic as parent,
                 but collision check is batched before the loop).
        Phase 2: pairwise push loop vectorized with triu_indices + scatter_add.
        Final fallback: sequential (same as parent — handles rare residual violations).
        """
        N = self.num_agents
        dev = old_positions.device
        safe = candidate_positions.clone()
        goals = torch.stack(self.goal_state_pos_l).to(**self.tensor_args)
        task = self.low_level_planner_l[0].task
        margin = self.robot_radius
        threshold = 2.0 * self.robot_radius

        # --- Phase 1: Per-agent obstacle backtrack (vectorized detection) ---
        # Batch collision check first, then only binary-search the violating agents
        collides = task.compute_collision(safe, margin=margin)  # [N]
        for i in torch.where(collides)[0].tolist():
            if at_goal_mask[i]:
                safe[i] = goals[i]
                continue
            alpha = 0.5
            for _ in range(6):
                cand = old_positions[i] + alpha * (candidate_positions[i] - old_positions[i])
                if not task.compute_collision(cand.unsqueeze(0), margin=margin)[0]:
                    safe[i] = cand
                    break
                alpha *= 0.5
            else:
                safe[i] = old_positions[i]
        # Clamp at-goal agents
        safe[at_goal_mask] = goals[at_goal_mask]

        # --- Phase 2: Vectorized iterative mass-weighted push ---
        mass = self._compute_dynamic_mass(old_positions, goals)
        inv_mass = 1.0 / mass.clamp_min(0.1)
        inv_mass[at_goal_mask] = 0.0   # truly immovable at-goal agents

        for _ in range(30):
            diff = safe.unsqueeze(0) - safe.unsqueeze(1)   # [N, N, 2]
            dist_mat = diff.norm(dim=2)                     # [N, N]
            colliding_mat = (dist_mat < threshold) & (dist_mat > 1e-6)

            if not colliding_mat.any():
                break

            # Only upper-triangle pairs to avoid double-counting
            ci, cj = torch.where(torch.triu(colliding_mat, diagonal=1))  # each [P]
            if len(ci) == 0:
                break

            d = safe[ci] - safe[cj]                        # [P, 2]
            d_norms = dist_mat[ci, cj].clamp_min(1e-6)     # [P]
            directions = d / d_norms.unsqueeze(1)           # [P, 2]
            push_needed = threshold * 1.02 - d_norms        # [P]

            w_i = inv_mass[ci]   # [P]
            w_j = inv_mass[cj]   # [P]
            total = w_i + w_j + 1e-6

            push_i =  (w_i / total * push_needed).unsqueeze(1) * directions   # [P, 2]
            push_j = -(w_j / total * push_needed).unsqueeze(1) * directions   # [P, 2]

            ci_exp = ci.unsqueeze(1).expand(-1, 2)
            cj_exp = cj.unsqueeze(1).expand(-1, 2)
            safe.scatter_add_(0, ci_exp, push_i)
            safe.scatter_add_(0, cj_exp, push_j)

            # Obstacle re-check (batched detection, per-agent revert)
            obs_coll = task.compute_collision(safe, margin=margin)  # [N]
            for i in torch.where(obs_coll & ~at_goal_mask)[0].tolist():
                safe[i] = old_positions[i]

        # --- Final fallback: priority-based single-agent freeze (same as parent) ---
        diff = safe.unsqueeze(0) - safe.unsqueeze(1)
        dist = diff.norm(dim=2)
        still_bad = (dist < threshold) & (dist > 1e-6)
        if still_bad.any():
            for i in range(N):
                for j in range(i + 1, N):
                    if not still_bad[i, j]:
                        continue
                    if at_goal_mask[i]:
                        safe[j] = old_positions[j]
                    elif at_goal_mask[j]:
                        safe[i] = old_positions[i]
                    elif mass[i] >= mass[j]:
                        safe[j] = old_positions[j]
                    else:
                        safe[i] = old_positions[i]

        return safe

    # ------------------------------------------------------------------
    # 3. Batched obstacle proximity
    # ------------------------------------------------------------------
    def _compute_obstacle_proximity(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Batched SDF query: replaces N individual SDF calls with 1 batched call.
        """
        N = positions.shape[0]
        proximity = torch.zeros(N, **self.tensor_args)

        try:
            env = self.low_level_planner_l[0].task.env
            has_obstacles = (
                hasattr(env, 'obj_fixed_list') and env.obj_fixed_list is not None
                and len(env.obj_fixed_list) > 0 and hasattr(env, 'compute_sdf')
            )
            if not has_obstacles:
                return proximity

            safe_dist = self.robot_radius * 3.0

            # Single batched call: [N, 1, 2] → [N, 1] → [N]
            sdf_vals = env.compute_sdf(positions.unsqueeze(1))[:, 0]  # [N]

            near_mask = sdf_vals < safe_dist
            if near_mask.any():
                denom = max(safe_dist - self.robot_radius, 1e-8)
                raw = (safe_dist - sdf_vals[near_mask]) / denom
                proximity[near_mask] = raw.clamp(0.0, 1.0)

        except Exception:
            pass   # fail silently, return zeros

        return proximity
