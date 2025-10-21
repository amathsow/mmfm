"""
Flow Matching Guidance System (Unified)
---------------------------------------
Modular guidance components for Flow Matching and Optimal Transport-based planners.
Supports both analytical (collision, smoothness, goal, constraint) and autograd (MMD-style) guides.
"""

import abc
import torch
import torch.nn as nn
from abc import ABC
from typing import List, Optional, Dict, Tuple

from torch_robotics.torch_planning_objectives.fields.distance_fields import interpolate_points_v1
from mmf.common.constraints import MultiPointConstraint
from mmf.config.mmf_params import MMFParams as params


# ===============================================================
# === Base & Modular Flow Matching Guides =======================
# ===============================================================

class FlowMatchingGuideBase(nn.Module, ABC):
    """Base class for flow matching guides."""

    def __init__(self, scale: float = 1e-3, tensor_args: Optional[Dict] = None, **kwargs):
        super().__init__()
        self.scale = scale
        self.tensor_args = tensor_args or {'device': 'cpu', 'dtype': torch.float32}

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute guidance gradients for trajectory x."""
        pass


class FlowMatchingCollisionAvoidanceGuide(FlowMatchingGuideBase):
    """Analytic collision avoidance guide for flow matching."""

    def __init__(self, env, scale: float = 1e-2, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.env = env

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute repulsive gradients from obstacles using SDF."""
        try:
            x_pos = x[..., :2]
            sdf_vals = self.env.compute_sdf(x_pos)
            sdf_grads = self.env.compute_sdf_gradient(x_pos)

            # Apply near obstacles
            collision_mask = sdf_vals < 0.1
            guidance = torch.zeros_like(x)
            guidance[..., :2] = sdf_grads * collision_mask.unsqueeze(-1)
            return self.scale * guidance

        except Exception:
            return torch.zeros_like(x)


class FlowMatchingSmoothnessGuide(FlowMatchingGuideBase):
    """Encourages locally smooth trajectories (small acceleration)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] < 3:
            return torch.zeros_like(x)
        try:
            x_pos = x[..., :2]
            accel = x_pos[:, 2:] - 2 * x_pos[:, 1:-1] + x_pos[:, :-2]
            guidance = torch.zeros_like(x)
            guidance[:, :-2, :2] += accel
            guidance[:, 1:-1, :2] -= 2 * accel
            guidance[:, 2:, :2] += accel
            return self.scale * guidance
        except Exception:
            return torch.zeros_like(x)


class FlowMatchingGoalGuide(FlowMatchingGuideBase):
    """Attracts final trajectory state to goal."""

    def __init__(self, goal_state=None, scale: float = 1e-3, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.goal_state = goal_state

    def set_goal(self, goal_state):
        self.goal_state = goal_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.goal_state is None:
            return torch.zeros_like(x)
        try:
            goal_error = self.goal_state[:2] - x[:, -1, :2]
            guidance = torch.zeros_like(x)
            guidance[:, -1, :2] = goal_error
            return self.scale * guidance
        except Exception:
            return torch.zeros_like(x)


class FlowMatchingConstraintGuide(FlowMatchingGuideBase):
    """
    Constraint-based guide for Flow Matching models.
    Provides repulsion from MultiPointConstraint objects.
    """

    def __init__(self, constraints_l=None, default_radius=None,
                 scale=0.2, hard_scale=None, soft_scale=None, tensor_args=None):
        super().__init__(scale=scale, tensor_args=tensor_args)
        default_r = 2.0 * getattr(params, 'robot_planar_disk_radius', 0.1)
        self.default_radius = default_radius or default_r
        self.hard_scale = hard_scale or scale
        self.soft_scale = soft_scale or scale
        self.constraints_per_t = {}
        if constraints_l:
            self._build_constraints_per_t(constraints_l)

    def _build_constraints_per_t(self, constraints_l):
        for c in constraints_l:
            if not isinstance(c, MultiPointConstraint):
                continue
            q_l, t_range_l = c.q_l, c.t_range_l
            radius_l = getattr(c, 'radius_l', None)
            is_soft = getattr(c, 'is_soft', False)
            scale = self.soft_scale if is_soft else self.hard_scale
            for idx, q in enumerate(q_l):
                r = radius_l[idx] if (radius_l and idx < len(radius_l)) else self.default_radius
                tr = t_range_l[idx] if idx < len(t_range_l) else t_range_l[-1]
                for t in range(int(tr[0]), int(tr[1])):
                    self.constraints_per_t.setdefault(t, []).append((q.to(**self.tensor_args), float(r), float(scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.constraints_per_t:
            return torch.zeros_like(x)
        B, H, D = x.shape
        grads = torch.zeros_like(x)
        x_pos = x[..., :2]
        for t, constraints in self.constraints_per_t.items():
            if not (0 <= t < H):
                continue
            x_t = x_pos[:, t, :]
            grad_pos_t = torch.zeros((B, 2), **self.tensor_args)
            for q, r, scale in constraints:
                diff = x_t - q.unsqueeze(0)
                dist = torch.norm(diff + 1e-9, dim=-1, keepdim=True)
                mask = (dist < r).float()
                direction = diff / (dist + 1e-6)
                strength = torch.clamp(r - dist, min=0.0)
                grad_pos_t += scale * mask * strength * direction.squeeze(-1)
            grads[:, t, :2] = grad_pos_t
        return grads


# ===============================================================
# === Unified Guide Manager =====================================
# ===============================================================

class FlowMatchingGuideManager(nn.Module):
    """
    Combines autograd-based costs (MMD style) with analytic modular guides.
    Supports constraint drift and embedded repulsion fields.
    """

    def __init__(self,
                 dataset=None,
                 cost=None,
                 robot=None,
                 guides: Optional[List[FlowMatchingGuideBase]] = None,
                 clip_grad=True,
                 clip_grad_rule='norm',
                 max_grad_norm=1.0,
                 max_grad_value=0.1,
                 interpolate_trajectories_for_collision=False,
                 num_interpolated_points_for_collision=128,
                 tensor_args=None):
        super().__init__()
        self.dataset = dataset
        self.cost = cost
        self.robot = robot
        self.guides = nn.ModuleList(guides or [])
        self.clip_grad = clip_grad
        self.clip_grad_rule = clip_grad_rule
        self.max_grad_norm = max_grad_norm
        self.max_grad_value = max_grad_value
        self.interpolate_trajectories_for_collision = interpolate_trajectories_for_collision
        self.num_interpolated_points_for_collision = num_interpolated_points_for_collision
        self.tensor_args = tensor_args or {'device': 'cpu', 'dtype': torch.float32}

        self.extra_cost_l = []
        self.extra_costs_grad_weight_l = []

    # -----------------------------
    # --- Guidance Computation ----
    # -----------------------------

    def forward(self, x_normalized: torch.Tensor, t: Optional[float] = None) -> torch.Tensor:
        """Compute total guidance gradient for given trajectory (autograd + modular)."""
        total_grad = torch.zeros_like(x_normalized)

        # 1. Analytic modular guides (collision, goal, smoothness, constraint)
        for guide in self.guides:
            total_grad += guide(x_normalized)

        # 2. Autograd-based cost gradients (MMD style)
        if self.cost is not None:
            total_grad += self._compute_autograd_guidance(x_normalized)

        # 3. Optional constraint drift field
        drift = getattr(self, "_compute_constraint_drift", None)
        if drift is not None and callable(drift):
            drift_term = self._compute_constraint_drift(x_normalized, t)
            if drift_term is not None:
                total_grad += drift_term

        return total_grad

    def _compute_autograd_guidance(self, x_normalized):
        x = x_normalized.clone().detach().requires_grad_(True)
        if self.dataset is not None:
            x = self.dataset.unnormalize_trajectories(x)

        x_interpolated = (
            interpolate_points_v1(x, num_interpolated_points=self.num_interpolated_points_for_collision)
            if self.interpolate_trajectories_for_collision
            else x
        )

        cost_l, weight_grad_cost_l = self.cost(
            x, x_interpolated=x_interpolated, return_invidual_costs_and_weights=True
        )

        grad_total = torch.zeros_like(x)
        for cost, w in zip(cost_l, weight_grad_cost_l):
            if torch.is_tensor(cost) and cost.requires_grad:
                grad = torch.autograd.grad(cost.sum(), x, retain_graph=True)[0]
                grad = self._clip_gradient(grad)
                grad[..., 0, :] = grad[..., -1, :] = 0.0
                grad_total += w * grad

        return -grad_total  # negative for descent

    # -----------------------------
    # --- Gradient Utilities ------
    # -----------------------------

    def _clip_gradient(self, grad):
        if not self.clip_grad:
            return grad
        if self.clip_grad_rule == 'norm':
            norm = torch.linalg.norm(grad + 1e-6, dim=-1, keepdim=True)
            scale_ratio = torch.clamp(norm, 0., self.max_grad_norm) / norm
            return grad * scale_ratio
        elif self.clip_grad_rule == 'value':
            return torch.clamp(grad, -self.max_grad_value, self.max_grad_value)
        return grad

    # -----------------------------
    # --- Constraint Drift API ----
    # -----------------------------
    def set_active_constraints(self, constraints_l):
        """Initialize active constraints for drift field computation."""
        from math import exp
        self._active_constraints_per_t = {}
        for c in constraints_l or []:
            if not isinstance(c, MultiPointConstraint):
                continue
            for idx, q in enumerate(c.q_l):
                t_range = c.t_range_l[idx] if idx < len(c.t_range_l) else c.t_range_l[-1]
                for t in range(int(t_range[0]), int(t_range[1])):
                    self._active_constraints_per_t.setdefault(t, []).append(q.to(**self.tensor_args))
    
    def add_extra_costs(self, extra_costs, extra_costs_grad_weights):
        self.extra_cost_l.extend(extra_costs)
        self.extra_costs_grad_weight_l.extend(extra_costs_grad_weights)
    
    def reset_extra_costs(self):
        """Clear all extra costs (matching MPD's API)."""
        self.extra_cost_l = []
        self.extra_costs_grad_weight_l = []
        
    def _compute_constraint_drift(self, x, t_scalar: float):
        if not hasattr(self, "_active_constraints_per_t"):
            return None
        if not getattr(params, 'embedded_constraint_drift', False):
            return None
        H = x.shape[1]
        t_idx = int(t_scalar * (H - 1))
        constraints = self._active_constraints_per_t.get(t_idx, [])
        if not constraints:
            return torch.zeros_like(x)

        device = x.device
        B = x.shape[0]
        drift = torch.zeros_like(x)
        x_pos = x[..., :2]
        x_t = x_pos[:, t_idx, :]
        grad_pos_t = torch.zeros((B, 2), device=device)
        for q in constraints:
            diff = x_t - q.unsqueeze(0)
            dist = torch.norm(diff + 1e-9, dim=-1, keepdim=True)
            direction = diff / (dist + 1e-6)
            strength = torch.exp(-0.5 * (dist / 0.3) ** 2) * 0.3
            grad_pos_t += strength * direction.squeeze(-1)
        drift[:, t_idx, :2] = grad_pos_t * getattr(params, 'constraint_drift_scale', 0.2)
        return drift


# ===============================================================
# === Helper Factory Functions ==================================
# ===============================================================

def create_default_guide_manager(env=None, robot=None, dataset=None, tensor_args=None) -> FlowMatchingGuideManager:
    """Default guide manager: collision + smoothness via autograd (MMD-style)."""
    from mp_baselines.planners.costs.cost_functions import CostCollision, CostComposite, CostGPTrajectory
    cost_l, weight_cost_l = [], []

    if env is not None and robot is not None:
        cost_l.append(CostCollision(robot, 64, field=env, tensor_args=tensor_args))
        weight_cost_l.append(getattr(params, 'weight_grad_cost_collision', 2e-2))
    if robot is not None:
        cost_l.append(CostGPTrajectory(robot, 64, tensor_args=tensor_args))
        weight_cost_l.append(getattr(params, 'weight_grad_cost_smoothness', 8e-2))

    from mp_baselines.planners.costs.cost_functions import CostComposite
    cost_composite = CostComposite(robot, 64, cost_list=cost_l, weights_cost_l=weight_cost_l, tensor_args=tensor_args)

    return FlowMatchingGuideManager(
        dataset=dataset,
        cost=cost_composite,
        robot=robot,
        interpolate_trajectories_for_collision=True,
        num_interpolated_points_for_collision=96,
        tensor_args=tensor_args
    )


def create_ot_guide_manager(env=None, robot=None, goal_state=None, tensor_args=None) -> FlowMatchingGuideManager:
    """Analytic guide manager optimized for Optimal Transport FM models."""
    guides = []
    if env is not None:
        guides.append(FlowMatchingCollisionAvoidanceGuide(env=env, scale=8.0, tensor_args=tensor_args))
    guides.append(FlowMatchingSmoothnessGuide(scale=0.05, tensor_args=tensor_args))
    if goal_state is not None:
        guides.append(FlowMatchingGoalGuide(goal_state=goal_state, scale=2.0, tensor_args=tensor_args))

    return FlowMatchingGuideManager(guides=guides, tensor_args=tensor_args)
