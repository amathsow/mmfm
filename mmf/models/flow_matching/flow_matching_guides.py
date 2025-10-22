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
    """
    Base class for flow matching guides.
    
    Two approaches (following MMD paper):
    1. Direct gradient computation (current approach)
    2. Cost-based with autograd (MMD approach)
    """

    def __init__(self, scale: float = 1e-3, tensor_args: Optional[Dict] = None, **kwargs):
        super().__init__()
        self.scale = scale
        self.tensor_args = tensor_args or {'device': 'cpu', 'dtype': torch.float32}

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute cost for trajectory x (to be maximized).
        
        Returns:
            Cost value (scalar per trajectory in batch)
        """
        pass
    
    def gradients(self, x: torch.Tensor) -> tuple:
        """
        Compute cost and gradients via autograd (MMD-style).
        
        Args:
            x: Trajectories [batch, horizon, state_dim]
        
        Returns:
            (cost, gradient) where gradient is [batch, horizon, state_dim]
        """
        x = x.clone()
        x.requires_grad_(True)
        y = self.forward(x)
        # y.sum() is a surrogate to compute gradients of independent quantities over the batch dimension
        grad = torch.autograd.grad([y.sum()], [x], create_graph=False)[0]
        x.detach()
        return y, grad


class FlowMatchingCollisionAvoidanceGuide(FlowMatchingGuideBase):
    """
    Collision avoidance guide using SDF (MMD-style cost-based).
    Computes collision cost for all points in trajectory.
    """

    def __init__(self, env, scale: float = 1e-2, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.env = env

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute collision cost (to be maximized, i.e., minimize collision).
        
        Args:
            x: Trajectories [batch, horizon, state_dim]
        
        Returns:
            Cost [batch] - negative collision cost (maximize = avoid collision)
        """
        try:
            x_pos = x[..., :2]  # Extract position
            collision_cost = self.env.compute_collision_cost(x_pos, field_type='sdf')
            cost = collision_cost.sum(-1)  # Sum over horizon
            return -1.0 * self.scale * cost  # Maximize (negative collision cost)
        except Exception:
            # Fallback if env doesn't have compute_collision_cost
            try:
                sdf_vals = self.env.compute_sdf(x_pos)
                # Penalize points inside or near obstacles
                collision_cost = torch.relu(-sdf_vals)  # Positive when in collision
                cost = collision_cost.sum(-1)
                return -1.0 * self.scale * cost
            except Exception:
                return torch.zeros(x.shape[0], device=x.device)


class FlowMatchingSmoothnessGuide(FlowMatchingGuideBase):
    """
    Smoothness cost as finite difference of velocity (acceleration).
    Following MMD GuideSmoothnessFiniteDifferenceVelocity.
    """

    def __init__(self, robot=None, method='central', scale: float = 1e-3, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.robot = robot
        self.method = method

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute smoothness cost (to be maximized, i.e., minimize acceleration).
        
        Args:
            x: Trajectories [batch, horizon, state_dim]
        
        Returns:
            Cost [batch] - negative smoothness cost
        """
        if x.shape[1] < 3:
            return torch.zeros(x.shape[0], device=x.device)
        
        try:
            x_pos = x[..., :2]  # Position only
            
            if self.method == 'central':
                # Velocity via central finite difference
                vel = 0.5 * (x_pos[:, 2:, :] - x_pos[:, :-2, :])
                # Acceleration via finite difference of velocity
                acc = vel[:, 1:, :] - vel[:, :-1, :]
                # Minimize sum of accelerations
                cost = torch.linalg.norm(acc, dim=-1).sum(-1)
            elif self.method == 'second_order':
                # Direct second-order finite difference (acceleration)
                acc = x_pos[:, 2:, :] - 2 * x_pos[:, 1:-1, :] + x_pos[:, :-2, :]
                cost = torch.linalg.norm(acc, dim=-1).sum(-1)
            else:
                raise NotImplementedError(f"Method {self.method} not implemented")
            
            return -1.0 * self.scale * cost  # Maximize (negative smoothness cost)
        except Exception:
            return torch.zeros(x.shape[0], device=x.device)


class FlowMatchingGoalGuide(FlowMatchingGuideBase):
    """
    Goal reaching cost - attracts final trajectory state to goal.
    Following MMD GuideStateGoal and GuideTrajectoryLastPoint.
    """

    def __init__(self, goal_state=None, idx=-1, scale: float = 1e-3, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.goal_state = goal_state
        self.idx = idx  # Which timestep to apply goal (default: -1 = last)

    def set_goal(self, goal_state):
        self.goal_state = goal_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute goal cost (to be maximized, i.e., minimize distance to goal).
        
        Args:
            x: Trajectories [batch, horizon, state_dim]
        
        Returns:
            Cost [batch] - negative distance to goal
        """
        if self.goal_state is None:
            return torch.zeros(x.shape[0], device=x.device)
        
        try:
            # L2 distance to goal
            cost = torch.linalg.norm(x[:, self.idx, :2] - self.goal_state[:2], dim=-1)
            return -1.0 * self.scale * cost  # Maximize (negative distance)
        except Exception:
            return torch.zeros(x.shape[0], device=x.device)


class FlowMatchingSmoothnessFirstOrderGuide(FlowMatchingGuideBase):
    """
    First-order smoothness - minimizes sum of distances between consecutive waypoints.
    Following MMD GuideTrajectorySmoothnessFirstOrder.
    """
    
    def __init__(self, scale: float = 1e-3, **kwargs):
        super().__init__(scale=scale, **kwargs)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute first-order smoothness cost.
        d(q_0,...,q_{H-1}) = sum_{i=1}^{H-1}(||q_i-q_{i-1}||^2)
        
        Args:
            x: Trajectories [batch, horizon, state_dim]
        
        Returns:
            Cost [batch] - negative path length
        """
        # x: [batch, horizon, dim]
        position_diff = torch.diff(x[..., :2], dim=1)  # Position only
        distance = torch.linalg.norm(position_diff, dim=-1).sum(-1)
        return -1.0 * self.scale * distance  # maximize negative distance = minimize distance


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
        """
        Compute constraint violation cost (to be maximized, i.e., minimize violations).
        
        Args:
            x: Trajectories [batch, horizon, state_dim]
        
        Returns:
            Cost [batch] - negative constraint violation cost
        """
        if not self.constraints_per_t:
            return torch.zeros(x.shape[0], device=x.device)
        
        B, H, D = x.shape
        x_pos = x[..., :2]
        total_cost = torch.zeros(B, device=x.device)
        
        for t, constraints in self.constraints_per_t.items():
            if not (0 <= t < H):
                continue
            x_t = x_pos[:, t, :]  # [B, 2]
            
            for q, r, scale in constraints:
                # Distance to constraint point
                diff = x_t - q.unsqueeze(0)
                dist = torch.norm(diff, dim=-1)  # [B]
                
                # Penalty when too close (inside radius r)
                violation = torch.clamp(r - dist, min=0.0)
                total_cost += scale * violation
        
        return -1.0 * total_cost  # Maximize (negative violation)


# ===============================================================
# === Unified Guide Manager =====================================
# ===============================================================

class FlowMatchingGuideManager(nn.Module):
    """
    Flow Matching Guide Manager following MMD's GuideManagerTrajectoriesWithVelocity pattern.
    
    Architecture (matching MMD exactly):
    - self.cost: CostComposite containing all cost functions
    - self.extra_cost_l: Runtime-added costs (for prioritized planning)
    - self.extra_costs_grad_weight_l: Weights for extra costs
    
    MMD Reference: GuideManagerTrajectoriesWithVelocity
    """

    def __init__(self,
                 dataset=None,
                 cost=None,  # CostComposite containing all cost functions
                 robot=None,
                 clip_grad=True,
                 clip_grad_rule='norm',
                 max_grad_norm=1.0,
                 max_grad_value=0.1,
                 interpolate_trajectories_for_collision=False,
                 num_interpolated_points_for_collision=128,
                 tensor_args=None):
        super().__init__()
        self.dataset = dataset
        self.cost = cost  # CostComposite. Will be complemented with extra_cost_l at runtime
        self.robot = robot
        self.clip_grad = clip_grad
        self.clip_grad_rule = clip_grad_rule
        self.max_grad_norm = max_grad_norm
        self.max_grad_value = max_grad_value
        self.interpolate_trajectories_for_collision = interpolate_trajectories_for_collision
        self.num_interpolated_points_for_collision = num_interpolated_points_for_collision
        self.tensor_args = tensor_args or {'device': 'cpu', 'dtype': torch.float32}

        # Extra costs (for prioritized planning - added/removed at runtime)
        self.extra_cost_l = []
        self.extra_costs_grad_weight_l = []

    # -----------------------------
    # --- Guidance Computation ----
    # -----------------------------

    def forward(self, x_normalized):  # This is called by the model when asking for guidance.
        x = x_normalized.clone()
        with torch.enable_grad():
            x.requires_grad_(True)

            # unnormalize x
            # x is normalized, but the guides are defined on unnormalized trajectory space
            x = self.dataset.unnormalize_trajectories(x)

            if self.interpolate_trajectories_for_collision:
                # finer interpolation of trajectory for better collision avoidance
                x_interpolated = interpolate_points_v1(x, num_interpolated_points=self.num_interpolated_points_for_collision)
            else:
                x_interpolated = x

            self.cost.cost_l.extend(self.extra_cost_l)
            self.cost.weight_cost_l.extend(self.extra_costs_grad_weight_l)

            # compute costs
            # append the current velocity trajectory to the position trajectory only for non-interpolated trajectories
            # self.cost calls the eval() method for each guide in the cost function.
            cost_l, weight_grad_cost_l = self.cost(x, x_interpolated=x_interpolated, return_invidual_costs_and_weights=True)

            self.cost.cost_l = self.cost.cost_l[:len(cost_l) - len(self.extra_cost_l)]
            self.cost.weight_cost_l = self.cost.weight_cost_l[:len(weight_grad_cost_l) - len(self.extra_costs_grad_weight_l)]

            grad = 0
            for cost, weight_grad_cost in zip(cost_l, weight_grad_cost_l):
                if torch.is_tensor(cost):
                    # y.sum() is a surrogate to compute gradients of independent quantities over the batch dimension
                    # x are the support points. Compute gradients wrt x, not x_interpolated
                    grad_cost = torch.autograd.grad([cost.sum()], [x], retain_graph=True)[0]

                    # clip gradients
                    grad_cost_clipped = self.clip_gradient(grad_cost)

                    # zeroing gradients at start and goal
                    grad_cost_clipped[..., 0, :] = 0.
                    grad_cost_clipped[..., -1, :] = 0.

                    # combine gradients
                    grad_cost_clipped_weighted = weight_grad_cost * grad_cost_clipped
                    grad += grad_cost_clipped_weighted

        # gradient ascent
        grad = -1. * grad
        return grad

    def clip_gradient(self, grad):
        if not self.clip_grad:
            return grad
        if self.clip_grad_rule == 'norm':
            norm = torch.linalg.norm(grad + 1e-6, dim=-1, keepdim=True)
            scale_ratio = torch.clamp(norm, 0., self.max_grad_norm) / norm
            return grad * scale_ratio
        elif self.clip_grad_rule == 'value':
            return torch.clamp(grad, -self.max_grad_value, self.max_grad_value)
        return grad

    
    
    def add_extra_costs(self, extra_costs, extra_costs_grad_weights):
        self.extra_cost_l.extend(extra_costs)
        self.extra_costs_grad_weight_l.extend(extra_costs_grad_weights)
    
    def reset_extra_costs(self):
        """Clear all extra costs (matching MPD's API)."""
        self.extra_cost_l = []
        self.extra_costs_grad_weight_l = []
        
    def clip_gradient(self, grad):
        if self.clip_grad:
            if self.clip_grad_rule == 'norm':
                return self.clip_grad_by_norm(grad)
            elif self.clip_grad_rule == 'value':
                return self.clip_grad_by_value(grad)
            else:
                raise NotImplementedError
        else:
            return grad

    def clip_grad_by_norm(self, grad):
        # clip gradient by norm
        if self.clip_grad:
            grad_norm = torch.linalg.norm(grad + 1e-6, dim=-1, keepdims=True)
            scale_ratio = torch.clip(grad_norm, 0., self.max_grad_norm) / grad_norm
            grad = scale_ratio * grad
        return grad

    def clip_grad_by_value(self, grad):
        # clip gradient by value
        if self.clip_grad:
            grad = torch.clip(grad, -self.max_grad_value, self.max_grad_value)
        return grad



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
