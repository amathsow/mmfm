"""
Flow Matching Guidance System
"""
import abc
import torch
import torch.nn as nn
from abc import ABC
from torch_robotics.torch_planning_objectives.fields.distance_fields import interpolate_points_v1
from torch_robotics.torch_utils.torch_utils import to_torch
from mmd.common.constraints import MultiPointConstraint
from mmd.config import MMDParams as params


class FlowMatchingGuideBase(nn.Module, ABC):
    """Base class for flow matching guides"""
    
    def __init__(self, scale=1e-3, tensor_args=None, **kwargs):
        super().__init__()
        self.scale = scale
        self.tensor_args = tensor_args or {'device': 'cpu', 'dtype': torch.float32}
    
    @abc.abstractmethod
    def forward(self, x):
        """Compute guidance gradients for trajectory x"""
        pass


class FlowMatchingCollisionAvoidanceGuide(FlowMatchingGuideBase):
    """Collision avoidance guide for flow matching"""
    
    def __init__(self, env, scale=1e-2, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.env = env
    
    def forward(self, x):
        """Compute collision avoidance gradients"""
        try:
            # Extract position (first 2 dimensions)
            x_pos = x[..., :2]
            
            # Get SDF values and gradients
            sdf_vals = self.env.compute_sdf(x_pos)
            sdf_grads = self.env.compute_sdf_gradient(x_pos)
            
            # Apply guidance only where close to obstacles
            collision_mask = sdf_vals < 0.1
            
            # Guidance pushes away from obstacles
            guidance = torch.zeros_like(x)
            guidance[..., :2] = sdf_grads * collision_mask.unsqueeze(-1)
            
            return self.scale * guidance
            
        except Exception as e:
            # Return zero guidance if computation fails
            return torch.zeros_like(x)


class FlowMatchingSmoothnessGuide(FlowMatchingGuideBase):
    """Smoothness guide for flow matching"""
    
    def __init__(self, scale=1e-4, **kwargs):
        super().__init__(scale=scale, **kwargs)
    
    def forward(self, x):
        """Compute smoothness gradients"""
        if x.shape[1] < 3:  # Need at least 3 points for second derivative
            return torch.zeros_like(x)
        
        try:
            # Compute second derivative (acceleration)
            x_pos = x[..., :2]
            
            # Finite differences for acceleration
            x_prev = x_pos[:, :-2]
            x_curr = x_pos[:, 1:-1]
            x_next = x_pos[:, 2:]
            
            accel = x_next - 2 * x_curr + x_prev
            
            # Gradients to minimize acceleration
            guidance = torch.zeros_like(x)
            guidance[:, :-2, :2] += accel
            guidance[:, 1:-1, :2] -= 2 * accel
            guidance[:, 2:, :2] += accel
            
            return self.scale * guidance
            
        except Exception as e:
            return torch.zeros_like(x)


class FlowMatchingGoalGuide(FlowMatchingGuideBase):
    """Goal attraction guide for flow matching"""
    
    def __init__(self, goal_state=None, scale=1e-3, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.goal_state = goal_state
    
    def set_goal(self, goal_state):
        """Set the goal state"""
        self.goal_state = goal_state
    
    def forward(self, x):
        """Compute goal attraction gradients"""
        if self.goal_state is None:
            return torch.zeros_like(x)
        
        try:
            # Attract final state to goal
            guidance = torch.zeros_like(x)
            
            # Only apply to final timestep
            goal_error = self.goal_state[:2] - x[:, -1, :2]
            guidance[:, -1, :2] = goal_error
            
            return self.scale * guidance
            
        except Exception as e:
            return torch.zeros_like(x)


class FlowMatchingGuideManager:
    """Manager for multiple flow matching guides"""
    
    def __init__(self, guides=None):
        self.guides = guides or []
    
    def add_guide(self, guide):
        """Add a guide to the manager"""
        self.guides.append(guide)
    
    def compute_guidance_gradients(self, x, t=None):
        """Compute combined guidance gradients"""
        if not self.guides:
            return torch.zeros_like(x)
        
        total_guidance = torch.zeros_like(x)
        
        for guide in self.guides:
            try:
                guidance = guide(x)
                total_guidance += guidance
            except Exception as e:
                # Skip failed guides
                continue
        
        return total_guidance


def create_default_guide_manager(env=None, robot=None, goal_state=None, tensor_args=None,
                                 collision_scale: float = None,
                                 smoothness_scale: float = None,
                                 goal_scale: float = None):
    """Create a default guide manager with common guides"""
    guides = []
    
    # Collision avoidance guide
    if env is not None:
        # Use provided scale or fallback to global params
        if collision_scale is None:
            collision_scale = getattr(params, 'weight_grad_cost_collision', 1e-2)
        collision_guide = FlowMatchingCollisionAvoidanceGuide(
            env=env,
            scale=collision_scale,
            tensor_args=tensor_args
        )
        guides.append(collision_guide)
    
    # Smoothness guide
    if smoothness_scale is None:
        smoothness_scale = getattr(params, 'weight_grad_cost_smoothness', 1e-4)
    smoothness_guide = FlowMatchingSmoothnessGuide(
        scale=smoothness_scale,
        tensor_args=tensor_args
    )
    guides.append(smoothness_guide)
    
    # Goal attraction guide
    if goal_state is not None:
        if goal_scale is None:
            goal_scale = 1e-3
        goal_guide = FlowMatchingGoalGuide(
            goal_state=goal_state,
            scale=goal_scale,
            tensor_args=tensor_args
        )
        guides.append(goal_guide)
    
    return FlowMatchingGuideManager(guides=guides)

def create_ot_guide_manager(env=None, robot=None, goal_state=None, tensor_args=None,
                           collision_scale: float = None,
                           smoothness_scale: float = None,
                           goal_scale: float = None):
    """Create guide manager optimized for multi-agent OT planning"""
    guides = []
    
    # Strong collision avoidance
    if env is not None:
        collision_scale = collision_scale if collision_scale is not None else 8.0
        collision_guide = FlowMatchingCollisionAvoidanceGuide(
            env=env,
            scale=collision_scale,
            tensor_args=tensor_args
        )
        guides.append(collision_guide)
    
    # Minimal smoothness (OT paths are naturally smooth)
    if smoothness_scale is not None:
        smoothness_guide = FlowMatchingSmoothnessGuide(
            scale=smoothness_scale * 0.1,
            tensor_args=tensor_args
        )
        guides.append(smoothness_guide)
    
    # Strong goal attraction
    if goal_state is not None:
        goal_scale = goal_scale if goal_scale is not None else 2.0
        goal_guide = FlowMatchingGoalGuide(
            goal_state=goal_state,
            scale=goal_scale,
            tensor_args=tensor_args
        )
        guides.append(goal_guide)
    
    return FlowMatchingGuideManager(guides=guides)


class FlowMatchingConstraintGuide(FlowMatchingGuideBase):
    """
    Basic constraint guidance for standard flow matching models.
    
    DEPRECATED: For optimal transport models, use OTFlowMatchingConstraintGuide instead.
    This class is kept for backward compatibility with non-OT flow matching models.
    
    Supports MultiPointConstraint by pushing states away from specified points
    within provided time ranges. Assumes constraints are in the agent's local time.
    """

    def __init__(self, constraints_l=None, default_radius=None, scale=2e-1, hard_scale=None, soft_scale=None, tensor_args=None):
        super().__init__(scale=scale, tensor_args=tensor_args)
        # Use twice the robot disk radius to match rr-collision threshold
        default_r = 2.0 * getattr(params, 'robot_planar_disk_radius', 0.1)
        self.default_radius = default_radius if default_radius is not None else default_r
        # Scales for hard/soft constraints. Fallback to global scale if not provided
        self.hard_scale = hard_scale if hard_scale is not None else scale
        self.soft_scale = soft_scale if soft_scale is not None else scale
        # Preprocess constraints into a per-timestep structure
        self.constraints_per_t = None
        if constraints_l:
            self._build_constraints_per_t(constraints_l)

    def _build_constraints_per_t(self, constraints_l):
        per_t = {}
        for c in constraints_l:
            if isinstance(c, MultiPointConstraint):
                q_l = c.q_l
                t_range_l = c.t_range_l
                radius_l = getattr(c, 'radius_l', None)
                is_soft = getattr(c, 'is_soft', False)
                scale = self.soft_scale if is_soft else self.hard_scale
                for idx, q in enumerate(q_l):
                    r = self.default_radius
                    if radius_l is not None and idx < len(radius_l):
                        r = radius_l[idx]
                    # Apply for all integer timesteps in range
                    tr = t_range_l[idx] if idx < len(t_range_l) else t_range_l[-1]
                    t_from, t_to = tr
                    for t in range(int(t_from), int(t_to)):
                        if t not in per_t:
                            per_t[t] = []
                        per_t[t].append((q.detach().to(**self.tensor_args), float(r), float(scale)))
        self.constraints_per_t = per_t

    def forward(self, x):
        """
        x: (B, H, state_dim)
        Returns repulsive gradients shaped like x.
        """
        if not self.constraints_per_t:
            return torch.zeros_like(x)

        B, H, D = x.shape
        grads = torch.zeros_like(x)
        # Only positions matter
        x_pos = x[..., :2]

        for t, constraints in self.constraints_per_t.items():
            if t < 0 or t >= H:
                continue
            if not constraints:
                continue
            # Aggregate repulsion from all points at this timestep
            # grads_pos shape (B, 2)
            grad_pos_t = torch.zeros((B, 2), **self.tensor_args)
            x_t = x_pos[:, t, :]  # (B, 2)
            for (q, r, scale) in constraints:
                diff = x_t - q.unsqueeze(0)  # (B, 2)
                dist = torch.norm(diff + 1e-9, dim=-1, keepdim=True)  # (B,1)
                # Only active within radius r
                mask = (dist < r).float()
                # Repulsive direction scaled by (r - dist)
                direction = diff / (dist + 1e-6)
                strength = torch.clamp(r - dist, min=0.0)
                grad_pos_t = grad_pos_t + scale * (mask * strength * direction.squeeze(-1))
            # No extra global scale here; per-constraint scales already applied
            grads[:, t, :2] = grad_pos_t

        return grads 


class OTFlowMatchingConstraintGuide(FlowMatchingGuideBase):
    """
    Enhanced Optimal Transport-aware constraint guidance for multi-agent planning.
    
    Key improvements:
    1. Stronger predictive collision avoidance
    2. Adaptive repulsion based on agent density
    3. Multi-step lookahead for better trajectory shaping
    4. CBS-optimized constraint handling
    """
    
    def __init__(self, constraints_l=None, default_radius=None, scale=8.0, 
                 hard_scale=None, soft_scale=None, predictive=True, tensor_args=None):
        super().__init__(scale=scale, tensor_args=tensor_args)
        
        # Use larger safety margin
        default_r = 3.0 * getattr(params, 'robot_planar_disk_radius', 0.1)
        self.default_radius = default_radius if default_radius is not None else default_r
        
        # Stronger scales for better avoidance
        self.hard_scale = hard_scale if hard_scale is not None else scale * 2.0
        self.soft_scale = soft_scale if soft_scale is not None else scale * 0.5
    
    def _build_constraints_per_t(self, constraints_l):
        """Build per-timestep constraint structure"""
        per_t = {}
        for c in constraints_l:
            if isinstance(c, MultiPointConstraint):
                q_l = c.q_l
                t_range_l = c.t_range_l
                radius_l = getattr(c, 'radius_l', None)
                is_soft = getattr(c, 'is_soft', False)
                scale = self.soft_scale if is_soft else self.hard_scale
                
                for idx, q in enumerate(q_l):
                    r = self.default_radius
                    if radius_l is not None and idx < len(radius_l):
                        r = radius_l[idx]
                    
                    tr = t_range_l[idx] if idx < len(t_range_l) else t_range_l[-1]
                    t_from, t_to = tr
                    
                    # For OT: extend temporal window for predictive avoidance
                    if self.predictive:
                        t_from = max(0, t_from - 2)  # Look ahead
                    
                    for t in range(int(t_from), int(t_to)):
                        if t not in per_t:
                            per_t[t] = []
                        per_t[t].append((q.detach().to(**self.tensor_args), float(r), float(scale)))
        
        self.constraints_per_t = per_t
    
    def _compute_predictive_gradient(self, x_pos, t, q, r, scale):
        """
        Compute predictive gradient with better multi-agent collision avoidance.
        """
        B, H, _ = x_pos.shape
        x_t = x_pos[:, t, :]
        
        # Get current distance
        diff = x_t - q.unsqueeze(0)
        dist = torch.norm(diff + 1e-9, dim=-1, keepdim=True)
        
        if t > 0 and t < H - 1:
            # Estimate velocity using window average
            vel = torch.zeros_like(x_t)
            window = min(3, t)
            
            if t > 0:
                # Past velocity
                for i in range(1, window + 1):
                    vel += (x_pos[:, t] - x_pos[:, t-i]) / i
                vel = vel / window
            
            if t < H - 1:
                # Future velocity
                future_steps = min(3, H - t - 1)
                for i in range(1, future_steps + 1):
                    vel += (x_pos[:, t+i] - x_pos[:, t]) / i
                vel = vel / (window + future_steps)
            
            # Predict future collisions
            collision_risk = torch.zeros(B, device=x_t.device)
            max_steps = min(8, H - t - 1)
            
            for step in range(1, max_steps + 1):
                # Project position forward
                future_pos = x_t + vel * step
                future_diff = future_pos - q.unsqueeze(0)
                future_dist = torch.norm(future_diff + 1e-9, dim=-1)
                
                # Compute risk factors
                dist_factor = torch.exp(-future_dist / (r * 1.5))
                time_factor = torch.exp(-step * 0.2)
                step_risk = dist_factor * time_factor
                collision_risk += step_risk * (1.0 + 0.2 * step)
            
            # Compute risk and response
            risk_level = collision_risk.mean()
            
            if risk_level > 0.05:  # Early response
                # Base direction
                direction = diff / (dist + 1e-6)
                
                # Add avoidance components
                perp = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
                
                # Risk-based blending
                alpha = torch.clamp(collision_risk.unsqueeze(-1) * 2.0, 0, 1)
                
                # Combine directions
                final_dir = (
                    (1 - alpha) * direction.squeeze(-1) + 
                    alpha * perp
                )
                
                # Scale based on risk
                risk_mult = 1.0 + risk_level * 2.0
                return final_dir, risk_mult
            else:
                # Gentle guidance for low risk
                direction = (diff / (dist + 1e-6)).squeeze(-1)
                return direction, 1.0
        
        # Fallback to simple radial repulsion
        direction = (diff / (dist + 1e-6)).squeeze(-1)
        return direction, 1.0
    
    def forward(self, x):
        """
        Compute guidance gradients with enhanced multi-agent handling.
        """
        if not self.constraints_per_t:
            return torch.zeros_like(x)
            
        B, H, D = x.shape
        grads = torch.zeros_like(x)
        x_pos = x[..., :2]
        
        for t, constraints in self.constraints_per_t.items():
            if t < 0 or t >= H:
                continue
                
            grad_pos_t = torch.zeros((B, 2), **self.tensor_args)
            x_t = x_pos[:, t, :]
            
            # Adaptive scaling based on constraint density
            density_factor = min(2.0, 1.0 + 0.2 * len(constraints))
            
            for (q, r, scale) in constraints:
                diff = x_t - q.unsqueeze(0)
                dist = torch.norm(diff + 1e-9, dim=-1, keepdim=True)
                
                if self.predictive:
                    # Get predictive guidance
                    direction, risk_mult = self._compute_predictive_gradient(
                        x_pos, t, q, r, scale
                    )
                    
                    # Adapt radius for density
                    r_effective = r * (1.0 + 0.2 * density_factor)
                    
                    # Smooth falloff
                    strength = torch.exp(-0.3 * (dist / r_effective)**2) * r_effective
                    
                    # Wider influence
                    mask = (dist < r_effective * 2.5).float()
                    
                    # Scale up in dense regions
                    scale_local = scale * density_factor
                    
                else:
                    # Simple repulsion
                    direction = (diff / (dist + 1e-6)).squeeze(-1)
                    strength = torch.exp(-0.5 * dist / r) * r
                    risk_mult = 1.0
                    mask = (dist < r * 2.0).float()
                    scale_local = scale
                
                # Compute gradient
                grad_pos_t = grad_pos_t + (
                    scale_local * risk_mult * mask * strength * direction
                )
            
            grads[:, t, :2] = grad_pos_t
        
        return grads


    def create_ot_guide_manager(env=None, robot=None, goal_state=None, tensor_args=None,
                           collision_scale: float = None,
                           smoothness_scale: float = None,
                           goal_scale: float = None):
        """Create enhanced OT guide manager for multi-agent planning"""
        guides = []
        
        # Stronger collision avoidance for multi-agent scenarios
        if env is not None and collision_scale is not None:
            collision_guide = FlowMatchingCollisionAvoidanceGuide(
                env=env,
                scale=collision_scale * 0.5,  # Moderate environment influence
                tensor_args=tensor_args
            )
            guides.append(collision_guide)
        
        # Balanced smoothness for natural paths
        if smoothness_scale is not None:
            smoothness_guide = FlowMatchingSmoothnessGuide(
                scale=smoothness_scale * 0.1,  # Light smoothing
                tensor_args=tensor_args
            )
            guides.append(smoothness_guide)
        
        # Enhanced goal attraction
        if goal_state is not None and goal_scale is not None:
            goal_guide = FlowMatchingGoalGuide(
                goal_state=goal_state,
                scale=goal_scale * 1.5,  # Stronger goal attraction
                tensor_args=tensor_args
            )
            guides.append(goal_guide)
        
        return FlowMatchingGuideManager(guides=guides)  