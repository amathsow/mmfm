"""
Flow Matching Guidance System
"""
import abc
import torch
import torch.nn as nn
from abc import ABC
from torch_robotics.torch_planning_objectives.fields.distance_fields import interpolate_points_v1
from torch_robotics.torch_utils.torch_utils import to_torch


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


def create_default_guide_manager(env=None, robot=None, goal_state=None, tensor_args=None):
    """Create a default guide manager with common guides"""
    guides = []
    
    # Collision avoidance guide
    if env is not None:
        collision_guide = FlowMatchingCollisionAvoidanceGuide(
            env=env,
            scale=1e-2,
            tensor_args=tensor_args
        )
        guides.append(collision_guide)
    
    # Smoothness guide
    smoothness_guide = FlowMatchingSmoothnessGuide(
        scale=1e-4,
        tensor_args=tensor_args
    )
    guides.append(smoothness_guide)
    
    # Goal attraction guide
    if goal_state is not None:
        goal_guide = FlowMatchingGoalGuide(
            goal_state=goal_state,
            scale=1e-3,
            tensor_args=tensor_args
        )
        guides.append(goal_guide)
    
    return FlowMatchingGuideManager(guides=guides) 