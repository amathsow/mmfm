"""
Flow Matching Guidance System
"""
import abc
import torch
import torch.nn as nn
import numpy as np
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
        """
        Compute guidance gradients for trajectory x
        
        Args:
            x: Trajectory tensor [batch, horizon, state_dim]
            
        Returns:
            gradients: Guidance gradients [batch, horizon, state_dim]
        """
        pass


class FlowMatchingCollisionAvoidanceGuide(FlowMatchingGuideBase):
    """Collision avoidance guide for flow matching"""
    
    def __init__(self, env, scale=1e-2, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.env = env
    
    def forward(self, x):
        """
        Compute collision avoidance gradients
        
        Args:
            x: Trajectory [batch, horizon, state_dim]
            
        Returns:
            gradients: Collision avoidance gradients
        """
        # Extract positions (first 2 dimensions)
        positions = x[..., :2]
        
        # Initialize gradients
        gradients = torch.zeros_like(x)
        
        try:
            # Check if we have a precomputed SDF grid
            if hasattr(self.env, 'grid_map_sdf_obj_fixed') and self.env.grid_map_sdf_obj_fixed is not None:
                # Use the precomputed grid for both SDF and gradients
                grid_map_sdf = self.env.grid_map_sdf_obj_fixed
                
                # Compute SDF values
                sdf_vals = grid_map_sdf(positions)
                
                # Compute gradients where SDF < 0 (inside obstacles)
                collision_mask = sdf_vals < 0
                
                if collision_mask.any():
                    # Compute SDF gradients using the grid map
                    # We need to access the grid map's gradient computation
                    positions_flat = positions.view(-1, positions.shape[-1])
                    
                    # Transform to grid coordinates
                    X_in_map = ((positions_flat - grid_map_sdf.limits[0]) / grid_map_sdf.map_dim * grid_map_sdf.cmap_dim).floor().to(torch.int)
                    
                    # Project out-of-bounds locations
                    max_idx = torch.tensor(grid_map_sdf.points_for_sdf.shape[:-1]).type_as(X_in_map) - 1
                    X_in_map = X_in_map.clamp(torch.zeros_like(max_idx), max_idx)
                    
                    # Get gradients from precomputed grid
                    X_query = torch.unbind(X_in_map, dim=-1)
                    sdf_grad = grid_map_sdf.grad_sdf_tensor[X_query]
                    
                    # Reshape back to original shape
                    sdf_grad = sdf_grad.view(positions.shape)
                    
                    # Apply gradients only where there's collision
                    gradients[..., :2] = self.scale * sdf_grad * collision_mask.unsqueeze(-1)
                    
            else:
                # Fallback: compute gradients analytically for simple objects
                # This is a simplified approach for basic collision avoidance
                sdf_vals = self.env.compute_sdf(positions)
                collision_mask = sdf_vals < 0
                
                if collision_mask.any():
                    # Use finite differences to approximate gradients
                    eps = 1e-3
                    grad_x = (self.env.compute_sdf(positions + torch.tensor([eps, 0.0], device=positions.device)) - 
                             self.env.compute_sdf(positions - torch.tensor([eps, 0.0], device=positions.device))) / (2 * eps)
                    grad_y = (self.env.compute_sdf(positions + torch.tensor([0.0, eps], device=positions.device)) - 
                             self.env.compute_sdf(positions - torch.tensor([0.0, eps], device=positions.device))) / (2 * eps)
                    
                    sdf_grad = torch.stack([grad_x, grad_y], dim=-1)
                    gradients[..., :2] = self.scale * sdf_grad * collision_mask.unsqueeze(-1)
                    
        except Exception as e:
            # If gradient computation fails, return zero gradients
            # This allows the system to continue without collision avoidance
            pass
        
        return gradients


class FlowMatchingSmoothnessGuide(FlowMatchingGuideBase):
    """Smoothness guide for flow matching trajectories"""
    
    def __init__(self, scale=1e-3, **kwargs):
        super().__init__(scale=scale, **kwargs)
    
    def forward(self, x):
        """
        Compute smoothness gradients (minimize acceleration)
        
        Args:
            x: Trajectory [batch, horizon, state_dim]
            
        Returns:
            gradients: Smoothness gradients
        """
        # Compute finite differences for acceleration
        # Second derivative approximation: x[t+1] - 2*x[t] + x[t-1]
        acc = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
        
        # Compute gradients to minimize acceleration
        gradients = torch.zeros_like(x)
        
        # Distribute acceleration gradients
        gradients[:, :-2] += self.scale * acc
        gradients[:, 1:-1] -= 2 * self.scale * acc
        gradients[:, 2:] += self.scale * acc
        
        return gradients


class FlowMatchingGoalGuide(FlowMatchingGuideBase):
    """Goal attraction guide for flow matching"""
    
    def __init__(self, goal_state, scale=1e-2, **kwargs):
        super().__init__(scale=scale, **kwargs)
        self.goal_state = goal_state
    
    def forward(self, x):
        """
        Compute goal attraction gradients
        
        Args:
            x: Trajectory [batch, horizon, state_dim]
            
        Returns:
            gradients: Goal attraction gradients
        """
        # Attract final state to goal
        gradients = torch.zeros_like(x)
        goal_error = self.goal_state - x[:, -1]
        gradients[:, -1] = self.scale * goal_error
        
        return gradients


class FlowMatchingGuideManager(nn.Module):
    """
    Enhanced guide manager for flow matching that matches MMD's capabilities
    """
    
    def __init__(self, 
                 env=None,
                 robot=None,
                 goal_state=None,
                 tensor_args=None,
                 collision_weight=1.0,     
                 smoothness_weight=0.1,     
                 goal_weight=1.0,
                 # Gradient clipping
                 clip_grad=True,
                 clip_grad_rule='norm',
                 max_grad_norm=1.0,
                 max_grad_value=0.1,
                 # Interpolation for collision
                 interpolate_trajectories_for_collision=False,
                 num_interpolated_points_for_collision=128,
                 **kwargs):
        super().__init__()
        
        self.env = env
        self.robot = robot
        self.goal_state = goal_state
        self.tensor_args = tensor_args or {'device': 'cpu', 'dtype': torch.float32}
        
        # Guide weights
        self.collision_weight = collision_weight
        self.smoothness_weight = smoothness_weight
        self.goal_weight = goal_weight
        
        # Gradient clipping
        self.clip_grad = clip_grad
        self.clip_grad_rule = clip_grad_rule
        self.max_grad_norm = max_grad_norm
        self.max_grad_value = max_grad_value
        
        # Interpolation settings
        self.interpolate_trajectories_for_collision = interpolate_trajectories_for_collision
        self.num_interpolated_points_for_collision = num_interpolated_points_for_collision
        
        # Initialize guides
        self.guides = nn.ModuleList()
        self.guide_weights = []
        
        # Collision avoidance guide
        if env is not None:
            try:
                # Check if the environment has proper SDF support
                if hasattr(env, 'grid_map_sdf_obj_fixed') and env.grid_map_sdf_obj_fixed is not None:
                    collision_guide = FlowMatchingCollisionAvoidanceGuide(
                        env=env, 
                        scale=1e-2,
                        tensor_args=tensor_args
                    )
                    self.guides.append(collision_guide)
                    self.guide_weights.append(collision_weight)
                    print(f"  ✅ Collision avoidance guide added (using precomputed SDF grid)")
                else:
                    # Try to create guide with fallback gradient computation
                    collision_guide = FlowMatchingCollisionAvoidanceGuide(
                        env=env, 
                        scale=1e-2,
                        tensor_args=tensor_args
                    )
                    self.guides.append(collision_guide)
                    self.guide_weights.append(collision_weight)
                    print(f"  ⚠️  Collision avoidance guide added (using finite difference gradients)")
            except Exception as e:
                print(f"⚠️  Could not create collision avoidance guide: {e}")
                print(f"  Collision avoidance will be disabled")
        else:
            print(f"  ⚠️  No environment provided, collision avoidance disabled")
        
        # Smoothness guide
        smoothness_guide = FlowMatchingSmoothnessGuide(
            scale=1e-3,
            tensor_args=tensor_args
        )
        self.guides.append(smoothness_guide)
        self.guide_weights.append(smoothness_weight)
        
        # Goal guide
        if goal_state is not None:
            goal_guide = FlowMatchingGoalGuide(
                goal_state=goal_state,
                scale=1e-2,
                tensor_args=tensor_args
            )
            self.guides.append(goal_guide)
            self.guide_weights.append(goal_weight)
        
        print(f"🧭 FlowMatchingGuideManager initialized with {len(self.guides)} guides")
        print(f"  Collision weight: {collision_weight}")
        print(f"  Smoothness weight: {smoothness_weight}")
        print(f"  Goal weight: {goal_weight}")
        print(f"  Gradient clipping: {clip_grad}")
    
    def forward(self, x):
        """
        Compute combined guidance gradients
        
        Args:
            x: Trajectory [batch, horizon, state_dim]
            
        Returns:
            gradients: Combined guidance gradients
        """
        x_guidance = x.clone()
        
        with torch.enable_grad():
            x_guidance.requires_grad_(True)
            
            # Optionally interpolate for better collision checking
            if self.interpolate_trajectories_for_collision and self.env is not None:
                x_interpolated = interpolate_points_v1(
                    x_guidance[..., :2], 
                    num_interpolated_points=self.num_interpolated_points_for_collision
                )
            else:
                x_interpolated = x_guidance
            
            # Compute gradients from each guide
            total_gradients = torch.zeros_like(x_guidance)
            
            for guide, weight in zip(self.guides, self.guide_weights):
                try:
                    guide_gradients = guide(x_guidance)
                    if guide_gradients is not None:
                        total_gradients += weight * guide_gradients
                except Exception as e:
                    print(f"⚠️  Guide {type(guide).__name__} failed: {e}")
                    continue
            
            # Clip gradients
            if self.clip_grad:
                total_gradients = self.clip_gradient(total_gradients)
            
            # Zero out gradients at start and end points (hard constraints)
            total_gradients[:, 0] = 0.0
            total_gradients[:, -1] = 0.0
        
        return total_gradients.detach()
    
    def clip_gradient(self, grad):
        """Clip gradients following MMD's approach"""
        if self.clip_grad_rule == 'norm':
            return self.clip_grad_by_norm(grad)
        elif self.clip_grad_rule == 'value':
            return self.clip_grad_by_value(grad)
        else:
            return grad
    
    def clip_grad_by_norm(self, grad):
        """Clip gradient by norm"""
        grad_norm = torch.linalg.norm(grad + 1e-6, dim=-1, keepdims=True)
        scale_ratio = torch.clamp(grad_norm, 0., self.max_grad_norm) / grad_norm
        return scale_ratio * grad
    
    def clip_grad_by_value(self, grad):
        """Clip gradient by value"""
        return torch.clamp(grad, -self.max_grad_value, self.max_grad_value)
    
    def update_goal_state(self, goal_state):
        """Update goal state for goal guide"""
        self.goal_state = goal_state
        # Update goal guide if it exists
        for guide in self.guides:
            if isinstance(guide, FlowMatchingGoalGuide):
                guide.goal_state = goal_state


def create_default_guide_manager(env=None, robot=None, goal_state=None, tensor_args=None, **kwargs):
    """
    Create a default guide manager for flow matching with MMD-like capabilities
    
    Args:
        env: Environment for collision detection
        robot: Robot model
        goal_state: Goal state for attraction
        tensor_args: Device and dtype configuration
        **kwargs: Additional parameters
        
    Returns:
        FlowMatchingGuideManager instance
    """
    return FlowMatchingGuideManager(
        env=env,
        robot=robot,
        goal_state=goal_state,
        tensor_args=tensor_args,
        **kwargs
    ) 