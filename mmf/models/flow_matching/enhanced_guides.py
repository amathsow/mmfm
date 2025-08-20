"""
Enhanced Flow Matching Guidance for multi-agent trajectory optimization.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional, Tuple

from mmf.models.flow_matching.flow_matching_guides import FlowMatchingGuideBase
from mmd.common.constraints import MultiPointConstraint

class EnhancedConstraintGuide(FlowMatchingGuideBase):
    """
    Enhanced constraint guidance for flow matching with better multi-agent handling.
    """
    
    def __init__(self, scale=5.0, safety_margin=0.1, 
                 tension_scale=1.0, repulsion_scale=2.0,
                 tensor_args=None, **kwargs):
        super().__init__(scale=scale, tensor_args=tensor_args)
        self.safety_margin = safety_margin
        self.tension_scale = tension_scale  # Controls path straightening
        self.repulsion_scale = repulsion_scale  # Controls obstacle avoidance
        self.constraints: List[MultiPointConstraint] = []
        
    def set_constraints(self, constraints: List[MultiPointConstraint]):
        """Update the active constraints"""
        self.constraints = constraints
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute guidance gradients for trajectory points.
        
        Args:
            x: Trajectory points [batch, time, state_dim]
            
        Returns:
            guidance: Guidance gradients [batch, time, state_dim]
        """
        if not self.constraints:
            return torch.zeros_like(x)
            
        guidance = torch.zeros_like(x)
        batch_size, n_steps = x.shape[:2]
        
        # Position coordinates
        pos = x[..., :2]
        
        for constraint in self.constraints:
            if not hasattr(constraint, 'radius_l'):
                continue
                
            for q, t_range, radius in zip(constraint.q_l, 
                                        constraint.t_range_l,
                                        constraint.radius_l):
                
                # Time window for this constraint
                t_start, t_end = t_range
                if t_start >= n_steps or t_end < 0:
                    continue
                    
                # Adjust time indices to valid range
                t_start = max(0, t_start)
                t_end = min(n_steps, t_end + 1)
                
                # Get positions in constraint time window
                pos_window = pos[:, t_start:t_end]
                
                # Compute distances to constraint point
                q_expanded = q.unsqueeze(0).unsqueeze(0)
                delta = pos_window - q_expanded
                distances = torch.norm(delta, dim=-1, keepdim=True)
                
                # Compute repulsion strength based on distance
                too_close = distances < (radius + self.safety_margin)
                repulsion = torch.where(
                    too_close,
                    self.repulsion_scale * (radius + self.safety_margin - distances) / (distances + 1e-6),
                    torch.zeros_like(distances)
                )
                
                # Apply repulsive gradients
                guidance[:, t_start:t_end, :2] += (
                    repulsion * delta / (distances + 1e-6)
                )
                
                # Path straightening between constraints
                if t_end - t_start > 2:
                    # Compute acceleration
                    pos_mid = pos_window[:, 1:-1]
                    pos_prev = pos_window[:, :-2]
                    pos_next = pos_window[:, 2:]
                    accel = pos_next - 2 * pos_mid + pos_prev
                    
                    # Apply smoothing gradients
                    smooth_grad = self.tension_scale * accel
                    guidance[:, t_start+1:t_end-1, :2] -= smooth_grad
        
        return self.scale * guidance
        
    def compute_violation_cost(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute constraint violation cost for a trajectory.
        
        Args:
            x: Trajectory points [batch, time, state_dim]
            
        Returns:
            cost: Constraint violation cost [batch]
        """
        if not self.constraints:
            return torch.zeros(x.shape[0], device=x.device)
            
        total_cost = torch.zeros(x.shape[0], device=x.device)
        pos = x[..., :2]
        
        for constraint in self.constraints:
            if not hasattr(constraint, 'radius_l'):
                continue
                
            for q, t_range, radius in zip(constraint.q_l, 
                                        constraint.t_range_l,
                                        constraint.radius_l):
                
                t_start, t_end = t_range
                if t_start >= x.shape[1] or t_end < 0:
                    continue
                    
                t_start = max(0, t_start)
                t_end = min(x.shape[1], t_end + 1)
                
                # Compute violations
                pos_window = pos[:, t_start:t_end]
                q_expanded = q.unsqueeze(0).unsqueeze(0)
                distances = torch.norm(pos_window - q_expanded, dim=-1)
                
                violations = torch.relu(radius - distances)
                total_cost += torch.sum(violations, dim=-1)
                
        return total_cost
