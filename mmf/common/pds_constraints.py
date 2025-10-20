"""
Projected Dynamical System (PDS) constraints for FM-MMP.
Implements constraint representation and projection operators.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple
from abc import ABC, abstractmethod


class PDSConstraint(ABC):
    """Base class for PDS constraints g(x) >= 0"""
    
    @abstractmethod
    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate constraint value g(x)"""
        pass
    
    @abstractmethod
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Compute constraint gradient ∇g(x)"""
        pass
    
    def is_active(self, x: torch.Tensor, tol: float = 1e-3) -> torch.Tensor:
        """Check if constraint is active (g(x) < tol)"""
        return self.evaluate(x) < tol
    
    def project_velocity(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Project velocity v onto tangent cone at x"""
        if not self.is_active(x).any():
            return v
        
        g = self.gradient(x)
        # Project: v_proj = v - min(0, g^T v) / ||g||^2 * g
        g_norm_sq = (g * g).sum(dim=-1, keepdim=True) + 1e-8
        violation = torch.minimum(torch.zeros_like(g_norm_sq), (g * v).sum(dim=-1, keepdim=True))
        v_proj = v - (violation / g_norm_sq) * g
        return v_proj


class LinearConstraint(PDSConstraint):
    """Linear constraint: a^T x - b >= 0"""
    
    def __init__(self, a: torch.Tensor, b: torch.Tensor):
        self.a = a  # Normal vector
        self.b = b  # Offset
    
    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Compute a^T x - b"""
        return (x @ self.a.T) - self.b
    
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient is constant: a"""
        return self.a.expand_as(x)


class CircleAvoidanceConstraint(PDSConstraint):
    """Constraint to avoid circular obstacle: ||x - center||^2 - r^2 >= 0"""
    
    def __init__(self, center: torch.Tensor, radius: float):
        self.center = center
        self.radius = radius
    
    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ||x - center||^2 - r^2"""
        diff = x[..., :2] - self.center[..., :2]
        return (diff * diff).sum(dim=-1) - self.radius ** 2
    
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient: 2(x - center)"""
        grad = torch.zeros_like(x)
        grad[..., :2] = 2 * (x[..., :2] - self.center[..., :2])
        return grad


class LocalRobotAvoidanceConstraint(PDSConstraint):
    """Local constraint to avoid another robot's current position + immediate next step"""
    
    def __init__(self, current_pos: torch.Tensor, next_pos: torch.Tensor, safety_radius: float):
        self.current_pos = current_pos[:2]  # [2] - current position
        self.next_pos = next_pos[:2] if next_pos is not None else current_pos[:2]  # [2] - next position
        self.safety_radius = safety_radius
        
        # Create expanded safety zone around the line segment current->next
        self.center = (self.current_pos + self.next_pos) / 2
        self.segment_length = torch.norm(self.next_pos - self.current_pos)
        # Inflate radius to cover the movement
        self.effective_radius = safety_radius + self.segment_length / 2
    
    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate constraint: distance to expanded safety zone"""
        diff = x[..., :2] - self.center
        return (diff * diff).sum(dim=-1) - self.effective_radius ** 2
    
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient: 2(x - center)"""
        grad = torch.zeros_like(x)
        grad[..., :2] = 2 * (x[..., :2] - self.center)
        return grad


class RobotAvoidanceConstraint(PDSConstraint):
    """Time-varying constraint to avoid another robot's trajectory"""
    
    def __init__(self, other_trajectory: torch.Tensor, safety_radius: float):
        self.other_trajectory = other_trajectory  # (H, D) trajectory
        self.safety_radius = safety_radius
        self.H = other_trajectory.shape[0]
    
    def get_other_position_at_time(self, t_idx: int) -> torch.Tensor:
        """Get other robot's position at discrete time index"""
        t_idx = min(max(0, t_idx), self.H - 1)
        return self.other_trajectory[t_idx, :2]
    
    def evaluate_at_time(self, x: torch.Tensor, t_idx: int) -> torch.Tensor:
        """Evaluate constraint at specific time"""
        other_pos = self.get_other_position_at_time(t_idx)
        diff = x[..., :2] - other_pos
        return (diff * diff).sum(dim=-1) - self.safety_radius ** 2
    
    def gradient_at_time(self, x: torch.Tensor, t_idx: int) -> torch.Tensor:
        """Gradient at specific time"""
        other_pos = self.get_other_position_at_time(t_idx)
        grad = torch.zeros_like(x)
        grad[..., :2] = 2 * (x[..., :2] - other_pos)
        return grad
    
    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """For compatibility - evaluates at t=0"""
        return self.evaluate_at_time(x, 0)
    
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """For compatibility - gradient at t=0"""
        return self.gradient_at_time(x, 0)


class VelocityLimitConstraint(PDSConstraint):
    """Constraint on maximum velocity: v_max^2 - ||v||^2 >= 0"""
    
    def __init__(self, v_max: float):
        self.v_max = v_max
    
    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Check velocity magnitude"""
        if x.shape[-1] >= 4:  # Has velocity components
            vel = x[..., 2:4]
            return self.v_max ** 2 - (vel * vel).sum(dim=-1)
        return torch.ones(x.shape[:-1], device=x.device)  # No velocity, always satisfied
    
    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient w.r.t velocity components"""
        grad = torch.zeros_like(x)
        if x.shape[-1] >= 4:
            grad[..., 2:4] = -2 * x[..., 2:4]
        return grad


class FeasibleSet:
    """Represents the feasible set F as a collection of constraints"""
    
    def __init__(self, constraints: List[PDSConstraint] = None):
        self.constraints = constraints or []
        self.time_varying_constraints = []
    
    def add_constraint(self, constraint: PDSConstraint):
        """Add a constraint to the feasible set"""
        self.constraints.append(constraint)
    
    def add_time_varying_constraint(self, constraint: RobotAvoidanceConstraint):
        """Add a time-varying constraint (e.g., robot avoidance)"""
        self.time_varying_constraints.append(constraint)
    
    def get_active_constraints(self, x: torch.Tensor, t_idx: int = 0, tol: float = 1e-3) -> List[PDSConstraint]:
        """Get all active constraints at point x and time t_idx"""
        active = []
        
        # Check static constraints
        for c in self.constraints:
            if c.is_active(x, tol).any():
                active.append(c)
        
        # Check time-varying constraints
        for c in self.time_varying_constraints:
            constraint_values = c.evaluate_at_time(x, t_idx)
            # Check if any sample in batch violates constraint
            if (constraint_values < tol).any():
                # Create a temporary static constraint for this time
                center = c.get_other_position_at_time(t_idx)
                active.append(CircleAvoidanceConstraint(
                    center.unsqueeze(0).expand_as(x[..., :2]),
                    c.safety_radius
                ))
        
        return active
    
    def project_velocity(self, x: torch.Tensor, v: torch.Tensor, t_idx: int = 0) -> torch.Tensor:
        """
        Project velocity onto tangent cone of feasible set.
        Uses iterative projection for multiple constraints.
        """
        active_constraints = self.get_active_constraints(x, t_idx)
        
        if len(active_constraints) == 0:
            return v
        
        # Debug: log active constraints
        if hasattr(self, '_debug_counter'):
            self._debug_counter += 1
            if self._debug_counter % 100 == 0:
                print(f"[PDS] t_idx={t_idx}, {len(active_constraints)} active constraints")
        else:
            self._debug_counter = 0
        
        # For single constraint: analytical projection
        if len(active_constraints) == 1:
            return active_constraints[0].project_velocity(x, v)
        
        # For multiple constraints: Use priority-based projection (PIBT-style)
        # Instead of trying to satisfy all constraints simultaneously,
        # prioritize the most violated constraint to avoid convergence issues
        v_proj = v.clone()
        
        # Find the most violated constraint
        max_violation = -float('inf')
        most_violated_constraint = None
        
        for c in active_constraints:
            constraint_value = c.evaluate(x)
            # More negative = more violated
            if hasattr(constraint_value, 'min'):
                violation = constraint_value.min().item()
            else:
                violation = constraint_value.item()
            
            if violation < max_violation:
                max_violation = violation
                most_violated_constraint = c
        
        # Project only against the most violated constraint
        if most_violated_constraint is not None:
            v_proj = most_violated_constraint.project_velocity(x, v_proj)
        
        return v_proj


def create_local_robot_feasible_set(
    robot_radius: float,
    env_obstacles: Optional[List[Tuple[torch.Tensor, float]]] = None,
    other_current_positions: Optional[List[torch.Tensor]] = None,
    v_max: Optional[float] = None
) -> FeasibleSet:
    """
    Create a feasible set for a robot using LOCAL constraints only.
    This avoids the multi-constraint projection issues by using immediate positions only.
    
    Args:
        robot_radius: Radius of the robot
        env_obstacles: List of (center, radius) tuples for static obstacles
        other_current_positions: List of other robots' CURRENT positions only
        v_max: Maximum velocity limit
    
    Returns:
        FeasibleSet with local constraints only
    """
    feasible_set = FeasibleSet()
    
    # Add static obstacle constraints
    if env_obstacles:
        for center, obs_radius in env_obstacles:
            feasible_set.add_constraint(
                CircleAvoidanceConstraint(center, obs_radius + robot_radius)
            )
    
    # Add LOCAL robot avoidance constraints (current positions only)
    if other_current_positions:
        from mmf.config.mmf_params import MMFParams as params
        safety_radius = params.vertex_constraint_radius
        print(f"[PDS Local] Adding {len(other_current_positions)} local robot constraints with radius {safety_radius:.3f}")
        
        for pos in other_current_positions:
            feasible_set.add_constraint(
                LocalRobotAvoidanceConstraint(pos, pos, safety_radius)  # current=next for static
            )
    
    # Add velocity constraint
    if v_max:
        feasible_set.add_constraint(VelocityLimitConstraint(v_max))
    
    return feasible_set


def create_robot_feasible_set(
    robot_radius: float,
    env_obstacles: Optional[List[Tuple[torch.Tensor, float]]] = None,
    other_trajectories: Optional[List[torch.Tensor]] = None,
    v_max: Optional[float] = None
) -> FeasibleSet:
    """
    Create a feasible set for a robot given environment and other robots.
    
    Args:
        robot_radius: Radius of the robot
        env_obstacles: List of (center, radius) tuples for static obstacles
        other_trajectories: List of other robots' trajectories to avoid
        v_max: Maximum velocity limit
    
    Returns:
        FeasibleSet with all constraints
    """
    feasible_set = FeasibleSet()
    
    # Add static obstacle constraints
    if env_obstacles:
        for center, obs_radius in env_obstacles:
            feasible_set.add_constraint(
                CircleAvoidanceConstraint(center, obs_radius + robot_radius)
            )
    
    # Add robot avoidance constraints
    if other_trajectories:
        from mmf.config.mmf_params import MMFParams as params
        safety_radius = params.vertex_constraint_radius
        print(f"[PDS] Adding {len(other_trajectories)} robot avoidance constraints with radius {safety_radius:.3f}")
        for traj in other_trajectories:
            feasible_set.add_time_varying_constraint(
                RobotAvoidanceConstraint(traj, safety_radius)
            )
    
    # Add velocity constraint
    if v_max:
        feasible_set.add_constraint(VelocityLimitConstraint(v_max))
    
    return feasible_set
