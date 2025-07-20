"""
Adaptive ODE Solver for Flow Matching
Provides sophisticated integration methods with adaptive step sizing
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Callable, Tuple, Dict, Any

try:
    from torchdiffeq import odeint, odeint_adjoint
    TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    TORCHDIFFEQ_AVAILABLE = False
    print("Warning: torchdiffeq not available. Using manual adaptive methods.")


class AdaptiveODEFunc(nn.Module):
    """
    ODE function wrapper for Flow Matching with adaptive integration
    """
    
    def __init__(self, model, context=None, hard_conds=None):
        super().__init__()
        self.model = model
        self.context = context
        self.hard_conds = hard_conds
        
    def forward(self, t, x):
        """
        Evaluate the vector field at time t and state x
        
        Args:
            t: Time tensor [1] or scalar
            x: State tensor [batch, horizon, state_dim]
            
        Returns:
            Vector field dx/dt
        """
        # Ensure t is properly shaped for the model
        if t.dim() == 0:
            t = t.unsqueeze(0)
        
        batch_size = x.shape[0]
        t_batch = t.expand(batch_size)
        
        # Predict velocity field
        v_t = self.model.predict_vector_field(x, t_batch, self.context)
        
        # Apply hard conditioning constraints
        if self.hard_conds is not None:
            # For hard conditioning, we need to project the velocity
            # to maintain constraints at fixed time points
            v_t = self._apply_hard_conditioning_to_velocity(v_t, x, t_batch)
        
        return v_t
    
    def _apply_hard_conditioning_to_velocity(self, v_t, x, t_batch):
        """
        Apply hard conditioning to velocity field to maintain constraints
        """
        if self.hard_conds is None:
            return v_t
        
        # For hard conditioning at specific time points, we need to
        # modify the velocity to maintain the constraints
        modified_v = v_t.clone()
        
        # This is a simplified approach - in practice, you might want
        # more sophisticated constraint handling
        for t_idx, target_state in self.hard_conds.items():
            # Convert relative time index to absolute time
            if t_idx == 0:  # Start condition
                time_threshold = 0.1
            elif t_idx == -1:  # End condition
                time_threshold = 0.9
            else:
                time_threshold = t_idx / (x.shape[1] - 1)
            
            # Apply conditioning when close to constraint time
            mask = torch.abs(t_batch - time_threshold) < 0.05
            if mask.any():
                if isinstance(target_state, torch.Tensor):
                    # Zero out velocity at constrained positions
                    modified_v[mask, t_idx] = 0.0
        
        return modified_v


class AdaptiveODESolver:
    """
    Adaptive ODE solver for Flow Matching with multiple integration methods
    """
    
    def __init__(self, 
                 method: str = 'dopri5',
                 rtol: float = 1e-5,
                 atol: float = 1e-7,
                 max_steps: int = 1000,
                 use_adjoint: bool = False,
                 fallback_method: str = 'rk4'):
        """
        Initialize adaptive ODE solver
        
        Args:
            method: Integration method ('dopri5', 'rk4', 'euler', 'adaptive_heun')
            rtol: Relative tolerance for adaptive methods
            atol: Absolute tolerance for adaptive methods
            max_steps: Maximum number of integration steps
            use_adjoint: Whether to use adjoint method for gradients
            fallback_method: Fallback method if torchdiffeq not available
        """
        self.method = method
        self.rtol = rtol
        self.atol = atol
        self.max_steps = max_steps
        self.use_adjoint = use_adjoint
        self.fallback_method = fallback_method
        
        # Check method availability
        if method in ['dopri5', 'rk4', 'euler'] and not TORCHDIFFEQ_AVAILABLE:
            print(f"Warning: {method} requires torchdiffeq. Falling back to {fallback_method}")
            self.method = fallback_method
    
    def solve(self, 
              model, 
              x0: torch.Tensor, 
              t_span: torch.Tensor,
              context: Optional[Dict] = None,
              hard_conds: Optional[Dict] = None,
              return_intermediate: bool = False) -> torch.Tensor:
        """
        Solve the ODE from x0 over time span t_span
        
        Args:
            model: Flow matching model
            x0: Initial state [batch, horizon, state_dim]
            t_span: Time points to evaluate at [n_times]
            context: Optional context information
            hard_conds: Hard conditioning constraints
            return_intermediate: Whether to return intermediate states
            
        Returns:
            Solution tensor [n_times, batch, horizon, state_dim] or [batch, horizon, state_dim]
        """
        if self.method in ['dopri5', 'rk4', 'euler'] and TORCHDIFFEQ_AVAILABLE:
            return self._solve_torchdiffeq(model, x0, t_span, context, hard_conds, return_intermediate)
        else:
            return self._solve_manual(model, x0, t_span, context, hard_conds, return_intermediate)
    
    def _solve_torchdiffeq(self, model, x0, t_span, context, hard_conds, return_intermediate):
        """Solve using torchdiffeq library"""
        ode_func = AdaptiveODEFunc(model, context, hard_conds)
        
        # Choose integration method
        if self.use_adjoint:
            solver = odeint_adjoint
        else:
            solver = odeint
        
        # Solve ODE
        solution = solver(
            ode_func,
            x0,
            t_span,
            method=self.method,
            rtol=self.rtol,
            atol=self.atol,
            options={'max_num_steps': self.max_steps}
        )
        
        if return_intermediate:
            return solution  # [n_times, batch, horizon, state_dim]
        else:
            return solution[-1]  # [batch, horizon, state_dim]
    
    def _solve_manual(self, model, x0, t_span, context, hard_conds, return_intermediate):
        """Solve using manual adaptive methods"""
        if self.fallback_method == 'adaptive_heun':
            return self._adaptive_heun(model, x0, t_span, context, hard_conds, return_intermediate)
        elif self.fallback_method == 'rk4':
            return self._rk4_manual(model, x0, t_span, context, hard_conds, return_intermediate)
        else:
            return self._euler_manual(model, x0, t_span, context, hard_conds, return_intermediate)
    
    def _adaptive_heun(self, model, x0, t_span, context, hard_conds, return_intermediate):
        """
        Adaptive Heun's method with error control
        """
        device = x0.device
        batch_size = x0.shape[0]
        
        # Initialize
        x = x0.clone()
        t_current = t_span[0]
        t_end = t_span[-1]
        
        solutions = [x.clone()] if return_intermediate else []
        
        # Adaptive step size parameters
        h = (t_end - t_current) / 50  # Initial step size
        h_min = 1e-6
        h_max = (t_end - t_current) / 10
        
        target_times = t_span[1:] if return_intermediate else [t_end]
        target_idx = 0
        
        while t_current < t_end and target_idx < len(target_times):
            target_time = target_times[target_idx]
            
            # Adjust step size to hit target time
            if t_current + h > target_time:
                h = target_time - t_current
            
            # Heun's method with error estimation
            t_batch = torch.full((batch_size,), t_current, device=device)
            k1 = model.predict_vector_field(x, t_batch, context)
            
            # Predictor step
            x_pred = x + h * k1
            
            # Apply hard conditioning
            if hard_conds is not None:
                x_pred = model.apply_hard_conditioning(x_pred, hard_conds)
            
            # Corrector step
            t_batch_next = torch.full((batch_size,), t_current + h, device=device)
            k2 = model.predict_vector_field(x_pred, t_batch_next, context)
            
            # Heun's update
            x_new = x + h * (k1 + k2) / 2
            
            # Apply hard conditioning
            if hard_conds is not None:
                x_new = model.apply_hard_conditioning(x_new, hard_conds)
            
            # Error estimation (simplified)
            error = torch.norm(h * (k2 - k1) / 2, dim=(-2, -1)).mean()
            
            # Adaptive step size control
            if error < self.atol or h <= h_min:
                # Accept step
                x = x_new
                t_current += h
                
                # Check if we've reached target time
                if abs(t_current - target_time) < 1e-6:
                    if return_intermediate:
                        solutions.append(x.clone())
                    target_idx += 1
                
                # Increase step size if error is small
                if error < self.atol / 10:
                    h = min(h * 1.5, h_max)
            else:
                # Reject step and reduce step size
                h = max(h * 0.5, h_min)
        
        if return_intermediate:
            return torch.stack(solutions, dim=0)
        else:
            return x
    
    def _rk4_manual(self, model, x0, t_span, context, hard_conds, return_intermediate):
        """Manual RK4 implementation"""
        device = x0.device
        batch_size = x0.shape[0]
        
        x = x0.clone()
        solutions = [x.clone()] if return_intermediate else []
        
        for i in range(len(t_span) - 1):
            t_current = t_span[i]
            t_next = t_span[i + 1]
            h = t_next - t_current
            
            # RK4 steps
            t_batch = torch.full((batch_size,), t_current, device=device)
            k1 = model.predict_vector_field(x, t_batch, context)
            
            x_k2 = x + h * k1 / 2
            if hard_conds is not None:
                x_k2 = model.apply_hard_conditioning(x_k2, hard_conds)
            t_batch_mid = torch.full((batch_size,), t_current + h/2, device=device)
            k2 = model.predict_vector_field(x_k2, t_batch_mid, context)
            
            x_k3 = x + h * k2 / 2
            if hard_conds is not None:
                x_k3 = model.apply_hard_conditioning(x_k3, hard_conds)
            k3 = model.predict_vector_field(x_k3, t_batch_mid, context)
            
            x_k4 = x + h * k3
            if hard_conds is not None:
                x_k4 = model.apply_hard_conditioning(x_k4, hard_conds)
            t_batch_next = torch.full((batch_size,), t_next, device=device)
            k4 = model.predict_vector_field(x_k4, t_batch_next, context)
            
            # RK4 update
            x = x + h * (k1 + 2*k2 + 2*k3 + k4) / 6
            
            # Apply hard conditioning
            if hard_conds is not None:
                x = model.apply_hard_conditioning(x, hard_conds)
            
            if return_intermediate:
                solutions.append(x.clone())
        
        if return_intermediate:
            return torch.stack(solutions, dim=0)
        else:
            return x
    
    def _euler_manual(self, model, x0, t_span, context, hard_conds, return_intermediate):
        """Manual Euler method implementation"""
        device = x0.device
        batch_size = x0.shape[0]
        
        x = x0.clone()
        solutions = [x.clone()] if return_intermediate else []
        
        for i in range(len(t_span) - 1):
            t_current = t_span[i]
            t_next = t_span[i + 1]
            h = t_next - t_current
            
            t_batch = torch.full((batch_size,), t_current, device=device)
            v_t = model.predict_vector_field(x, t_batch, context)
            
            x = x + h * v_t
            
            # Apply hard conditioning
            if hard_conds is not None:
                x = model.apply_hard_conditioning(x, hard_conds)
            
            if return_intermediate:
                solutions.append(x.clone())
        
        if return_intermediate:
            return torch.stack(solutions, dim=0)
        else:
            return x


def create_adaptive_solver(config: Dict[str, Any]) -> AdaptiveODESolver:
    """
    Create an adaptive ODE solver from configuration
    
    Args:
        config: Configuration dictionary with solver parameters
        
    Returns:
        Configured AdaptiveODESolver instance
    """
    return AdaptiveODESolver(
        method=config.get('method', 'dopri5'),
        rtol=config.get('rtol', 1e-5),
        atol=config.get('atol', 1e-7),
        max_steps=config.get('max_steps', 1000),
        use_adjoint=config.get('use_adjoint', False),
        fallback_method=config.get('fallback_method', 'adaptive_heun')
    ) 