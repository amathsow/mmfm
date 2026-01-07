"""
Flow Matching Model for Trajectory Generation

This module implements the core Flow Matching model for robot trajectory generation.
Flow matching learns a vector field that transforms noise into smooth robot trajectories.
"""
import torch
import torch.nn as nn
import numpy as np
import einops
from copy import copy
from abc import ABC
from typing import Dict, Optional, List, Any

try:
    from torch_robotics.torch_utils.torch_timer import TimerCUDA
    TORCH_ROBOTICS_AVAILABLE = True
except ImportError:
    TORCH_ROBOTICS_AVAILABLE = False

try:
    from mmf.models.flow_matching.flow_matching_guides import (
        FlowMatchingGuideManager, 
        create_default_guide_manager
    )
    GUIDES_AVAILABLE = True
except ImportError:
    GUIDES_AVAILABLE = False

try:
    from torchdiffeq import odeint
    TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    TORCHDIFFEQ_AVAILABLE = False


def make_timesteps(batch_size, i, device):
    """
    Create timestep tensor for batch processing during training/inference.
    
    Used in: Training loop to create time embeddings for the neural network
    
    Args:
        batch_size: Number of trajectories in batch
        i: Current timestep index
        device: PyTorch device (CPU/GPU)
    
    Returns:
        Tensor of shape (batch_size,) with timestep values
    """
    t = torch.full((batch_size,), i, device=device, dtype=torch.long)
    return t


def pad_t_like_x(t, x):
    """
    Reshape time vector t by the number of dimensions of x.
    Following TorchCFM implementation.
    
    Parameters
    ----------
    t : Tensor, shape (bs,)
        Time values for each sample in batch
    x : Tensor, shape (bs, *dim)
        Data tensor (e.g., trajectories)
    
    Returns
    -------
    t : Tensor, shape (bs, 1, 1, ...) with (x.dim() - 1) ones
        Time values reshaped for broadcasting
        
    Example
    -------
    x: Tensor (bs, horizon, state_dim) -> shape (128, 64, 4)
    t: Tensor (bs,) -> shape (128,)
    pad_t_like_x(t, x): Tensor (bs, 1, 1) -> shape (128, 1, 1)
    """
    if isinstance(t, (float, int)):
        return t
    return t.reshape(-1, *([1] * (x.dim() - 1)))


def build_context(model, dataset, input_dict):
    """
    Build context information for conditioning the model during training.
    
    Used in: Training loop to provide environment and task information to the model
    
    Args:
        model: FlowMatchingModel instance
        dataset: Training dataset containing environment/task info
        input_dict: Dictionary with normalized data fields
    
    Returns:
        Dictionary with 'env' and 'tasks' context or None if no context model
    """
    context = None
    if model.context_model is not None:
        context = dict()
        
        # Environment context (obstacles, workspace layout)
        if hasattr(dataset, 'variable_environment') and dataset.variable_environment:
            if hasattr(dataset, 'field_key_env'):
                env_key = f'{dataset.field_key_env}_normalized'
                if env_key in input_dict:
                    context['env'] = input_dict[env_key]

        # Task context (goals, waypoints, task-specific info)
        if hasattr(dataset, 'field_key_task'):
            task_key = f'{dataset.field_key_task}_normalized'
            if task_key in input_dict:
                context['tasks'] = input_dict[task_key]
    return context


class FlowMatchingModel(nn.Module, ABC):
    """
    Core Flow Matching model for robot trajectory generation.
    
    This model learns a vector field that transforms noise into smooth robot trajectories.
    Unlike diffusion models, flow matching uses a continuous-time approach with ODEs.
    
    Used in:
    - Training: Learns to predict vector fields from trajectory data
    - Inference: Generates new trajectories by integrating the learned vector field
    - Multi-robot planning: Provides single-robot trajectories for CBS coordination
    
    Key concepts:
    - Vector field: Direction and magnitude of change at each point in trajectory space
    - Flow matching: Learning the optimal transport between noise and data distributions
    - ODE integration: Numerical methods to follow the vector field from noise to trajectory
    """

    def __init__(self,
                 model=None,                    # Neural network backbone (usually TemporalUNet)
                 n_flow_steps=25,              # Number of integration steps during inference
                 sigma_min=1e-4,               # Minimum noise level
                 loss_type='flow_matching',    # Type of loss function to use
                 context_model=None,           # Model for processing environment/task context
                 use_guidance=True,            # Whether to use physics-based guidance
                 guide_manager=None,           # Manager for physics guides
                 n_guide_steps=5,              # Number of guidance steps per integration step
                 guide_scale=1.0,              # Scaling factor for guidance gradients
                 start_guide_fraction=0.5,     # When to start applying guidance (0.8 = last 20% of flow)
                 lambda_smooth_train=0.05,     # Smoothness regularization weight during training (0.0 = disabled)
                 **kwargs):
        super().__init__()

        self.model = model  # Neural network that predicts vector field
        self.context_model = context_model  # Processes environment/task info
        self.n_flow_steps = n_flow_steps  # Integration steps for ODE solver

        self.state_dim = self.model.state_dim  # Dimension of robot state (position + velocity)
        self.sigma_min = sigma_min  # Minimum noise for numerical stability (inference)
        self.loss_type = loss_type  # Which loss function to use during training
        
        # Guidance parameters (physics-based corrections during inference)
        self.use_guidance = use_guidance
        self.guide_manager = guide_manager
        self.n_guide_steps = n_guide_steps
        self.guide_scale = guide_scale
        self.start_guide_fraction = start_guide_fraction
        
        # Training regularization
        self.lambda_smooth_train = lambda_smooth_train  # Smoothness loss weight during training
        
        # Numerical stability parameter (inference only)
        self.clip_magnitude = None  # Set via params.clip_vector_field_magnitude if needed
        
        # Available ODE integration methods
        # Novel: 'kar' (Kinematically-Anchored Residual) - exploits physics prior for speed
        base_methods = ['euler', 'kar', 'rk4', 'rkf45']
        torchdiffeq_methods = ['dopri5', 'dopri8', 'adaptive_heun', 'bosh3'] if TORCHDIFFEQ_AVAILABLE else []
        self.available_sampling_methods = base_methods + torchdiffeq_methods
        
        # KAR parameters (Kinematically-Anchored Residual)
        self.kar_dt_min_factor = 1.0      # Minimum dt = dt_base * factor
        self.kar_dt_max_factor = 4.0      # Maximum dt = dt_base * factor (for free space)
        self.kar_residual_threshold = 0.1 # Threshold to switch to fine stepping
        self.kar_skip_threshold = 0.02    # Below this, skip NN entirely

    @classmethod
    def get_available_sampling_methods(cls):
        """
        Get list of available ODE integration methods for inference.
        
        Used in: Inference scripts to choose integration method
        
        Returns:
            List of method names
            Novel: 'kar' - Kinematically-Anchored Residual (FAST, exploits physics prior)
            Standard: ['euler', 'rk4', 'rkf45']
            torchdiffeq (if installed): ['dopri5', 'dopri8', 'adaptive_heun', 'bosh3']
        """
        base_methods = ['euler', 'kar', 'rk4', 'rkf45']
        torchdiffeq_methods = ['dopri5', 'dopri8', 'adaptive_heun', 'bosh3'] if TORCHDIFFEQ_AVAILABLE else []
        return base_methods + torchdiffeq_methods

    def set_guide_manager(self, guide_manager):
        """
        Set the physics-based guidance system.
        
        Used in: Planner initialization to add collision avoidance and smoothness
        
        Args:
            guide_manager: FlowMatchingGuideManager with physics constraints
        """
        self.guide_manager = guide_manager
        if guide_manager is not None:
            self.use_guidance = True

    def disable_guidance(self):
        """
        Disable physics-based guidance system.
        
        Used in: Debugging or when you want pure neural network predictions
        """
        self.use_guidance = False
        self.guide_manager = None

    def forward(self, x, t, context=None):
        """
        Forward pass through the neural network.
        
        Used in: Training and inference to predict vector field
        
        Args:
            x: Current trajectory state [batch, horizon, state_dim]
            t: Current time in flow [batch]
            context: Environment/task information (optional)
        
        Returns:
            Predicted vector field [batch, horizon, state_dim]
        """
        return self.model(x, t, context=context)

    def predict_vector_field(self, x_t, t, context=None):
        """
        Predict the vector field at current time and state.
        
        Used in: ODE integration during INFERENCE only (not training)
        
        Args:
            x_t: Current trajectory [batch, horizon, state_dim]
            t: Current time [batch]
            context: Environment/task context
        
        Returns:
            Vector field (direction of change) [batch, horizon, state_dim]
        """
        v = self.forward(x_t, t, context=context)
        
        # Optional: Clip vector field magnitude for numerical stability during INFERENCE
        # Useful for small sigma_min or when model predicts very large velocities
        # NOTE: Only active during inference, never during training
        if self.clip_magnitude is not None:
            v_norm = torch.norm(v, dim=-1, keepdim=True)
            v = torch.where(v_norm > self.clip_magnitude, 
                           v * (self.clip_magnitude / (v_norm + 1e-8)), 
                           v)
        
        return v

    def _apply_hard_conditioning(self, x, hard_conds):
        
        if hard_conds is None:
            print(f"Hard conditions are None")
            return x
            
        for t_cond, value in hard_conds.items():
            if t_cond == -1:  # -1 means final timestep
                t_cond = x.shape[1] - 1
            if 0 <= t_cond < x.shape[1]:
                # Handle both batched [batch, state_dim] and unbatched [state_dim] values
                if value.ndim == 1:
                    x[:, t_cond] = value.expand(x.shape[0], -1)
                else:
                    x[:, t_cond] = value
        
        # Set angle (dx dy) to be in the direction of the position finite difference.
        # This ensures velocity is consistent with position changes (commented out in MMD too)
        # dir_finite_diff = x[:, 1:, 0:2] - x[:, 0:-1, 0:2]
        # x[:, 1:, 2:4] = dir_finite_diff / torch.norm(dir_finite_diff, dim=-1, keepdim=True)
        
        return x

    @torch.no_grad()
    def sample_trajectory(self, 
                         context=None,
                         hard_conds=None,
                         n_samples=1,
                         horizon=64,
                         sampling_method='euler'):
        """
        Generate trajectories by integrating the learned vector field.
        
        Used in: Inference to create robot trajectories from start to goal
        
        Args:
            context: Environment/task information
            hard_conds: Fixed waypoints {timestep: state} (e.g., {0: start, -1: goal})
            n_samples: Number of trajectories to generate
            horizon: Length of trajectories (number of waypoints)
            sampling_method: ODE integration method
                Custom: 'euler', 'rk4' (recommended), 'rkf45'
                torchdiffeq: 'dopri5', 'dopri8', 'adaptive_heun', 'bosh3'
        
        Returns:
            Generated trajectories [n_samples, horizon, state_dim]
        """
        
        device = next(self.parameters()).device
        
        # Start from random noise (this gets transformed into smooth trajectories)
        x = torch.randn(n_samples, horizon, self.state_dim, device=device)
        
        # Apply hard conditioning initially
        x = self._apply_hard_conditioning(x, hard_conds)
        
        # Choose ODE integration method
        if sampling_method == 'euler':
            return self._sample_with_euler(x, context, hard_conds)
        elif sampling_method == 'kar':
            return self._sample_with_kar(x, context, hard_conds)
        elif sampling_method == 'rk4':
            return self._sample_with_rk4(x, context, hard_conds)
        elif sampling_method == 'rkf45':
            return self._sample_with_rkf45(x, context, hard_conds)
        elif sampling_method in ['dopri5', 'dopri8', 'adaptive_heun', 'bosh3']:
            # Use torchdiffeq for these methods
            return self._sample_with_torchdiffeq(x, context, hard_conds, method=sampling_method)
        else:
            available = ', '.join(self.available_sampling_methods)
            raise ValueError(f"Unknown sampling method: {sampling_method}. Available: {available}")

    @torch.no_grad()
    def _sample_with_euler(self, x, context=None, hard_conds=None):
        """
        Euler method for ODE integration (first-order ODE solver).
        
        Used in: Fast inference when speed is more important than precision
        
        Args:
            x: Initial trajectory (noise) [batch, horizon, state_dim]
            context: Environment/task context
            hard_conds: Fixed waypoints to maintain
        
        Returns:
            Final trajectory after integration [batch, horizon, state_dim]
        """
        dt = 1.0 / self.n_flow_steps  # Time step size
        
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps  # Current time in [0,1]
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # Get vector field prediction from neural network
            v_pred = self.predict_vector_field(x, t_batch, context=context)
            
            # Euler integration step
            x = x + dt * v_pred
            
            # guidance
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
            
            # Re-apply hard conditioning AFTER guidance (preserve start/goal)
            x = self._apply_hard_conditioning(x, hard_conds)
        
        return x

    @torch.no_grad()
    def _sample_with_kar(self, x, context=None, hard_conds=None):
        """
        Kinematically-Anchored Residual (KAR) Sampling - Novel adaptive solver.
        
        Key Innovation:
        ---------------
        Standard FM: dx/dt = v_θ(x,t)                    [NN predicts everything]
        KAR-Flow:    dx/dt = u_kin(x,goal) + v_residual   [Physics + NN correction]
        
        where:
        - u_kin: Analytical kinematic prior (P-controller to goal) - FAST/FREE
        - v_residual = v_θ - u_kin: Learned correction for obstacles - EXPENSIVE
        
        Adaptive Integration:
        - FREE SPACE (small residual): Large steps, optionally skip NN
        - OBSTACLES (large residual): Small precise steps with full NN
        
        Speedup Mechanism:
        - Standard Euler: N steps × N NN calls
        - KAR: N steps but only ~N/3 NN calls (most in obstacle regions)
        
        This exploits the insight that in free space, simple physics suffices.
        The NN only needs to "correct" near obstacles or complex dynamics.
        
        Args:
            x: Initial trajectory (noise) [batch, horizon, state_dim]
            context: Environment/task context
            hard_conds: Fixed waypoints {timestep: state}
        
        Returns:
            Final trajectory [batch, horizon, state_dim]
        """
        # Extract goal from hard conditions
        goal_state = None
        if hard_conds is not None and -1 in hard_conds:
            goal_state = hard_conds[-1]
            if goal_state.ndim == 1:
                goal_state = goal_state.unsqueeze(0).expand(x.shape[0], -1)
        
        # KAR parameters
        dt_base = 1.0 / self.n_flow_steps
        dt_min = dt_base * self.kar_dt_min_factor
        dt_max = dt_base * self.kar_dt_max_factor
        residual_threshold = self.kar_residual_threshold
        skip_threshold = self.kar_skip_threshold
        
        # Kinematic prior: simple P-controller toward goal for each waypoint
        def get_kinematic_field(current_x, t_frac):
            """
            Analytical kinematic prior: interpolate toward goal.
            At t=0, we want noise. At t=1, we want goal.
            So u_kin = (1-t) * 0 + t * (goal - x) scaled appropriately.
            """
            if goal_state is None:
                return torch.zeros_like(current_x)
            
            # For trajectory: each waypoint should move toward goal
            # Scale by remaining time (more aggressive as t→1)
            batch, horizon, state_dim = current_x.shape
            
            # Goal attraction for position dimensions (first 2)
            u_kin = torch.zeros_like(current_x)
            
            # Final waypoint should reach goal
            goal_expanded = goal_state.unsqueeze(1).expand(-1, horizon, -1)
            
            # Linear interpolation target at time t
            # At t=0: target = start (from hard_conds[0])
            # At t=1: target = goal
            direction = goal_expanded - current_x
            
            # Kinematic prior: proportional to direction, scaled by (1-t) remaining
            # This gives the "expected" motion without obstacles
            remaining_time = max(1.0 - t_frac, 0.01)
            u_kin = direction / remaining_time
            
            return u_kin
        
        # State variables
        t = 0.0
        nn_calls = 0
        steps = 0
        v_residual_prev = None
        
        while t < 1.0 - 1e-6:
            t_batch = torch.full((x.shape[0],), t, device=x.device)
            
            # 1. Compute kinematic prior (FREE - no NN)
            u_kin = get_kinematic_field(x, t)
            
            # 2. Decide whether to query NN based on previous residual
            skip_nn = False
            if v_residual_prev is not None:
                prev_residual_mag = torch.norm(v_residual_prev, dim=-1).mean().item()
                if prev_residual_mag < skip_threshold and t < 0.5:
                    # Very low residual in early flow - skip NN, use kinematic only
                    skip_nn = True
            
            if skip_nn:
                # FREE SPACE MODE: Use kinematic prior only
                v_total = u_kin
                dt = min(dt_max, 1.0 - t)
            else:
                # Query neural network (EXPENSIVE)
                v_total = self.predict_vector_field(x, t_batch, context=context)
                nn_calls += 1
                
                # Compute residual: what is NN adding beyond simple physics?
                v_residual = v_total - u_kin
                v_residual_prev = v_residual
                
                # Compute residual magnitude (per-waypoint, averaged)
                residual_mag = torch.norm(v_residual, dim=-1).mean().item()
                
                # 3. Adaptive step size based on residual
                if residual_mag < residual_threshold:
                    # Low residual: take larger step (free space)
                    dt = min(dt_max, 1.0 - t)
                else:
                    # High residual: take smaller step (near obstacles)
                    dt = min(dt_min, 1.0 - t)
            
            # 4. Integration step
            x = x + dt * v_total
            t += dt
            steps += 1
            
            # 5. Apply guidance (after start_guide_fraction)
            if self.use_guidance and self.guide_manager is not None and t >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t, hard_conds)
            
            # 6. Re-apply hard conditioning
            x = self._apply_hard_conditioning(x, hard_conds)
        
        # Debug: print efficiency stats
        # print(f"KAR: {steps} steps, {nn_calls} NN calls ({100*nn_calls/max(steps,1):.0f}% utilization)")
        
        return x

    @torch.no_grad()
    def _sample_with_rk4(self, x, context=None, hard_conds=None):
        """
        4th-order Runge-Kutta method (higher accuracy but slower).
        
        Used in: High-quality inference when precision is important
        
        Args:
            x: Initial trajectory [batch, horizon, state_dim]
            context: Environment/task context
            hard_conds: Fixed waypoints
        
        Returns:
            Integrated trajectory [batch, horizon, state_dim]
        """
        dt = 1.0 / self.n_flow_steps
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # RK4 method: compute 4 slope estimates and combine them
            k1 = self.predict_vector_field(x, t_batch, context=context)
            k2 = self.predict_vector_field(x + 0.5 * dt * k1, t_batch + 0.5 * dt, context=context)
            k3 = self.predict_vector_field(x + 0.5 * dt * k2, t_batch + 0.5 * dt, context=context)
            k4 = self.predict_vector_field(x + dt * k3, t_batch + dt, context=context)
            
            # Weighted combination of slopes (RK4)
            x = x + dt * (k1 + 2*k2 + 2*k3 + k4) / 6.0
            
            # guidance
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
            
            # Re-apply hard conditioning AFTER guidance (preserve start/goal)
            x = self._apply_hard_conditioning(x, hard_conds)
        
        return x

    @torch.no_grad()
    def _sample_with_rkf45(self, x, context=None, hard_conds=None):
        """
        Fixed-step Cash-Karp RK45 implementation (4th/5th order pair).
        Uses Cash-Karp coefficients (see Press et al., Numerical Recipes).
        """
        dt = 1.0 / self.n_flow_steps

        # Cash-Karp coefficients
        a2, a3, a4, a5, a6 = 1/5.0, 3/10.0, 3/5.0, 1.0, 7/8.0
        b21 = 1/5.0
        b31, b32 = 3/40.0, 9/40.0
        b41, b42, b43 = 3/10.0, -9/10.0, 6/5.0
        b51, b52, b53, b54 = -11/54.0, 5/2.0, -70/27.0, 35/27.0
        b61, b62, b63, b64, b65 = 1631/55296.0, 175/512.0, 575/13824.0, 44275/110592.0, 253/4096.0

        c1 = 37/378.0
        c3 = 250/621.0
        c4 = 125/594.0
        c6 = 512/1771.0

        # 5th-order solution uses c_i; 4th-order uses an alternative set if you want an error estimate.
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)

            k1 = self.predict_vector_field(x, t_batch, context=context)
            k2 = self.predict_vector_field(x + dt * (b21 * k1), torch.full((x.shape[0],), t_current + a2*dt, device=x.device), context=context)
            k3 = self.predict_vector_field(x + dt * (b31 * k1 + b32 * k2), torch.full((x.shape[0],), t_current + a3*dt, device=x.device), context=context)
            k4 = self.predict_vector_field(x + dt * (b41 * k1 + b42 * k2 + b43 * k3), torch.full((x.shape[0],), t_current + a4*dt, device=x.device), context=context)
            k5 = self.predict_vector_field(x + dt * (b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4), torch.full((x.shape[0],), t_current + a5*dt, device=x.device), context=context)
            k6 = self.predict_vector_field(x + dt * (b61 * k1 + b62 * k2 + b63 * k3 + b64 * k4 + b65 * k5), torch.full((x.shape[0],), t_current + a6*dt, device=x.device), context=context)

            # 5th-order update (Cash-Karp)
            x = x + dt * (c1 * k1 + c3 * k3 + c4 * k4 + c6 * k6)

            # guidance (same behavior as RK4): apply when t_current >= start fraction
            t_next = (i + 1) / self.n_flow_steps
            if self.use_guidance and self.guide_manager is not None and t_next >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_next, hard_conds)

            # Re-apply hard conditioning AFTER guidance (preserve start/goal)
            x = self._apply_hard_conditioning(x, hard_conds)

        return x


    @torch.no_grad()
    def _sample_with_torchdiffeq(self, x, context=None, hard_conds=None, method='dopri5'):
        """
        Use torchdiffeq for adaptive ODE integration with state-of-the-art solvers.
        
        Supports:
        - dopri5: Dormand-Prince 5th order (default, recommended for most cases)
        - dopri8: Dormand-Prince 8th order (very high accuracy)
        - adaptive_heun: 2nd order adaptive Heun's method
        - bosh3: Bogacki-Shampine 3rd order
        
        Args:
            x: Initial state [batch, horizon, state_dim]
            context: Environment/task information
            hard_conds: Fixed waypoints
            method: torchdiffeq solver name
        
        Returns:
            Integrated trajectory [batch, horizon, state_dim]
        """
        if not TORCHDIFFEQ_AVAILABLE:
            raise ImportError("torchdiffeq is not installed. Install with: pip install torchdiffeq")
        
        # Store context and hard_conds for the ODE function
        self._temp_context = context
        self._temp_hard_conds = hard_conds
        
        # Define ODE function: dx/dt = f(t, x)
        def ode_func(t, x_flat):
            """
            ODE right-hand side for torchdiffeq.
            
            Args:
                t: Current time (scalar tensor)
                x_flat: Flattened state [batch * horizon * state_dim]
            
            Returns:
                dx/dt with same shape as x_flat
            """
            # Reshape to [batch, horizon, state_dim]
            batch_size, horizon, state_dim = self._temp_x_shape
            x = x_flat.reshape(batch_size, horizon, state_dim)
            
            # Create time batch
            t_batch = torch.full((batch_size,), t.item(), device=x.device)
            
            # Predict vector field and flatten for torchdiffeq
            dx_dt = self.predict_vector_field(x, t_batch, context=self._temp_context)
            return dx_dt.reshape(-1)
        
        # Store shape for reshaping inside ODE function
        self._temp_x_shape = x.shape
        
        # Get tolerance parameters from config (if available)
        try:
            from mmf.config import mmf_params as params
            rtol = params.torchdiffeq_rtol
            atol = params.torchdiffeq_atol
        except:
            rtol = 1e-5
            atol = 1e-7
        
        # To apply guidance during integration (matching Euler/RK4/RKF45 behavior),
        # we split the integration into n_flow_steps segments and apply guidance between them
        dt = 1.0 / self.n_flow_steps
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps
            t_next = (i + 1) / self.n_flow_steps
            
            # Flatten x for torchdiffeq
            x_flat = x.reshape(-1)
            
            # Integrate from t_current to t_next
            t_span = torch.tensor([t_current, t_next], device=x.device)
            solution = odeint(ode_func, x_flat, t_span, method=method, rtol=rtol, atol=atol)
            x_flat = solution[-1]  # State at t_next
            
            # Reshape back to [batch, horizon, state_dim]
            x = x_flat.reshape(self._temp_x_shape)
            
            # Apply iterative guidance (matching other integrators' behavior)
            if self.use_guidance and self.guide_manager is not None and t_next >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_next, hard_conds)
            
            # Apply hard conditioning after each step
            x = self._apply_hard_conditioning(x, hard_conds)

        # Clean up temporary storage
        del self._temp_context
        del self._temp_hard_conds
        del self._temp_x_shape
        
        return x

    def _apply_iterative_guidance(self, x, t_current, hard_conds):
        """
        Apply multiple guidance gradient steps (MMD-style iterative refinement).
        
        The guidance follows this pattern:
        ```python
        for _ in range(n_guide_steps):
            grad = guide(x)                    # Returns -grad (negative gradient for ascent)
            x = x + guide_scale * grad         # Scaled gradient ascent
            x = apply_hard_conditioning(x)     # Re-apply start/goal constraints
        ```
        
        Args:
            x: Current trajectories [batch, horizon, state_dim]
            t_current: Current flow time in [0, 1] (unused, kept for API compatibility)
            hard_conds: Hard conditioning constraints
        
        Returns:
            Refined trajectories after n_guide_steps gradient ascent steps
        """
        for _ in range(self.n_guide_steps):
            # Compute guidance gradient (returns -grad for ascent)
            # FlowMatchingGuideManager.forward() returns: grad = -1. * grad_cost
            grad = self.guide_manager(x)
            
            # Apply guidance with scaling factor
            # Since grad is already negated (-grad_cost), this is gradient ascent
            x = x + self.guide_scale * grad
            
            # Re-apply hard conditioning after each guidance step 
            x = self._apply_hard_conditioning(x, hard_conds)
        
        return x

    @torch.no_grad()
    def run_inference(self,
                     context=None,
                     hard_conds=None,
                     n_samples=1,
                     horizon=64,
                     return_chain=False,
                     sampling_method='rkf45'):
        
        
        hard_conds = copy(hard_conds) 
        context = copy(context) 
        
        # repeat hard conditions and contexts for n_samples
        for k, v in hard_conds.items():
            new_state = einops.repeat(v, 'd -> b d', b=n_samples)
            hard_conds[k] = new_state

        if context is not None:
            for k, v in context.items():
                context[k] = einops.repeat(v, 'd -> b d', b=n_samples)
        
        # Generate trajectories using flow matching
        trajectories = self.sample_trajectory(
            context=context,
            hard_conds=hard_conds,
            n_samples=n_samples,
            horizon=horizon,
            sampling_method=sampling_method
        )
        
        if return_chain:
            # Wrap in list for compatibility 
            return trajectories.unsqueeze(0)  # [1, n_samples, horizon, state_dim]
        else:
            return trajectories  # [n_samples, horizon, state_dim]

    def run_local_inference(self,
                           seed_trajectory_b,
                           context=None,
                           n_denoising_steps=20,
                           hard_conds=None,
                           n_samples=None,
                           return_chain=False):
        """
        Refine existing trajectories using local optimization.
        
        Used in: Multi-robot planning when CBS finds conflicts and needs trajectory refinement
        
        Args:
            seed_trajectory_b: Starting trajectory to refine [batch, horizon, state_dim]
            context: Environment/task context
            n_denoising_steps: Number of refinement steps (fewer than full generation)
            hard_conds: Constraints to maintain during refinement
            n_samples: Number of refined trajectories (defaults to batch size)
            return_chain: Whether to return intermediate steps
        
        Returns:
            Refined trajectories [batch, horizon, state_dim]
        """
        
        if n_samples is None:
            n_samples = seed_trajectory_b.shape[0]
        
        # Add small amount of noise to seed trajectory
        noise_level = 0.1
        x = seed_trajectory_b + noise_level * torch.randn_like(seed_trajectory_b)
        
        # Use fewer integration steps for local refinement
        dt = 1.0 / n_denoising_steps
        
        for i in range(n_denoising_steps):
            t_current = i / n_denoising_steps
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # Predict vector field
            v_pred = self.predict_vector_field(x, t_batch, context=context)
            
            # Apply guidance
            if self.use_guidance and self.guide_manager is not None:
                v_pred = self._apply_guidance(x, v_pred, t_current)
            
            # Integration step
            x = x + dt * v_pred
            
            # Maintain hard constraints
            if hard_conds is not None:
                for t_cond, value in hard_conds.items():
                    if t_cond == -1:
                        t_cond = x.shape[1] - 1
                    if 0 <= t_cond < x.shape[1]:
                        x[:, t_cond] = value.expand(x.shape[0], -1)
        
        if return_chain:
            return [x]
        else:
            return x

    def loss(self, input_dict, dataset):
        """
        Compute training loss for flow matching.
        
        Used in: Training loop to optimize the neural network
        
        Args:
            input_dict: Batch data with 'traj_normalized' and context
            dataset: Dataset object with environment/task information
        
        Returns:
            Scalar loss value for backpropagation
        """
        
        # Extract trajectory data and context
        traj_normalized = input_dict['traj_normalized']
        context = build_context(self, dataset, input_dict)
        
        # Choose loss function based on training configuration
        if self.loss_type == 'flow_matching':
            loss = self.compute_flow_matching_loss(traj_normalized, context)
        elif self.loss_type == 'optimal_transport':
            loss = self.compute_optimal_transport_loss(traj_normalized, context, input_dict.get('hard_conds'))
        elif self.loss_type == 'conditional_flow_matching':
            loss = self.compute_conditional_flow_matching_loss(traj_normalized, context, input_dict.get('hard_conds'))
        elif self.loss_type == 'rectified_flow':
            loss = self.compute_rectified_flow_loss(traj_normalized, context)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        # Return loss and info dict (as expected by loss wrapper)
        info = {
            'loss_type': self.loss_type,
            'loss_value': loss.item() if hasattr(loss, 'item') else float(loss)
        }
        
        return loss, info

    def compute_flow_matching_loss(self, x_1, context=None):
        """
        Standard flow matching loss (learns to match vector field).
        
        Used in: Basic training to learn trajectory generation
        
        Args:
            x_1: Target trajectories from dataset [batch, horizon, state_dim]
            context: Environment/task context
        
        Returns:
            MSE loss between predicted and true vector field
        """
        batch_size = x_1.shape[0]
        device = x_1.device
        
        # Sample random time points for training
        t = torch.rand(batch_size, device=device)
        
        # Sample noise (starting point of flow)
        x_0 = torch.randn_like(x_1)
        
        # LINEAR INTERPOLATION: Core of flow matching - interpolate between noise and data
        # At t=0: x_t = x_0 (pure noise), At t=1: x_t = x_1 (real data)
        x_t = (1 - t.view(-1, 1, 1)) * x_0 + t.view(-1, 1, 1) * x_1
        
        # True vector field (derivative of linear interpolation)
        # This is the direction we want to learn: from noise to data
        u_t = x_1 - x_0
        
        # Neural network prediction
        v_pred = self.predict_vector_field(x_t, t, context=context)
        
        # Mean squared error loss
        loss = torch.mean((v_pred - u_t) ** 2)
        
        return loss

    def compute_optimal_transport_loss(self, x_1, context=None, hard_conds=None):
        """
        Optimal transport flow matching loss (learns straight-line paths).
        
        Can optionally include smoothness regularization if lambda_smooth_train > 0.
        
        Follows MMD's pattern: apply hard conditioning to both noisy input and prediction.
        
        Used in: Training for more direct, efficient trajectories
        
        Args:
            x_1: Target trajectories [batch, horizon, state_dim]
            context: Environment/task context
            hard_conds: Hard constraints to respect during training (dict: {timestep: value})
        
        Returns:
            Loss that encourages straight-line optimal transport paths
        """
        batch_size = x_1.shape[0]
        device = x_1.device
        
        # Sample random time
        t = torch.rand(batch_size, device=device)
        
        # Sample noise from standard normal distribution
        x_0 = torch.randn_like(x_1)
        
        # OPTIMAL TRANSPORT CONDITIONAL FLOW MATCHING (OT-CFM) with optional noise
        # Following TorchCFM: x_t = mu_t + sigma_t * epsilon
        # where mu_t = (1-t)*x_0 + t*x_1 (straight-line interpolation)
        
        # Compute mean of the probability path
        t_expanded = pad_t_like_x(t, x_1)
        mu_t = (1 - t_expanded) * x_0 + t_expanded * x_1
        
        # Standard OT-CFM: x_t = mu_t (deterministic interpolation)
        x_t = mu_t
        
        # Apply hard conditioning to interpolated trajectory 
        x_t = self._apply_hard_conditioning(x_t, hard_conds)
        
        # True vector field (constant velocity along straight line)
        u_t = x_1 - x_0
        
        # Predicted vector field
        v_pred = self.predict_vector_field(x_t, t, context=context)
        
        # Apply hard conditioning to prediction 
        # Note: This ensures the model respects boundary conditions
        #v_pred = self._apply_hard_conditioning(v_pred, hard_conds)
        
        # MSE loss (main OT objective)
        loss_ot = torch.mean((v_pred - u_t) ** 2)
        
        # Optional: Add smoothness regularization during training
        if hasattr(self, 'lambda_smooth_train') and self.lambda_smooth_train > 0:
            # Smoothness loss on the interpolated trajectories x_t
            # x_t has shape [batch, horizon, state_dim]
            # For state_dim = 4 (pos_x, pos_y, vel_x, vel_y), velocity is last 2 dims
            
            if self.state_dim == 4:  # 2D planar robot with velocity
                vel_t = x_t[:, :, 2:]  # [batch, horizon, 2]
            elif self.state_dim == 6:  # 3D robot with velocity
                vel_t = x_t[:, :, 3:]  # [batch, horizon, 3]
            else:
                # General case: assume second half is velocity
                vel_t = x_t[:, :, self.state_dim // 2:]
            
            # Acceleration = change in velocity
            acc_t = torch.diff(vel_t, dim=1)  # [batch, horizon-1, vel_dim]
            
            # Smoothness loss: minimize acceleration magnitude
            loss_smooth = torch.mean(torch.linalg.norm(acc_t, dim=-1))
            
            # Combined loss
            loss = loss_ot + self.lambda_smooth_train * loss_smooth
            
            # Debug logging (only occasionally to avoid spam)
            if torch.rand(1).item() < 0.001:  # Log 0.1% of batches
                print(f"[Smoothness Training] loss_ot={loss_ot.item():.4f}, loss_smooth={loss_smooth.item():.6f}, "
                      f"weighted_smooth={self.lambda_smooth_train * loss_smooth.item():.4f}, total={loss.item():.4f}")
        else:
            loss = loss_ot
        
        return loss

    def compute_conditional_flow_matching_loss(self, x_1, context=None, hard_conds=None):
        """
        Conditional flow matching loss (same as optimal transport).
        
        Used in: Training with boundary conditions (start/goal constraints)
        
        Args:
            x_1: Target trajectories [batch, horizon, state_dim]
            context: Environment/task context
            hard_conds: Boundary conditions to enforce
        
        Returns:
            Loss for conditional flow matching
        """
        return self.compute_optimal_transport_loss(x_1, context, hard_conds)

    def compute_rectified_flow_loss(self, x_1, context=None):
        """
        Rectified flow loss (encourages straighter paths).
        
        Used in: Advanced training to learn more direct trajectories
        
        Args:
            x_1: Target trajectories [batch, horizon, state_dim]
            context: Environment/task context
        
        Returns:
            Loss with regularization for straight paths
        """
        batch_size = x_1.shape[0]
        device = x_1.device
        
        # Sample random time
        t = torch.rand(batch_size, device=device)
        
        # Use noise as starting point (could use previous model's output for true rectification)
        with torch.no_grad():
            x_0 = torch.randn_like(x_1)
        
        # LINEAR INTERPOLATION: Rectified flow path (learning straighter trajectories)
        # Goal is to make the flow as straight as possible
        x_t = (1 - t.view(-1, 1, 1)) * x_0 + t.view(-1, 1, 1) * x_1
        
        # Rectified vector field (straight line)
        u_t = x_1 - x_0
        
        # Predicted vector field
        v_pred = self.predict_vector_field(x_t, t, context=context)
        
        # MSE loss
        mse_loss = torch.mean((v_pred - u_t) ** 2)
        
        # Regularization term to encourage straight paths
        straightness_reg = torch.mean(torch.var(v_pred, dim=1))
        
        # Combined loss
        loss = mse_loss + 0.1 * straightness_reg
        
        return loss 

    @torch.no_grad()
    def warmup(self, horizon=64, device='cuda'):
        """
        Run a dummy forward pass to warm up TorchDynamo / cudnn / compile caches.
        """
        shape = (2, horizon, self.state_dim)
        x = torch.randn(shape, device=device)
        t = make_timesteps(2, 1, device)
        _ = self.model(x, t, context=None)  # run one forward to build graph