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
                 n_guide_steps=2,              # Number of guidance steps per integration step
                 guide_scale=1.0,              # Scaling factor for guidance gradients
                 start_guide_fraction=0.8,     # When to start applying guidance (0.8 = last 20% of flow)
                 **kwargs):
        super().__init__()

        self.model = model  # Neural network that predicts vector field
        self.context_model = context_model  # Processes environment/task info
        self.n_flow_steps = n_flow_steps  # Integration steps for ODE solver

        self.state_dim = self.model.state_dim  # Dimension of robot state (position + velocity)
        self.sigma_min = sigma_min  # Minimum noise for numerical stability
        self.loss_type = loss_type  # Which loss function to use during training
        
        # Guidance parameters (physics-based corrections during inference)
        self.use_guidance = use_guidance
        self.guide_manager = guide_manager
        self.n_guide_steps = n_guide_steps
        self.guide_scale = guide_scale
        self.start_guide_fraction = start_guide_fraction
        
        # Numerical stability parameter (inference only)
        self.clip_magnitude = None  # Set via params.clip_vector_field_magnitude if needed
        
        # Available ODE integration methods
        base_methods = ['euler', 'rk4', 'rkf45']
        torchdiffeq_methods = ['dopri5', 'dopri8', 'adaptive_heun', 'bosh3'] if TORCHDIFFEQ_AVAILABLE else []
        self.available_sampling_methods = base_methods + torchdiffeq_methods

    @classmethod
    def get_available_sampling_methods(cls):
        """
        Get list of available ODE integration methods for inference.
        
        Used in: Inference scripts to choose integration method
        
        Returns:
            List of method names
            Custom: ['euler', 'rk4', 'rkf45']
            torchdiffeq (if installed): ['dopri5', 'dopri8', 'adaptive_heun', 'bosh3']
        """
        base_methods = ['euler', 'rk4', 'rkf45']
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
        Euler method for ODE integration (first-order, fast but less accurate).
        
        Used in: Fast inference when speed is more important than precision
        
        Args:
            x: Initial trajectory (noise) [batch, horizon, state_dim]
            context: Environment/task context
            hard_conds: Fixed waypoints to maintain
        
        Returns:
            Final trajectory after integration [batch, horizon, state_dim]
        """
        dt = 1.0 / self.n_flow_steps  # Time step size
        
        # Debug: Print guidance frequency info (only once)
        if hasattr(self, '_debug_printed') is False:
            print(f"ODE Integration: {self.n_flow_steps} steps, dt={dt:.6f}")
            if self.use_guidance:
                start_step = int(self.n_flow_steps * self.start_guide_fraction)
                guided_ode_steps = self.n_flow_steps - start_step
                total_guidance_calls = guided_ode_steps * self.n_guide_steps
                print(f"Guidance: {self.n_guide_steps} grad steps × {guided_ode_steps} ODE steps (from t≥{self.start_guide_fraction}) = {total_guidance_calls} total calls")
            self._debug_printed = True
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps  # Current time in [0,1]
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # Get vector field prediction from neural network
            v_pred = self.predict_vector_field(x, t_batch, context=context)
            
            # Euler integration step
            x = x + dt * v_pred
            
            # MMD-style guidance pattern: integrate → guide → hard_condition
            # (analogous to MMD's: denoise → guide_gradient_steps → add_noise)
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
            
            # Re-apply hard conditioning AFTER guidance (preserve start/goal)
            x = self._apply_hard_conditioning(x, hard_conds)
        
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
            
            # MMD-style guidance pattern: integrate → guide → hard_condition
            # (analogous to MMD's: denoise → guide_gradient_steps → add_noise)
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
            
            # Re-apply hard conditioning AFTER guidance (preserve start/goal)
            x = self._apply_hard_conditioning(x, hard_conds)
        
        return x

    @torch.no_grad()
    def _sample_with_rkf45(self, x, context=None, hard_conds=None):
        """
        Runge-Kutta-Fehlberg 4(5) method - 4th order with 5th order error estimation.
        Based on Fehlberg's original formulation (NASA TR R-315, 1969).
        
        Note: This is a FIXED-STEP version for simplicity. True RKF45 has adaptive stepping.
        
        Used in: High-accuracy inference for Flow Matching
        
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
            
            # RKF45 stages (Fehlberg's coefficients)
            # k1 at t
            k1 = self.predict_vector_field(x, t_batch, context=context)
            
            # k2 at t + h/4
            x_temp = x + dt * k1 / 4.0
            t_temp = torch.full((x.shape[0],), t_current + dt/4.0, device=x.device)
            k2 = self.predict_vector_field(x_temp, t_temp, context=context)
            
            # k3 at t + 3h/8
            x_temp = x + dt * (3.0*k1 + 9.0*k2) / 32.0
            t_temp = torch.full((x.shape[0],), t_current + 3.0*dt/8.0, device=x.device)
            k3 = self.predict_vector_field(x_temp, t_temp, context=context)
            
            # k4 at t + 12h/13
            x_temp = x + dt * (1932.0*k1 + (7296.0*k2 - 7200.0*k3)) / 2197.0
            t_temp = torch.full((x.shape[0],), t_current + 12.0*dt/13.0, device=x.device)
            k4 = self.predict_vector_field(x_temp, t_temp, context=context)
            
            # k5 at t + h
            x_temp = x + dt * ((8341.0*k1 - 845.0*k4) + (29440.0*k2 - 32832.0*k3)) / 4104.0
            t_temp = torch.full((x.shape[0],), t_current + dt, device=x.device)
            k5 = self.predict_vector_field(x_temp, t_temp, context=context)
            
            # k6 at t + h/2
            x_temp = x + dt * ((-6080.0*k1 + (9295.0*k4 - 5643.0*k5)) + (41040.0*k2 - 28352.0*k3)) / 20520.0
            t_temp = torch.full((x.shape[0],), t_current + dt/2.0, device=x.device)
            k6 = self.predict_vector_field(x_temp, t_temp, context=context)
            
            # 5th order solution (more accurate)
            x = x + dt * ((902880.0*k1 + (3855735.0*k4 - 1371249.0*k5)) + (3953664.0*k2 + 277020.0*k6)) / 7618050.0
            
            # Re-apply hard conditioning after each step (like MMD)
            x = self._apply_hard_conditioning(x, hard_conds)
            
            # Apply iterative guidance (MMD-style: multiple gradient steps per ODE step)
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                print(f"Applying guidance at time {t_current}")
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
        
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
        
        # Flatten x for torchdiffeq
        x_flat = x.reshape(-1)
        
        # Time span [0, 1]
        t_span = torch.tensor([0.0, 1.0], device=x.device)
        
        # Get tolerance parameters from config (if available)
        try:
            from mmf.config import mmf_params as params
            rtol = params.torchdiffeq_rtol
            atol = params.torchdiffeq_atol
        except:
            rtol = 1e-5
            atol = 1e-7
        
        # Integrate ODE
        # Note: torchdiffeq returns [2, batch*horizon*state_dim], we take the final state
        solution = odeint(ode_func, x_flat, t_span, method=method, rtol=rtol, atol=atol)
        x_final_flat = solution[-1]  # Final state at t=1
        
        # Reshape back to [batch, horizon, state_dim]
        x = x_final_flat.reshape(self._temp_x_shape)
        
        # Apply hard conditioning at the end
        x = self._apply_hard_conditioning(x, hard_conds)
        
        # Apply iterative guidance at the final state
        if self.use_guidance and self.guide_manager is not None:
            x = self._apply_iterative_guidance(x, 1.0, hard_conds)
        
        # Clean up temporary storage
        del self._temp_context
        del self._temp_hard_conds
        del self._temp_x_shape
        
        return x

    def _apply_iterative_guidance(self, x, t_current, hard_conds):
        """
        Apply multiple guidance gradient steps (MMD-style iterative refinement).
        
        Following MMD's guide_gradient_steps pattern EXACTLY:
        ```python
        for _ in range(n_guide_steps):
            grad_scaled = guide(x)      # Returns -grad (negative gradient)
            x = x + grad_scaled         # Gradient ASCENT (x = x + (-grad))
            x = apply_hard_conditioning(x, hard_conds)
        ```
        
        Args:
            x: Current trajectories [batch, horizon, state_dim]
            t_current: Current flow time in [0, 1]
            hard_conds: Hard conditioning constraints
        
        Returns:
            Refined trajectories after n_guide_steps gradient ascent steps
        """
        for guide_step in range(self.n_guide_steps):
            # Compute guidance gradient (returns -grad for ascent)
            # FlowMatchingGuideManager.forward() returns: grad = -1. * grad_cost
            grad_scaled = self.guide_manager(x)
            
            # Apply gradient step (MMD pattern: x = x + grad_scaled)
            # Since grad_scaled is already negated, this is gradient ascent
            x = x + grad_scaled
            
            # Re-apply hard conditioning after each guidance step (preserve start/goal)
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
        
        Used in: Training for more direct, efficient trajectories
        
        Args:
            x_1: Target trajectories [batch, horizon, state_dim]
            context: Environment/task context
            hard_conds: Hard constraints to respect during training
        
        Returns:
            Loss that encourages straight-line optimal transport paths
        """
        batch_size = x_1.shape[0]
        device = x_1.device
        
        # Sample random time
        t = torch.rand(batch_size, device=device)
        
        # Sample noise from standard normal distribution
        x_0 = torch.randn_like(x_1)
        
        # LINEAR INTERPOLATION: Optimal transport path (straight line from noise to data)
        # This enforces the most direct path between distributions
        x_t = (1 - t.view(-1, 1, 1)) * x_0 + t.view(-1, 1, 1) * x_1
        
        # Apply hard conditioning if available
        if hard_conds is not None:
            for t_cond, value in hard_conds.items():
                if t_cond == -1:
                    t_cond = x_t.shape[1] - 1
                if 0 <= t_cond < x_t.shape[1]:
                    # Handle different batch sizes
                    if value.dim() == 1:
                        value = value.unsqueeze(0)
                    if value.shape[0] == 1 and batch_size > 1:
                        value = value.expand(batch_size, -1)
                    x_t[:, t_cond] = value
        
        # True vector field (constant velocity along straight line)
        u_t = x_1 - x_0
        
        # Predicted vector field
        v_pred = self.predict_vector_field(x_t, t, context=context)
        
        # MSE loss
        loss = torch.mean((v_pred - u_t) ** 2)
        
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
        shape = (2, horizon, self.state_dim)
        x = torch.randn(shape, device=device)
        t = make_timesteps(2, 1, device)
        self.model(x, t, context=None)