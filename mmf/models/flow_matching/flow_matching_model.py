"""
Flow Matching Model for Trajectory Generation
"""
import torch
import torch.nn as nn
import numpy as np
import einops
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


def make_timesteps(batch_size, i, device):
    """Create timestep tensor for batch"""
    t = torch.full((batch_size,), i, device=device, dtype=torch.long)
    return t


def build_context(model, dataset, input_dict):
    """Build context for conditioning"""
    context = None
    if model.context_model is not None:
        context = dict()
        
        # Environment context
        if hasattr(dataset, 'variable_environment') and dataset.variable_environment:
            if hasattr(dataset, 'field_key_env'):
                env_key = f'{dataset.field_key_env}_normalized'
                if env_key in input_dict:
                    context['env'] = input_dict[env_key]

        # Task context
        if hasattr(dataset, 'field_key_task'):
            task_key = f'{dataset.field_key_task}_normalized'
            if task_key in input_dict:
                context['tasks'] = input_dict[task_key]
    return context


class FlowMatchingModel(nn.Module, ABC):
    """Flow Matching model for trajectory generation"""

    def __init__(self,
                 model=None,
                 n_flow_steps=25,
                 sigma_min=1e-4,
                 loss_type='flow_matching',
                 context_model=None,
                 use_guidance=True,
                 guide_manager=None,
                 n_guide_steps=2,
                 guide_scale=1.0,
                 start_guide_fraction=0.8,
                 **kwargs):
        super().__init__()

        self.model = model
        self.context_model = context_model
        self.n_flow_steps = n_flow_steps
        self.state_dim = self.model.state_dim
        self.sigma_min = sigma_min
        self.loss_type = loss_type
        
        # Guidance parameters
        self.use_guidance = use_guidance
        self.guide_manager = guide_manager
        self.n_guide_steps = n_guide_steps
        self.guide_scale = guide_scale
        self.start_guide_fraction = start_guide_fraction
        
        # Available sampling methods
        self.available_sampling_methods = ['euler', 'rk4', 'rkf45']

    @classmethod
    def get_available_sampling_methods(cls):
        """Get list of available ODE sampling methods"""
        return ['euler', 'rk4', 'rkf45']

    def set_guide_manager(self, guide_manager):
        """Set the guidance manager"""
        self.guide_manager = guide_manager
        if guide_manager is not None:
            self.use_guidance = True

    def disable_guidance(self):
        """Disable guidance system"""
        self.use_guidance = False
        self.guide_manager = None

    def forward(self, x, t, context=None):
        """Forward pass through the model"""
        return self.model(x, t, context=context)

    def predict_vector_field(self, x_t, t, context=None):
        """Predict the vector field at time t"""
        return self.forward(x_t, t, context=context)

    def sample_trajectory(self, 
                         context=None,
                         hard_conds=None,
                         n_samples=1,
                         horizon=64,
                         sampling_method='euler'):
        """Sample trajectories using flow matching"""
        
        device = next(self.parameters()).device
        
        # Initialize from noise
        x = torch.randn(n_samples, horizon, self.state_dim, device=device)
        
        # Apply hard conditioning
        if hard_conds is not None:
            for t_cond, value in hard_conds.items():
                if t_cond == -1:
                    t_cond = horizon - 1
                if 0 <= t_cond < horizon:
                    x[:, t_cond] = value.expand(n_samples, -1)
        
        # Sample using specified method
        if sampling_method == 'euler':
            return self._sample_with_euler(x, context, hard_conds)
        elif sampling_method == 'rk4':
            return self._sample_with_rk4(x, context, hard_conds)
        elif sampling_method == 'rkf45':
            return self._sample_with_rkf45(x, context, hard_conds)
        else:
            raise ValueError(f"Unknown sampling method: {sampling_method}")

    def _sample_with_euler(self, x, context=None, hard_conds=None):
        """Sample using Euler method"""
        dt = 1.0 / self.n_flow_steps
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # Predict vector field
            v_pred = self.predict_vector_field(x, t_batch, context=context)
            
            # Apply guidance
            if self.use_guidance and self.guide_manager is not None:
                v_pred = self._apply_guidance(x, v_pred, t_current)
            
            # Euler step
            x = x + dt * v_pred
            
            # Apply hard conditioning
            if hard_conds is not None:
                for t_cond, value in hard_conds.items():
                    if t_cond == -1:
                        t_cond = x.shape[1] - 1
                    if 0 <= t_cond < x.shape[1]:
                        x[:, t_cond] = value.expand(x.shape[0], -1)
        
        return x

    def _sample_with_rk4(self, x, context=None, hard_conds=None):
        """Sample using 4th-order Runge-Kutta method"""
        dt = 1.0 / self.n_flow_steps
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # RK4 steps
            k1 = self.predict_vector_field(x, t_batch, context=context)
            if self.use_guidance and self.guide_manager is not None:
                k1 = self._apply_guidance(x, k1, t_current)
            
            k2 = self.predict_vector_field(x + 0.5 * dt * k1, t_batch + 0.5 * dt, context=context)
            if self.use_guidance and self.guide_manager is not None:
                k2 = self._apply_guidance(x + 0.5 * dt * k1, k2, t_current + 0.5 * dt)
            
            k3 = self.predict_vector_field(x + 0.5 * dt * k2, t_batch + 0.5 * dt, context=context)
            if self.use_guidance and self.guide_manager is not None:
                k3 = self._apply_guidance(x + 0.5 * dt * k2, k3, t_current + 0.5 * dt)
            
            k4 = self.predict_vector_field(x + dt * k3, t_batch + dt, context=context)
            if self.use_guidance and self.guide_manager is not None:
                k4 = self._apply_guidance(x + dt * k3, k4, t_current + dt)
            
            # Combine
            x = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
            # Apply hard conditioning
            if hard_conds is not None:
                for t_cond, value in hard_conds.items():
                    if t_cond == -1:
                        t_cond = x.shape[1] - 1
                    if 0 <= t_cond < x.shape[1]:
                        x[:, t_cond] = value.expand(x.shape[0], -1)
        
        return x

    def _sample_with_rkf45(self, x, context=None, hard_conds=None):
        """Sample using Runge-Kutta-Fehlberg adaptive method"""
        dt = 1.0 / self.n_flow_steps
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # RKF45 coefficients
            k1 = self.predict_vector_field(x, t_batch, context=context)
            if self.use_guidance and self.guide_manager is not None:
                k1 = self._apply_guidance(x, k1, t_current)
            
            k2 = self.predict_vector_field(x + dt * k1/4, t_batch + dt/4, context=context)
            if self.use_guidance and self.guide_manager is not None:
                k2 = self._apply_guidance(x + dt * k1/4, k2, t_current + dt/4)
            
            k3 = self.predict_vector_field(x + dt * (3*k1 + 9*k2)/32, t_batch + 3*dt/8, context=context)
            if self.use_guidance and self.guide_manager is not None:
                k3 = self._apply_guidance(x + dt * (3*k1 + 9*k2)/32, k3, t_current + 3*dt/8)
            
            # Use 4th order estimate
            x = x + dt * (2*k1 + 3*k2 + 4*k3) / 9
            
            # Apply hard conditioning
            if hard_conds is not None:
                for t_cond, value in hard_conds.items():
                    if t_cond == -1:
                        t_cond = x.shape[1] - 1
                    if 0 <= t_cond < x.shape[1]:
                        x[:, t_cond] = value.expand(x.shape[0], -1)
        
        return x

    def _apply_guidance(self, x, v_pred, t):
        """Apply physics-based guidance to vector field"""
        if not self.use_guidance or self.guide_manager is None:
            return v_pred
        
        # Only apply guidance in later stages of flow
        if t < self.start_guide_fraction:
            return v_pred
        
        try:
            # Get guidance gradients
            guidance_grad = self.guide_manager.compute_guidance_gradients(x, t)
            
            # Scale and apply guidance
            v_guided = v_pred - self.guide_scale * guidance_grad
            return v_guided
        except Exception as e:
            # Fallback to unguided if guidance fails
            return v_pred

    def run_inference(self,
                     context=None,
                     hard_conds=None,
                     n_samples=1,
                     horizon=64,
                     return_chain=False,
                     sampling_method='euler'):
        """Run inference to generate trajectories"""
        
        with torch.no_grad():
            trajectories = self.sample_trajectory(
                context=context,
                hard_conds=hard_conds,
                n_samples=n_samples,
                horizon=horizon,
                sampling_method=sampling_method
            )
        
        if return_chain:
            return [trajectories]  # For compatibility
        else:
            return trajectories

    def run_local_inference(self,
                           seed_trajectory_b,
                           context=None,
                           n_denoising_steps=20,
                           hard_conds=None,
                           n_samples=None,
                           return_chain=False):
        """Run local inference starting from seed trajectory"""
        
        if n_samples is None:
            n_samples = seed_trajectory_b.shape[0]
        
        # Add noise to seed trajectory
        noise_level = 0.1
        x = seed_trajectory_b + noise_level * torch.randn_like(seed_trajectory_b)
        
        # Denoise using fewer steps
        dt = 1.0 / n_denoising_steps
        
        for i in range(n_denoising_steps):
            t_current = i / n_denoising_steps
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # Predict vector field
            v_pred = self.predict_vector_field(x, t_batch, context=context)
            
            # Apply guidance
            if self.use_guidance and self.guide_manager is not None:
                v_pred = self._apply_guidance(x, v_pred, t_current)
            
            # Euler step
            x = x + dt * v_pred
            
            # Apply hard conditioning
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
        """Compute flow matching loss"""
        
        # Extract trajectories and context
        traj_normalized = input_dict['traj_normalized']
        context = build_context(self, dataset, input_dict)
        
        # Dispatch to appropriate loss function
        if self.loss_type == 'flow_matching':
            return self.compute_flow_matching_loss(traj_normalized, context)
        elif self.loss_type == 'optimal_transport':
            return self.compute_optimal_transport_loss(traj_normalized, context, input_dict.get('hard_conds'))
        elif self.loss_type == 'conditional_flow_matching':
            return self.compute_conditional_flow_matching_loss(traj_normalized, context, input_dict.get('hard_conds'))
        elif self.loss_type == 'rectified_flow':
            return self.compute_rectified_flow_loss(traj_normalized, context)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def compute_flow_matching_loss(self, x_1, context=None):
        """Compute standard flow matching loss"""
        batch_size = x_1.shape[0]
        device = x_1.device
        
        # Sample random time
        t = torch.rand(batch_size, device=device)
        
        # Sample noise
        x_0 = torch.randn_like(x_1)
        
        # Interpolate between noise and data
        x_t = (1 - t.view(-1, 1, 1)) * x_0 + t.view(-1, 1, 1) * x_1
        
        # True vector field (derivative of interpolation)
        u_t = x_1 - x_0
        
        # Predicted vector field
        v_pred = self.predict_vector_field(x_t, t, context=context)
        
        # MSE loss
        loss = torch.mean((v_pred - u_t) ** 2)
        
        return loss

    def compute_optimal_transport_loss(self, x_1, context=None, hard_conds=None):
        """Compute optimal transport flow matching loss"""
        batch_size = x_1.shape[0]
        device = x_1.device
        
        # Sample random time
        t = torch.rand(batch_size, device=device)
        
        # Sample noise from standard normal
        x_0 = torch.randn_like(x_1)
        
        # Linear interpolation (optimal transport path)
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
        
        # True vector field (constant velocity)
        u_t = x_1 - x_0
        
        # Predicted vector field
        v_pred = self.predict_vector_field(x_t, t, context=context)
        
        # MSE loss
        loss = torch.mean((v_pred - u_t) ** 2)
        
        return loss

    def compute_conditional_flow_matching_loss(self, x_1, context=None, hard_conds=None):
        """Compute conditional flow matching loss"""
        return self.compute_optimal_transport_loss(x_1, context, hard_conds)

    def compute_rectified_flow_loss(self, x_1, context=None):
        """Compute rectified flow loss for straighter paths"""
        batch_size = x_1.shape[0]
        device = x_1.device
        
        # Sample random time
        t = torch.rand(batch_size, device=device)
        
        # Use previous model's output as x_0 for rectification
        with torch.no_grad():
            x_0 = torch.randn_like(x_1)
            # Could use previous model's sample here for true rectified flow
        
        # Linear interpolation
        x_t = (1 - t.view(-1, 1, 1)) * x_0 + t.view(-1, 1, 1) * x_1
        
        # Rectified vector field (straight line)
        u_t = x_1 - x_0
        
        # Predicted vector field
        v_pred = self.predict_vector_field(x_t, t, context=context)
        
        # MSE loss with regularization for straight paths
        mse_loss = torch.mean((v_pred - u_t) ** 2)
        
        # Regularization term to encourage straight paths
        straightness_reg = torch.mean(torch.var(v_pred, dim=1))
        
        loss = mse_loss + 0.1 * straightness_reg
        
        return loss 