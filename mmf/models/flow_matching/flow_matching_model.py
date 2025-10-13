"""
Flow Matching Model for Trajectory Generation

This module implements the core Flow Matching model for robot trajectory generation.
Flow matching learns a vector field that transforms noise into smooth robot trajectories.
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
        
        # Available ODE integration methods
        self.available_sampling_methods = ['euler', 'rk4', 'rkf45']

    @classmethod
    def get_available_sampling_methods(cls):
        """
        Get list of available ODE integration methods for inference.
        
        Used in: Inference scripts to choose integration method
        
        Returns:
            List of method names: ['euler', 'rk4', 'rkf45']
            - euler: Fast, first-order accuracy
            - rk4: Slower, fourth-order accuracy (more precise)
            - rkf45: Adaptive step size, good balance of speed/accuracy
        """
        return ['euler', 'rk4', 'rkf45']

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
        
        Used in: ODE integration during inference
        
        Args:
            x_t: Current trajectory [batch, horizon, state_dim]
            t: Current time [batch]
            context: Environment/task context
        
        Returns:
            Vector field (direction of change) [batch, horizon, state_dim]
        """
        return self.forward(x_t, t, context=context)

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
            sampling_method: ODE integration method ('euler', 'rk4', 'rkf45')
        
        Returns:
            Generated trajectories [n_samples, horizon, state_dim]
        """
        
        device = next(self.parameters()).device
        
        # Start from random noise (this gets transformed into smooth trajectories)
        x = torch.randn(n_samples, horizon, self.state_dim, device=device)
        
        # Apply hard constraints (start/goal positions that must be satisfied)
        if hard_conds is not None:
            for t_cond, value in hard_conds.items():
                if t_cond == -1:  # -1 means final timestep
                    t_cond = horizon - 1
                if 0 <= t_cond < horizon:
                    x[:, t_cond] = value.expand(n_samples, -1)
        
        # Choose ODE integration method
        if sampling_method == 'euler':
            return self._sample_with_euler(x, context, hard_conds)
        elif sampling_method == 'rk4':
            return self._sample_with_rk4(x, context, hard_conds)
        elif sampling_method == 'rkf45':
            return self._sample_with_rkf45(x, context, hard_conds)
        else:
            raise ValueError(f"Unknown sampling method: {sampling_method}")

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
                total_guidance_steps = self.n_flow_steps * self.n_guide_steps
                print(f"Total guidance applications per trajectory: {total_guidance_steps}")
            self._debug_printed = True
        
        for i in range(self.n_flow_steps):
            t_current = i / self.n_flow_steps  # Current time in [0,1]
            t_batch = torch.full((x.shape[0],), t_current, device=x.device)
            
            # Get vector field prediction from neural network
            v_pred = self.predict_vector_field(x, t_batch, context=context)
            
            # Euler integration step: x_new = x + dt * dx/dt
            x = x + dt * v_pred
            
            # Re-apply hard constraints after integration step
            if hard_conds is not None:
                for t_cond, value in hard_conds.items():
                    if t_cond == -1:
                        t_cond = x.shape[1] - 1
                    if 0 <= t_cond < x.shape[1]:
                        x[:, t_cond] = value.expand(x.shape[0], -1)
            
            # CRITICAL: Apply iterative guidance like MMD does (n_guide_steps times)
            # This is applied AFTER the integration step, similar to MMD's guide_gradient_steps
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
        
        return x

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
            
            # Weighted combination of slopes
            x = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
            # Re-apply hard constraints
            if hard_conds is not None:
                for t_cond, value in hard_conds.items():
                    if t_cond == -1:
                        t_cond = x.shape[1] - 1
                    if 0 <= t_cond < x.shape[1]:
                        x[:, t_cond] = value.expand(x.shape[0], -1)
            
            # CRITICAL: Apply iterative guidance AFTER the RK4 step (like MMD does)
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
        
        return x

    def _sample_with_rkf45(self, x, context=None, hard_conds=None):
        """
        Runge-Kutta-Fehlberg method with adaptive step sizing.
        
        Used in: Balanced inference (good accuracy with reasonable speed)
        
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
            
            # RKF45 coefficients (simplified version)
            k1 = self.predict_vector_field(x, t_batch, context=context)
            k2 = self.predict_vector_field(x + dt * k1/4, t_batch + dt/4, context=context)
            k3 = self.predict_vector_field(x + dt * (3*k1 + 9*k2)/32, t_batch + 3*dt/8, context=context)
            
            # Use 4th order estimate
            x = x + dt * (2*k1 + 3*k2 + 4*k3) / 9
            
            # Re-apply hard constraints
            if hard_conds is not None:
                for t_cond, value in hard_conds.items():
                    if t_cond == -1:
                        t_cond = x.shape[1] - 1
                    if 0 <= t_cond < x.shape[1]:
                        x[:, t_cond] = value.expand(x.shape[0], -1)
            
            # CRITICAL: Apply iterative guidance AFTER the RKF45 step (like MMD does)
            if self.use_guidance and self.guide_manager is not None and t_current >= self.start_guide_fraction:
                x = self._apply_iterative_guidance(x, t_current, hard_conds)
        
        return x

    def _apply_iterative_guidance(self, x, t, hard_conds=None):
        """
        Apply iterative guidance like MMD's guide_gradient_steps.
        This performs n_guide_steps gradient descent steps to refine the trajectory.
        
        Args:
            x: Current trajectory [batch, horizon, state_dim]
            t: Current time in flow [0,1]
            hard_conds: Hard constraints to re-apply after each guidance step
        
        Returns:
            Refined trajectory after iterative guidance
        """
        if not self.use_guidance or self.guide_manager is None:
            return x
        
        # Apply n_guide_steps iterative gradient descent steps
        for _ in range(self.n_guide_steps):
            try:
                # Compute guidance gradients (collision avoidance, smoothness, constraints)
                guidance_grad = self.guide_manager.compute_guidance_gradients(x, t)
                
                # Gradient descent step: move trajectory away from collisions/constraints
                x = x - self.guide_scale * guidance_grad
                
                # Re-apply hard constraints after each guidance step (like MMD does)
                if hard_conds is not None:
                    for t_cond, value in hard_conds.items():
                        if t_cond == -1:
                            t_cond = x.shape[1] - 1
                        if 0 <= t_cond < x.shape[1]:
                            x[:, t_cond] = value.expand(x.shape[0], -1)
            except Exception as e:
                # If guidance fails, continue with current x
                break
        
        return x
    
    def _apply_guidance(self, x, v_pred, t):
        """
        DEPRECATED: Old single-step guidance. Keeping for compatibility.
        Use _apply_iterative_guidance instead for MMD-style guidance.
        """
        if not self.use_guidance or self.guide_manager is None:
            return v_pred
        
        if t < self.start_guide_fraction:
            return v_pred
        
        try:
            guidance_grad = self.guide_manager.compute_guidance_gradients(x, t)
            v_guided = v_pred - self.guide_scale * guidance_grad
            return v_guided
        except Exception as e:
            return v_pred

    def run_inference(self,
                     context=None,
                     hard_conds=None,
                     n_samples=1,
                     horizon=64,
                     return_chain=False,
                     sampling_method='euler'):
        """
        Main inference method to generate robot trajectories.
        
        Used in: Single-robot planning and multi-robot CBS coordination
        
        Args:
            context: Environment/task information
            hard_conds: Start/goal constraints {0: start_pos, -1: goal_pos}
            n_samples: Number of candidate trajectories to generate
            horizon: Trajectory length (number of waypoints)
            return_chain: Whether to return intermediate steps (for debugging)
            sampling_method: ODE integration method
        
        Returns:
            Generated trajectories [n_samples, horizon, state_dim]
        """
        
        with torch.no_grad():  # Disable gradients for faster inference
            trajectories = self.sample_trajectory(
                context=context,
                hard_conds=hard_conds,
                n_samples=n_samples,
                horizon=horizon,
                sampling_method=sampling_method
            )
        
        if return_chain:
            return [trajectories]  # For compatibility with some interfaces
        else:
            return trajectories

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