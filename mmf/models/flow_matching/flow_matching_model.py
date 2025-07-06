"""
Flow Matching Model for Trajectory Generation
Adapted from MMD's diffusion approach for multi-robot motion planning
"""
import abc
import torch
import torch.nn as nn
import numpy as np
import einops
from copy import copy
from abc import ABC

try:
    from torch_robotics.torch_utils.torch_timer import TimerCUDA
    TORCH_ROBOTICS_AVAILABLE = True
except ImportError:
    TORCH_ROBOTICS_AVAILABLE = False
    print("Warning: torch_robotics not available. Some functionality may be limited.")


def make_timesteps(batch_size, i, device):
    """Create timestep tensor for batch"""
    t = torch.full((batch_size,), i, device=device, dtype=torch.long)
    return t


def build_context(model, dataset, input_dict):
    """Build context for conditioning (same as MMD)"""
    context = None
    if model.context_model is not None:
        context = dict()
        # Check if dataset has the expected attributes
        if hasattr(dataset, 'variable_environment') and dataset.variable_environment:
            if hasattr(dataset, 'field_key_env'):
                env_key = f'{dataset.field_key_env}_normalized'
                if env_key in input_dict:
                    context['env'] = input_dict[env_key]

        # Check for task data
        if hasattr(dataset, 'field_key_task'):
            task_key = f'{dataset.field_key_task}_normalized'
            if task_key in input_dict:
                context['tasks'] = input_dict[task_key]
    return context


class FlowMatchingModel(nn.Module, ABC):
    """
    Flow Matching model for trajectory generation.
    
    Flow matching learns a vector field that continuously transforms 
    samples from a noise distribution to the data distribution.
    Unlike diffusion models, this happens in a single continuous flow.
    """

    def __init__(self,
                 model=None,
                 n_flow_steps=100,
                 sigma_min=1e-4,
                 loss_type='flow_matching',
                 context_model=None,
                 **kwargs):
        super().__init__()

        self.model = model  # Usually a UNet-like architecture
        self.context_model = context_model
        self.n_flow_steps = n_flow_steps
        self.state_dim = self.model.state_dim
        self.sigma_min = sigma_min
        self.loss_type = loss_type

        # More parameters
        self.visualize_local_inference = False

    def forward(self, x, context=None):
        """Forward pass through the flow matching model"""
        # For compatibility with planning interface
        # Sample a random time and predict the vector field
        batch_size = x.shape[0]
        device = x.device
        
        # Sample random time steps
        t = torch.rand(batch_size, device=device)
        
        # Predict vector field at this time
        return self.predict_vector_field(x, t, context)

    def predict_vector_field(self, x_t, t, context=None):
        """
        Predict the vector field v_t(x) at time t
        
        Args:
            x_t: Current state at time t [batch, horizon, state_dim]
            t: Time parameter [batch]
            context: Optional context information
            
        Returns:
            Vector field prediction [batch, horizon, state_dim]
        """
        # Handle context processing
        processed_context = None
        if self.context_model is not None and context is not None:
            processed_context = self.context_model(context)
        else:
            # Always provide dummy context for the UNet model
            batch_size = x_t.shape[0]
            device = x_t.device
            # Use the conditioning_embed_dim from model creation
            context_dim = getattr(self.model, 'conditioning_embed_dim', 32)
            processed_context = torch.zeros(
                (batch_size, context_dim), 
                device=device, 
                dtype=x_t.dtype
            )
        
        # Convert time to appropriate format for the model
        # Some models expect discrete timesteps
        t_discrete = (t * self.n_flow_steps).long().clamp(0, self.n_flow_steps - 1)
        
        # Predict the vector field
        v_t = self.model(x_t, t_discrete, processed_context)
        
        return v_t

    def sample_ode_path(self, x0, x1, t):
        """
        Sample a point along the ODE path from x0 to x1 at time t
        
        This implements the conditional flow matching formulation:
        x_t = (1 - t) * x0 + t * x1 + sigma_t * epsilon
        
        Args:
            x0: Source distribution sample (noise) [batch, horizon, state_dim]
            x1: Target distribution sample (data) [batch, horizon, state_dim]  
            t: Time parameter [batch, 1, 1]
            
        Returns:
            x_t: Interpolated sample at time t
            v_t: True vector field (for training)
        """
        # Reshape t for broadcasting
        t = t.view(-1, 1, 1)
        
        # Add noise with time-dependent variance
        sigma_t = self.sigma_min
        epsilon = torch.randn_like(x1)
        
        # Linear interpolation path with noise
        x_t = (1 - t) * x0 + t * x1 + sigma_t * epsilon
        
        # True vector field (what we want to match)
        v_t = x1 - x0 + sigma_t * epsilon
        
        return x_t, v_t

    @torch.no_grad()
    def sample_trajectory(self, shape, hard_conds=None, context=None, 
                         return_chain=False, n_flow_steps=None,
                         warm_start_path=None, **kwargs):
        """
        Sample a trajectory using the learned flow field
        
        Args:
            shape: Shape of trajectory to generate [batch, horizon, state_dim]
            hard_conds: Hard conditioning constraints (start/goal states)
            context: Optional context information
            return_chain: Whether to return the full integration chain
            n_flow_steps: Number of integration steps
            warm_start_path: Optional initial trajectory
            
        Returns:
            Generated trajectory(ies)
        """
        device = next(self.parameters()).device
        batch_size = shape[0]
        
        if n_flow_steps is None:
            n_flow_steps = self.n_flow_steps
            
        # Initialize from noise or warm start
        if warm_start_path is not None:
            x = warm_start_path
        else:
            x = torch.randn(shape, device=device)
            
        # Apply hard conditioning (start/goal states)
        x = self.apply_hard_conditioning(x, hard_conds)
        
        chain = [x.clone()] if return_chain else None
        
        # Integrate the ODE using Euler method
        dt = 1.0 / n_flow_steps
        
        for i in range(n_flow_steps):
            t = torch.full((batch_size,), i * dt, device=device)
            
            # Predict vector field
            v_t = self.predict_vector_field(x, t, context)
            
            # Euler step
            x = x + dt * v_t
            
            # Apply hard conditioning at each step
            x = self.apply_hard_conditioning(x, hard_conds)
            
            if return_chain:
                chain.append(x.clone())
        
        if return_chain:
            return torch.stack(chain, dim=0)  # [n_steps+1, batch, horizon, state_dim]
        else:
            return x

    def apply_hard_conditioning(self, x, hard_conds):
        """Apply hard conditioning constraints (same as MMD)"""
        if hard_conds is None:
            return x
            
        for t_idx, state in hard_conds.items():
            if isinstance(state, dict):
                for state_idx, state_val in state.items():
                    x[:, t_idx, state_idx] = state_val
            else:
                x[:, t_idx] = state
                
        return x

    @torch.no_grad()
    def run_inference(self, context=None, hard_conds=None, n_samples=1, 
                     horizon=64, return_chain=False, **flow_kwargs):
        """
        Run inference to generate trajectories (interface compatible with MMD)
        
        Args:
            context: Context information
            hard_conds: Hard conditioning constraints  
            n_samples: Number of trajectories to generate
            horizon: Trajectory length
            return_chain: Whether to return integration chain
            
        Returns:
            Generated trajectories
        """
        # Prepare hard conditions and context for n_samples
        hard_conds = copy(hard_conds) if hard_conds else {}
        context = copy(context) if context else None

        # Repeat hard conditions and contexts for n_samples
        for k, v in hard_conds.items():
            if isinstance(v, dict):
                for state_k, state_v in v.items():
                    hard_conds[k][state_k] = einops.repeat(state_v, 'd -> b d', b=n_samples)
            else:
                new_state = einops.repeat(v, 'd -> b d', b=n_samples)
                hard_conds[k] = new_state

        if context is not None:
            for k, v in context.items():
                context[k] = einops.repeat(v, 'd -> b d', b=n_samples)

        # Generate trajectory shape
        shape = (n_samples, horizon, self.state_dim)
        
        # Sample trajectories
        trajectories = self.sample_trajectory(
            shape, hard_conds=hard_conds, context=context, 
            return_chain=return_chain, **flow_kwargs
        )

        if return_chain:
            # Rearrange to match MMD format: [n_steps, batch, horizon, state_dim]
            return trajectories
        else:
            return trajectories

    def run_local_inference(self, seed_trajectory_b, n_noising_steps=None, 
                           n_denoising_steps=None, context=None, hard_conds=None,
                           n_samples=1, return_chain=False, **flow_kwargs):
        """
        Run local inference (refinement) starting from a seed trajectory
        
        Args:
            seed_trajectory_b: Initial trajectory to refine
            n_noising_steps: Not used in flow matching (for compatibility)
            n_denoising_steps: Number of flow steps for refinement
            context: Context information
            hard_conds: Hard conditioning constraints
            n_samples: Number of samples
            return_chain: Whether to return integration chain
            
        Returns:
            Refined trajectories
        """
        # Prepare conditions
        hard_conds = copy(hard_conds) if hard_conds else {}
        context = copy(context) if context else None

        # Repeat for n_samples
        for k, v in hard_conds.items():
            if isinstance(v, dict):
                for state_k, state_v in v.items():
                    hard_conds[k][state_k] = einops.repeat(state_v, 'd -> b d', b=n_samples)
            else:
                new_state = einops.repeat(v, 'd -> b d', b=n_samples)
                hard_conds[k] = new_state

        if context is not None:
            for k, v in context.items():
                context[k] = einops.repeat(v, 'd -> b d', b=n_samples)

        # Use seed trajectory as warm start
        if n_denoising_steps is None:
            n_denoising_steps = self.n_flow_steps // 4  # Quick refinement
            
        # Generate trajectories starting from seed
        trajectories = self.sample_trajectory(
            seed_trajectory_b.shape, hard_conds=hard_conds, context=context,
            return_chain=return_chain, n_flow_steps=n_denoising_steps,
            warm_start_path=seed_trajectory_b, **flow_kwargs
        )

        if return_chain:
            return trajectories
        else:
            return trajectories

    def compute_flow_matching_loss(self, x0, x1, context=None):
        """
        Compute the flow matching loss
        
        Args:
            x0: Source samples (noise) [batch, horizon, state_dim]
            x1: Target samples (data) [batch, horizon, state_dim]
            context: Optional context
            
        Returns:
            loss: Flow matching loss
            info: Additional information
        """
        batch_size = x1.shape[0]
        device = x1.device
        
        # Sample random time
        t = torch.rand(batch_size, device=device)
        
        # Sample point on ODE path and get true vector field
        x_t, v_t_true = self.sample_ode_path(x0, x1, t)
        
        # Predict vector field
        v_t_pred = self.predict_vector_field(x_t, t, context)
        
        # Flow matching loss (MSE between predicted and true vector field)
        loss = torch.mean((v_t_pred - v_t_true) ** 2)
        
        info = {
            'flow_matching_loss': loss.item(),
            'mean_vector_field_norm': torch.mean(torch.norm(v_t_pred, dim=-1)).item()
        }
        
        return loss, info

    def loss(self, x, context=None, hard_conds=None):
        """
        Compute loss for training (interface compatible with MMD)
        
        Args:
            x: Target trajectories [batch, horizon, state_dim]
            context: Context information
            hard_conds: Hard conditioning (not used in loss computation)
            
        Returns:
            loss: Training loss
            info: Additional information
        """
        # Sample noise as source
        x0 = torch.randn_like(x)
        
        # Compute flow matching loss
        return self.compute_flow_matching_loss(x0, x, context)

    @torch.no_grad()
    def warmup(self, horizon=64, device='cuda'):
        """Warmup the model (interface compatible with MMD)"""
        print("Warming up FlowMatchingModel...")
        shape = (1, horizon, self.state_dim)
        dummy_x = torch.randn(shape, device=device)
        dummy_t = torch.rand(1, device=device)
        _ = self.predict_vector_field(dummy_x, dummy_t)
        print("FlowMatchingModel warmup completed.") 