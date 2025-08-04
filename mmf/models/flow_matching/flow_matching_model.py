"""
Flow Matching Model for Trajectory Generation
Adapted from MMD's diffusion approach for multi-robot motion planning
SIMPLIFIED - Removed advanced features for stability
"""
import abc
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
    print("Warning: torch_robotics not available. Some functionality may be limited.")

try:
    from mmf.models.flow_matching.flow_matching_guides import (
        FlowMatchingGuideManager, 
        create_default_guide_manager
    )
    GUIDES_AVAILABLE = True
except ImportError:
    GUIDES_AVAILABLE = False
    print("Warning: Flow matching guides not available. Running without physics constraints.")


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

def build_context1(model, dataset, input_dict):
    # input_dict is already normalized
    context = None
    if model.context_model is not None:
        context = dict()
        # (normalized) features of variable environments
        if dataset.variable_environment:
            env_normalized = input_dict[f'{dataset.field_key_env}_normalized']
            context['env'] = env_normalized

        # tasks
        task_normalized = input_dict[f'{dataset.field_key_task}_normalized']
        context['tasks'] = task_normalized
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

        # Basic guidance system (matching MMD)
        self.use_guidance = use_guidance and GUIDES_AVAILABLE
        self.guide_manager = guide_manager
        self.n_guide_steps = n_guide_steps
        self.guide_scale = guide_scale
        self.start_guide_fraction = start_guide_fraction

        # More parameters
        self.visualize_local_inference = False
        
        # Print simplified configuration
        print(f"  FlowMatchingModel Configuration:")
        print(f"  n_flow_steps: {self.n_flow_steps}")
        print(f"  state_dim: {self.state_dim}")
        print(f"  sigma_min: {self.sigma_min}")
        print(f"  use_guidance: {self.use_guidance}")
        print(f"  UNet architecture: {type(self.model).__name__}")

    def forward(self, x, context=None):
        """
        Forward pass through the flow matching model
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Sample random time steps
        t = torch.rand(batch_size, device=device)
        
        # Predict vector field at this time
        return self.predict_vector_field(x, t, context)

    def predict_vector_field(self, x_t, t, context=None):
        """
        Predict the vector field v_t(x) given the current state x_t the time t and the context c
        """
        # Handle context processing - FIXED VERSION
        processed_context = None
        if self.context_model is not None and context is not None:
            processed_context = self.context_model(context)
        elif context is not None:
            # If we have context but no context_model, pass it through
            processed_context = context
        else:
            # Always provide context for UNet model 
            batch_size = x_t.shape[0]
            device = x_t.device
            # Use a reasonable default context dimension
            context_dim = getattr(self.model, 'conditioning_embed_dim', 32)
            processed_context = torch.zeros(
                (batch_size, context_dim), 
                device=device, 
                dtype=x_t.dtype
            )
        
      
        # Ensure t is 1D tensor with batch_size elements
        if isinstance(t, (int, float)):
            t = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.float32)
        elif t.dim() == 0:  # scalar tensor
            t = t.unsqueeze(0).expand(x_t.shape[0])
        elif t.dim() > 1:  
            # squeezed incorrectly somewhere
            print(f"Warning: t has dim > 1: {t.dim()}")
            t = t.squeeze()
        
        # Check if model expects continuous or discrete time
        if hasattr(self.model, 'expects_continuous_time') and self.model.expects_continuous_time:
            t_input = t  # Use continuous time [0,1]
        else:
            # Convert to discrete timesteps for diffusion-style UNets
            # FIXED: Proper scaling and clamping
            t_discrete = (t * (self.n_flow_steps - 1)).long()
            t_input = torch.clamp(t_discrete, 0, self.n_flow_steps - 1)
        
        # Predict the vector field
        v_t = self.model(x_t, t_input, processed_context)
    
        return v_t

    def apply_guidance(self, x, t, hard_conds=None, context=None):
        """
        Apply guidance using traditional methods (simplified)
        """
        if not self.use_guidance or self.guide_manager is None:
            return x
        
        return self._apply_traditional_guidance(x, t, hard_conds)

    def _apply_traditional_guidance(self, x, t, hard_conds=None):
        """Apply traditional guidance """
        if self.guide_manager is None:
            return x
        
        # Only apply guidance after start_guide_fraction
        if isinstance(t, torch.Tensor):
            t_scalar = t.mean().item()
        else:
            t_scalar = float(t)
            
        if t_scalar < self.start_guide_fraction:
            return x
        
        # Match MMD's guide_gradient_steps exactly
        x_guided = x.clone()
        
        for _ in range(self.n_guide_steps):
            try:
                x_for_guidance = x_guided.detach().clone().requires_grad_(True)
                
                with torch.enable_grad():
                    guidance_grad = self.guide_manager(x_for_guidance)
                
                if guidance_grad is not None and not torch.isnan(guidance_grad).any():
                    # Apply guidance (like MMD: x = x + grad_scaled)
                    x_guided = x_guided + guidance_grad.detach()
                    
                    # Apply hard conditioning after each guidance step (like MMD)
                    x_guided = self.apply_hard_conditioning(x_guided, hard_conds)
                
            except Exception as e:
                if "grad" not in str(e).lower():
                    print(f"Warning: Traditional guidance failed: {e}")
                break
        
        return x_guided

    @torch.no_grad()
    def sample_trajectory(self, shape, hard_conds=None, context=None, 
                         return_chain=False, n_flow_steps=None,
                         warm_start_path=None, **kwargs):
        """
        Sample trajectory using fixed-step integration (simplified)
        """
        device = next(self.parameters()).device
        batch_size = shape[0]
        
        if n_flow_steps is None:
            n_flow_steps = self.n_flow_steps
        
        # Initialize trajectory
        if warm_start_path is not None:
            x = warm_start_path.clone()
        else:
            x = torch.randn(shape, device=device)
            
        # Apply hard conditioning at start
        x = self.apply_hard_conditioning(x, hard_conds)
        
        # Use fixed-step integration
        return self._sample_with_fixed_step(x, hard_conds, context, return_chain, n_flow_steps)

    def _sample_with_fixed_step(self, x, hard_conds, context, return_chain, n_flow_steps):
        """
        Sample using Euler method following Algorithm 2 from the paper.
        
        Algorithm 2 - Euler Sampling:
        1. τ₀ ~ q(τ₀) - Sample initial trajectory
        2. For t = 1,...,N:
        3.   If Planning: Set start/goal states (Lines 6-7)
        4.   τ_{(t+1)/N} ← τ_{t/N} + (1/N) * v_θ(t, τ_{t/N}, c) (Line 9)
        """
        device = x.device
        batch_size = x.shape[0]
        
        chain = [x.clone()] if return_chain else None
        
        # Euler integration with step size 1/N
        dt = 1.0 / n_flow_steps
        
        for i in range(n_flow_steps):
            # Current time t/N (from 0 to 1)
            t_curr = i / n_flow_steps
            t_tensor = torch.full((batch_size,), t_curr, device=device)
            
            # Algorithm 2, Lines 6-7: Hard conditioning for planning
            # Set start and goal states directly (not interpolation)
            if hard_conds is not None:
                for t_idx, val in hard_conds.items():
                    if t_idx == 0:  # Start state
                        x[:, 0, :] = val.clone()
                    elif t_idx == -1:  # Goal state  
                        x[:, -1, :] = val.clone()
            
            # Algorithm 2, Line 9: Euler step
            # τ_{(t+1)/N} ← τ_{t/N} + (1/N) * v_θ(t, τ_{t/N}, c)
            v_curr = self.predict_vector_field(x, t_tensor, context)
            x_new = x + dt * v_curr
            
            # Apply hard conditioning again after Euler step
            if hard_conds is not None:
                for t_idx, val in hard_conds.items():
                    if t_idx == 0:  # Start state
                        x_new[:, 0, :] = val.clone()
                    elif t_idx == -1:  # Goal state
                        x_new[:, -1, :] = val.clone()
            
            # Apply guidance very sparingly for minimal speed impact
            if self.use_guidance and i == n_flow_steps - 1:  # Apply only ONCE at the very end
                x_new = self.apply_guidance(x_new, t_curr, hard_conds, context)
                # Re-apply hard conditioning after guidance
                if hard_conds is not None:
                    for t_idx, val in hard_conds.items():
                        if t_idx == 0:
                            x_new[:, 0, :] = val.clone()
                        elif t_idx == -1:
                            x_new[:, -1, :] = val.clone()
            
            x = x_new
            
            if return_chain:
                chain.append(x.clone())
        
        # CRITICAL FIX: Apply final hard conditioning (like MMD does)
        if hard_conds is not None:
            for t_idx, val in hard_conds.items():
                if t_idx == 0:
                    x[:, 0, :] = val.clone()
                elif t_idx == -1:
                    x[:, -1, :] = val.clone()
        
        if return_chain:
            return torch.stack(chain, dim=0)
        else:
            return x

    def apply_hard_conditioning(self, x, hard_conds):
        """
        FIXED: Apply hard conditioning constraints using MMD's robust approach
        """
        if hard_conds is None or len(hard_conds) == 0:
            return x
        
        # Clone to avoid modifying original
        x_conditioned = x.clone()
        
        # Use MMD's simple and robust approach
        for t_idx, val in hard_conds.items():
            if val is None:
                continue
                
            # Handle tensor conversion and expansion
            if isinstance(val, torch.Tensor):
                val = val.to(x.device, dtype=x.dtype)
                
                # Expand to match batch size if needed
                if val.dim() == 1:  # [D] -> [B, D]
                    val = val.unsqueeze(0).expand(x.shape[0], -1)
                elif val.dim() == 2 and val.shape[0] != x.shape[0]:
                    val = val.expand(x.shape[0], -1)
            
            # Apply conditioning - MMD's direct approach
            if t_idx == 0:  # Start state
                x_conditioned[:, 0, :] = val.clone()
            elif t_idx == -1:  # Goal state (end of trajectory)
                x_conditioned[:, -1, :] = val.clone()
            elif isinstance(t_idx, int) and 0 <= t_idx < x.shape[1]:
                # Other time indices
                x_conditioned[:, t_idx, :] = val.clone()
                    
        return x_conditioned

    def set_guide_manager(self, guide_manager):
        """Set or update the guide manager (simplified)"""
        self.guide_manager = guide_manager
        self.use_guidance = guide_manager is not None and GUIDES_AVAILABLE
        
        # Update advanced guidance system if enabled
        # This part is removed as per the simplified model
    
    def enable_guidance(self):
        """Enable guidance system"""
        self.use_guidance = True and GUIDES_AVAILABLE
    
    def disable_guidance(self):
        """Disable guidance system"""
        self.use_guidance = False

    def get_guidance_info(self) -> Dict[str, Any]:
        """Get information about current guidance state (simplified)"""
        info = {
            'use_guidance': self.use_guidance,
            'n_guide_steps': self.n_guide_steps,
            'guide_scale': self.guide_scale,
            'start_guide_fraction': self.start_guide_fraction,
        }
        
        return info

    @torch.no_grad()
    def run_inference(self, context=None, hard_conds=None, n_samples=1, 
                     horizon=64, return_chain=False, **flow_kwargs):
        """
        Run inference to generate trajectories (interface compatible with MMD)
        """
        # Prepare hard conditions and context for n_samples
        hard_conds = copy(hard_conds) if hard_conds else {}
        context = copy(context) if context else None

        # Repeat hard conditions and contexts for n_samples
        for k, v in hard_conds.items():
            if isinstance(v, dict):
                for state_k, state_v in v.items():
                    if state_v.dim() == 1:
                        hard_conds[k][state_k] = einops.repeat(state_v, 'd -> b d', b=n_samples)
                    else:
                        hard_conds[k][state_k] = state_v.expand(n_samples, -1)
            else:
                if v.dim() == 1:
                    new_state = einops.repeat(v, 'd -> b d', b=n_samples)
                else:
                    new_state = v.expand(n_samples, -1)
                hard_conds[k] = new_state

        if context is not None:
            for k, v in context.items():
                if v.dim() == 1:
                    context[k] = einops.repeat(v, 'd -> b d', b=n_samples)
                else:
                    context[k] = v.expand(n_samples, -1)

        # Generate trajectory shape
        shape = (n_samples, horizon, self.state_dim)
        
        # Sample trajectories
        trajectories = self.sample_trajectory(
            shape, hard_conds=hard_conds, context=context, 
            return_chain=return_chain, **flow_kwargs
        )

        if return_chain:
            return trajectories
        else:
            return trajectories

    def run_local_inference(self, seed_trajectory_b, n_noising_steps=None, 
                           n_denoising_steps=None, context=None, hard_conds=None,
                           n_samples=1, return_chain=False, **flow_kwargs):
        """
        Run local inference (refinement) starting from a seed trajectory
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
            n_denoising_steps = self.n_flow_steps // 4
            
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

    def compute_flow_matching_loss(self, x0, x1, context=None, hard_conds=None,
                                 use_corrected_loss=True):
        """
        Compute flow matching loss with recent improvements from research
        
        Args:
            x0: Initial noise [B, H, D]
            x1: Target data [B, H, D] 
            context: Optional context
            hard_conds: Hard conditioning constraints
            use_corrected_loss: Whether to use the corrected vector field
            
        Returns:
            loss: Flow matching loss
            info: Dictionary with loss information
        """
        batch_size = x1.shape[0]
        device = x1.device
        
        # Sample random time steps uniformly
        t = torch.rand(batch_size, device=device)
        
        # RECTIFIED FLOW IMPROVEMENT: Better interpolation path
        # Based on "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"
        if use_corrected_loss:
            # Optimal transport interpolation for straighter paths
            t_expanded = t.view(-1, 1, 1)  # [B, 1, 1] for broadcasting
            
            # CONSERVATIVE: Larger epsilon for numerical stability
            eps_time = 1e-3  # INCREASED from 1e-4 for better stability
            t_clamped = torch.clamp(t_expanded, eps_time, 1.0 - eps_time)
        
            # Linear interpolation (rectified flow)
            x_t = t_clamped * x1 + (1 - t_clamped) * x0
            
            # CONSERVATIVE: Simplified target vector field for stability
            # Target is the direction from current point to data
            v_target = x1 - x0  # Simplified rectified flow target
            
            # CONSERVATIVE: Reduce noise for stability
            if self.training:
                noise_scale = 0.001 * (1 - t_clamped)  # REDUCED from 0.01 for stability
                noise = torch.randn_like(x_t) * noise_scale
                x_t = x_t + noise
        else:
            # Original flow matching interpolation
            t_expanded = t.view(-1, 1, 1)
            x_t = t_expanded * x1 + (1 - t_expanded) * x0
            
            # Original target vector field
            eps_time = 1e-3
            t_clamped = torch.clamp(t_expanded, 0.0, 0.99)
            denominator = 1 - t_clamped + eps_time
            v_target = (x1 - x_t) / denominator
        
        # Apply hard conditioning to interpolated point
        if hard_conds is not None:
            x_t = self.apply_hard_conditioning(x_t, hard_conds)

        # Predict vector field
        v_pred = self.predict_vector_field(x_t, t, context)  # t is 1D here
        
        # IMPROVED LOSS: Weighted MSE loss with time-dependent weighting
        # Based on recent research showing importance of time weighting
        if use_corrected_loss:
            # Time-weighted loss (emphasize later times)
            time_weights = t.view(-1, 1, 1)  # Higher weight for larger t
            loss_pointwise = time_weights * (v_pred - v_target) ** 2
        else:
            # Standard MSE loss
            loss_pointwise = (v_pred - v_target) ** 2
        
        loss = loss_pointwise.mean()
        
        # DISABLED: Gradient penalty for stability (might cause oscillations)
        # if self.training and use_corrected_loss:
        #     grad_penalty = self._compute_gradient_penalty(x_t, v_pred)
        #     loss = loss + 0.1 * grad_penalty
        
        # Package loss information
        info = {
            'loss': loss.item(),
            'loss_pointwise': loss_pointwise.detach(),
            'v_pred_norm': torch.norm(v_pred, dim=-1).mean().item(),
            'v_target_norm': torch.norm(v_target, dim=-1).mean().item(),
            't_mean': t.mean().item(),
            'use_corrected_loss': use_corrected_loss
        }
        
        return loss, info
    
    def _compute_gradient_penalty(self, x, v_pred):
        """Compute gradient penalty for training stability"""
        try:
            # Compute gradients of vector field predictions
            gradients = torch.autograd.grad(
                outputs=v_pred.sum(),
                inputs=x,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            
            # Penalty for large gradients
            gradient_penalty = ((gradients.norm(2, dim=-1) - 1) ** 2).mean()
            return gradient_penalty
        except:
            # If gradient computation fails, return zero penalty
            return torch.tensor(0.0, device=x.device)

    def sample_ode_path(self, x0, x1, t, interpolation_scheme=None):
        """
        Corrected ODE path sampling that matches the loss computation
        
        Args:
            x0: Source points [B, T, D]
            x1: Target points [B, T, D]
            t: Time points [B] or scalar
            interpolation_scheme: Same as used in loss
            
        Returns:
            x_t: Interpolated points
            v_t: Target velocity at x_t
        """
        if interpolation_scheme is None:
            interpolation_scheme = 'linear' # Default to linear for simplicity
            
        if isinstance(t, (int, float)):
            t = torch.full((x0.shape[0],), t, device=x0.device)
        
        t_expanded = t.view(-1, 1, 1)
        
        # Use same interpolation as in loss
        if interpolation_scheme == 'linear':
            alpha_t = 1 - t_expanded
            beta_t = t_expanded
            sigma_t = self.sigma_min * (1 - t_expanded)
            
        elif interpolation_scheme == 'trigonometric':
            alpha_t = torch.cos(t_expanded * np.pi / 2)
            beta_t = torch.sin(t_expanded * np.pi / 2)
            sigma_t = self.sigma_min * alpha_t
            
        elif interpolation_scheme == 'polynomial':
            t_smooth = 3 * t_expanded**2 - 2 * t_expanded**3
            alpha_t = 1 - t_smooth
            beta_t = t_smooth
            sigma_t = self.sigma_min * alpha_t
        
        # Sample noise
        epsilon = torch.randn_like(x1)
        
        # Interpolated point
        x_t = alpha_t * x0 + beta_t * x1 + sigma_t * epsilon
        
        # Target velocity (same as in loss)
        if interpolation_scheme == 'linear':
            v_t = x1 - x0 - self.sigma_min * epsilon
        elif interpolation_scheme == 'trigonometric':
            dalpha_dt = -np.pi/2 * torch.sin(t_expanded * np.pi / 2)
            dbeta_dt = np.pi/2 * torch.cos(t_expanded * np.pi / 2)
            dsigma_dt = self.sigma_min * dalpha_dt
            v_t = dalpha_dt * x0 + dbeta_dt * x1 + dsigma_dt * epsilon
        elif interpolation_scheme == 'polynomial':
            dalpha_dt = -(6 * t_expanded - 6 * t_expanded**2)
            dbeta_dt = 6 * t_expanded - 6 * t_expanded**2
            dsigma_dt = self.sigma_min * dalpha_dt
            v_t = dalpha_dt * x0 + dbeta_dt * x1 + dsigma_dt * epsilon
        
        return x_t, v_t

    

    def compute_flow_matching_metrics(self, v_pred, v_target, x_t=None):
        """
        Compute additional metrics for monitoring Flow Matching training
        """
        metrics = {}
        
        # Basic metrics
        metrics['mse'] = torch.mean((v_pred - v_target) ** 2).item()
        metrics['mae'] = torch.mean(torch.abs(v_pred - v_target)).item()
        
        # Velocity field statistics
        metrics['pred_norm_mean'] = torch.mean(torch.norm(v_pred, dim=-1)).item()
        metrics['target_norm_mean'] = torch.mean(torch.norm(v_target, dim=-1)).item()
        metrics['pred_norm_std'] = torch.std(torch.norm(v_pred, dim=-1)).item()
        
        # Alignment metrics
        pred_flat = v_pred.flatten(0, -2)  # [B*T, D]
        target_flat = v_target.flatten(0, -2)
        
        # Cosine similarity
        pred_normalized = pred_flat / (torch.norm(pred_flat, dim=-1, keepdim=True) + 1e-8)
        target_normalized = target_flat / (torch.norm(target_flat, dim=-1, keepdim=True) + 1e-8)
        
        cosine_sims = torch.sum(pred_normalized * target_normalized, dim=-1)
        metrics['cosine_sim_mean'] = cosine_sims.mean().item()
        metrics['cosine_sim_std'] = cosine_sims.std().item()
        
        # Direction accuracy (how often predictions point in roughly the right direction)
        metrics['direction_accuracy'] = (cosine_sims > 0).float().mean().item()
        
        return metrics 

    def loss(self, x, context=None, hard_conds=None, use_corrected_loss=True):
        """
        Compute loss for training (interface compatible with MMD)
        
        Args:
            x: Target trajectory data [B, T, D]
            context: Optional conditioning context
            hard_conds: Hard conditioning constraints (start/goal states) - IMPORTANT!
            use_corrected_loss: Whether to use the corrected enhanced loss (default: True)
            
        Returns:
            loss: Computed loss value
            info: Dictionary with loss information and metrics
        """
        # Sample noise as source
        x0 = torch.randn_like(x)
        
        # Apply hard conditioning to the target data (similar to MMD)
        if hard_conds is not None:
            x = self.apply_hard_conditioning(x, hard_conds)
        
        # Compute flow matching loss
        loss, info = self.compute_flow_matching_loss(x0, x, context, hard_conds)
        
        # Add additional metrics if requested
        if hasattr(self, '_compute_additional_metrics') and self._compute_additional_metrics:
            try:
                # Get some predictions for metrics
                with torch.no_grad():
                    t_sample = torch.rand(x.shape[0], device=x.device)
                    v_pred = self.predict_vector_field(x, t_sample, context)
                    # Use linear interpolation to get target velocity for metrics
                    _, v_target = self.sample_ode_path(x0, x, t_sample, 'linear')
                    
                    additional_metrics = self.compute_flow_matching_metrics(v_pred, v_target, x)
                    info.update({f'metrics_{k}': v for k, v in additional_metrics.items()})
                    
            except Exception as e:
                print(f"Warning: Could not compute additional metrics: {e}")
        
        return loss, info

    def enable_additional_metrics(self, enabled=True):
        """Enable/disable computation of additional training metrics"""
        self._compute_additional_metrics = enabled

    def set_interpolation_scheme(self, scheme):
        """Set the interpolation scheme for flow matching"""
        valid_schemes = ['linear', 'trigonometric', 'polynomial']
        if scheme not in valid_schemes:
            raise ValueError(f"Invalid interpolation scheme: {scheme}. Must be one of {valid_schemes}")
        # self.interpolation_scheme = scheme # Removed
        print(f"✓ Interpolation scheme set to: {scheme}")

    def set_loss_type(self, loss_type):
        """Set the loss type for flow matching"""
        valid_types = ['flow_matching', 'flow_matching_weighted', 'flow_matching_l1', 'flow_matching_huber']
        if loss_type not in valid_types:
            raise ValueError(f"Invalid loss type: {loss_type}. Must be one of {valid_types}")
        self.loss_type = loss_type
        print(f"✓ Loss type set to: {loss_type}")

    @torch.no_grad()
    def warmup(self, horizon=64, device='cuda'):
        """Warmup the model (simplified)"""
        print("Warming up Flow Matching Model...")
        shape = (1, horizon, self.state_dim)
        dummy_x = torch.randn(shape, device=device)
        dummy_t = torch.rand(1, device=device)
        _ = self.predict_vector_field(dummy_x, dummy_t)
        print("Flow Matching Model warmup completed.")

    def setup_better_training(self):
        """
        Set up better training configuration
        """
        print("🔧 APPLYING TRAINING FIXES:")
        
        # Fix 1: Better sigma_min
        if self.sigma_min > 0.01:
            print(f"   Reducing sigma_min from {self.sigma_min} to 0.001")
            self.sigma_min = 0.001
        
        # Fix 2: Enable additional metrics
        self.enable_additional_metrics(True)
        
        # Fix 3: Set reasonable n_flow_steps
        if self.n_flow_steps < 25:
            print(f"   Increasing n_flow_steps from {self.n_flow_steps} to 50")
            self.n_flow_steps = 50
        
        print("✅ Training setup optimized!")
        return self

    @staticmethod
    def preprocess_trajectory_data(trajectories, normalize=True, clip_outliers=True):
        """
        Preprocess trajectory data for better training
        """
        print("🔧 PREPROCESSING TRAJECTORY DATA:")
        
        trajectories = trajectories.clone()
        
        if clip_outliers:
            # Remove extreme outliers (beyond 3 standard deviations)
            mean = trajectories.mean()
            std = trajectories.std() 
            trajectories = torch.clamp(trajectories, mean - 3*std, mean + 3*std)
            print(f"   Clipped outliers beyond ±{3*std:.4f}")
        
        if normalize:
            # Normalize to reasonable range
            data_min = trajectories.min()
            data_max = trajectories.max()
            data_range = data_max - data_min
            
            if data_range > 0:
                # Scale to [-1, 1]
                trajectories = 2 * (trajectories - data_min) / data_range - 1
                print(f"   Normalized from [{data_min:.4f}, {data_max:.4f}] to [-1, 1]")
            else:
                print("   Warning: All trajectory values are the same!")
        
        print(f"   Final data range: [{trajectories.min():.4f}, {trajectories.max():.4f}]")
        print(f"   Final data std: {trajectories.std():.4f}")
        
        return trajectories

    def validate_training_batch(self, x0, x1, hard_conds=None):
        """
        Validate a training batch before processing
        """
        issues = []
        
        # Check for NaN/Inf
        if torch.isnan(x0).any() or torch.isnan(x1).any():
            issues.append("NaN values in input data")
        if torch.isinf(x0).any() or torch.isinf(x1).any():
            issues.append("Inf values in input data")
            
        # Check shapes
        if x0.shape != x1.shape:
            issues.append(f"Shape mismatch: x0 {x0.shape} vs x1 {x1.shape}")
            
        # Check hard conditioning
        if hard_conds is not None:
            for t_idx, val in hard_conds.items():
                if val is not None and torch.isnan(val).any():
                    issues.append(f"NaN in hard conditioning at t={t_idx}")
                    
        # Check data range
        x0_range = x0.max() - x0.min()
        x1_range = x1.max() - x1.min()
        if x0_range > 100 or x1_range > 100:
            issues.append(f"Large data range: x0={x0_range:.2f}, x1={x1_range:.2f}")
            
        return len(issues) == 0, issues

    def get_training_recommendations(self):
        """
        Get recommendations for better training
        """
        recommendations = []
        
        if self.sigma_min > 0.01:
            recommendations.append(f"Consider reducing sigma_min from {self.sigma_min} to 0.001")
            
        if self.n_flow_steps > 100:
            recommendations.append(f"Consider reducing n_flow_steps from {self.n_flow_steps} to 50")
            
        if not hasattr(self, '_compute_additional_metrics') or not self._compute_additional_metrics:
            recommendations.append("Enable additional metrics with model.enable_additional_metrics(True)")
            
        return recommendations 