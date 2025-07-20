"""
Flow Matching Model for Trajectory Generation
Adapted from MMD's diffusion approach for multi-robot motion planning
ENHANCED with Adaptive ODE Integration and Learnable Guidance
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

# Import new advanced components
try:
    from mmf.models.flow_matching.adaptive_ode_solver import AdaptiveODESolver, create_adaptive_solver
    from mmf.models.flow_matching.learnable_guidance import (
        AdaptiveGuidanceManager, 
        ContextAwareGuidanceScheduler,
        create_advanced_guidance_system
    )
    ADVANCED_FEATURES_AVAILABLE = True
except ImportError:
    ADVANCED_FEATURES_AVAILABLE = False
    print("Warning: Advanced features not available. Using basic implementation.")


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
    Enhanced Flow Matching model for trajectory generation.
    
    Flow matching learns a vector field that continuously transforms 
    samples from a noise distribution to the data distribution.
    Unlike diffusion models, this happens in a single continuous flow.
    
    ENHANCED FEATURES:
    - Adaptive ODE integration with multiple solvers
    - Learnable guidance scaling with neural networks
    - Context-aware guidance scheduling
    - Temporal smoothing and adaptive clipping
    """

    def __init__(self,
                 model=None,
                 n_flow_steps=25,
                 sigma_min=1e-4,
                 loss_type='flow_matching',
                 context_model=None,
                 # Original guidance parameters
                 use_guidance=True,
                 guide_manager=None,
                 n_guide_steps=2,
                 guide_scale=1.0,
                 start_guide_fraction=0.8,
                 # NEW: Enhanced Flow Matching parameters
                 interpolation_scheme='linear',
                 max_grad_norm=None,
                 # NEW: Advanced ODE integration parameters
                 use_adaptive_ode=True,
                 ode_solver_config=None,
                 # NEW: Learnable guidance parameters
                 use_learnable_guidance=True,
                 learnable_guidance_config=None,
                 # NEW: Advanced guidance scheduling
                 use_guidance_scheduling=True,
                 guidance_schedule_config=None,
                 **kwargs):
        super().__init__()

        self.model = model
        self.context_model = context_model
        self.n_flow_steps = n_flow_steps
        self.state_dim = self.model.state_dim
        self.sigma_min = sigma_min
        self.loss_type = loss_type

        # Original guidance system (maintained for backward compatibility)
        self.use_guidance = use_guidance and GUIDES_AVAILABLE
        self.guide_manager = guide_manager
        self.n_guide_steps = n_guide_steps
        self.guide_scale = guide_scale
        self.start_guide_fraction = start_guide_fraction

        # NEW: Enhanced Flow Matching parameters
        self.interpolation_scheme = interpolation_scheme
        self.max_grad_norm = max_grad_norm

        # NEW: Advanced ODE integration
        self.use_adaptive_ode = use_adaptive_ode and ADVANCED_FEATURES_AVAILABLE
        if self.use_adaptive_ode:
            ode_config = ode_solver_config or {
                'method': 'dopri5',
                'rtol': 1e-5,
                'atol': 1e-7,
                'fallback_method': 'adaptive_heun'
            }
            self.adaptive_solver = create_adaptive_solver(ode_config)
        else:
            self.adaptive_solver = None

        # NEW: Learnable guidance system
        self.use_learnable_guidance = use_learnable_guidance and ADVANCED_FEATURES_AVAILABLE
        if self.use_learnable_guidance and self.use_guidance:
            self._setup_learnable_guidance(learnable_guidance_config)
        else:
            self.advanced_guidance_manager = None

        # NEW: Guidance scheduling
        self.use_guidance_scheduling = use_guidance_scheduling and ADVANCED_FEATURES_AVAILABLE
        if self.use_guidance_scheduling and self.advanced_guidance_manager is not None:
            self._setup_guidance_scheduling(guidance_schedule_config)
        else:
            self.guidance_scheduler = None

        # More parameters
        self.visualize_local_inference = False
        
        # Print enhanced configuration
        print(f"🔧 Enhanced FlowMatchingModel Configuration:")
        print(f"  n_flow_steps: {self.n_flow_steps}")
        print(f"  state_dim: {self.state_dim}")
        print(f"  sigma_min: {self.sigma_min}")
        print(f"  use_guidance: {self.use_guidance}")
        print(f"  use_adaptive_ode: {self.use_adaptive_ode}")
        print(f"  use_learnable_guidance: {self.use_learnable_guidance}")
        print(f"  use_guidance_scheduling: {self.use_guidance_scheduling}")
        print(f"  UNet architecture: {type(self.model).__name__}")

    def _setup_learnable_guidance(self, config):
        """Setup learnable guidance system"""
        if not ADVANCED_FEATURES_AVAILABLE:
            return
            
        config = config or {}
        
        # Create guidance functions list from existing guide_manager
        guidance_functions = []
        guidance_names = []
        
        if self.guide_manager is not None:
            # Extract guidance functions from existing manager
            if hasattr(self.guide_manager, 'guides'):
                for guide in self.guide_manager.guides:
                    guidance_functions.append(guide)
                    guidance_names.append(type(guide).__name__)
            else:
                # Fallback: create basic guidance functions
                guidance_functions = [self.guide_manager]
                guidance_names = ['combined_guidance']
        
        if guidance_functions:
            # Create advanced guidance system
            self.advanced_guidance_manager = create_advanced_guidance_system(
                guidance_functions=guidance_functions,
                guidance_names=guidance_names,
                config=config
            )
        else:
            self.advanced_guidance_manager = None

    def _setup_guidance_scheduling(self, config):
        """Setup guidance scheduling system"""
        if not ADVANCED_FEATURES_AVAILABLE or self.advanced_guidance_manager is None:
            return
            
        config = config or {}
        
        # The advanced guidance manager already includes scheduling
        # This is handled by the ContextAwareGuidanceScheduler
        self.guidance_scheduler = self.advanced_guidance_manager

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
        Predict the vector field v_t(x) at time t
        """
        # Handle context processing
        processed_context = None
        if self.context_model is not None and context is not None:
            processed_context = self.context_model(context)
        else:
            # Always provide dummy context for the UNet model
            batch_size = x_t.shape[0]
            device = x_t.device
            context_dim = getattr(self.model, 'conditioning_embed_dim', 32)
            processed_context = torch.zeros(
                (batch_size, context_dim), 
                device=device, 
                dtype=x_t.dtype
            )
        
        # Handle time input for the model
        if hasattr(self.model, 'expects_continuous_time') and self.model.expects_continuous_time:
            t_input = t
        else:
            t_input = (t * (self.n_flow_steps - 1)).long().clamp(0, self.n_flow_steps - 1)
        
        # Predict the vector field
        v_t = self.model(x_t, t_input, processed_context)
        
        return v_t

    def sample_ode_path(self, x0, x1, t):
        """
        Sample a point along the ODE path from x0 to x1 at time t
        """
        # Reshape t for broadcasting
        t = t.view(-1, 1, 1)
        
        # FIXED: Use simpler, consistent noise scaling (matching loss function)
        sigma_t = self.sigma_min * (1 - t)
        
        epsilon = torch.randn_like(x1)
        
        # Linear interpolation path with time-dependent noise
        x_t = (1 - t) * x0 + t * x1 + sigma_t * epsilon
        
        v_t = x1 - x0 - self.sigma_min * epsilon
        
        return x_t, v_t

    def apply_guidance(self, x, t, hard_conds=None, context=None):
        """
        ENHANCED: Apply guidance using advanced or traditional methods
        """
        if not self.use_guidance:
            return x
        
        # Use advanced guidance system if available
        if self.use_learnable_guidance and self.advanced_guidance_manager is not None:
            return self._apply_advanced_guidance(x, t, hard_conds, context)
        else:
            return self._apply_traditional_guidance(x, t, hard_conds)

    def _apply_advanced_guidance(self, x, t, hard_conds=None, context=None):
        """Apply advanced learnable guidance"""
        if self.advanced_guidance_manager is None:
            return x
        
        # Only apply guidance after start_guide_fraction
        if isinstance(t, torch.Tensor):
            t_scalar = t.mean().item()
        else:
            t_scalar = float(t)
            
        if t_scalar < self.start_guide_fraction:
            return x
        
        try:
            # Create a tensor with gradients enabled
            x_for_guidance = x.detach().clone().requires_grad_(True)
            
            # Compute advanced guidance gradients
            with torch.enable_grad():
                if self.use_guidance_scheduling and self.guidance_scheduler is not None:
                    guidance_grad = self.guidance_scheduler(x_for_guidance, t, context, hard_conds)
                else:
                    guidance_grad = self.advanced_guidance_manager(x_for_guidance, t, context, hard_conds)
            
            # Apply guidance
            if guidance_grad is not None and not torch.isnan(guidance_grad).any():
                # Apply masking for hard conditions
                if hard_conds is not None:
                    for t_idx in hard_conds.keys():
                        guidance_grad[:, t_idx] = 0.0
                
                # Apply guidance (scaling is handled by advanced system)
                x_guided = x + guidance_grad.detach()
            else:
                x_guided = x
                
        except Exception as e:
            print(f"Warning: Advanced guidance failed: {e}")
            x_guided = x
        
        return x_guided

    def _apply_traditional_guidance(self, x, t, hard_conds=None):
        """Apply traditional guidance (original implementation)"""
        if self.guide_manager is None:
            return x
        
        # Only apply guidance after start_guide_fraction
        if isinstance(t, torch.Tensor):
            t_scalar = t.mean().item()
        else:
            t_scalar = float(t)
            
        if t_scalar < self.start_guide_fraction:
            return x
        
        # Traditional guidance scaling
        dt = 1.0 / self.n_flow_steps
        scaled_guide_scale = self.guide_scale * dt
        
        x_guided = x.clone()
        
        for _ in range(self.n_guide_steps):
            try:
                x_for_guidance = x_guided.detach().clone().requires_grad_(True)
                
                with torch.enable_grad():
                    guidance_grad = self.guide_manager(x_for_guidance)
                
                if guidance_grad is not None and not torch.isnan(guidance_grad).any():
                    masked_grad = guidance_grad.clone()
                    if hard_conds is not None:
                        for t_idx in hard_conds.keys():
                            masked_grad[:, t_idx] = 0.0
                    
                    x_guided = x_guided + scaled_guide_scale * masked_grad.detach()
                
            except Exception as e:
                if "grad" not in str(e).lower():
                    print(f"Warning: Traditional guidance failed: {e}")
                break
        
        return x_guided

    @torch.no_grad()
    def sample_trajectory(self, shape, hard_conds=None, context=None, 
                         return_chain=False, n_flow_steps=None,
                         warm_start_path=None, use_adaptive_solver=None, **kwargs):
        """
        ENHANCED: Sample trajectory with optional adaptive ODE integration
        """
        device = next(self.parameters()).device
        batch_size = shape[0]
        
        if n_flow_steps is None:
            n_flow_steps = self.n_flow_steps
        
        # Determine whether to use adaptive solver
        if use_adaptive_solver is None:
            use_adaptive_solver = self.use_adaptive_ode
        
        # Initialize trajectory
        if warm_start_path is not None:
            x = warm_start_path.clone()
        else:
            x = torch.randn(shape, device=device)
            
        # Apply hard conditioning at start
        x = self.apply_hard_conditioning(x, hard_conds)
        
        # Choose integration method
        if use_adaptive_solver and self.adaptive_solver is not None:
            return self._sample_with_adaptive_ode(x, hard_conds, context, return_chain, n_flow_steps)
        else:
            return self._sample_with_fixed_step(x, hard_conds, context, return_chain, n_flow_steps)

    def _sample_with_adaptive_ode(self, x0, hard_conds, context, return_chain, n_flow_steps):
        """Sample using adaptive ODE solver"""
        device = x0.device
        
        # Create time span
        t_span = torch.linspace(0, 1, n_flow_steps + 1, device=device)
        
        # Solve ODE
        solution = self.adaptive_solver.solve(
            model=self,
            x0=x0,
            t_span=t_span,
            context=context,
            hard_conds=hard_conds,
            return_intermediate=return_chain
        )
        
        return solution

    def _sample_with_fixed_step(self, x, hard_conds, context, return_chain, n_flow_steps):
        """Sample using fixed-step integration (original method)"""
        device = x.device
        batch_size = x.shape[0]
        
        chain = [x.clone()] if return_chain else None
        
        # Integrate the ODE using Heun's method
        dt = 1.0 / n_flow_steps
        
        for i in range(n_flow_steps):
            t = torch.full((batch_size,), i * dt, device=device)
            t_normalized = i / n_flow_steps
            
            # Predictor step
            v_t = self.predict_vector_field(x, t, context)
            x_pred = x + dt * v_t
            
            # Apply hard conditioning to predictor
            x_pred = self.apply_hard_conditioning(x_pred, hard_conds)
            
            # Corrector step
            t_next = torch.full((batch_size,), (i + 1) * dt, device=device)
            v_t_next = self.predict_vector_field(x_pred, t_next, context)
            
            # Average and update
            v_avg = (v_t + v_t_next) / 2
            x = x + dt * v_avg
            
            # Apply hard conditioning after each step
            x = self.apply_hard_conditioning(x, hard_conds)
            
            # Apply guidance after hard conditioning
            x = self.apply_guidance(x, t_normalized, hard_conds, context)
            
            # Apply hard conditioning again after guidance
            x = self.apply_hard_conditioning(x, hard_conds)
            
            if return_chain:
                chain.append(x.clone())
        
        if return_chain:
            return torch.stack(chain, dim=0)
        else:
            return x

    def apply_hard_conditioning(self, x, hard_conds):
        """Apply hard conditioning constraints"""
        if hard_conds is None:
            return x
            
        x_conditioned = x.clone()
            
        for t_idx, state in hard_conds.items():
            if isinstance(state, dict):
                # Partial state conditioning
                for state_idx, state_val in state.items():
                    if isinstance(state_val, torch.Tensor):
                        x_conditioned[:, t_idx, state_idx] = state_val
                    else:
                        x_conditioned[:, t_idx, state_idx] = state_val
            else:
                # Full state conditioning
                if isinstance(state, torch.Tensor):
                    x_conditioned[:, t_idx] = state
                else:
                    x_conditioned[:, t_idx] = state
                
        return x_conditioned

    def set_guide_manager(self, guide_manager):
        """Set or update the guide manager"""
        self.guide_manager = guide_manager
        self.use_guidance = guide_manager is not None and GUIDES_AVAILABLE
        
        # Update advanced guidance system if enabled
        if self.use_learnable_guidance and ADVANCED_FEATURES_AVAILABLE:
            self._setup_learnable_guidance(None)
    
    def enable_guidance(self):
        """Enable guidance system"""
        self.use_guidance = True and GUIDES_AVAILABLE
    
    def disable_guidance(self):
        """Disable guidance system"""
        self.use_guidance = False

    def get_guidance_info(self) -> Dict[str, Any]:
        """Get information about current guidance state"""
        info = {
            'use_guidance': self.use_guidance,
            'use_adaptive_ode': self.use_adaptive_ode,
            'use_learnable_guidance': self.use_learnable_guidance,
            'use_guidance_scheduling': self.use_guidance_scheduling,
        }
        
        # Add advanced guidance info if available
        if self.advanced_guidance_manager is not None:
            if hasattr(self.advanced_guidance_manager, 'guidance_manager'):
                guidance_manager = self.advanced_guidance_manager.guidance_manager
                if hasattr(guidance_manager, 'get_guidance_info'):
                    info.update(guidance_manager.get_guidance_info())
        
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

    def compute_flow_matching_loss(self, x0, x1, context=None):
        """
        Compute the flow matching loss with CORRECTED CFM formulation
        """
        batch_size = x1.shape[0]
        device = x1.device
        
        # Sample random time τ from [0, 1]
        tau = torch.rand(batch_size, device=device)
        tau_reshaped = tau.view(-1, 1, 1)
        
        # FIXED: Use simpler, more stable noise scaling
        # Instead of computing signal_scale, use a fixed scale that works well
        sigma_t = self.sigma_min * (1 - tau_reshaped)
        
        epsilon = torch.randn_like(x1)
        x_t = (1 - tau_reshaped) * x0 + tau_reshaped * x1 + sigma_t * epsilon
        
        # Predict vector field
        v_t_pred = self.predict_vector_field(x_t, tau, context)
        
        # CORRECTED: Proper CFM target velocity field (simplified)
        # For x_t = (1-t)*x0 + t*x1 + σ_t*ε where σ_t = σ_min*(1-t)
        # The velocity field is: dx_t/dt = x1 - x0 - σ_min*ε
        target_v = x1 - x0 - self.sigma_min * epsilon
        
        # Compute loss
        if self.loss_type == 'flow_matching':
            loss = torch.mean((v_t_pred - target_v) ** 2)
        elif self.loss_type == 'flow_matching_l1':
            loss = torch.mean(torch.abs(v_t_pred - target_v))
        elif self.loss_type == 'flow_matching_huber':
            loss = torch.nn.functional.huber_loss(v_t_pred, target_v)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")
        
        info = {
            'flow_matching_loss': loss.item(),
            'mean_vector_field_norm': torch.mean(torch.norm(v_t_pred, dim=-1)).item(),
            'mean_target_velocity_norm': torch.mean(torch.norm(target_v, dim=-1)).item(),
            'effective_sigma': self.sigma_min,
            'loss_type': self.loss_type,
            'guidance_enabled': self.use_guidance,
            **self.get_guidance_info()
        }
        
        return loss, info

    def compute_flow_matching_loss_corrected(self, x0, x1, context=None, 
                                           interpolation_scheme=None,
                                           eps=1e-5):
        """
        Compute the flow matching loss with proper CFM formulation
        
        Key corrections:
        1. Use proper CFM interpolation paths
        2. Consistent velocity field computation
        3. Better numerical stability
        4. Support for different interpolation schemes
        
        Args:
            x0: Source samples (noise) [B, T, D]
            x1: Target samples (data) [B, T, D] 
            context: Optional conditioning context
            interpolation_scheme: 'linear', 'trigonometric', or 'polynomial'
            eps: Small epsilon for numerical stability
            
        Returns:
            loss: Flow matching loss
            info: Dictionary with loss information
        """
        if interpolation_scheme is None:
            interpolation_scheme = self.interpolation_scheme
            
        batch_size = x1.shape[0]
        device = x1.device
        
        # Sample random time t from [0, 1]
        t = torch.rand(batch_size, device=device)
        t_expanded = t.view(-1, 1, 1)  # [B, 1, 1] for broadcasting
        
        # Choose interpolation scheme
        if interpolation_scheme == 'linear':
            # Standard linear interpolation: x_t = (1-t)*x0 + t*x1 + σ(t)*ε
            alpha_t = 1 - t_expanded
            beta_t = t_expanded
            
            # Noise schedule: σ(t) = σ_min * (1-t) for stability
            sigma_t = self.sigma_min * (1 - t_expanded)
            
        elif interpolation_scheme == 'trigonometric':
            # Trigonometric interpolation for smoother paths
            alpha_t = torch.cos(t_expanded * np.pi / 2)
            beta_t = torch.sin(t_expanded * np.pi / 2)
            sigma_t = self.sigma_min * alpha_t
            
        elif interpolation_scheme == 'polynomial':
            # Polynomial interpolation: smoother at boundaries
            # Using 3t²-2t³ (smooth step function)
            t_smooth = 3 * t_expanded**2 - 2 * t_expanded**3
            alpha_t = 1 - t_smooth
            beta_t = t_smooth
            sigma_t = self.sigma_min * alpha_t
            
        else:
            raise ValueError(f"Unknown interpolation scheme: {interpolation_scheme}")
        
        # Sample noise
        epsilon = torch.randn_like(x1)
        
        # Construct interpolated path: x_t = α(t)*x0 + β(t)*x1 + σ(t)*ε
        x_t = alpha_t * x0 + beta_t * x1 + sigma_t * epsilon
        
        # Predict vector field v_θ(x_t, t)
        v_pred = self.predict_vector_field(x_t, t, context)
        
        # Compute target velocity field u_t(x_t) = dx_t/dt
        if interpolation_scheme == 'linear':
            # For linear: dx_t/dt = x1 - x0 - σ_min * ε
            v_target = x1 - x0 - self.sigma_min * epsilon
            
        elif interpolation_scheme == 'trigonometric':
            # For trigonometric: need to compute derivatives
            dalpha_dt = -np.pi/2 * torch.sin(t_expanded * np.pi / 2)
            dbeta_dt = np.pi/2 * torch.cos(t_expanded * np.pi / 2)
            dsigma_dt = self.sigma_min * dalpha_dt
            
            v_target = dalpha_dt * x0 + dbeta_dt * x1 + dsigma_dt * epsilon
            
        elif interpolation_scheme == 'polynomial':
            # For polynomial: compute derivatives of smooth step
            dalpha_dt = -(6 * t_expanded - 6 * t_expanded**2)
            dbeta_dt = 6 * t_expanded - 6 * t_expanded**2
            dsigma_dt = self.sigma_min * dalpha_dt
            
            v_target = dalpha_dt * x0 + dbeta_dt * x1 + dsigma_dt * epsilon
        
        # Optional: Apply gradient clipping for stability
        if self.max_grad_norm is not None:
            v_pred = torch.clamp(v_pred, -self.max_grad_norm, self.max_grad_norm)
            v_target = torch.clamp(v_target, -self.max_grad_norm, self.max_grad_norm)
        
        # Compute loss with optional weighting
        if self.loss_type == 'flow_matching':
            # Standard L2 loss
            loss = torch.mean((v_pred - v_target) ** 2)
            
        elif self.loss_type == 'flow_matching_weighted':
            # Time-weighted loss (emphasize later times)
            weight = t_expanded + eps  # Avoid zero weights
            loss = torch.mean(weight * (v_pred - v_target) ** 2)
            
        elif self.loss_type == 'flow_matching_l1':
            # L1 loss for robustness
            loss = torch.mean(torch.abs(v_pred - v_target))
            
        elif self.loss_type == 'flow_matching_huber':
            # Huber loss for robustness to outliers
            loss = torch.nn.functional.huber_loss(v_pred, v_target, delta=1.0)
            
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")
        
        # Compute diagnostics
        info = {
            'flow_matching_loss': loss.item(),
            'interpolation_scheme': interpolation_scheme,
            'mean_time': t.mean().item(),
            'std_time': t.std().item(),
            'mean_pred_norm': torch.mean(torch.norm(v_pred, dim=-1)).item(),
            'mean_target_norm': torch.mean(torch.norm(v_target, dim=-1)).item(),
            'mean_sigma': sigma_t.mean().item(),
            'max_sigma': sigma_t.max().item(),
            'loss_type': self.loss_type,
            'sigma_min': self.sigma_min,
            'guidance_enabled': self.use_guidance,
            'max_grad_norm': self.max_grad_norm,
        }
        
        # Add velocity field statistics for debugging
        pred_mean = v_pred.mean(dim=(0, 1))  # [D]
        target_mean = v_target.mean(dim=(0, 1))  # [D]
        
        # Compute cosine similarity safely
        pred_mean_norm = torch.norm(pred_mean)
        target_mean_norm = torch.norm(target_mean)
        
        if pred_mean_norm > 1e-8 and target_mean_norm > 1e-8:
            cosine_sim = torch.nn.functional.cosine_similarity(
                pred_mean.unsqueeze(0), target_mean.unsqueeze(0)
            ).item()
        else:
            cosine_sim = 0.0
        
        info.update({
            'pred_velocity_mean_norm': pred_mean_norm.item(),
            'target_velocity_mean_norm': target_mean_norm.item(),
            'velocity_cosine_sim': cosine_sim,
        })
        
        # Add guidance info if available
        if hasattr(self, 'get_guidance_info'):
            info.update(self.get_guidance_info())
        
        return loss, info

    def sample_ode_path_corrected(self, x0, x1, t, interpolation_scheme=None):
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
            interpolation_scheme = self.interpolation_scheme
            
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

    def validate_flow_matching_setup(self, x0, x1):
        """
        Validate that the Flow Matching setup is correct
        """
        print("🔍 Validating Flow Matching Setup...")
        
        # Check dimensions
        assert x0.shape == x1.shape, f"Shape mismatch: x0 {x0.shape} vs x1 {x1.shape}"
        print(f"✓ Shapes match: {x0.shape}")
        
        # Check for NaN/Inf values
        if torch.isnan(x0).any() or torch.isnan(x1).any():
            print("❌ NaN values detected in input data!")
            return False
        
        if torch.isinf(x0).any() or torch.isinf(x1).any():
            print("❌ Inf values detected in input data!")
            return False
        
        # Check that x0 and x1 are different enough
        diff_norm = torch.norm(x1 - x0, dim=-1).mean()
        print(f"✓ Mean data-noise distance: {diff_norm:.4f}")
        
        if diff_norm < 0.1:
            print("⚠️  Warning: x0 and x1 are very similar. Consider using larger noise scale.")
        
        # Check data range
        print(f"✓ x0 range: [{x0.min():.4f}, {x0.max():.4f}]")
        print(f"✓ x1 range: [{x1.min():.4f}, {x1.max():.4f}]")
        
        # Check sigma_min
        print(f"✓ sigma_min: {self.sigma_min}")
        print(f"✓ interpolation_scheme: {self.interpolation_scheme}")
        print(f"✓ loss_type: {self.loss_type}")
        
        if self.sigma_min > 0.1:
            print("⚠️  Warning: sigma_min might be too large")
        if self.sigma_min < 1e-6:
            print("⚠️  Warning: sigma_min might be too small (numerical issues)")
        
        # Test forward pass
        try:
            with torch.no_grad():
                t = torch.rand(x0.shape[0], device=x0.device)
                v_pred = self.predict_vector_field(x0, t)
                print(f"✓ Forward pass works, output shape: {v_pred.shape}")
        except Exception as e:
            print(f"❌ Forward pass failed: {e}")
            return False
        
        # Test loss computation
        try:
            loss, info = self.compute_flow_matching_loss_corrected(x0[:2], x1[:2])
            print(f"✓ Loss computation works: {loss:.4f}")
            print(f"✓ Loss info keys: {list(info.keys())}")
        except Exception as e:
            print(f"❌ Loss computation failed: {e}")
            return False
        
        print("✅ Validation complete!")
        return True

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
            hard_conds: Hard conditioning constraints (start/goal states)
            use_corrected_loss: Whether to use the corrected enhanced loss (default: True)
            
        Returns:
            loss: Computed loss value
            info: Dictionary with loss information and metrics
        """
        # Sample noise as source
        x0 = torch.randn_like(x)
        
        # Use corrected loss implementation by default
        if use_corrected_loss:
            loss, info = self.compute_flow_matching_loss_corrected(x0, x, context)
        else:
            # Fallback to original loss (for compatibility)
            loss, info = self.compute_flow_matching_loss(x0, x, context)
        
        # Add additional metrics if requested
        if hasattr(self, '_compute_additional_metrics') and self._compute_additional_metrics:
            try:
                # Get some predictions for metrics
                with torch.no_grad():
                    t_sample = torch.rand(x.shape[0], device=x.device)
                    v_pred = self.predict_vector_field(x, t_sample, context)
                    # Use linear interpolation to get target velocity for metrics
                    _, v_target = self.sample_ode_path_corrected(x0, x, t_sample, 'linear')
                    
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
        self.interpolation_scheme = scheme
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
        """Warmup the model (interface compatible with MMD)"""
        print("Warming up Enhanced FlowMatchingModel...")
        shape = (1, horizon, self.state_dim)
        dummy_x = torch.randn(shape, device=device)
        dummy_t = torch.rand(1, device=device)
        _ = self.predict_vector_field(dummy_x, dummy_t)
        print("Enhanced FlowMatchingModel warmup completed.") 