"""
Learnable Guidance System for Flow Matching
Implements adaptive guidance scaling using small neural networks
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List, Tuple
import math


class TimeContextEmbedding(nn.Module):
    """
    Embedding layer for time and context information
    """
    
    def __init__(self, 
                 time_embed_dim: int = 32,
                 context_dim: int = 0,
                 max_time_steps: int = 1000):
        super().__init__()
        
        self.time_embed_dim = time_embed_dim
        self.context_dim = context_dim
        self.max_time_steps = max_time_steps
        
        # Sinusoidal time embedding (similar to transformer positional encoding)
        self.time_embedding = nn.Linear(time_embed_dim, time_embed_dim)
        
        # Context projection if needed
        if context_dim > 0:
            self.context_proj = nn.Linear(context_dim, time_embed_dim)
        else:
            self.context_proj = None
            
        # Combined embedding
        input_dim = time_embed_dim + (time_embed_dim if context_dim > 0 else 0)
        self.combined_proj = nn.Linear(input_dim, time_embed_dim)
        
    def forward(self, t: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Create time-context embedding
        
        Args:
            t: Time tensor [batch] or [batch, 1]
            context: Optional context tensor [batch, context_dim]
            
        Returns:
            Combined embedding [batch, time_embed_dim]
        """
        batch_size = t.shape[0]
        
        # Ensure t is properly shaped
        if t.dim() == 1:
            t = t.unsqueeze(1)
        
        # Create sinusoidal time embedding
        time_embed = self._create_sinusoidal_embedding(t, self.time_embed_dim)
        time_embed = self.time_embedding(time_embed)
        
        # Combine with context if available
        if context is not None and self.context_proj is not None:
            context_embed = self.context_proj(context)
            combined = torch.cat([time_embed, context_embed], dim=-1)
        else:
            combined = time_embed
            
        return self.combined_proj(combined)
    
    def _create_sinusoidal_embedding(self, t: torch.Tensor, embed_dim: int) -> torch.Tensor:
        """Create sinusoidal positional embeddings for time"""
        device = t.device
        half_dim = embed_dim // 2
        
        # Create frequency components
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=device) / half_dim
        )
        
        # Apply to time
        args = t * freqs.unsqueeze(0)
        
        # Create sin/cos embeddings
        sin_embed = torch.sin(args)
        cos_embed = torch.cos(args)
        
        # Concatenate
        embedding = torch.cat([sin_embed, cos_embed], dim=-1)
        
        # Handle odd embedding dimensions
        if embed_dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            
        return embedding


class LearnableGuidanceScaler(nn.Module):
    """
    Learnable guidance scaling network that adapts based on time and context
    """
    
    def __init__(self,
                 time_embed_dim: int = 32,
                 context_dim: int = 0,
                 hidden_dim: int = 64,
                 num_guidance_types: int = 3,  # collision, smoothness, goal
                 min_scale: float = 0.0,
                 max_scale: float = 5.0,
                 use_attention: bool = False):
        super().__init__()
        
        self.num_guidance_types = num_guidance_types
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.use_attention = use_attention
        
        # Time-context embedding
        self.embedding = TimeContextEmbedding(time_embed_dim, context_dim)
        
        # Main scaling network
        self.scale_net = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_guidance_types)
        )
        
        # Optional attention mechanism for guidance type weighting
        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=4,
                batch_first=True
            )
            self.attention_proj = nn.Linear(time_embed_dim, hidden_dim)
        
        # Initialize to reasonable defaults
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights to produce reasonable initial scaling"""
        # Initialize final layer to output moderate scales
        with torch.no_grad():
            self.scale_net[-1].weight.fill_(0.0)
            self.scale_net[-1].bias.fill_(1.0)  # Start with scale = 1.0
    
    def forward(self, 
                t: torch.Tensor, 
                context: Optional[torch.Tensor] = None,
                guidance_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute adaptive guidance scales
        
        Args:
            t: Time tensor [batch] or [batch, 1]
            context: Optional context tensor [batch, context_dim]
            guidance_features: Optional features about current guidance state [batch, feature_dim]
            
        Returns:
            Guidance scales [batch, num_guidance_types]
        """
        # Get time-context embedding
        embed = self.embedding(t, context)
        
        # Apply attention if enabled
        if self.use_attention and guidance_features is not None:
            query = self.attention_proj(embed).unsqueeze(1)
            key = value = guidance_features.unsqueeze(1)
            
            attended, _ = self.attention(query, key, value)
            embed = embed + attended.squeeze(1)
        
        # Compute raw scales
        raw_scales = self.scale_net(embed)
        
        # Apply sigmoid and scale to [min_scale, max_scale]
        scales = torch.sigmoid(raw_scales)
        scales = self.min_scale + scales * (self.max_scale - self.min_scale)
        
        return scales


class AdaptiveGuidanceManager(nn.Module):
    """
    Advanced guidance manager with learnable scaling and sophisticated control
    """
    
    def __init__(self,
                 guidance_functions: List[nn.Module],
                 guidance_names: List[str],
                 time_embed_dim: int = 32,
                 context_dim: int = 0,
                 hidden_dim: int = 64,
                 use_learnable_scaling: bool = True,
                 use_temporal_smoothing: bool = True,
                 smoothing_alpha: float = 0.9,
                 adaptive_clipping: bool = True,
                 **kwargs):
        super().__init__()
        
        self.guidance_functions = nn.ModuleList(guidance_functions)
        self.guidance_names = guidance_names
        self.use_learnable_scaling = use_learnable_scaling
        self.use_temporal_smoothing = use_temporal_smoothing
        self.smoothing_alpha = smoothing_alpha
        self.adaptive_clipping = adaptive_clipping
        
        # Learnable guidance scaler
        if use_learnable_scaling:
            self.scaler = LearnableGuidanceScaler(
                time_embed_dim=time_embed_dim,
                context_dim=context_dim,
                hidden_dim=hidden_dim,
                num_guidance_types=len(guidance_functions),
                **kwargs
            )
        
        # Temporal smoothing buffers
        if use_temporal_smoothing:
            self.register_buffer('prev_scales', torch.ones(len(guidance_functions)))
            self.register_buffer('prev_gradients', torch.zeros(1))  # Will be resized dynamically
        
        # Adaptive clipping parameters
        if adaptive_clipping:
            self.register_buffer('gradient_history', torch.zeros(100))  # Rolling history
            self.register_buffer('history_idx', torch.zeros(1, dtype=torch.long))
    
    def forward(self, 
                x: torch.Tensor,
                t: torch.Tensor,
                context: Optional[Dict] = None,
                hard_conds: Optional[Dict] = None) -> torch.Tensor:
        """
        Compute adaptive guidance gradients
        
        Args:
            x: Current trajectory [batch, horizon, state_dim]
            t: Current time [batch] or scalar
            context: Optional context information
            hard_conds: Hard conditioning constraints
            
        Returns:
            Combined guidance gradient [batch, horizon, state_dim]
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Ensure t is properly shaped
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(batch_size)
        elif t.shape[0] == 1:
            t = t.expand(batch_size)
        
        # Compute individual guidance gradients
        guidance_gradients = []
        guidance_magnitudes = []
        
        for i, guidance_fn in enumerate(self.guidance_functions):
            try:
                # Compute guidance gradient
                grad = guidance_fn(x, t, context, hard_conds)
                
                if grad is not None:
                    guidance_gradients.append(grad)
                    guidance_magnitudes.append(torch.norm(grad, dim=(-2, -1)).mean())
                else:
                    guidance_gradients.append(torch.zeros_like(x))
                    guidance_magnitudes.append(torch.tensor(0.0, device=device))
                    
            except Exception as e:
                print(f"Warning: Guidance function {self.guidance_names[i]} failed: {e}")
                guidance_gradients.append(torch.zeros_like(x))
                guidance_magnitudes.append(torch.tensor(0.0, device=device))
        
        # Stack gradients and magnitudes
        if guidance_gradients:
            stacked_gradients = torch.stack(guidance_gradients, dim=0)  # [num_guides, batch, horizon, state_dim]
            stacked_magnitudes = torch.stack(guidance_magnitudes, dim=0)  # [num_guides]
        else:
            return torch.zeros_like(x)
        
        # Compute adaptive scales
        if self.use_learnable_scaling:
            # Create context tensor for scaling network
            context_tensor = None
            if context is not None:
                # Simple context encoding (can be made more sophisticated)
                context_features = []
                for key, value in context.items():
                    if isinstance(value, torch.Tensor):
                        context_features.append(value.mean(dim=tuple(range(1, value.dim()))))
                
                if context_features:
                    context_tensor = torch.cat(context_features, dim=-1)
            
            # Compute learnable scales
            scales = self.scaler(t, context_tensor, stacked_magnitudes.unsqueeze(0))  # [batch, num_guides]
            
            # Apply temporal smoothing
            if self.use_temporal_smoothing:
                current_scales = scales.mean(dim=0)  # Average over batch
                smoothed_scales = self.smoothing_alpha * self.prev_scales + (1 - self.smoothing_alpha) * current_scales
                self.prev_scales.copy_(smoothed_scales)
                
                # Apply smoothed scales
                scales = smoothed_scales.unsqueeze(0).expand_as(scales)
        else:
            # Use fixed scales
            scales = torch.ones(batch_size, len(self.guidance_functions), device=device)
        
        # Apply scales to gradients
        scales_expanded = scales.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [batch, num_guides, 1, 1, 1]
        scaled_gradients = stacked_gradients * scales_expanded.transpose(0, 1)  # [num_guides, batch, horizon, state_dim]
        
        # Combine guidance gradients
        combined_gradient = scaled_gradients.sum(dim=0)  # [batch, horizon, state_dim]
        
        # Adaptive gradient clipping
        if self.adaptive_clipping:
            combined_gradient = self._adaptive_clip_gradients(combined_gradient)
        
        return combined_gradient
    
    def _adaptive_clip_gradients(self, gradients: torch.Tensor) -> torch.Tensor:
        """Apply adaptive gradient clipping based on historical statistics"""
        grad_norm = torch.norm(gradients, dim=(-2, -1)).mean()
        
        # Update gradient history
        idx = self.history_idx.item()
        self.gradient_history[idx] = grad_norm
        self.history_idx.fill_((idx + 1) % self.gradient_history.shape[0])
        
        # Compute adaptive clip threshold
        history_mean = self.gradient_history.mean()
        history_std = self.gradient_history.std()
        
        # Clip threshold: mean + 2*std (adaptive to recent gradient magnitudes)
        clip_threshold = history_mean + 2 * history_std
        
        # Apply clipping if needed
        if grad_norm > clip_threshold and clip_threshold > 0:
            gradients = gradients * (clip_threshold / grad_norm)
        
        return gradients
    
    def get_guidance_info(self) -> Dict[str, float]:
        """Get information about current guidance state"""
        info = {}
        
        if self.use_learnable_scaling:
            info['learnable_scaling'] = True
            if hasattr(self, 'prev_scales'):
                for i, name in enumerate(self.guidance_names):
                    info[f'scale_{name}'] = self.prev_scales[i].item()
        
        if self.adaptive_clipping:
            info['adaptive_clipping'] = True
            info['gradient_history_mean'] = self.gradient_history.mean().item()
            info['gradient_history_std'] = self.gradient_history.std().item()
        
        return info


class ContextAwareGuidanceScheduler(nn.Module):
    """
    Context-aware guidance scheduler that adapts guidance intensity based on 
    trajectory progress, environment complexity, and task requirements
    """
    
    def __init__(self,
                 guidance_manager: AdaptiveGuidanceManager,
                 schedule_type: str = 'adaptive',  # 'fixed', 'linear', 'cosine', 'adaptive'
                 start_fraction: float = 0.0,
                 end_fraction: float = 1.0,
                 intensity_curve: str = 'increasing',  # 'constant', 'increasing', 'decreasing', 'bell'
                 context_sensitivity: float = 1.0):
        super().__init__()
        
        self.guidance_manager = guidance_manager
        self.schedule_type = schedule_type
        self.start_fraction = start_fraction
        self.end_fraction = end_fraction
        self.intensity_curve = intensity_curve
        self.context_sensitivity = context_sensitivity
        
    def forward(self, 
                x: torch.Tensor,
                t: torch.Tensor,
                context: Optional[Dict] = None,
                hard_conds: Optional[Dict] = None) -> torch.Tensor:
        """
        Apply scheduled guidance
        
        Args:
            x: Current trajectory [batch, horizon, state_dim]
            t: Current time [batch] or scalar
            context: Optional context information
            hard_conds: Hard conditioning constraints
            
        Returns:
            Scheduled guidance gradient [batch, horizon, state_dim]
        """
        # Compute base guidance
        base_guidance = self.guidance_manager(x, t, context, hard_conds)
        
        # Compute schedule multiplier
        schedule_multiplier = self._compute_schedule_multiplier(t, context)
        
        # Apply scheduling
        scheduled_guidance = base_guidance * schedule_multiplier
        
        return scheduled_guidance
    
    def _compute_schedule_multiplier(self, t: torch.Tensor, context: Optional[Dict] = None) -> torch.Tensor:
        """Compute scheduling multiplier based on time and context"""
        device = t.device
        
        # Normalize time to [0, 1]
        t_norm = t.clamp(0, 1)
        
        # Base schedule
        if self.schedule_type == 'fixed':
            base_mult = torch.ones_like(t_norm)
        elif self.schedule_type == 'linear':
            base_mult = self._linear_schedule(t_norm)
        elif self.schedule_type == 'cosine':
            base_mult = self._cosine_schedule(t_norm)
        elif self.schedule_type == 'adaptive':
            base_mult = self._adaptive_schedule(t_norm, context)
        else:
            base_mult = torch.ones_like(t_norm)
        
        # Apply intensity curve
        if self.intensity_curve == 'increasing':
            curve_mult = t_norm
        elif self.intensity_curve == 'decreasing':
            curve_mult = 1.0 - t_norm
        elif self.intensity_curve == 'bell':
            curve_mult = 4 * t_norm * (1 - t_norm)  # Bell curve
        else:  # constant
            curve_mult = torch.ones_like(t_norm)
        
        # Combine
        total_mult = base_mult * curve_mult
        
        # Apply context sensitivity
        if context is not None and self.context_sensitivity != 1.0:
            context_mult = self._compute_context_multiplier(context)
            total_mult = total_mult * context_mult
        
        return total_mult.unsqueeze(-1).unsqueeze(-1)  # [batch, 1, 1] for broadcasting
    
    def _linear_schedule(self, t: torch.Tensor) -> torch.Tensor:
        """Linear scheduling between start and end fractions"""
        active_mask = (t >= self.start_fraction) & (t <= self.end_fraction)
        
        # Linear interpolation in active region
        t_scaled = (t - self.start_fraction) / (self.end_fraction - self.start_fraction)
        t_scaled = t_scaled.clamp(0, 1)
        
        return active_mask.float() * t_scaled
    
    def _cosine_schedule(self, t: torch.Tensor) -> torch.Tensor:
        """Cosine scheduling for smooth transitions"""
        active_mask = (t >= self.start_fraction) & (t <= self.end_fraction)
        
        # Cosine interpolation in active region
        t_scaled = (t - self.start_fraction) / (self.end_fraction - self.start_fraction)
        t_scaled = t_scaled.clamp(0, 1)
        
        cosine_mult = 0.5 * (1 - torch.cos(math.pi * t_scaled))
        
        return active_mask.float() * cosine_mult
    
    def _adaptive_schedule(self, t: torch.Tensor, context: Optional[Dict] = None) -> torch.Tensor:
        """Adaptive scheduling based on trajectory progress and context"""
        # Base schedule (can be customized based on context)
        base_schedule = self._cosine_schedule(t)
        
        # Adaptive adjustments based on context
        if context is not None:
            # Example: Increase guidance in complex environments
            if 'env_complexity' in context:
                complexity_factor = context['env_complexity'].mean()
                base_schedule = base_schedule * (1 + 0.5 * complexity_factor)
            
            # Example: Increase guidance when far from goal
            if 'distance_to_goal' in context:
                distance_factor = context['distance_to_goal'].mean()
                base_schedule = base_schedule * (1 + 0.3 * distance_factor)
        
        return base_schedule
    
    def _compute_context_multiplier(self, context: Dict) -> torch.Tensor:
        """Compute context-based multiplier for guidance intensity"""
        multiplier = 1.0
        
        # Example context-based adjustments
        if 'obstacle_density' in context:
            # Increase guidance in dense obstacle environments
            density = context['obstacle_density'].mean()
            multiplier *= (1 + self.context_sensitivity * density)
        
        if 'trajectory_complexity' in context:
            # Increase guidance for complex trajectories
            complexity = context['trajectory_complexity'].mean()
            multiplier *= (1 + 0.5 * self.context_sensitivity * complexity)
        
        return torch.tensor(multiplier, device=context[list(context.keys())[0]].device)


def create_advanced_guidance_system(guidance_functions: List[nn.Module],
                                   guidance_names: List[str],
                                   config: Dict) -> ContextAwareGuidanceScheduler:
    """
    Create an advanced guidance system with learnable scaling and scheduling
    
    Args:
        guidance_functions: List of guidance function modules
        guidance_names: Names of guidance functions
        config: Configuration dictionary
        
    Returns:
        Configured ContextAwareGuidanceScheduler
    """
    # Create adaptive guidance manager
    guidance_manager = AdaptiveGuidanceManager(
        guidance_functions=guidance_functions,
        guidance_names=guidance_names,
        time_embed_dim=config.get('time_embed_dim', 32),
        context_dim=config.get('context_dim', 0),
        hidden_dim=config.get('hidden_dim', 64),
        use_learnable_scaling=config.get('use_learnable_scaling', True),
        use_temporal_smoothing=config.get('use_temporal_smoothing', True),
        smoothing_alpha=config.get('smoothing_alpha', 0.9),
        adaptive_clipping=config.get('adaptive_clipping', True),
        min_scale=config.get('min_scale', 0.0),
        max_scale=config.get('max_scale', 5.0),
        use_attention=config.get('use_attention', False)
    )
    
    # Create context-aware scheduler
    scheduler = ContextAwareGuidanceScheduler(
        guidance_manager=guidance_manager,
        schedule_type=config.get('schedule_type', 'adaptive'),
        start_fraction=config.get('start_fraction', 0.0),
        end_fraction=config.get('end_fraction', 1.0),
        intensity_curve=config.get('intensity_curve', 'increasing'),
        context_sensitivity=config.get('context_sensitivity', 1.0)
    )
    
    return scheduler 