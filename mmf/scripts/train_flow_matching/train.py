import os
import torch
import sys

# Add project root to path (when running from mmfm directory)
project_root = os.path.abspath('.')
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Also add the directory containing this script to path
script_dir = os.path.dirname(os.path.abspath(__file__))
mmf_root = os.path.dirname(os.path.dirname(script_dir))
if mmf_root not in sys.path:
    sys.path.insert(0, mmf_root)

# Add experiment_launcher to path
experiment_launcher_path = os.path.join(project_root, 'mmd', 'deps', 'experiment_launcher')
if experiment_launcher_path not in sys.path:
    sys.path.insert(0, experiment_launcher_path)

from experiment_launcher import single_experiment_yaml, run_experiment
from mmf.trainer import trainer
from mmf.trainer.train_loaders import get_dataset, get_model, get_loss, get_summary
from mmf.trainer.trainer import get_num_epochs
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.torch_utils.torch_utils import get_torch_device

# Add MMD to path to import TemporalUnet (matching MMD's approach)
mmd_path = os.path.join(project_root, 'mmd')
if mmd_path not in sys.path:
    sys.path.append(mmd_path)

try:
    from mmd.models.diffusion_models.temporal_unet import TemporalUnet, UNET_DIM_MULTS
    UNET_AVAILABLE = True
except ImportError:
    print("Warning: Could not import TemporalUnet from MMD. Using basic implementation.")
    UNET_AVAILABLE = False

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


@single_experiment_yaml
def experiment(
    ########################################################################
    # Dataset 
    dataset_subdir: str = 'EnvConveyor2D-RobotPlanarDisk',
    # dataset_subdir: str = 'EnvSpheres3D-RobotPanda',
    include_velocity: bool = True,

    ########################################################################
    # Enhanced Flow Matching Model
    model_class: str = 'FlowMatchingModel',
    n_flow_steps: int = 25,  # 25 denoising steps
    sigma_min: float = 0.001,  # 🔧 CRITICAL FIX: Much smaller for better flow matching (was 0.01)
    # This is the key hyperparameter - flow matching works best with very small noise scales
    
    ########################################################################
    # NEW: Enhanced Flow Matching Parameters
    interpolation_scheme: str = 'linear',  # 'linear', 'trigonometric', 'polynomial'
    max_grad_norm: float = None,  # Gradient clipping for stability (set to 1.0 if needed)
    use_corrected_loss: bool = True,  # Use the enhanced corrected loss implementation
    enable_additional_metrics: bool = False,  # Enable detailed training metrics
    
    # UNet architecture parameters 
    unet_input_dim: int = 32,
    unet_dim_mults_option: int = 1,  # Use option 1 for complex architecture: (1, 2, 4, 8) 

    ########################################################################
    # NEW: Advanced ODE Integration Parameters
    use_adaptive_ode: bool = True,
    ode_solver_method: str = 'dopri5',  # 'dopri5', 'rk4', 'euler', 'adaptive_heun'
    ode_rtol: float = 1e-5,
    ode_atol: float = 1e-7,
    ode_max_steps: int = 1000,
    ode_use_adjoint: bool = False,
    ode_fallback_method: str = 'adaptive_heun',

    ########################################################################
    # NEW: Learnable Guidance Parameters (SIMPLIFIED for better core performance)
    use_learnable_guidance: bool = False,  # 🔧 DISABLE initially - focus on core flow matching
    guidance_time_embed_dim: int = 32,
    guidance_hidden_dim: int = 64,
    guidance_min_scale: float = 0.0,
    guidance_max_scale: float = 2.0,  # 🔧 REDUCED from 5.0
    guidance_use_attention: bool = False,
    guidance_use_temporal_smoothing: bool = False,  # 🔧 SIMPLIFIED
    guidance_smoothing_alpha: float = 0.9,
    guidance_adaptive_clipping: bool = True,

    ########################################################################
    # NEW: Guidance Scheduling Parameters (SIMPLIFIED)
    use_guidance_scheduling: bool = False,  # 🔧 DISABLE initially
    guidance_schedule_type: str = 'fixed',  # 🔧 SIMPLIFIED from 'adaptive'
    guidance_start_fraction: float = 0.8,  # 🔧 MATCH MMD exactly
    guidance_end_fraction: float = 1.0,
    guidance_intensity_curve: str = 'constant',  # 🔧 SIMPLIFIED from 'increasing'
    guidance_context_sensitivity: float = 1.0,

    ########################################################################
    # Loss
    loss_class: str = 'FlowMatchingLoss',
    loss_type: str = 'flow_matching',  # 'flow_matching', 'flow_matching_weighted', 'flow_matching_l1', 'flow_matching_huber'

    # Training parameters 
    batch_size: int = 128,        # FIXED: Match MMD's batch size (was 64)
    lr: float = 3e-4,            # FIXED: Match MMD's learning rate (was 1e-4)
    num_train_steps: int = 500000, # FIXED: Match MMD's training steps (was 100000)

    # EMA parameters - matching MMD exactly
    use_ema: bool = True,  # Start with False for initial testing
    ema_decay: float = 0.995,
    step_start_ema: int = 1000,
    update_ema_every: int = 10,

    use_amp: bool = False,

    # Summary parameters 
    steps_til_summary: int = 20000,
    summary_class: str = 'SummaryTrajectoryGeneration',

    steps_til_ckpt: int = 20000,

    ########################################################################
    device: str = 'cuda',

    debug: bool = False,  

    ########################################################################
    # MANDATORY
    seed: int = 0,
    results_dir: str = 'logs',

    ########################################################################
    # WandB
    wandb_mode: str = 'disabled',  # "online", "offline" or "disabled"
    wandb_entity: str = None,  # Use None to use default personal workspace
    wandb_project: str = 'mmd',  # 🔧 Use existing project as requested
    **kwargs
):
    
    fix_random_seed(seed)

    device = get_torch_device(device=device)
    tensor_args = {'device': device, 'dtype': torch.float32}

    # Dataset
    train_subset, train_dataloader, val_subset, val_dataloader = get_dataset(
        dataset_class='TrajectoryDataset',
        include_velocity=include_velocity,
        dataset_subdir=dataset_subdir,
        batch_size=batch_size,
        results_dir=results_dir,
        save_indices=True,
        tensor_args=tensor_args
    )

    dataset = train_subset.dataset

    # Extract dataset parameters for model creation
    state_dim = dataset.state_dim if hasattr(dataset, 'state_dim') else 4
    n_support_points = dataset.n_support_points if hasattr(dataset, 'n_support_points') else 64

    # Check if UNet is available
    if not UNET_AVAILABLE:
        raise ImportError("TemporalUnet not available. Please ensure MMD is properly installed.")
    
    # Enhanced Flow matching configuration
    flow_matching_configs = dict(
        n_flow_steps=n_flow_steps,
        sigma_min=sigma_min,
        loss_type=loss_type,
        # NEW: Enhanced Flow Matching parameters
        interpolation_scheme=interpolation_scheme,
        max_grad_norm=max_grad_norm,
        # Advanced ODE integration
        use_adaptive_ode=use_adaptive_ode,
        ode_solver_config={
            'method': ode_solver_method,
            'rtol': ode_rtol,
            'atol': ode_atol,
            'max_steps': ode_max_steps,
            'use_adjoint': ode_use_adjoint,
            'fallback_method': ode_fallback_method,
        },
        # Learnable guidance
        use_learnable_guidance=use_learnable_guidance,
        learnable_guidance_config={
            'time_embed_dim': guidance_time_embed_dim,
            'hidden_dim': guidance_hidden_dim,
            'min_scale': guidance_min_scale,
            'max_scale': guidance_max_scale,
            'use_attention': guidance_use_attention,
            'use_temporal_smoothing': guidance_use_temporal_smoothing,
            'smoothing_alpha': guidance_smoothing_alpha,
            'adaptive_clipping': guidance_adaptive_clipping,
        },
        # Guidance scheduling
        use_guidance_scheduling=use_guidance_scheduling,
        guidance_schedule_config={
            'schedule_type': guidance_schedule_type,
            'start_fraction': guidance_start_fraction,
            'end_fraction': guidance_end_fraction,
            'intensity_curve': guidance_intensity_curve,
            'context_sensitivity': guidance_context_sensitivity,
        },
    )

    # UNet configuration (matching MMD's structure)
    unet_configs = dict(
        state_dim=state_dim,
        n_support_points=n_support_points,
        unet_input_dim=unet_input_dim,
        dim_mults=UNET_DIM_MULTS[unet_dim_mults_option], 
    )

    # Model creation 
    model = get_model(
        model_class=model_class,
        model=TemporalUnet(**unet_configs),  
        env=getattr(dataset, 'env', None),
        robot=getattr(dataset, 'robot', None),
        tensor_args=tensor_args,
        **flow_matching_configs,
        **unet_configs,
    )

    # Configure enhanced features
    if hasattr(model, 'enable_additional_metrics'):
        model.enable_additional_metrics(enable_additional_metrics)
        if enable_additional_metrics:
            print(f"✅ Additional training metrics enabled")
    
    # Loss
    loss_fn = val_loss_fn = get_loss(
        loss_class=loss_class
    )

    # Store corrected loss preference for the loss function (after creation)
    if hasattr(loss_fn, 'use_corrected_loss'):
        loss_fn.use_corrected_loss = use_corrected_loss

    # Summary
    summary_fn = get_summary(
        summary_class=summary_class,
    )

    # Print enhanced configuration
    print(f"  Enhanced Flow Matching Training Configuration:")
    print(f"  Dataset: {dataset_subdir}")
    print(f"  Flow steps: {n_flow_steps}")
    print(f"  Sigma min: {sigma_min}")
    print(f"  Interpolation scheme: {interpolation_scheme}")
    print(f"  Max grad norm: {max_grad_norm}")
    print(f"  Use corrected loss: {use_corrected_loss}")
    print(f"  Additional metrics: {enable_additional_metrics}")
    print(f"  Adaptive ODE: {use_adaptive_ode}")
    if use_adaptive_ode:
        print(f"    Method: {ode_solver_method}")
        print(f"    Tolerances: rtol={ode_rtol}, atol={ode_atol}")
        print(f"    Fallback: {ode_fallback_method}")
    print(f"  Learnable Guidance: {use_learnable_guidance}")
    if use_learnable_guidance:
        print(f"    Time embed dim: {guidance_time_embed_dim}")
        print(f"    Hidden dim: {guidance_hidden_dim}")
        print(f"    Scale range: [{guidance_min_scale}, {guidance_max_scale}]")
        print(f"    Attention: {guidance_use_attention}")
        print(f"    Temporal smoothing: {guidance_use_temporal_smoothing}")
        print(f"    Adaptive clipping: {guidance_adaptive_clipping}")
    print(f"  Guidance Scheduling: {use_guidance_scheduling}")
    if use_guidance_scheduling:
        print(f"    Schedule type: {guidance_schedule_type}")
        print(f"    Active fraction: [{guidance_start_fraction}, {guidance_end_fraction}]")
        print(f"    Intensity curve: {guidance_intensity_curve}")
    print(f"  Training steps: {num_train_steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}")
    print(f"  EMA: {use_ema}")

    # Train with enhanced configuration
    trainer.train(
        model=model,
        train_dataloader=train_dataloader,
        train_subset=train_subset,
        val_dataloader=val_dataloader,
        val_subset=train_subset,
        epochs=get_num_epochs(num_train_steps, batch_size, len(dataset)),
        model_dir=results_dir,
        summary_fn=summary_fn,
        lr=lr,
        loss_fn=loss_fn,
        val_loss_fn=val_loss_fn,
        steps_til_summary=steps_til_summary,
        steps_til_checkpoint=steps_til_ckpt,
        clip_grad=True,
        # EMA parameters (matching MMD)
        use_ema=use_ema,
        ema_decay=ema_decay,
        step_start_ema=step_start_ema,
        update_ema_every=update_ema_every,
        use_amp=use_amp,
        debug=debug,
        tensor_args=tensor_args,
        # WandB parameters
        wandb_mode=wandb_mode,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        max_steps=num_train_steps,
    )


if __name__ == '__main__':
    # Leave unchanged
    run_experiment(experiment) 