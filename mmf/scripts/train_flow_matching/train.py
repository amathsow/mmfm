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

# Add MMD to path to import TemporalUnet 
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
    dataset_subdir: str = 'EnvDropRegion2D-RobotPlanarDisk',
    include_velocity: bool = True,

    ########################################################################
    # Improved Flow Matching Model
    model_class: str = 'FlowMatchingModel',
    n_flow_steps: int = 25,
    sigma_min: float = 0.0001,      
    # UNet architecture parameters 
    unet_input_dim: int = 32,
    unet_dim_mults_option: int = 0,   # Simple architecture (1,2,4)

    # New parameters for improved model
    smoothness_weight: float = 0.01,
    guide_scale: float = 2.0,
    start_guide_fraction: float = 0.5,
    use_velocity_conditioning: bool = True,

    ########################################################################
    # Loss
    loss_class: str = 'FlowMatchingLoss',
    loss_type: str = 'flow_matching',

    # Training parameters 
    batch_size: int = 64,         
    lr: float = 3e-4,              
    num_train_steps: int = 500000,  
    
    # RECTIFIED FLOW:
    use_corrected_loss: bool = True, 

    # EMA parameters for stability
    use_ema: bool = True,
    ema_decay: float = 0.995,     
    step_start_ema: int = 1000,   
    update_ema_every: int = 10,   

    use_amp: bool = False,

    # DISABLED: Learning rate scheduler 
    use_scheduler: bool = False,   
    scheduler_type: str = 'cosine',

    # monitoring 
    steps_til_summary: int = 1000,    
    summary_class: str = 'SummaryTrajectoryGeneration',

    steps_til_ckpt: int = 5000,      

    ########################################################################
    device: str = 'cuda',
    debug: bool = False,  

    ########################################################################
    # MANDATORY
    seed: int = 0,
    results_dir: str = 'logs',

    ########################################################################
    # WandB
    wandb_mode: str = 'online',
    wandb_entity: str = None,
    wandb_project: str = 'mmd',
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
    
    # Simplified Flow matching configuration
    flow_matching_configs = dict(
        n_flow_steps=n_flow_steps,
        sigma_min=sigma_min,
        loss_type=loss_type,
    )

    # UNet configuration 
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
    
    # Loss
    loss_fn = val_loss_fn = get_loss(
        loss_class=loss_class
    )

    # Summary
    summary_fn = get_summary(
        summary_class=summary_class,
    )

    # Print simplified configuration
    print(f"  Flow Matching Training Configuration:")
    print(f"  Dataset: {dataset_subdir}")
    print(f"  Flow steps: {n_flow_steps}")
    print(f"  Sigma min: {sigma_min}")
    print(f"  Training steps: {num_train_steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}")
    print(f"  EMA: {use_ema}")

    # Train with simplified configuration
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
        # training stability parameters
        clip_grad=True,
        clip_grad_max_norm=0.1,  
        # EMA parameters 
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
        max_steps=num_train_steps
    )


if __name__ == '__main__':
    # Leave unchanged
    run_experiment(experiment) 