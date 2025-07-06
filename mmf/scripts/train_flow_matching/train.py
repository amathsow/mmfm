import os
import torch
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiment_launcher import single_experiment_yaml, run_experiment
from mmf.trainer import trainer
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.trainer.train_loaders import get_dataset, get_model, get_loss, get_summary
from mmf.trainer.train_loaders import get_num_epochs
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.torch_utils.torch_utils import get_torch_device

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


@single_experiment_yaml
def experiment(
    ########################################################################
    # Dataset
    dataset_subdir: str = 'EnvConveyor2D-RobotPlanarDisk',
    include_velocity: bool = True,

    ########################################################################
    # Flow Matching Model
    model_class: str = 'FlowMatchingModel',
    n_flow_steps: int = 100,
    sigma_min: float = 1e-4,
    
    # UNet architecture parameters (from MMD)
    unet_input_dim: int = 32,
    dim_mults_option: int = 0,  # 0: (1, 2, 4), 1: (1, 2, 4, 8)
    conditioning_embed_dim: int = 32,
    conditioning_type: str = 'default',
    self_attention: bool = False,
    time_emb_dim: int = 32,

    ########################################################################
    # Loss
    loss_class: str = 'FlowMatchingLoss',

    # Training parameters
    batch_size: int = 32,
    lr: float = 1e-4,
    num_train_steps: int = 500000,

    use_amp: bool = False,

    # Summary parameters
    steps_til_summary: int = 10,
    summary_class: str = 'SummaryTrajectoryGeneration',

    steps_til_ckpt: int = 50000,

    ########################################################################
    device: str = 'cuda',

    debug: bool = True,

    ########################################################################
    # MANDATORY
    seed: int = 0,
    results_dir: str = 'logs',

    ########################################################################
    # WandB
    wandb_mode: str = 'disabled',  # "online", "offline" or "disabled"
    wandb_entity: str = 'scoreplan',
    wandb_project: str = 'test_train',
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

    # Model
    model = get_model(
        model_class=model_class,
        # Flow matching parameters
        n_flow_steps=n_flow_steps,
        sigma_min=sigma_min,
        # Dataset parameters
        state_dim=state_dim,
        n_support_points=n_support_points,
        # UNet architecture parameters
        unet_input_dim=unet_input_dim,
        dim_mults_option=dim_mults_option,
        conditioning_embed_dim=conditioning_embed_dim,
        conditioning_type=conditioning_type,
        self_attention=self_attention,
        time_emb_dim=time_emb_dim,
        # Context parameters
        use_context=False,  # Set to True if you want to use environmental context
        tensor_args=tensor_args,
    )

    # Loss
    loss_fn = val_loss_fn = get_loss(
        loss_class=loss_class
    )

    # Summary
    summary_fn = get_summary(
        summary_class=summary_class,
    )

    # Train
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
        use_amp=use_amp,
        debug=debug,
        tensor_args=tensor_args
    )


if __name__ == '__main__':
    # Leave unchanged
    run_experiment(experiment) 