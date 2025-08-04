"""
Simple train_loaders.py matching MMD's approach exactly
"""
import os
import torch
from torch.utils.data import DataLoader, random_split
from functools import wraps

from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.losses.flow_matching_loss import FlowMatchingLoss
from mmf.trainer.summary import SummaryTrajectoryGeneration
from mmf.datasets.trajectory_dataset import TrajectoryDataset

from torch_robotics.torch_utils.torch_utils import freeze_torch_model_params
from mmd.models.diffusion_models.temporal_unet import TemporalUnet, UNET_DIM_MULTS


def model_loader(model_load_function):
    """Decorator that adds submodules to model (matching MMD exactly)"""
    @wraps(model_load_function)
    def wrapper(**kwargs):
        # Inject submodels if any
        if "submodules" in kwargs:
            for module_name, submodule in kwargs["submodules"].items():
                kwargs[module_name] = submodule

        # Run the experiment
        model = model_load_function(**kwargs)

        # Save submodules in a dictionary (for saving, ...)
        model.submodules = kwargs["submodules"] if "submodules" in kwargs else {}

        return model

    return wrapper


def pretrain_helper(model_load_function):
    """Decorator that saves model kwargs (matching MMD exactly)"""
    @wraps(model_load_function)
    def wrapper(**kwargs):
        # Run the experiment
        model = model_load_function(**kwargs)
        setattr(model, '_all_kwargs', kwargs)

        return model

    return wrapper


@model_loader
def get_model(model_class=None, checkpoint_path=None,
              freeze_loaded_model=False,
              tensor_args=None,
              model=None,  # Pre-built model (training case)
              # UNet config parameters (planner case)
              state_dim=None,
              n_support_points=None,
              unet_input_dim=None,
              dim_mults_option=None,
              **kwargs):
    """Get model (matching MMD's approach exactly)"""
    if checkpoint_path is not None:
        model = torch.load(checkpoint_path)
        if freeze_loaded_model:
            freeze_torch_model_params(model)
    else:
        # Simple approach: just create the model directly
        if model_class == 'FlowMatchingModel':
            # If no pre-built model is passed, create UNet from config parameters
            if model is None:
                if all(param is not None for param in [state_dim, n_support_points, unet_input_dim, dim_mults_option]):
                    unet_configs = dict(
                        state_dim=state_dim,
                        n_support_points=n_support_points,
                        unet_input_dim=unet_input_dim,
                        dim_mults=UNET_DIM_MULTS[dim_mults_option],
                    )
                    model = TemporalUnet(**unet_configs)
                else:
                    raise ValueError("Either pass a pre-built model or provide all UNet config parameters: state_dim, n_support_points, unet_input_dim, dim_mults_option")
            
            # Create FlowMatchingModel with the UNet
            model = FlowMatchingModel(model=model, **kwargs).to(tensor_args['device'])
        
        else:
            raise ValueError(f"Unknown model class: {model_class}")

    return model


@pretrain_helper
def get_pretrain_model(model_class=None, device=None, checkpoint_path=None, **kwargs):
    """Get pretrained model (matching MMD's approach exactly)"""
    if model_class == 'FlowMatchingModel':
        model = FlowMatchingModel(**kwargs).to(device)
    else:
        raise ValueError(f"Unknown model class: {model_class}")

    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path))

    return model


def build_module(model_class=None, submodules=None, **kwargs):
    """Build module with submodules (matching MMD's approach exactly)"""
    if submodules is not None:
        for key, value in submodules.items():
            kwargs[key] = build_module(**value)

    if model_class == 'FlowMatchingModel':
        model = FlowMatchingModel(**kwargs)
    else:
        raise ValueError(f"Unknown model class: {model_class}")

    return model


def get_loss(loss_class=None, **kwargs):
    """Get loss function (matching MMD's approach exactly)"""
    if loss_class == 'FlowMatchingLoss':
        loss = FlowMatchingLoss(**kwargs)
        loss_fn = loss.loss_fn
        return loss_fn
    else:
        raise ValueError(f"Unknown loss class: {loss_class}")


def get_dataset(dataset_class=None,
                dataset_subdir=None,
                batch_size=2,
                val_set_size=0.05,
                results_dir=None,
                save_indices=False,
                **kwargs):
    """Get dataset and dataloaders (matching MMD's approach exactly)"""
    if dataset_class == 'TrajectoryDataset':
        print('\n---------------Loading data')
        
        # Construct full dataset path - FIXED to use mmf/data_trajectories
        import git
        repo = git.Repo('.', search_parent_directories=True)
        dataset_base_dir = os.path.join(repo.working_dir, 'mmf', 'data_trajectories')  # FIXED: added 'mmf'
        full_data_dir = os.path.join(dataset_base_dir, dataset_subdir)
        
        # MMF's TrajectoryDataset uses 'data_dir' instead of 'dataset_subdir'
        full_dataset = TrajectoryDataset(data_dir=full_data_dir, **kwargs)
        print(full_dataset)
    else:
        raise ValueError(f"Unknown dataset class: {dataset_class}")

    # split into train and validation
    train_subset, val_subset = random_split(full_dataset, [1-val_set_size, val_set_size])
    train_dataloader = DataLoader(train_subset, batch_size=batch_size)
    val_dataloader = DataLoader(val_subset, batch_size=batch_size)

    if save_indices:
        # save the indices of training and validation sets (for later evaluation)
        torch.save(train_subset.indices, os.path.join(results_dir, f'train_subset_indices.pt'))
        torch.save(val_subset.indices, os.path.join(results_dir, f'val_subset_indices.pt'))

    return train_subset, train_dataloader, val_subset, val_dataloader


def get_summary(summary_class=None, **kwargs):
    """Get summary function (matching MMD's approach exactly)"""
    if summary_class == 'SummaryTrajectoryGeneration':
        from mmf.trainer.summary import SummaryTrajectoryGeneration
        return SummaryTrajectoryGeneration.write_summary
    else:
        raise ValueError(f"Unknown summary class: {summary_class}")


def get_num_epochs(num_train_steps, batch_size, dataset_size):
    """Get number of epochs for training"""
    from math import ceil
    return ceil(num_train_steps * batch_size / dataset_size) 