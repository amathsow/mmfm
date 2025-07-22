"""
Dataset utilities for loading trajectory datasets
"""
import os
import torch
from torch.utils.data import DataLoader, random_split
from mmf.datasets.trajectory_dataset import TrajectoryDataset


def get_trajectory_dataset(dataset_subdir=None, batch_size=32, 
                          include_velocity=True, results_dir=None, save_indices=False,
                          tensor_args=None, **kwargs):
    """
    Load trajectory dataset and create dataloaders
    
    Args:
        dataset_subdir: Subdirectory containing the data
        batch_size: Batch size for dataloaders
        include_velocity: Whether to include velocity in trajectories
        results_dir: Directory to save results
        save_indices: Whether to save dataset indices
        tensor_args: Device and dtype configuration
        **kwargs: Additional arguments
    
    Returns:
        train_subset, train_dataloader, val_subset, val_dataloader
    """
    # Construct data directory path
    data_dir = f"mmf/data_trajectories/{dataset_subdir}"
    
    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory not found: {data_dir}")
    
    # Create dataset
    dataset = TrajectoryDataset(
        data_dir=data_dir,
        include_velocity=include_velocity,
        tensor_args=tensor_args
    )
    
    # Split dataset into train/validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_subset, val_subset = random_split(dataset, [train_size, val_size])
    
    # Create dataloaders
    train_dataloader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues
        pin_memory=False  # Disable pin_memory to avoid GPU tensor pinning issues
    )
    
    val_dataloader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False  # Disable pin_memory to avoid GPU tensor pinning issues
    )
    
    print(f"📊 Dataset Summary:")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Train samples: {train_size}")
    print(f"  Val samples: {val_size}")
    print(f"  State dimension: {dataset.state_dim}")
    print(f"  Trajectory length: {dataset.n_support_points}")
    
    return train_subset, train_dataloader, val_subset, val_dataloader 