"""
Trajectory Dataset 
"""
import torch
import pickle
import glob
import numpy as np
from torch.utils.data import Dataset
import os


class TrajectoryDataset(Dataset):
    """Dataset for loading trajectory data - FIXED to match MMD's approach"""
    
    def __init__(self, data_dir, include_velocity=True, tensor_args=None):
        self.data_dir = data_dir
        self.include_velocity = include_velocity
        # Always create tensors on CPU in dataset, let training loop handle device placement
        self.tensor_args = {'device': 'cpu', 'dtype': torch.float32}
        
        # Load all trajectories from pickle files (MMF format)
        self.trajectories = []
        self.data_files = glob.glob(f"{data_dir}/*/results_data_dict.pickle")
        
        print(f"Loading trajectory data from {len(self.data_files)} files...")
        
        for file_path in self.data_files:
            try:
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                
                # Extract free trajectories from MMF format
                if 'trajs_iters_free' in data:
                    trajs_free = data['trajs_iters_free']  # Shape: [1, N, 64, 4]
                    
                    # Remove the extra dimension to match MMD format
                    if len(trajs_free.shape) == 4 and trajs_free.shape[0] == 1:
                        trajs_free = trajs_free[0]  # Now shape: [N, 64, 4]
                    
                    # Convert to CPU tensor
                    if isinstance(trajs_free, torch.Tensor):
                        trajs_free = trajs_free.cpu()
                    else:
                        trajs_free = torch.tensor(trajs_free, dtype=torch.float32)
                    
                    # Add all trajectories from this file
                    for i in range(trajs_free.shape[0]):
                        self.trajectories.append(trajs_free[i])  # Shape: [64, 4]
                        
            except Exception as e:
                print(f"Warning: Could not load {file_path}: {e}")
                continue
        
        if len(self.trajectories) == 0:
            raise ValueError(f"No valid trajectory data found in {data_dir}")
        
        # Stack all trajectories
        self.trajectories = torch.stack(self.trajectories)  # Shape: [total_trajs, 64, 4]
        
        # Set dimensions to match MMD
        self.n_trajs = self.trajectories.shape[0]
        self.n_support_points = self.trajectories.shape[1]  # 64
        self.state_dim = self.trajectories.shape[2]  # 4
        self.trajectory_dim = (self.n_support_points, self.state_dim)
        
        print(f"Loaded {self.n_trajs} trajectories with shape {self.trajectory_dim}")
    
    def __len__(self):
        return self.n_trajs
    
    def __getitem__(self, idx):
        """Get a trajectory sample - FIXED to match MMD format"""
        trajectory = self.trajectories[idx]  # Shape: [64, 4]
        
        # Extract start and goal states (matching MMD's approach)
        start_state = trajectory[0]   # First timestep
        goal_state = trajectory[-1]   # Last timestep
        
        # If not including velocity, use only position
        if not self.include_velocity:
            trajectory = trajectory[:, :2]  # Only [x, y]
            start_state = start_state[:2]
            goal_state = goal_state[:2]
        
        # Create hard conditions (matching MMD's format)
        hard_conds = {
            0: start_state,
            self.n_support_points - 1: goal_state
        }
        
        # Return in MMD-compatible format
        return {
            'traj_normalized': trajectory,  # This will be normalized by the trainer
            'task_normalized': torch.cat([start_state[:2], goal_state[:2]], dim=-1),  # [start_pos, goal_pos]
            'hard_conds': hard_conds
        } 