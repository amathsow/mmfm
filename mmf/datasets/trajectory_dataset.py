"""
Trajectory Dataset for loading trajectory data from pickle files
"""
import torch
import pickle
import glob
import numpy as np
from torch.utils.data import Dataset
import os


class TrajectoryDataset(Dataset):
    """Dataset for loading trajectory data from pickle files"""
    
    def __init__(self, data_dir, include_velocity=True, tensor_args=None):
        self.data_dir = data_dir
        self.include_velocity = include_velocity
        # Always create tensors on CPU in dataset, let training loop handle device placement
        self.tensor_args = {'device': 'cpu', 'dtype': torch.float32}
        
        # Load all pickle files
        self.data_files = glob.glob(f"{data_dir}/*/results_data_dict.pickle")
        self.data_cache = {}
        
        # Load a sample to determine dimensions
        if len(self.data_files) > 0:
            sample_data = self._load_pickle_file(self.data_files[0])
            self._determine_dimensions(sample_data)
        else:
            raise ValueError(f"No pickle files found in {data_dir}")
    
    def _load_pickle_file(self, file_path):
        """Load a pickle file and return the data"""
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        return data
    
    def _determine_dimensions(self, sample_data):
        """Determine dimensions from sample data"""
        # Extract trajectory data - assume it's in 'trajectory' key
        if 'trajectory' in sample_data:
            traj = sample_data['trajectory']
            if isinstance(traj, np.ndarray):
                self.n_support_points = traj.shape[0]
                self.state_dim = traj.shape[1]
            else:
                # Handle other data formats
                self.n_support_points = 64
                self.state_dim = 4  # [x, y, vx, vy]
        else:
            # Default values
            self.n_support_points = 64
            self.state_dim = 4
    
    def __len__(self):
        return len(self.data_files)
    
    def __getitem__(self, idx):
        """Get a trajectory sample"""
        file_path = self.data_files[idx]
        
        # Load from cache or file
        if file_path not in self.data_cache:
            data = self._load_pickle_file(file_path)
            self.data_cache[file_path] = data
        else:
            data = self.data_cache[file_path]
        
        # Process the data
        trajectory = self._process_trajectory(data)
        
        # Create sample dict
        sample = {
            'trajectory': trajectory,
            'start_state': trajectory[0],
            'goal_state': trajectory[-1],
        }
        
        # Convert to tensors
        for key, value in sample.items():
            if isinstance(value, np.ndarray):
                sample[key] = torch.tensor(value, **self.tensor_args)
        
        return sample
    
    def _process_trajectory(self, data):
        """Process trajectory from raw data"""
        if 'trajectory' in data:
            traj = data['trajectory']
            if isinstance(traj, np.ndarray):
                return traj.astype(np.float32)
        
        # If no trajectory key, try to construct from other data
        # This is a fallback - you might need to adjust based on your data format
        if 'path' in data:
            path = data['path']
            if isinstance(path, np.ndarray):
                return path.astype(np.float32)
        
        # Default trajectory (should not happen with real data)
        return np.random.randn(self.n_support_points, self.state_dim).astype(np.float32) 