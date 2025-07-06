from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.losses.flow_matching_loss import FlowMatchingLoss
import mmf.models as models
import mmf.losses as losses
import mmf.summaries as summaries
from torch_robotics.torch_utils.torch_utils import freeze_torch_model_params
import torch
import pickle
import glob
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
import os


# Import UNet architecture from MMD (we'll reuse the TemporalUnet)
import sys
import os
# Add MMD to path to import TemporalUnet
mmd_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd')
if mmd_path not in sys.path:
    sys.path.append(mmd_path)

try:
    from mmd.models.diffusion_models.temporal_unet import TemporalUnet, UNET_DIM_MULTS
    from mmd.models.diffusion_models.temporal_unet import ContextModel, TaskModel, EnvModel
    UNET_AVAILABLE = True
except ImportError:
    print("Warning: Could not import TemporalUnet from MMD. Using basic implementation.")
    UNET_AVAILABLE = False


def model_loader(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


@model_loader
def get_model(model_class=None, checkpoint_path=None,
              freeze_loaded_model=False,
              tensor_args=None,
              **kwargs):

    if checkpoint_path is not None:
        model = torch.load(checkpoint_path)
        if freeze_loaded_model:
            freeze_torch_model_params(model)
    else:
        if model_class == 'FlowMatchingModel':
            # Create FlowMatchingModel with proper UNet architecture
            model = create_flow_matching_model(tensor_args=tensor_args, **kwargs)
        else:
            ModelClass = getattr(models, model_class)
            model = ModelClass(**kwargs).to(tensor_args['device'])

    return model


def create_flow_matching_model(tensor_args=None, **kwargs):
    """
    Create a FlowMatchingModel with UNet architecture (adapted from MMD)
    
    Args:
        tensor_args: Device and dtype configuration
        **kwargs: Additional arguments for model configuration
        
    Returns:
        FlowMatchingModel instance
    """
    if not UNET_AVAILABLE:
        raise ImportError("TemporalUnet not available. Please ensure MMD is properly installed.")
    
    # Default parameters (similar to MMD)
    state_dim = kwargs.get('state_dim', 4)  # Default: [x, y, vx, vy]
    n_support_points = kwargs.get('n_support_points', 64)
    unet_input_dim = kwargs.get('unet_input_dim', 32)
    dim_mults_option = kwargs.get('dim_mults_option', 0)
    dim_mults = UNET_DIM_MULTS.get(dim_mults_option, (1, 2, 4))
    
    # Flow matching specific parameters
    n_flow_steps = kwargs.get('n_flow_steps', 100)
    sigma_min = kwargs.get('sigma_min', 1e-4)
    
    # Context model parameters
    conditioning_embed_dim = kwargs.get('conditioning_embed_dim', 32)
    
    # Create UNet backbone
    unet_configs = dict(
        state_dim=state_dim,
        n_support_points=n_support_points,
        unet_input_dim=unet_input_dim,
        dim_mults=dim_mults,
        conditioning_embed_dim=conditioning_embed_dim,
        conditioning_type=kwargs.get('conditioning_type', 'default'),
        self_attention=kwargs.get('self_attention', False),
        time_emb_dim=kwargs.get('time_emb_dim', 32),
    )
    
    unet_model = TemporalUnet(**unet_configs)
    
    # Create context model if needed
    context_model = None
    if kwargs.get('use_context', False):
        context_model = ContextModel(
            env_model=EnvModel(**kwargs.get('env_model_config', {})),
            task_model=TaskModel(**kwargs.get('task_model_config', {})),
            out_dim=conditioning_embed_dim
        )
    
    # Filter kwargs for FlowMatchingModel constructor
    flow_model_kwargs = {
        'model': unet_model,
        'context_model': context_model,
        'n_flow_steps': n_flow_steps,
        'sigma_min': sigma_min,
        'loss_type': kwargs.get('loss_type', 'flow_matching'),
    }
    
    # Create FlowMatchingModel
    flow_model = FlowMatchingModel(**flow_model_kwargs)
    
    # Move to device
    if tensor_args:
        flow_model = flow_model.to(tensor_args['device'])
    
    return flow_model


def get_loss(loss_class=None, **kwargs):
    LossClass = getattr(losses, loss_class)
    loss = LossClass(**kwargs)
    loss_fn = loss.loss_fn
    return loss_fn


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


def get_dataset(dataset_class=None, dataset_subdir=None, batch_size=32, 
                include_velocity=True, results_dir=None, save_indices=False,
                tensor_args=None, **kwargs):
    """
    Load trajectory dataset and create dataloaders
    
    Args:
        dataset_class: Name of dataset class ('TrajectoryDataset')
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
    if dataset_class == 'TrajectoryDataset':
        dataset = TrajectoryDataset(
            data_dir=data_dir,
            include_velocity=include_velocity,
            tensor_args=tensor_args
        )
    else:
        raise ValueError(f"Unknown dataset class: {dataset_class}")
    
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
    
    return train_subset, train_dataloader, val_subset, val_dataloader


def get_summary(summary_class=None, **kwargs):
    if summary_class is None:
        return None
    SummaryClass = getattr(summaries, summary_class)
    summary_fn = SummaryClass(**kwargs).summary_fn
    return summary_fn


def get_num_epochs(num_train_steps, batch_size, dataset_size):
    """Calculate number of epochs from training steps"""
    steps_per_epoch = dataset_size // batch_size
    return max(1, num_train_steps // steps_per_epoch) 