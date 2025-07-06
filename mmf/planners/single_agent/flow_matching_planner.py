"""
Flow Matching Single-Agent Planner
Compatible with MMD planning framework but using flow matching instead of diffusion
"""
import torch
import numpy as np
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Add MMD path for compatibility
mmd_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd')
if mmd_path not in sys.path:
    sys.path.append(mmd_path)

# Basic imports only
from torch_robotics.torch_utils.torch_utils import get_torch_device

# MMF imports
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.trainer.train_loaders import get_model
from mmf.utils.loading import load_params_from_yaml


class FlowMatchingPlanner:
    """
    Single-agent planner using Flow Matching for trajectory generation.
    
    This class provides an interface compatible with MMD's planning framework
    but uses flow matching instead of diffusion for trajectory generation.
    """
    
    def __init__(self, 
                 planner_alg='flow_matching',
                 model_id=None,
                 model_ids=None,
                 transforms=None,
                 start_state_pos=None,
                 goal_state_pos=None,
                 n_samples=64,
                 n_flow_steps=100,
                 trajectory_duration=10.0,
                 trained_models_dir='../../data_trained_models/',
                 device='cuda',
                 debug=False,
                 seed=0,
                 results_dir='logs',
                 **kwargs):
        """
        Initialize Flow Matching Planner
        
        Args:
            planner_alg: Algorithm name ('flow_matching')
            model_id: Single model ID for compatibility
            model_ids: List of model IDs for multi-environment planning
            transforms: Coordinate transforms for multi-environment
            start_state_pos: Start position [x, y]
            goal_state_pos: Goal position [x, y]
            n_samples: Number of trajectory samples to generate
            n_flow_steps: Number of flow integration steps
            trajectory_duration: Duration of trajectory (for timing)
            trained_models_dir: Directory containing trained models
            device: Device for computation
            debug: Debug mode
            seed: Random seed
            results_dir: Results directory
        """
        self.planner_alg = planner_alg
        self.model_id = model_id
        self.model_ids = model_ids if model_ids is not None else [model_id]
        self.transforms = transforms
        self.start_state_pos = start_state_pos
        self.goal_state_pos = goal_state_pos
        self.n_samples = n_samples
        self.n_flow_steps = n_flow_steps
        self.trajectory_duration = trajectory_duration
        self.trained_models_dir = trained_models_dir
        # Fix device handling
        if isinstance(device, str):
            self.device = get_torch_device(device)
        else:
            self.device = device
        self.debug = debug
        self.seed = seed
        self.results_dir = results_dir
        
        # Set tensor args
        self.tensor_args = {'device': self.device, 'dtype': torch.float32}
        
        # Load trained flow matching model
        self.flow_model = self._load_flow_matching_model()
        
        # Create robot and environment (for compatibility with MMD interface)
        self._setup_robot_and_environment()
        
        # Planning parameters
        self.horizon = 64  # Default trajectory length
        
    def _load_flow_matching_model(self):
        """Load the trained flow matching model"""
        # Look for trained flow matching models
        # Default path structure: logs/0/checkpoints/model_*.pth
        model_path = os.path.join(self.results_dir, '0', 'checkpoints')
        config_path = os.path.join(self.results_dir, '0', 'args.yaml')
        
        # Find latest checkpoint
        if os.path.exists(model_path):
            checkpoints = [f for f in os.listdir(model_path) if f.startswith('model_') and f.endswith('.pth')]
            if checkpoints:
                # Sort by step number and take the latest
                checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
                latest_checkpoint = os.path.join(model_path, checkpoints[-1])
                
                # Load model configuration
                config = {}
                if os.path.exists(config_path):
                    config = load_params_from_yaml(config_path)
                
                # Set defaults
                config.setdefault('state_dim', 4)
                config.setdefault('n_support_points', 64)
                config.setdefault('n_flow_steps', 100)
                config.setdefault('sigma_min', 1e-4)
                config.setdefault('unet_input_dim', 32)
                config.setdefault('dim_mults_option', 0)
                config.setdefault('conditioning_embed_dim', 32)
                config.setdefault('conditioning_type', 'default')
                config.setdefault('self_attention', False)
                config.setdefault('time_emb_dim', 32)
                
                # Create and load model
                model = get_model(
                    model_class='FlowMatchingModel',
                    n_flow_steps=config['n_flow_steps'],
                    sigma_min=config['sigma_min'],
                    state_dim=config['state_dim'],
                    n_support_points=config['n_support_points'],
                    unet_input_dim=config['unet_input_dim'],
                    dim_mults_option=config['dim_mults_option'],
                    conditioning_embed_dim=config['conditioning_embed_dim'],
                    conditioning_type=config['conditioning_type'],
                    self_attention=config['self_attention'],
                    time_emb_dim=config['time_emb_dim'],
                    use_context=False,
                    tensor_args=self.tensor_args
                )
                
                # Load weights
                checkpoint = torch.load(latest_checkpoint, map_location=self.device)
                if 'model' in checkpoint:
                    model.load_state_dict(checkpoint['model'])
                else:
                    model.load_state_dict(checkpoint)
                
                model.eval()
                self.horizon = config['n_support_points']
                
                if self.debug:
                    print(f"Loaded Flow Matching model from: {latest_checkpoint}")
                    print(f"Model config: {config}")
                
                return model
            else:
                raise FileNotFoundError(f"No checkpoints found in {model_path}")
        else:
            raise FileNotFoundError(f"Model directory not found: {model_path}")
    
    def _setup_robot_and_environment(self):
        """Setup robot and environment for compatibility with MMD interface"""
        # Import robot and environment classes
        from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
        from torch_robotics.environments.env_conveyor_2d import EnvConveyor2D
        
        # Create robot
        self.robot = RobotPlanarDisk(
            radius=0.1,
            tensor_args=self.tensor_args
        )
        
        # Create environment (default to conveyor for now)
        self.task = EnvConveyor2D(
            precompute_sdf_obj_fixed=True,
            sdf_cell_size=0.01,
            tensor_args=self.tensor_args
        )
        
        # For compatibility, set environment as task
        self.env = self.task
    
    def plan(self, start_state_pos=None, goal_state_pos=None, **kwargs):
        """
        Plan a trajectory using flow matching
        
        Args:
            start_state_pos: Start position [x, y]
            goal_state_pos: Goal position [x, y]
            **kwargs: Additional planning parameters
            
        Returns:
            trajectory: Planned trajectory [horizon, state_dim]
        """
        # Use provided start/goal or defaults
        if start_state_pos is not None:
            self.start_state_pos = start_state_pos
        if goal_state_pos is not None:
            self.goal_state_pos = goal_state_pos
            
        # Convert to tensors
        start_state = torch.tensor(
            list(self.start_state_pos) + [0.0, 0.0],  # Add zero velocities
            device=self.device, dtype=torch.float32
        )
        goal_state = torch.tensor(
            list(self.goal_state_pos) + [0.0, 0.0],   # Add zero velocities
            device=self.device, dtype=torch.float32
        )
        
        # Set hard conditioning
        hard_conds = {
            0: start_state,                # First waypoint
            self.horizon - 1: goal_state   # Last waypoint
        }
        
        # Generate trajectory using flow matching
        with torch.no_grad():
            trajectory = self.flow_model.run_inference(
                hard_conds=hard_conds,
                n_samples=1,  # Single trajectory for single-agent planning
                horizon=self.horizon,
                return_chain=False,
                n_flow_steps=self.n_flow_steps
            )
        
        # Return single trajectory [horizon, state_dim]
        return trajectory[0]
    
    def plan_trajectories(self, n_samples=None, **kwargs):
        """
        Plan multiple trajectories using flow matching
        
        Args:
            n_samples: Number of trajectories to generate
            **kwargs: Additional planning parameters
            
        Returns:
            trajectories: Multiple trajectories [n_samples, horizon, state_dim]
        """
        if n_samples is None:
            n_samples = self.n_samples
            
        # Convert to tensors
        start_state = torch.tensor(
            list(self.start_state_pos) + [0.0, 0.0],  # Add zero velocities
            device=self.device, dtype=torch.float32
        )
        goal_state = torch.tensor(
            list(self.goal_state_pos) + [0.0, 0.0],   # Add zero velocities
            device=self.device, dtype=torch.float32
        )
        
        # Set hard conditioning
        hard_conds = {
            0: start_state,                # First waypoint
            self.horizon - 1: goal_state   # Last waypoint
        }
        
        # Generate trajectories using flow matching
        with torch.no_grad():
            trajectories = self.flow_model.run_inference(
                hard_conds=hard_conds,
                n_samples=n_samples,
                horizon=self.horizon,
                return_chain=False,
                n_flow_steps=self.n_flow_steps
            )
        
        return trajectories
    
    def set_start_goal_state_pos(self, start_state_pos, goal_state_pos):
        """Set start and goal positions"""
        self.start_state_pos = start_state_pos
        self.goal_state_pos = goal_state_pos
    
    def get_state_dim(self):
        """Get state dimension"""
        return self.flow_model.state_dim
    
    def get_trajectory_len(self):
        """Get trajectory length"""
        return self.horizon
    
    def compute_trajectory_cost(self, trajectory):
        """Compute trajectory cost (for compatibility with MMD interface)"""
        # Simple cost based on path length and smoothness
        pos_traj = trajectory[:, :2]
        
        # Path length cost
        path_length = torch.sum(torch.norm(pos_traj[1:] - pos_traj[:-1], dim=1))
        
        # Smoothness cost (acceleration)
        if trajectory.shape[0] > 2:
            vel_traj = trajectory[:, 2:4]
            acc_traj = vel_traj[1:] - vel_traj[:-1]
            smoothness_cost = torch.sum(torch.norm(acc_traj, dim=1))
        else:
            smoothness_cost = 0.0
        
        return path_length + 0.1 * smoothness_cost


class FlowMatchingEnsemble(FlowMatchingPlanner):
    """
    Ensemble version of Flow Matching Planner
    Similar to MPDEnsemble but using flow matching
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.n_samples = kwargs.get('n_samples', 64)
    
    def plan(self, start_state_pos=None, goal_state_pos=None, **kwargs):
        """
        Plan trajectory using ensemble of flow matching samples
        
        Returns the best trajectory from multiple samples
        """
        # Generate multiple trajectories
        trajectories = self.plan_trajectories(n_samples=self.n_samples, 
                                            start_state_pos=start_state_pos,
                                            goal_state_pos=goal_state_pos,
                                            **kwargs)
        
        # Select best trajectory based on cost
        best_trajectory = None
        best_cost = float('inf')
        
        for i in range(trajectories.shape[0]):
            trajectory = trajectories[i]
            cost = self.compute_trajectory_cost(trajectory)
            
            if cost < best_cost:
                best_cost = cost
                best_trajectory = trajectory
        
        return best_trajectory 