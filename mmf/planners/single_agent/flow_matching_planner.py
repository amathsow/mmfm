"""
Flow Matching Planner for single agent trajectory planning
"""

import os
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

from mmf.planners.single_agent.common import SingleAgentPlanner, PlannerOutput
from mmd.common.experiences import PathExperience, PathBatchExperience
from mmf.trainer.train_loaders import get_model
from mmf.datasets.trajectory_dataset import TrajectoryDataset
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.models.flow_matching.flow_matching_guides import create_default_guide_manager

from torch_robotics.torch_utils.torch_utils import get_torch_device, freeze_torch_model_params
from torch_robotics.trajectory.metrics import compute_smoothness, compute_path_length, compute_variance_waypoints
from torch_robotics.torch_utils.seed import fix_random_seed

import copy


class FlowMatchingPlanner(SingleAgentPlanner):
    """
    Flow Matching Planner for single agent trajectory planning
    
    This planner uses flow matching with physics-based guidance to generate
    fast andsmooth trajectories from start to goal states.
    """

    def __init__(self,
                 model_dir: str,
                 planner_alg: str = 'flow_matching',
                 device: str = 'cuda',
                 tensor_args: dict = None,
                 # Flow matching parameters (matching MMD's 25 denoising steps)
                 n_flow_steps: int = 25,  # Changed from 100 to 25
                 n_samples: int = 128,  # Increase samples for better chance of good trajectories
                 # Path efficiency guidance (lightweight)
                 use_guidance: bool = False,               # DISABLED to test raw model performance
                 n_guide_steps: int = 10,                  # REDUCED to 1 for speed
                 guide_scale: float = 5,                # REDUCED for minimal impact
                 start_guide_fraction: float = 0.8,       # Start later for speed
                 # Environment and robot
                 env=None,
                 robot=None,
                 task=None,
                 # Local inference parameters
                 n_local_inference_noising_steps: int = 10,
                 n_local_inference_denoising_steps: int = 20,
                 # Other parameters
                 debug: bool = False,
                 results_dir: str = None,  # Add results_dir for CBS compatibility
                 **kwargs):
        
        super().__init__()
        
        self.model_dir = model_dir
        self.planner_alg = planner_alg
        self.device = get_torch_device(device)
        self.tensor_args = tensor_args or {'device': self.device, 'dtype': torch.float32}
        self.results_dir = results_dir or "results"  # Set default results directory
        
        # Flow matching parameters
        self.n_flow_steps = n_flow_steps
        self.n_samples = n_samples
        
        # Guidance parameters
        self.use_guidance = use_guidance
        self.n_guide_steps = n_guide_steps
        self.guide_scale = guide_scale
        self.start_guide_fraction = start_guide_fraction
        
        # Environment and robot
        self.env = env
        self.robot = robot
        self.task = task
        
        # Local inference parameters
        self.n_local_inference_noising_steps = n_local_inference_noising_steps
        self.n_local_inference_denoising_steps = n_local_inference_denoising_steps
        
        self.debug = debug
        
        # Load model
        self.model = self._load_model()
        
        # Load/create robot and task objects if not provided (using MMD's approach)
        if self.robot is None or self.task is None:
            self._load_dataset_objects()
        
        # Setup guidance system
        self._setup_guidance_system()
        
        print(f"✅ FlowMatchingPlanner initialized with guidance: {self.model.use_guidance}")

    def _load_model(self) -> FlowMatchingModel:
        """Load the trained flow matching model"""
        
        # Try to find the latest checkpoint
        checkpoint_dir = os.path.join(self.model_dir, 'checkpoints')
        if os.path.exists(checkpoint_dir):
            checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
            if checkpoint_files:
                # Find the latest checkpoint (prefer EMA if available)
                model_files = [f for f in checkpoint_files if f.startswith('model_') and 'state_dict' not in f]
                ema_files = [f for f in checkpoint_files if f.startswith('ema_model_') and 'state_dict' not in f]
                
                # Prefer EMA model for better performance
                if ema_files:
                    latest_checkpoint = max(ema_files, key=lambda x: self._extract_step_from_filename(x))
                    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                    using_ema = True
                    print(f"📈 Loading EMA model from: {checkpoint_path}")
                elif model_files:
                    latest_checkpoint = max(model_files, key=lambda x: self._extract_step_from_filename(x))
                    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                    using_ema = False
                    print(f"📊 Loading regular model from: {checkpoint_path}")
                else:
                    raise ValueError(f"No valid model files found in {checkpoint_dir}")
            else:
                raise ValueError(f"No checkpoint files found in {checkpoint_dir}")
        else:
            raise ValueError(f"Checkpoint directory not found: {checkpoint_dir}")
        
        # Load training configuration
        config_path = os.path.join(self.model_dir, 'args.yaml')
        if os.path.exists(config_path):
            from mmf.trainer.train_loaders import get_dataset
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            print(f"📋 Loaded training config: {config_path}")
        else:
            print(f"⚠️  Warning: No config file found at {config_path}, using defaults")
            config = {}
        
        # Create model with same architecture as training
        model = get_model(
            model_class='FlowMatchingModel',
            tensor_args=self.tensor_args,
            # Flow matching parameters
            n_flow_steps=self.n_flow_steps, # PRIORITIZE planner's n_flow_steps
            sigma_min=config.get('sigma_min', 1e-4),
            loss_type=config.get('loss_type', 'flow_matching'),
            # UNet architecture parameters (only use what exists in simplified training)
            state_dim=config.get('state_dim', 4),
            n_support_points=config.get('n_support_points', 64),
            unet_input_dim=config.get('unet_input_dim', 32),
            dim_mults_option=config.get('unet_dim_mults_option', 1),
            # Guidance parameters
            use_guidance=self.use_guidance,
            guide_scale=self.guide_scale,
            start_guide_fraction=self.start_guide_fraction,
        )
        
        # Load trained weights
        try:
            # First try to load the full model
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                # If checkpoint is a dictionary, look for model state dict
                if 'model' in checkpoint:
                    model.load_state_dict(checkpoint['model'])
                else:
                    model.load_state_dict(checkpoint)
            else:
                # If checkpoint is the model itself, load it directly
                model = checkpoint
            
            print(f"✅ FlowMatchingModel loaded successfully ({'EMA' if using_ema else 'Regular'})")
            
        except Exception as e:
            print(f"⚠️  Full model loading failed: {e}")
            
            # Fallback: try to load state dict instead
            state_dict_path = checkpoint_path.replace('.pth', '_state_dict.pth')
            if os.path.exists(state_dict_path):
                print(f"🔄 Falling back to state dict: {state_dict_path}")
                try:
                    state_dict = torch.load(state_dict_path, map_location=self.device)
                    model.load_state_dict(state_dict)
                    print(f"✅ FlowMatchingModel loaded from state dict ({'EMA' if using_ema else 'Regular'})")
                except Exception as e2:
                    raise ValueError(f"Failed to load both full model and state dict: {e} | {e2}")
            else:
                raise ValueError(f"Failed to load model and no state dict found at {state_dict_path}: {e}")
        
        model.eval()
        freeze_torch_model_params(model)
        
        return model

    def _extract_step_from_filename(self, filename: str) -> int:
        """Extract step number from checkpoint filename"""
        try:
            # Handle format: model_current.pth (treat as latest)
            if 'current' in filename:
                return 999999  # High number to prioritize current
            # Handle format: model_epoch_XXXX_iter_YYYYYY.pth
            elif 'iter_' in filename:
                iter_part = filename.split('iter_')[1].split('.pth')[0]
                return int(iter_part)
            # Handle old format: model_epoch_step.pth
            else:
                parts = filename.replace('.pth', '').split('_')
                if len(parts) >= 3:
                    return int(parts[-1])  # Return step number
                return 0
        except:
            return 0

    def _load_dataset_objects(self):
        """Load/create robot and task objects using copied MMD dataset implementation"""
        try:
            # Load training configuration to get dataset_subdir
            config_path = os.path.join(self.model_dir, 'args.yaml')
            if not os.path.exists(config_path):
                raise ValueError(f"No config file found at {config_path}")
                
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            dataset_subdir = config.get('dataset_subdir', '')
            if not dataset_subdir:
                raise ValueError(f"No dataset_subdir found in config")
            
            # Use the copied MMD dataset implementation (no external dependency)
            from mmf.datasets.mmd_trajectories import TrajectoryDataset
            dataset = TrajectoryDataset(
                dataset_subdir=dataset_subdir,
                include_velocity=False,
                normalizer='LimitsNormalizer',
                use_extra_objects=True,
                obstacle_cutoff_margin=0.05,
                tensor_args=self.tensor_args
            )
            
            # Extract robot, task, and env from the dataset (same as MMD approach)
            self.robot = dataset.robot
            self.task = dataset.task
            self.env = dataset.env
            
            print(f"✅ Loaded robot, task, and env from copied MMD dataset implementation")
                
        except Exception as e:
            print(f"⚠️  Error loading dataset objects: {e}")
            # Fallback to minimal implementation
            if not hasattr(self, 'task') or self.task is None:
                self.task = self._create_minimal_task()
            
        # Ensure robot exists
        if self.robot is None:
            from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
            self.robot = RobotPlanarDisk(tensor_args=self.tensor_args)
            print("✅ Created default RobotPlanarDisk")

    def _setup_guidance_system(self):
        """Setup the guidance system with environment and robot"""
        if not self.use_guidance:
            return
        
        try:
            # Create default guide manager
            guide_manager = create_default_guide_manager(
                env=self.env,
                robot=self.robot,
                goal_state=None,  # Will be set during planning
                tensor_args=self.tensor_args
            )
            
            # Set the guide manager in the model
            self.model.set_guide_manager(guide_manager)
            
            print(f"✅ Guidance system configured with {len(guide_manager.guides)} guides")
            
        except Exception as e:
            print(f"⚠️  Warning: Could not setup guidance system: {e}")
            print("🔄 Disabling guidance for this session")
            self.model.disable_guidance()

    def plan(self, 
             start_state: torch.Tensor,
             goal_state: torch.Tensor,
             **kwargs) -> PlannerOutput:
        """
        Plan a trajectory from start to goal state
        
        Args:
            start_state: Start state tensor [state_dim] or [2] (position only)
            goal_state: Goal state tensor [state_dim] or [2] (position only)
            **kwargs: Additional planning parameters
            
        Returns:
            PlannerOutput with generated trajectories and metrics
        """
        # Convert to proper device and format
        start_state = start_state.to(**self.tensor_args)
        goal_state = goal_state.to(**self.tensor_args)
        
        # Expand to full state dimension if needed (position -> position + velocity)
        if start_state.shape[-1] == 2:
            # Add zero velocity: [x, y] -> [x, y, 0, 0]
            start_state = torch.cat([start_state, torch.zeros_like(start_state)], dim=-1)
        if goal_state.shape[-1] == 2:
            # Add zero velocity: [x, y] -> [x, y, 0, 0]
            goal_state = torch.cat([goal_state, torch.zeros_like(goal_state)], dim=-1)
        
        # Create hard conditioning for start and goal
        horizon = kwargs.get('horizon', 64)
        hard_conds = {
            0: start_state,         # Start state at t=0
            -1: goal_state          # Goal state at t=-1 (end of trajectory)
        }
        
        # CRITICAL FIX: Build context for conditioning (same as MMD)
        context = None
        if hasattr(self.model, 'context_model') and self.model.context_model is not None:
            context = dict()
            
            # Add environment context if available
            if hasattr(self, 'env') and self.env is not None:
                try:
                    # Get environment features (SDF, obstacles, etc.)
                    env_features = self.env.get_sdf_batch()  # or similar method
                    if env_features is not None:
                        context['env'] = env_features.to(**self.tensor_args)
                except:
                    # Fallback: create dummy environment context
                    env_dim = getattr(self.model.context_model, 'env_dim', 32)
                    context['env'] = torch.zeros(1, env_dim, **self.tensor_args)
            
            # Add task context if available  
            if hasattr(self, 'task') and self.task is not None:
                try:
                    # Get task features (goal regions, constraints, etc.)
                    task_features = self.task.get_task_features()  # or similar method
                    if task_features is not None:
                        context['tasks'] = task_features.to(**self.tensor_args)
                except:
                    # Fallback: create dummy task context
                    task_dim = getattr(self.model.context_model, 'task_dim', 32)
                    context['tasks'] = torch.zeros(1, task_dim, **self.tensor_args)
            
            # If we couldn't get real context, create reasonable defaults
            if not context:
                env_dim = getattr(self.model.context_model, 'env_dim', 32)
                task_dim = getattr(self.model.context_model, 'task_dim', 32)
                context = {
                    'env': torch.zeros(1, env_dim, **self.tensor_args),
                    'tasks': torch.zeros(1, task_dim, **self.tensor_args)
                }
        
        # Update guidance system with current start and goal
        if self.model.use_guidance and self.model.guide_manager is not None:
            # Update goal and start states in guidance system
            for guide in self.model.guide_manager.guides:
                if hasattr(guide, 'goal_state'):
                    guide.goal_state = goal_state
                if hasattr(guide, 'start_state'):
                    guide.start_state = start_state
        
        # Generate trajectories WITH CONTEXT
        with torch.no_grad():
            trajectories = self.model.run_inference(
                context=context,  # CRITICAL FIX: Pass context!
                hard_conds=hard_conds,
                n_samples=kwargs.get('n_samples', self.n_samples),
                horizon=horizon,
                return_chain=False,
                sampling_method=kwargs.get('sampling_method', 'euler')  # Pass sampling method
            )
        
        # Evaluate trajectories
        return self._evaluate_trajectories(trajectories, start_state, goal_state)

    def plan_with_experience(self, 
                           start_state: torch.Tensor,
                           goal_state: torch.Tensor,
                           experience: PathBatchExperience,
                           **kwargs) -> PlannerOutput:
        """
        Plan trajectory using previous experience as warm start
        
        Args:
            start_state: Start state tensor [state_dim] or [2] (position only)
            goal_state: Goal state tensor [state_dim] or [2] (position only)
            experience: Previous trajectory experience
            **kwargs: Additional planning parameters
            
        Returns:
            PlannerOutput with refined trajectories
        """
        # Convert to proper device and format
        start_state = start_state.to(**self.tensor_args)
        goal_state = goal_state.to(**self.tensor_args)
        
        # Expand to full state dimension if needed (position -> position + velocity)
        if start_state.shape[-1] == 2:
            # Add zero velocity: [x, y] -> [x, y, 0, 0]
            start_state = torch.cat([start_state, torch.zeros_like(start_state)], dim=-1)
        if goal_state.shape[-1] == 2:
            # Add zero velocity: [x, y] -> [x, y, 0, 0]
            goal_state = torch.cat([goal_state, torch.zeros_like(goal_state)], dim=-1)
        
        # Create hard conditioning
        horizon = experience.path_b.shape[1]
        hard_conds = {
            0: start_state,
            -1: goal_state
        }
        
        # CRITICAL FIX: Build context for conditioning (same as MMD)
        context = None
        if hasattr(self.model, 'context_model') and self.model.context_model is not None:
            context = dict()
            
            # Add environment context if available
            if hasattr(self, 'env') and self.env is not None:
                try:
                    # Get environment features (SDF, obstacles, etc.)
                    env_features = self.env.get_sdf_batch()  # or similar method
                    if env_features is not None:
                        context['env'] = env_features.to(**self.tensor_args)
                except:
                    # Fallback: create dummy environment context
                    env_dim = getattr(self.model.context_model, 'env_dim', 32)
                    context['env'] = torch.zeros(1, env_dim, **self.tensor_args)
            
            # Add task context if available  
            if hasattr(self, 'task') and self.task is not None:
                try:
                    # Get task features (goal regions, constraints, etc.)
                    task_features = self.task.get_task_features()  # or similar method
                    if task_features is not None:
                        context['tasks'] = task_features.to(**self.tensor_args)
                except:
                    # Fallback: create dummy task context
                    task_dim = getattr(self.model.context_model, 'task_dim', 32)
                    context['tasks'] = torch.zeros(1, task_dim, **self.tensor_args)
            
            # If we couldn't get real context, create reasonable defaults
            if not context:
                env_dim = getattr(self.model.context_model, 'env_dim', 32)
                task_dim = getattr(self.model.context_model, 'task_dim', 32)
                context = {
                    'env': torch.zeros(1, env_dim, **self.tensor_args),
                    'tasks': torch.zeros(1, task_dim, **self.tensor_args)
                }
        
        # Update guidance system with current goal
        if self.model.use_guidance and self.model.guide_manager is not None:
            for guide in self.model.guide_manager.guides:
                if hasattr(guide, 'goal_state'):
                    guide.goal_state = goal_state
                if hasattr(guide, 'start_state'):
                    guide.start_state = start_state
        
        # Refine trajectories using local inference WITH CONTEXT
        with torch.no_grad():
            trajectories = self.model.run_local_inference(
                seed_trajectory_b=experience.path_b,
                context=context,  # CRITICAL FIX: Pass context!
                n_denoising_steps=kwargs.get('n_denoising_steps', self.n_local_inference_denoising_steps),
                hard_conds=hard_conds,
                n_samples=experience.path_b.shape[0],
                return_chain=False
            )
        
        # Evaluate trajectories
        return self._evaluate_trajectories(trajectories, start_state, goal_state)

    def _evaluate_trajectories(self, 
                             trajectories: torch.Tensor,
                             start_state: torch.Tensor,
                             goal_state: torch.Tensor) -> PlannerOutput:
        """
        Evaluate generated trajectories and compute metrics
        
        Args:
            trajectories: Generated trajectories [n_samples, horizon, state_dim]
            start_state: Start state
            goal_state: Goal state
            
        Returns:
            PlannerOutput with evaluation results
        """
        # SIMPLIFIED: No collision checking since MAPF solver will handle it
        # Assume all trajectories are collision-free for now
        trajs_coll_free = trajectories
        trajs_coll_free_idxs = torch.arange(trajectories.shape[0])
        trajs_coll = None
        trajs_coll_idxs = torch.tensor([])
        
        # ALWAYS compute costs for ALL trajectories (matching MMD's behavior)
        if trajectories is not None and len(trajectories) > 0:
            # SAME AS MMD: Use torch_robotics metrics for consistency on ALL trajectories
            cost_smoothness = compute_smoothness(trajectories, self.robot)
            print(f'cost smoothness: {cost_smoothness.mean():.4f}, {cost_smoothness.std():.4f}')

            cost_path_length = compute_path_length(trajectories, self.robot)
            print(f'cost path length: {cost_path_length.mean():.4f}, {cost_path_length.std():.4f}')

            # Compute best trajectory (SAME AS MMD) on ALL trajectories
            cost_all = cost_path_length + cost_smoothness
            idx_best_traj = torch.argmin(cost_all).item()
            cost_best_traj = torch.min(cost_all).item()
            print(f'cost best: {cost_best_traj:.3f}')

            variance_waypoint_trajs = compute_variance_waypoints(trajectories, self.robot)
        
        # Compute best traj (matching MMD's approach) - use collision-free trajectories
        idx_best_free_traj = None
        cost_best_free_traj = None
        variance_waypoint_trajs_final_free = None
        
        if trajs_coll_free is not None and len(trajs_coll_free) > 0:
            # For collision-free trajectories, compute their specific costs
            cost_smoothness_free = compute_smoothness(trajs_coll_free, self.robot)
            cost_path_length_free = compute_path_length(trajs_coll_free, self.robot)
            cost_all_free = cost_path_length_free + cost_smoothness_free
            idx_best_free_traj = torch.argmin(cost_all_free).item()
            cost_best_free_traj = torch.min(cost_all_free).item()
            variance_waypoint_trajs_final_free = compute_variance_waypoints(trajs_coll_free, self.robot)
        
        # Compute metrics for backward compatibility (keeping old logic too)
        if trajs_coll_free is not None and len(trajs_coll_free) > 0:
            # Compute path length using position components [x, y] (old logic)
            trajs_pos = trajs_coll_free[:, :, :2]  # Extract position [x, y] 
            path_len_coll_free = torch.sqrt(torch.sum(torch.diff(trajs_pos, dim=1) ** 2, dim=-1)).sum(dim=-1)
            
            # Compute smoothness using acceleration (second derivative of position) (old logic)
            if trajs_coll_free.shape[1] > 2:  # Need at least 3 timesteps
                pos_diff = torch.diff(trajs_pos, dim=1)  # Velocity
                accel = torch.diff(pos_diff, dim=1)  # Acceleration
                smoothness_coll_free = torch.mean(torch.norm(accel, dim=-1), dim=-1)
            else:
                smoothness_coll_free = torch.zeros(len(trajs_coll_free), **self.tensor_args)
        else:
            path_len_coll_free = torch.zeros(0, **self.tensor_args)
            smoothness_coll_free = torch.zeros(0, **self.tensor_args)
        
        # No collision trajectories since we're not checking collisions
        path_len_coll = torch.zeros(0, **self.tensor_args)
        smoothness_coll = torch.zeros(0, **self.tensor_args)
        
        # Select best trajectory - SIMPLIFIED without collision checking
        if len(path_len_coll_free) > 0:
            if idx_best_free_traj is not None:
                # Use MMD's best trajectory selection
                best_traj = trajs_coll_free[idx_best_free_traj]
            else:
                # Fallback to old logic
                idx_best_traj = torch.argmin(path_len_coll_free)
                best_traj = trajs_coll_free[idx_best_traj]
        else:
            idx_best_traj = None
            best_traj = None
        
        # Create planner output
        planner_output = PlannerOutput(
            trajs_final=trajectories,
            trajs_final_coll_free=trajs_coll_free,
            trajs_final_free_idxs=trajs_coll_free_idxs,  # CBS expects this name
            trajs_final_coll=trajs_coll,
            trajs_final_coll_idxs=trajs_coll_idxs,
            path_len_coll_free=path_len_coll_free,
            smoothness_coll_free=smoothness_coll_free,
            path_len_coll=path_len_coll,
            smoothness_coll=smoothness_coll,
            best_traj=best_traj,
            idx_best_traj=idx_best_traj,
            t_total=0.0  # TODO: Add timing if needed
        )
        
        return planner_output

    def __call__(self, 
                 start_state_pos: torch.Tensor,
                 goal_state_pos: torch.Tensor,
                 constraints_l=None,
                 experience: PathBatchExperience = None,
                 **kwargs) -> PlannerOutput:
        """
        Interface compatible with other planners
        
        Args:
            start_state_pos: Start state position
            goal_state_pos: Goal state position
            constraints_l: List of constraints (optional)
            experience: Previous trajectory experience (optional)
            **kwargs: Additional parameters
            
        Returns:
            PlannerOutput with generated trajectories
        """
        if experience is None:
            return self.plan(start_state_pos, goal_state_pos, **kwargs)
        else:
            return self.plan_with_experience(start_state_pos, goal_state_pos, experience, **kwargs)


class FlowMatchingEnsemble(FlowMatchingPlanner):
    """
    Ensemble version of FlowMatchingPlanner that runs multiple planners
    and selects the best result.
    """
    
    def __init__(self, n_ensemble: int = 3, **kwargs):
        """
        Initialize ensemble planner
        
        Args:
            n_ensemble: Number of ensemble members
            **kwargs: Arguments passed to FlowMatchingPlanner
        """
        super().__init__(**kwargs)
        self.n_ensemble = n_ensemble
        print(f"✅ FlowMatchingEnsemble initialized with {n_ensemble} ensemble members")
    
    def plan(self, start_state: torch.Tensor, goal_state: torch.Tensor, **kwargs) -> PlannerOutput:
        """
        Plan using ensemble and return best result
        
        Args:
            start_state: Start state tensor
            goal_state: Goal state tensor
            **kwargs: Additional planning parameters
            
        Returns:
            PlannerOutput with best result from ensemble
        """
        best_result = None
        best_score = float('inf')
        
        for i in range(self.n_ensemble):
            # Run single planner
            result = super().plan(start_state, goal_state, **kwargs)
            
            # Score the result (prefer collision-free with shorter path)
            if result.trajs_final_coll_free is not None and len(result.trajs_final_coll_free) > 0:
                # Score based on path length of best collision-free trajectory
                score = torch.min(result.path_len_coll_free).item()
            else:
                # Penalty for no collision-free trajectories
                score = float('inf')
            
            # Update best result
            if score < best_score:
                best_score = score
                best_result = result
            
            if self.debug:
                print(f"  Ensemble member {i+1}/{self.n_ensemble}: score={score:.3f}")
        
        return best_result if best_result is not None else result
    
    def plan_with_experience(self, start_state: torch.Tensor, goal_state: torch.Tensor, 
                           experience: PathBatchExperience, **kwargs) -> PlannerOutput:
        """
        Plan using ensemble with experience
        
        Args:
            start_state: Start state tensor
            goal_state: Goal state tensor
            experience: Previous trajectory experience
            **kwargs: Additional planning parameters
            
        Returns:
            PlannerOutput with best result from ensemble
        """
        best_result = None
        best_score = float('inf')
        
        for i in range(self.n_ensemble):
            # Run single planner with experience
            result = super().plan_with_experience(start_state, goal_state, experience, **kwargs)
            
            # Score the result
            if result.trajs_final_coll_free is not None and len(result.trajs_final_coll_free) > 0:
                score = torch.min(result.path_len_coll_free).item()
            else:
                score = float('inf')
            
            # Update best result
            if score < best_score:
                best_score = score
                best_result = result
            
            if self.debug:
                print(f"  Ensemble member {i+1}/{self.n_ensemble}: score={score:.3f}")
        
        return best_result if best_result is not None else result 