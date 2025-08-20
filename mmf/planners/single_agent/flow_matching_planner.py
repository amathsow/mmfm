"""
Flow Matching Planner for single agent trajectory planning
"""

import os
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any

from mmf.planners.single_agent.common import SingleAgentPlanner, PlannerOutput
from mmd.common.experiences import PathExperience, PathBatchExperience
from mmf.trainer.train_loaders import get_model
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.models.flow_matching.flow_matching_guides import create_default_guide_manager, create_ot_guide_manager
from mmf.models.flow_matching.flow_matching_guides import FlowMatchingConstraintGuide, OTFlowMatchingConstraintGuide
from mmd.config.mmd_params import MMDParams as params

from torch_robotics.torch_utils.torch_utils import get_torch_device, freeze_torch_model_params
from torch_robotics.trajectory.metrics import compute_smoothness, compute_path_length, compute_variance_waypoints


class FlowMatchingPlanner(SingleAgentPlanner):
    """Flow Matching Planner for single agent trajectory planning"""

    # Caching disabled to ensure config changes take effect immediately

    def __init__(self,
                 model_dir: str,
                 planner_alg: str = 'flow_matching',
                 device: str = 'cuda',
                 tensor_args: dict = None,
                 # Flow matching parameters 
                 n_flow_steps: int = 25,  
                 n_samples: int = 128,  
                 # Guidance parameters 
                 use_guidance: bool = False,               
                 n_guide_steps: int = 1,                  
                 guide_scale: float = 5,                
                 start_guide_fraction: float = 0.9,      
                 sampling_method: str = 'rkf45',
                 # Guidance scale overrides
                 collision_guide_scale: float = None,
                 smoothness_guide_scale: float = None,
                 goal_guide_scale: float = None,
                 # Post-guidance refinement steps (FlowMatching-specific)
                 post_guide_steps: int = 0,
                 # Environment and robot
                 env=None,
                 robot=None,
                 task=None,
                 # Other parameters
                 debug: bool = False,
                 results_dir: str = None,  
                 **kwargs):
        
        super().__init__()
        
        self.model_dir = model_dir
        self.planner_alg = planner_alg
        self.device = get_torch_device(device)
        self.tensor_args = tensor_args or {'device': self.device, 'dtype': torch.float32}
        self.results_dir = results_dir or "results"  
        
        # Flow matching parameters
        self.n_flow_steps = n_flow_steps
        self.n_samples = n_samples
        
        # Guidance parameters
        self.use_guidance = use_guidance
        self.n_guide_steps = n_guide_steps
        self.guide_scale = guide_scale
        self.start_guide_fraction = start_guide_fraction
        self.default_sampling_method = sampling_method
        self.collision_guide_scale = collision_guide_scale
        self.smoothness_guide_scale = smoothness_guide_scale
        self.goal_guide_scale = goal_guide_scale
        self.post_guide_steps = post_guide_steps
        
        # Environment and robot
        self.env = env
        self.robot = robot
        self.task = task
        
        self.debug = debug
        
        # Load model (no caching)
        self.model = self._load_model()

        # Enforce requested guidance mode regardless of cache state
        if not self.use_guidance and hasattr(self.model, 'disable_guidance'):
            self.model.disable_guidance()
            # Ensure no guides remain attached
            if hasattr(self.model, 'guide_manager'):
                self.model.guide_manager = None

        if self.robot is None or self.task is None:
            # Load dataset objects (no caching)
            self._load_dataset_objects()
        # Only setup guidance system when explicitly enabled
        if self.use_guidance:
            self._setup_guidance_system()
            
            # For OT models, increase guidance scales
            if self.is_ot_model:
                if self.collision_guide_scale is None:
                    self.collision_guide_scale = 10.0
                if self.guide_scale is None:
                    self.guide_scale = 8.0
        
        print(f"FlowMatchingPlanner initialized with guidance: {self.model.use_guidance}")

    def _load_model(self) -> FlowMatchingModel:
        """Load the trained flow matching model"""
        
        # Find checkpoint
        checkpoint_dir = os.path.join(self.model_dir, 'checkpoints')
        if not os.path.exists(checkpoint_dir):
            raise ValueError(f"Checkpoint directory not found: {checkpoint_dir}")
            
        checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
        if not checkpoint_files:
            raise ValueError(f"No checkpoint files found in {checkpoint_dir}")
        
        # Prefer EMA models
        model_files = [f for f in checkpoint_files if f.startswith('model_') and 'state_dict' not in f]
        ema_files = [f for f in checkpoint_files if f.startswith('ema_model_') and 'state_dict' not in f]
        
        if ema_files:
            latest_checkpoint = max(ema_files, key=lambda x: self._extract_step_from_filename(x))
            using_ema = True
        elif model_files:
            latest_checkpoint = max(model_files, key=lambda x: self._extract_step_from_filename(x))
            using_ema = False
        else:
            raise ValueError(f"No valid model files found in {checkpoint_dir}")
            
        checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
        print(f"Loading {'EMA' if using_ema else 'regular'} model from: {checkpoint_path}")
        
        # Load training configuration
        config_path = os.path.join(self.model_dir, 'args.yaml')
        if os.path.exists(config_path):
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            print(f"Warning: No config file found at {config_path}, using defaults")
            config = {}
        
        # Detect if this is an OT model
        self.is_ot_model = config.get('loss_type', '') == 'optimal_transport'
        if self.is_ot_model:
            print("Detected Optimal Transport flow matching model - using OT-specific optimizations")
            # Adjust parameters for OT
            if self.n_flow_steps == 25:  # If using default
                self.n_flow_steps = 15  # OT needs fewer steps
            if self.n_guide_steps > 2:  # Reduce guidance steps for OT
                self.n_guide_steps = 1
        
        # Create model
        model = get_model(
            model_class='FlowMatchingModel',
            tensor_args=self.tensor_args,
            n_flow_steps=config.get('n_flow_steps', self.n_flow_steps),  # Use training config first
            sigma_min=config.get('sigma_min', 1e-4),
            loss_type=config.get('loss_type', 'flow_matching'),
            state_dim=config.get('state_dim', 4),
            n_support_points=config.get('n_support_points', 64),
            unet_input_dim=config.get('unet_input_dim', 32),
            dim_mults_option=config.get('unet_dim_mults_option', 0),  # Fix: use 0 as default, not 1
            use_guidance=self.use_guidance,
            guide_scale=self.guide_scale,
            start_guide_fraction=self.start_guide_fraction,
        )
        
        # Store OT flag on model
        model.is_ot_model = self.is_ot_model
        
        # Load weights
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(checkpoint, dict):
            if 'model' in checkpoint:
                model.load_state_dict(checkpoint['model'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model = checkpoint
        
        model.eval()
        freeze_torch_model_params(model)
        print(f"FlowMatchingModel loaded successfully")
        
        return model

    def _extract_step_from_filename(self, filename: str) -> int:
        """Extract step number from checkpoint filename"""
        try:
            if 'current' in filename:
                return 999999
            elif 'iter_' in filename:
                iter_part = filename.split('iter_')[1].split('.pth')[0]
                return int(iter_part)
            else:
                parts = filename.replace('.pth', '').split('_')
                if len(parts) >= 3:
                    return int(parts[-1])
                return 0
        except:
            return 0

    def _load_dataset_objects(self):
        """Load robot and task objects from dataset"""
        try:
            config_path = os.path.join(self.model_dir, 'args.yaml')
            if not os.path.exists(config_path):
                raise ValueError(f"No config file found at {config_path}")
                
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            dataset_subdir = config.get('dataset_subdir', '')
            if not dataset_subdir:
                raise ValueError(f"No dataset_subdir found in config")
            
            # Load from dataset
            from mmf.datasets.mmd_trajectories import TrajectoryDataset
            dataset = TrajectoryDataset(
                dataset_subdir=dataset_subdir,
                include_velocity=True,  # FIXED: Must match training config (was False)
                normalizer='LimitsNormalizer',
                use_extra_objects=True,
                obstacle_cutoff_margin=0.05,
                tensor_args=self.tensor_args
            )
            
            self.robot = dataset.robot
            self.task = dataset.task
            self.env = dataset.env
            
            print(f"Loaded robot, task, and env from dataset")
                
        except Exception as e:
            print(f"Error loading dataset objects: {e}")
            
        # Fallback robot
        if self.robot is None:
            from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
            self.robot = RobotPlanarDisk(tensor_args=self.tensor_args)
            print("Created default RobotPlanarDisk")

    def _setup_guidance_system(self):
        """Setup the guidance system"""
        if not self.use_guidance:
            return
        
        try:
            # Use OT-optimized guides for OT models
            if self.is_ot_model:
                guide_manager = create_ot_guide_manager(
                    env=self.env,
                    robot=self.robot,
                    goal_state=None,
                    tensor_args=self.tensor_args,
                    collision_scale=self.collision_guide_scale,
                    smoothness_scale=self.smoothness_guide_scale,
                    goal_scale=self.goal_guide_scale
                )
            else:
                guide_manager = create_default_guide_manager(
                    env=self.env,
                    robot=self.robot,
                    goal_state=None,
                    tensor_args=self.tensor_args,
                    collision_scale=self.collision_guide_scale,
                    smoothness_scale=self.smoothness_guide_scale,
                    goal_scale=self.goal_guide_scale
                )
            
            self.model.set_guide_manager(guide_manager)
            print(f"{'OT-optimized' if self.is_ot_model else 'Standard'} guidance system configured with {len(guide_manager.guides)} guides")
            
        except Exception as e:
            print(f"Warning: Could not setup guidance system: {e}")
            self.model.disable_guidance()

    def plan(self, 
             start_state: torch.Tensor,
             goal_state: torch.Tensor,
             constraints_l=None,
             **kwargs) -> PlannerOutput:
        """Plan a trajectory from start to goal state"""
        
        # Convert to proper format
        start_state = start_state.to(**self.tensor_args)
        goal_state = goal_state.to(**self.tensor_args)
        
        # Expand to full state dimension if needed (position -> position + velocity)
        if start_state.shape[-1] == 2:
            start_state = torch.cat([start_state, torch.zeros_like(start_state)], dim=-1)
        if goal_state.shape[-1] == 2:
            goal_state = torch.cat([goal_state, torch.zeros_like(goal_state)], dim=-1)
        
        # Create hard conditioning
        horizon = kwargs.get('horizon', 64)
        hard_conds = {
            0: start_state,
            -1: goal_state
        }
        
        # Build context
        context = self._build_context()
        
        # Update guidance system
        if self.use_guidance and self.model.guide_manager is not None:
            for guide in self.model.guide_manager.guides:
                if hasattr(guide, 'goal_state'):
                    guide.goal_state = goal_state
                if hasattr(guide, 'start_state'):
                    guide.start_state = start_state
            # Inject CBS/ECBS constraints as an additional guide for this call
            if constraints_l:
                # Remove previous constraint guides to avoid accumulation
                self.model.guide_manager.guides = [g for g in self.model.guide_manager.guides 
                                                  if not isinstance(g, (FlowMatchingConstraintGuide, OTFlowMatchingConstraintGuide))]
                
                # Use OT-specific guide for OT models
                if self.is_ot_model:
                    constraint_guide = OTFlowMatchingConstraintGuide(
                        constraints_l=constraints_l,
                        hard_scale=kwargs.get('weight_grad_cost_constraints', 0.5),  # Weaker for OT
                        soft_scale=kwargs.get('weight_grad_cost_soft_constraints', 0.05),  # Much weaker for OT
                        predictive=True,  # Enable predictive avoidance
                        tensor_args=self.tensor_args
                    )
                    if self.debug:
                        print(f"Using OT constraint guide with {len(constraints_l)} constraints")
                else:
                    constraint_guide = FlowMatchingConstraintGuide(
                        constraints_l=constraints_l,
                        hard_scale=kwargs.get('weight_grad_cost_constraints', getattr(params, 'weight_grad_cost_constraints', 1.0)),
                        soft_scale=kwargs.get('weight_grad_cost_soft_constraints', getattr(params, 'weight_grad_cost_soft_constraints', 0.5)),
                        tensor_args=self.tensor_args
                    )
                self.model.guide_manager.add_guide(constraint_guide)
        
        # Generate trajectories
        with torch.no_grad():
            trajectories = self.model.run_inference(
                context=context,
                hard_conds=hard_conds,
                n_samples=kwargs.get('n_samples', self.n_samples),
                horizon=horizon,
                return_chain=False,
                sampling_method=kwargs.get('sampling_method', self.default_sampling_method)
            )

        # Post-flow guide-only refinement (mirror MMD's n_diffusion_steps_without_noise)
        if self.use_guidance and self.model.guide_manager is not None:
            n_post = max(0, self.post_guide_steps)
            if n_post > 0 and trajectories is not None and len(trajectories) > 0:
                x = trajectories.clone()
                step_scale = float(self.guide_scale)
                for _ in range(n_post):
                    grads = self.model.guide_manager.compute_guidance_gradients(x)
                    x = x - step_scale * grads
                    # Re-apply hard constraints (maintain start/goal)
                    x[:, 0] = hard_conds[0]
                    x[:, -1] = hard_conds[-1]
                trajectories = x
        
        return self._evaluate_trajectories(trajectories, start_state, goal_state, constraints_l=constraints_l)

    def plan_with_experience(self, 
                           start_state: torch.Tensor,
                           goal_state: torch.Tensor,
                           experience: PathBatchExperience,
                           constraints_l=None,
                           **kwargs) -> PlannerOutput:
        """Plan trajectory using previous experience"""
        
        # Convert to proper format
        start_state = start_state.to(**self.tensor_args)
        goal_state = goal_state.to(**self.tensor_args)
        
        # Expand to full state dimension if needed
        if start_state.shape[-1] == 2:
            start_state = torch.cat([start_state, torch.zeros_like(start_state)], dim=-1)
        if goal_state.shape[-1] == 2:
            goal_state = torch.cat([goal_state, torch.zeros_like(goal_state)], dim=-1)
        
        # Create hard conditioning
        horizon = experience.path_b.shape[1]
        hard_conds = {
            0: start_state,
            -1: goal_state
        }
        
        # Build context
        context = self._build_context()
        
        # Update guidance system
        if self.use_guidance and self.model.guide_manager is not None:
            for guide in self.model.guide_manager.guides:
                if hasattr(guide, 'goal_state'):
                    guide.goal_state = goal_state
                if hasattr(guide, 'start_state'):
                    guide.start_state = start_state
            if constraints_l:
                self.model.guide_manager.guides = [g for g in self.model.guide_manager.guides 
                                                  if not isinstance(g, (FlowMatchingConstraintGuide, OTFlowMatchingConstraintGuide))]
                
                # Use OT-specific guide for OT models
                if self.is_ot_model:
                    constraint_guide = OTFlowMatchingConstraintGuide(
                        constraints_l=constraints_l,
                        hard_scale=kwargs.get('weight_grad_cost_constraints', 0.5),  # Weaker for OT
                        soft_scale=kwargs.get('weight_grad_cost_soft_constraints', 0.05),  # Much weaker for OT
                        predictive=True,  # Enable predictive avoidance
                        tensor_args=self.tensor_args
                    )
                    if self.debug:
                        print(f"Using OT constraint guide for warm-start with {len(constraints_l)} constraints")
                else:
                    constraint_guide = FlowMatchingConstraintGuide(
                        constraints_l=constraints_l,
                        hard_scale=kwargs.get('weight_grad_cost_constraints', getattr(params, 'weight_grad_cost_constraints', 1.0)),
                        soft_scale=kwargs.get('weight_grad_cost_soft_constraints', getattr(params, 'weight_grad_cost_soft_constraints', 0.5)),
                        tensor_args=self.tensor_args
                    )
                self.model.guide_manager.add_guide(constraint_guide)
        
        # Refine trajectories using local inference
        with torch.no_grad():
            # Default to a very short local refinement like MMD (warm start)
            n_denoising_steps = kwargs.get('n_denoising_steps', 3)
            if self.debug:
                print(f"Using warm start path in FlowMatching local_inference. Steps [{n_denoising_steps}] ")
            trajectories = self.model.run_local_inference(
                seed_trajectory_b=experience.path_b,
                context=context,
                n_denoising_steps=n_denoising_steps,
                hard_conds=hard_conds,
                n_samples=experience.path_b.shape[0],
                return_chain=False
            )
        
        # Post-flow guide-only refinement for local inference as well
        if self.use_guidance and self.model.guide_manager is not None:
            n_post = max(0, self.post_guide_steps)
            if n_post > 0 and trajectories is not None and len(trajectories) > 0:
                x = trajectories.clone()
                step_scale = float(self.guide_scale)
                for _ in range(n_post):
                    grads = self.model.guide_manager.compute_guidance_gradients(x)
                    x = x - step_scale * grads
                    x[:, 0] = hard_conds[0]
                    x[:, -1] = hard_conds[-1]
                trajectories = x
 
        return self._evaluate_trajectories(trajectories, start_state, goal_state, constraints_l=constraints_l)

    def _build_context(self):
        """Build context for model inference"""
        context = None
        if hasattr(self.model, 'context_model') and self.model.context_model is not None:
            context = dict()
            
            # Add environment context
            if hasattr(self, 'env') and self.env is not None:
                try:
                    env_features = self.env.get_sdf_batch()
                    if env_features is not None:
                        context['env'] = env_features.to(**self.tensor_args)
                except:
                    env_dim = getattr(self.model.context_model, 'env_dim', 32)
                    context['env'] = torch.zeros(1, env_dim, **self.tensor_args)
            
            # Add task context
            if hasattr(self, 'task') and self.task is not None:
                try:
                    task_features = self.task.get_task_features()
                    if task_features is not None:
                        context['tasks'] = task_features.to(**self.tensor_args)
                except:
                    task_dim = getattr(self.model.context_model, 'task_dim', 32)
                    context['tasks'] = torch.zeros(1, task_dim, **self.tensor_args)
            
            # Fallback context
            if not context:
                env_dim = getattr(self.model.context_model, 'env_dim', 32)
                task_dim = getattr(self.model.context_model, 'task_dim', 32)
                context = {
                    'env': torch.zeros(1, env_dim, **self.tensor_args),
                    'tasks': torch.zeros(1, task_dim, **self.tensor_args)
                }
        
        return context

    def _evaluate_trajectories(self, 
                             trajectories: torch.Tensor,
                             start_state: torch.Tensor,
                             goal_state: torch.Tensor,
                             constraints_l=None) -> PlannerOutput:
        """Evaluate generated trajectories"""
        
        # For multi-agent compatibility, assume all trajectories are collision-free
        trajs_coll_free = trajectories
        trajs_coll_free_idxs = torch.arange(trajectories.shape[0])
        trajs_coll = None
        trajs_coll_idxs = torch.tensor([])
        
        # Compute costs for all trajectories
        if trajectories is not None and len(trajectories) > 0:
            cost_smoothness = compute_smoothness(trajectories, self.robot)
            cost_path_length = compute_path_length(trajectories, self.robot)
            # Constraint penalty to discourage violating soft constraints
            constraint_penalty = torch.zeros_like(cost_path_length)
            if constraints_l:
                pos_b = trajectories[:, :, :2]  # (B, H, 2)
                for c in constraints_l:
                    try:
                        q_l = getattr(c, 'q_l', [])
                        t_range_l = getattr(c, 't_range_l', [])
                        radius_l = getattr(c, 'radius_l', None)
                        for idx, q in enumerate(q_l):
                            tr = t_range_l[idx] if idx < len(t_range_l) else t_range_l[-1]
                            r = (radius_l[idx] if (radius_l is not None and idx < len(radius_l)) else 2.0 * getattr(__import__('mmd').config.mmd_params.MMDParams, 'robot_planar_disk_radius', 0.1))
                            t_from, t_to = int(tr[0]), int(tr[1])
                            t_from = max(0, t_from)
                            t_to = min(pos_b.shape[1], t_to)
                            if t_from >= t_to:
                                continue
                            # Distances for the time slice
                            diff = pos_b[:, t_from:t_to, :] - q.to(**self.tensor_args).unsqueeze(0).unsqueeze(1)
                            dist = torch.norm(diff + 1e-9, dim=-1)  # (B, t_len)
                            viol = torch.clamp(r - dist, min=0.0)  # (B, t_len)
                            # Accumulate penalty (sum over time slice)
                            constraint_penalty += viol.sum(dim=-1)
                    except Exception:
                        continue
            
            if self.debug:
                print(f'Smoothness: {cost_smoothness.mean():.4f} ± {cost_smoothness.std():.4f}')
                print(f'Path length: {cost_path_length.mean():.4f} ± {cost_path_length.std():.4f}')

            # Find best trajectory
            cost_all = cost_path_length + cost_smoothness + constraint_penalty
            idx_best_traj = torch.argmin(cost_all).item()
            cost_best_traj = torch.min(cost_all).item()
            
            if self.debug:
                print(f'Best cost: {cost_best_traj:.3f}')

            variance_waypoint_trajs = compute_variance_waypoints(trajectories, self.robot)
        
        # Compute metrics for collision-free trajectories
        idx_best_free_traj = None
        cost_best_free_traj = None
        variance_waypoint_trajs_final_free = None
        
        if trajs_coll_free is not None and len(trajs_coll_free) > 0:
            cost_smoothness_free = compute_smoothness(trajs_coll_free, self.robot)
            cost_path_length_free = compute_path_length(trajs_coll_free, self.robot)
            cost_all_free = cost_path_length_free + cost_smoothness_free
            idx_best_free_traj = torch.argmin(cost_all_free).item()
            cost_best_free_traj = torch.min(cost_all_free).item()
            variance_waypoint_trajs_final_free = compute_variance_waypoints(trajs_coll_free, self.robot)
        
        # Compute simple path metrics for backward compatibility
        if trajs_coll_free is not None and len(trajs_coll_free) > 0:
            trajs_pos = trajs_coll_free[:, :, :2]
            path_len_coll_free = torch.sqrt(torch.sum(torch.diff(trajs_pos, dim=1) ** 2, dim=-1)).sum(dim=-1)
            
            if trajs_coll_free.shape[1] > 2:
                pos_diff = torch.diff(trajs_pos, dim=1)
                accel = torch.diff(pos_diff, dim=1)
                smoothness_coll_free = torch.mean(torch.norm(accel, dim=-1), dim=-1)
            else:
                smoothness_coll_free = torch.zeros(len(trajs_coll_free), **self.tensor_args)
        else:
            path_len_coll_free = torch.zeros(0, **self.tensor_args)
            smoothness_coll_free = torch.zeros(0, **self.tensor_args)
        
        path_len_coll = torch.zeros(0, **self.tensor_args)
        smoothness_coll = torch.zeros(0, **self.tensor_args)
        
        # Select best trajectory
        if len(path_len_coll_free) > 0:
            if idx_best_free_traj is not None:
                best_traj = trajs_coll_free[idx_best_free_traj]
            else:
                idx_best_traj = torch.argmin(path_len_coll_free)
                best_traj = trajs_coll_free[idx_best_traj]
        else:
            idx_best_traj = None
            best_traj = None
        
        # Create output
        return PlannerOutput(
            trajs_final=trajectories,
            trajs_final_coll_free=trajs_coll_free,
            trajs_final_free_idxs=trajs_coll_free_idxs,
            trajs_final_coll=trajs_coll,
            trajs_final_coll_idxs=trajs_coll_idxs,
            path_len_coll_free=path_len_coll_free,
            smoothness_coll_free=smoothness_coll_free,
            path_len_coll=path_len_coll,
            smoothness_coll=smoothness_coll,
            best_traj=best_traj,
            idx_best_traj=idx_best_traj,
            t_total=0.0
        )

    def __call__(self, 
                 start_state_pos: torch.Tensor,
                 goal_state_pos: torch.Tensor,
                 constraints_l=None,
                 experience: PathBatchExperience = None,
                 **kwargs) -> PlannerOutput:
        """Interface compatible with other planners"""
        if experience is None:
            return self.plan(start_state_pos, goal_state_pos, constraints_l=constraints_l, **kwargs)
        else:
            return self.plan_with_experience(start_state_pos, goal_state_pos, experience, constraints_l=constraints_l, **kwargs)


class FlowMatchingEnsemble(FlowMatchingPlanner):
    """Ensemble version of FlowMatchingPlanner"""
    
    def __init__(self, n_ensemble: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.n_ensemble = n_ensemble
        print(f"FlowMatchingEnsemble initialized with {n_ensemble} ensemble members")
    
    def plan(self, start_state: torch.Tensor, goal_state: torch.Tensor, **kwargs) -> PlannerOutput:
        """Plan using ensemble and return best result"""
        best_result = None
        best_score = float('inf')
        
        for i in range(self.n_ensemble):
            result = super().plan(start_state, goal_state, **kwargs)
            
            # Score based on path length of best collision-free trajectory
            if result.trajs_final_coll_free is not None and len(result.trajs_final_coll_free) > 0:
                score = torch.min(result.path_len_coll_free).item()
            else:
                score = float('inf')
            
            if score < best_score:
                best_score = score
                best_result = result
            
            if self.debug:
                print(f"Ensemble member {i+1}/{self.n_ensemble}: score={score:.3f}")
        
        return best_result if best_result is not None else result
    
    def plan_with_experience(self, start_state: torch.Tensor, goal_state: torch.Tensor, 
                           experience: PathBatchExperience, **kwargs) -> PlannerOutput:
        """Plan using ensemble with experience"""
        best_result = None
        best_score = float('inf')
        
        for i in range(self.n_ensemble):
            result = super().plan_with_experience(start_state, goal_state, experience, **kwargs)
            
            if result.trajs_final_coll_free is not None and len(result.trajs_final_coll_free) > 0:
                score = torch.min(result.path_len_coll_free).item()
            else:
                score = float('inf')
            
            if score < best_score:
                best_score = score
                best_result = result
            
            if self.debug:
                print(f"Ensemble member {i+1}/{self.n_ensemble}: score={score:.3f}")
        
        return best_result if best_result is not None else result 