"""
Flow Matching Planner for single agent trajectory planning
License: MIT (c) 2024-2025 Yorai Shaoul / Amath SOW
"""

import os
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any

from mmf.planners.single_agent.common import SingleAgentPlanner, PlannerOutput
from mmf.common.experiences import PathExperience, PathBatchExperience
from mmf.trainer.train_loaders import get_model
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.models.flow_matching.flow_matching_guides import (
    create_default_guide_manager,
    create_ot_guide_manager,
)
from mmf.models.flow_matching.flow_matching_guides import (
    FlowMatchingConstraintGuide,
    OTFlowMatchingConstraintGuide,
)
from mmf.config.mmf_params import MMFParams as params

from torch_robotics.torch_utils.torch_utils import get_torch_device, freeze_torch_model_params
from torch_robotics.trajectory.metrics import (
    compute_smoothness,
    compute_path_length,
    compute_variance_waypoints,
)

from mp_baselines.planners.costs.cost_functions import CostConstraint


class FlowMatchingPlanner(SingleAgentPlanner):
    """Flow Matching Planner for single agent trajectory planning"""

    def __init__(self,
                 model_dir: str,
                 planner_alg: str = 'flow_matching',
                 device: str = 'cuda',
                 tensor_args: dict = None,
                 # Start/Goal states (like MMD's MPD)
                 start_state_pos: torch.Tensor = None,
                 goal_state_pos: torch.Tensor = None,
                 # Flow matching parameters 
                 n_flow_steps: int = 25,  
                 n_samples: int = 128,  
                 # Guidance parameters (matching MMD exactly)
                 use_guidance: bool = True,
                 n_guide_steps: int = 1,                  
                 start_guide_fraction: float = 0.5,
                 sampling_method: str = 'rkf45',
                 # Cost weights (exactly matching MMD)
                 weight_grad_cost_collision: float = 2e-2,
                 weight_grad_cost_smoothness: float = 8e-2,
                 weight_grad_cost_constraints: float = 2e-1,
                 weight_grad_cost_soft_constraints: float = 2e-2,
                 factor_num_interpolated_points_for_collision: float = 4.0,
                 trajectory_duration: float = 5.0,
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
        


        # Guidance parameters (matching MMD exactly)
        self.use_guidance = use_guidance
        self.n_guide_steps = n_guide_steps
        self.start_guide_fraction = start_guide_fraction
        self.default_sampling_method = sampling_method
        
        # Cost weights (exactly matching MMD)
        self.weight_grad_cost_collision = weight_grad_cost_collision
        self.weight_grad_cost_smoothness = weight_grad_cost_smoothness
        self.weight_grad_cost_constraints = weight_grad_cost_constraints
        self.weight_grad_cost_soft_constraints = weight_grad_cost_soft_constraints
        self.factor_num_interpolated_points_for_collision = factor_num_interpolated_points_for_collision
        self.trajectory_duration = trajectory_duration

        # Environment and robot
        self.env = env
        self.robot = robot
        self.task = task

        self.debug = debug
        
        # Store start/goal states (like MMD's MPD)
        self.start_state_pos = start_state_pos.clone() if start_state_pos is not None else None
        self.goal_state_pos = goal_state_pos.clone() if goal_state_pos is not None else None
        
        # Constraint storage (like MMD)
        self.constraints = []
        self.constraint_costs = []

        # Load model
        self.model = self._load_model()

        if self.robot is None or self.task is None:
            self._load_dataset_objects()

        # Setup guidance system
        if self.use_guidance:
            self._setup_guidance_system()
            # Propagate start_guide_fraction and guide_scale to model
            if hasattr(self.model, 'start_guide_fraction'):
                self.model.start_guide_fraction = self.start_guide_fraction
            if hasattr(self.model, 'guide_scale'):
                # Use combined scale from weights (keep same magnitude as MMD)
                self.model.guide_scale = 1.0

        print(f"FlowMatchingPlanner initialized with guidance: {self.use_guidance}")

    def _load_model(self) -> FlowMatchingModel:
        """Load the trained flow matching model"""
        # Load training configuration
        config_path = os.path.join(self.model_dir, 'args.yaml')
        if os.path.exists(config_path):
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            print(f"Warning: No config file found at {config_path}, using defaults")
            config = {}

        # Create model using get_model
        model = get_model(
            model_class='FlowMatchingModel',
            tensor_args=self.tensor_args,
            n_flow_steps=self.n_flow_steps,  # Force use of current parameter, not saved config
            n_guide_steps=self.n_guide_steps,  # Force use of current parameter, not default
            sigma_min=config.get('sigma_min', 1e-4),
            loss_type=config.get('loss_type', 'flow_matching'),
            state_dim=config.get('state_dim', 4),
            n_support_points=config.get('n_support_points', 64),
            unet_input_dim=config.get('unet_input_dim', 32),
            dim_mults_option=config.get('unet_dim_mults_option', 0),
        )

        # Find and load checkpoint
        checkpoint_dir = os.path.join(self.model_dir, 'checkpoints')
        if os.path.exists(checkpoint_dir):
            checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth') and not f.endswith('_state_dict.pth')]
            state_dict_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('_state_dict.pth')]
            
            if checkpoint_files:
                # Filter out potentially corrupted 'current' files
                valid_checkpoints = [f for f in checkpoint_files if 'current' not in f]
                if not valid_checkpoints:
                    valid_checkpoints = checkpoint_files
                
                # Use the latest valid checkpoint
                latest_checkpoint = max(valid_checkpoints, key=lambda x: self._extract_step_from_filename(x))
                checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                print(f"Loading model from: {checkpoint_path}")
                
                try:
                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    if isinstance(checkpoint, dict):
                        if 'model' in checkpoint:
                            model.load_state_dict(checkpoint['model'])
                        else:
                            model.load_state_dict(checkpoint)
                    else:
                        # Don't replace the entire model - just load the weights
                        # This preserves our updated parameters like n_flow_steps
                        model.load_state_dict(checkpoint.state_dict())
                except Exception as e:
                    print(f"Failed to load {checkpoint_path}: {e}")
                    # Try state_dict files as fallback
                    if state_dict_files:
                        latest_state_dict = max(state_dict_files, key=lambda x: self._extract_step_from_filename(x))
                        state_dict_path = os.path.join(checkpoint_dir, latest_state_dict)
                        print(f"Trying state_dict fallback: {state_dict_path}")
                        state_dict = torch.load(state_dict_path, map_location=self.device)
                        model.load_state_dict(state_dict)
            elif state_dict_files:
                # Only state_dict files available
                latest_state_dict = max(state_dict_files, key=lambda x: self._extract_step_from_filename(x))
                state_dict_path = os.path.join(checkpoint_dir, latest_state_dict)
                print(f"Loading state_dict from: {state_dict_path}")
                state_dict = torch.load(state_dict_path, map_location=self.device)
                model.load_state_dict(state_dict)

        model.eval()
        freeze_torch_model_params(model)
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
        """Load dataset and extract robot, task, env objects"""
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
                include_velocity=True,
                normalizer='LimitsNormalizer',
                tensor_args=self.tensor_args
            )

            # Store dataset for guidance system
            self.dataset = dataset
            self.robot = dataset.robot
            self.task = dataset.task
            self.env = dataset.env

            print(f"Loaded robot, task, and env from dataset")

        except Exception as e:
            print(f"Error loading dataset objects: {e}")
            self.dataset = None

        # Fallback robot
        if self.robot is None:
            from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
            self.robot = RobotPlanarDisk(tensor_args=self.tensor_args)
            print("Created default RobotPlanarDisk")

    def _setup_guidance_system(self):
        """Setup MMD-style autograd-based guidance system"""
        if not self.use_guidance:
            return

        try:
            from mp_baselines.planners.costs.cost_functions import (
                CostCollision, CostComposite, CostGPTrajectory
            )
            from mmf.models.flow_matching.flow_matching_guides import FlowMatchingGuideManager
            from math import ceil
            
            # Create cost functions like MMD does
            cost_collision_l = []
            weights_grad_cost_l = []
            
            # Collision cost
            collision_fields = self.task.get_collision_fields()
            for collision_field in collision_fields:
                cost_collision_l.append(
                    CostCollision(
                        self.robot,
                        64,  # n_support_points
                        field=collision_field,
                        sigma_coll=1.0,
                        tensor_args=self.tensor_args
                    )
                )
                weights_grad_cost_l.append(self.weight_grad_cost_collision)
            
            # Smoothness cost
            dt = self.trajectory_duration / 64
            cost_smoothness_l = [
                CostGPTrajectory(
                    self.robot, 64, dt, sigma_gp=1.0,
                    tensor_args=self.tensor_args
                )
            ]
            weights_grad_cost_l.append(self.weight_grad_cost_smoothness)
            
            # Composite cost
            cost_func_list = [*cost_collision_l, *cost_smoothness_l]
            cost_composite = CostComposite(
                self.robot, 64, cost_func_list,
                weights_cost_l=weights_grad_cost_l,
                tensor_args=self.tensor_args
            )
            
            # Create MMD-style guide manager
            guide_manager = FlowMatchingGuideManager(
                dataset=self.dataset,
                cost=cost_composite,
                robot=self.robot,
                clip_grad=True,
                interpolate_trajectories_for_collision=True,
                num_interpolated_points_for_collision=ceil(64 * self.factor_num_interpolated_points_for_collision),
                tensor_args=self.tensor_args
            )
            
            # Set the guide manager in the model
            self.model.guide_manager = guide_manager
            
            print(f"Guidance system: using MMD-style autograd guidance with {len(cost_collision_l)} collision costs")

        except Exception as e:
            print(f"Warning: Could not setup MMD-style guidance: {e}")
            print(f"Falling back to no guidance")
            self.model.guide_manager = None

    def plan(self, 
             start_state: torch.Tensor,
             goal_state: torch.Tensor,
             constraints_l=None,
             agent_id: int = None,
             **kwargs):
        """
        Main planning method.
        Generates trajectories and evaluates them.
        """
        # 1. Set hard conditions for start and goal
        # Convert to proper format and expand to full state dimension if needed
        start_state = start_state.to(**self.tensor_args)
        goal_state = goal_state.to(**self.tensor_args)
        
        # Expand to full state dimension if needed (position -> position + velocity)
        if start_state.shape[-1] == 2:
            start_state = torch.cat([start_state, torch.zeros_like(start_state)], dim=-1)
        if goal_state.shape[-1] == 2:
            goal_state = torch.cat([goal_state, torch.zeros_like(goal_state)], dim=-1)
            
        self.start_state_pos = start_state.clone()
        self.goal_state_pos = goal_state.clone()
        hard_conds = {
            0: self.start_state_pos,
            -1: self.goal_state_pos
        }

        # 2. Add constraints to guide manager (MMD-style)
        if constraints_l is not None and len(constraints_l) > 0:
            if self.model.guide_manager is not None:
                # Convert MultiPointConstraint to CostConstraint
                cost_constraints_l = []
                for c in constraints_l:
                    cost_constraint = CostConstraint(
                        self.robot,
                        64,  # n_support_points
                        q_l=c.get_q_l(),
                        traj_range_l=c.get_t_range_l(),
                        radius_l=c.radius_l,
                        is_soft=c.is_soft,
                        tensor_args=self.tensor_args
                    )
                    cost_constraints_l.append(cost_constraint)
                
                # Add to guide manager with appropriate weights
                weights = [self.weight_grad_cost_soft_constraints if c.is_soft else 
                          self.weight_grad_cost_constraints 
                          for c in constraints_l]
                self.model.guide_manager.add_extra_costs(cost_constraints_l, weights)

        # 3. Run inference with constraints integrated
        trajectories = self.model.run_inference(
            context=self._build_context(),
            hard_conds=hard_conds,
            n_samples=kwargs.get('n_samples', self.n_samples),
            horizon=64,  # from params
            sampling_method=kwargs.get('sampling_method', self.default_sampling_method),
        )
        
        # 4. Reset extra costs after planning
        if constraints_l is not None and len(constraints_l) > 0:
            if self.model.guide_manager is not None:
                self.model.guide_manager.reset_extra_costs()

        # 5. Evaluate trajectories
        output = self._evaluate_trajectories_advanced(trajectories, constraints_l)
        
        return output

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

        return context


        
    def _evaluate_trajectories_advanced(self, trajectories, constraints_l):
        """
        Evaluates trajectories for environment collisions and costs, and filters by constraints.
        This now combines environment collision checking with a final constraint check.
        """
        # 1. Check for collisions with static environment obstacles
        trajs_final_coll, trajs_final_coll_idxs, trajs_final_free, trajs_final_free_idxs, _ = (
            self.task.get_trajs_collision_and_free(trajectories, return_indices=True)
        )

        # 2. Further filter the collision-free trajectories by the dynamic inter-agent constraints
        # This is a final safety check. Ideally, the guidance should handle this.
        if trajs_final_free is not None and len(trajs_final_free) > 0:
            trajs_final_free, trajs_final_free_idxs_after_constraint_check = self._filter_trajectories_by_constraints(
                trajs_final_free, constraints_l
            )
            # We need to map the indices back to the original trajectory batch
            if len(trajs_final_free_idxs_after_constraint_check) > 0:
                trajs_final_free_idxs = trajs_final_free_idxs[trajs_final_free_idxs_after_constraint_check.long()]
            else:
                trajs_final_free_idxs = torch.tensor([], dtype=torch.long, device=trajectories.device)
        else:
            trajs_final_free_idxs = torch.tensor([], dtype=torch.long, device=trajectories.device)
        
        print(f"Generated {len(trajectories)} trajectories, {len(trajs_final_free) if trajs_final_free is not None else 0} valid trajectories after filtering")

        # 3. Compute costs for the valid trajectories
        idx_best_traj = None
        cost_best_free_traj = None
        cost_all = None
        best_traj = None
        cost_smoothness = None
        cost_path_length = None
        
        if trajs_final_free is not None and len(trajs_final_free) > 0:
            # Compute smoothness cost
            if self.robot is not None:
                try:
                    cost_smoothness = compute_smoothness(trajs_final_free, self.robot)
                    cost_path_length = compute_path_length(trajs_final_free, self.robot)
                except:
                    # Fallback to simple metrics
                    cost_smoothness = self._compute_simple_smoothness(trajs_final_free)
                    cost_path_length = self._compute_simple_path_length(trajs_final_free)
            else:
                cost_smoothness = self._compute_simple_smoothness(trajs_final_free)
                cost_path_length = self._compute_simple_path_length(trajs_final_free)
            
            print(f'cost smoothness: {cost_smoothness.mean():.4f}, {cost_smoothness.std():.4f}')
            print(f'cost path length: {cost_path_length.mean():.4f}, {cost_path_length.std():.4f}')
            
            # Compute best trajectory (like MMD)
            cost_all = cost_path_length + cost_smoothness
            idx_best_traj = torch.argmin(cost_all).item()
            best_traj = trajs_final_free[idx_best_traj]
            cost_best_free_traj = torch.min(cost_all).item()
            print(f'cost best: {cost_best_free_traj:.3f}')
                
        # Create output (using correct PlannerOutput field names)
        output = PlannerOutput()
        output.trajs_final = trajectories
        output.trajs_final_coll = trajs_final_coll
        output.trajs_final_coll_idxs = trajs_final_coll_idxs
        output.trajs_final_coll_free = trajs_final_free
        output.trajs_final_free_idxs = trajs_final_free_idxs
        output.path_len_coll_free = cost_path_length
        output.smoothness_coll_free = cost_smoothness
        output.best_traj = best_traj
        output.idx_best_traj = idx_best_traj
        output.t_total = 0.0
        
        # Store additional MMD-style metrics in debug_info
        if output.debug_info is None:
            output.debug_info = {}
        output.debug_info['cost_best_free_traj'] = cost_best_free_traj
        output.debug_info['cost_all'] = cost_all
        
        return output
    
    def _filter_trajectories_by_constraints(self, trajectories, constraints_l):
        """Filter trajectories based on constraints (this is now a final safety check)"""
        if constraints_l is None or len(constraints_l) == 0:
            print("No constraints - all trajectories valid")
            return trajectories, torch.arange(trajectories.shape[0], device=trajectories.device)
        
        print(f"Filtering with {len(constraints_l)} constraints")
        
        # Debug: Print constraint details
        for i, constraint in enumerate(constraints_l):
            if hasattr(constraint, 'q_l') and hasattr(constraint, 't_range_l') and hasattr(constraint, 'radius_l'):
                print(f"  Constraint {i}: {len(constraint.q_l)} points, radius={constraint.radius_l[0]:.4f}")
                if len(constraint.q_l) > 0:
                    print(f"    First point: {constraint.q_l[0][:2]}, time range: {constraint.t_range_l[0]}")
        
        trajs_free_idxs = []
        
        for traj_idx in range(trajectories.shape[0]):
            traj = trajectories[traj_idx]
            is_valid = True
            
            # Check each constraint
            for constraint in constraints_l:
                if hasattr(constraint, 'q_l') and hasattr(constraint, 't_range_l') and hasattr(constraint, 'radius_l'):
                    # MultiPointConstraint: check discrete collision points
                    for q, t_range, radius in zip(constraint.q_l, constraint.t_range_l, constraint.radius_l):
                        for t in range(max(0, t_range[0]), min(len(traj), t_range[1] + 1)):
                            if t < len(traj):
                                traj_pos = traj[t, :2]  # Get position
                                constraint_pos = q[:2] if len(q) > 2 else q
                                dist = torch.norm(traj_pos - constraint_pos)
                                if dist < radius:
                                    is_valid = False
                                    break
                        if not is_valid:
                            break
                if not is_valid:
                    break
            
            if is_valid:
                trajs_free_idxs.append(traj_idx)
        
        trajs_free_idxs = torch.tensor(trajs_free_idxs, device=trajectories.device)
        if len(trajs_free_idxs) > 0:
            trajs_free = trajectories[trajs_free_idxs]
        else:
            trajs_free = torch.empty((0,) + trajectories.shape[1:], device=trajectories.device)
        
        return trajs_free, trajs_free_idxs

    def _compute_simple_smoothness(self, trajectories):
        """Compute simple smoothness metric"""
        if trajectories.shape[1] > 2:
            pos_trajs = trajectories[:, :, :2]
            pos_diff = torch.diff(pos_trajs, dim=1)
            accel = torch.diff(pos_diff, dim=1)
            smoothness = torch.mean(torch.norm(accel, dim=-1), dim=-1)
        else:
            smoothness = torch.zeros(len(trajectories), **self.tensor_args)
        return smoothness

    def _compute_simple_path_length(self, trajectories):
        """Compute simple path length metric"""
        pos_trajs = trajectories[:, :, :2]
        path_length = torch.sqrt(torch.sum(torch.diff(pos_trajs, dim=1) ** 2, dim=-1)).sum(dim=-1)
        return path_length

    def __call__(self,
                 start_state_pos: torch.Tensor,
                 goal_state_pos: torch.Tensor,
                 constraints_l=None,
                 experience: PathBatchExperience = None,
                 **kwargs) -> PlannerOutput:
        """Interface compatible with other planners"""
        return self.plan(start_state_pos, goal_state_pos, constraints_l=constraints_l, **kwargs)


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