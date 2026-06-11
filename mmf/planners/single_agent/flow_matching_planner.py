"""
Flow Matching Planner for single agent trajectory planning
License: MIT (c) 2025 Amath SOW
"""

import os
import torch
import pickle
from math import ceil
from pathlib import Path
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from einops._torch_specific import allow_ops_in_compiled_graph  # requires einops>=0.6.1
from mmf.planners.single_agent.common import SingleAgentPlanner, PlannerOutput
from mmf.common.experiences import PathExperience, PathBatchExperience
from mmf.trainer.train_loaders import get_dataset, get_model
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.config.mmf_params import MMFParams as params
from mmf.utils.loading import load_params_from_yaml
from torch_robotics.robots import *
from mmf.models import TemporalUnet
from mmf.models import UNET_DIM_MULTS
from mmf.trainer.train_loaders import get_dataset, get_model
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.torch_utils.torch_timer import TimerCUDA
from torch_robotics.torch_utils.torch_utils import get_torch_device, freeze_torch_model_params
from torch_robotics.trajectory.metrics import compute_smoothness, compute_path_length, compute_variance_waypoints
from torch_robotics.trajectory.utils import interpolate_traj_via_points
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer

from mp_baselines.planners.costs.cost_functions import CostCollision, CostComposite, CostGPTrajectory, CostConstraint, CostMaxVelocity
from mmf.models.flow_matching.flow_matching_guides import FlowMatchingGuideManager
from mmf.common.trajectory_utils import smooth_trajs


class FlowMatchingPlanner(SingleAgentPlanner):
    """Flow Matching Planner for single agent trajectory planning"""

    def __init__(self,
                 model_dir: str,
                 # Start/Goal states (required)
                 start_state_pos: torch.Tensor,
                 goal_state_pos: torch.Tensor,
                 # Flow matching parameters (required)
                 n_flow_steps: int,  
                 n_samples: int,  
                 n_guide_steps: int,                  
                 start_guide_fraction: float,
                 # Cost weights (required, exactly matching MMD)
                 weight_grad_cost_collision: float,
                 weight_grad_cost_smoothness: float,
                 weight_grad_cost_constraints: float,
                 weight_grad_cost_soft_constraints: float,
                 factor_num_interpolated_points_for_collision: float,
                 trajectory_duration: float,
                 debug: bool,
                 # Optional parameters with defaults
                 planner_alg: str = 'flow_matching',
                 device: str = 'cuda',
                 tensor_args: dict = None,
                 use_guidance: bool = True,
                 sampling_method: str = 'rkf45',
                 results_dir: str = None,
                 coord_scale: float = 1.0,
                 **kwargs):

        super().__init__()

        self.constraints = []
        self.weight_grad_cost_constraints = weight_grad_cost_constraints
        self.weight_grad_cost_soft_constraints = weight_grad_cost_soft_constraints

        ####################################
        fix_random_seed(params.seed)
        ####################################
        print(f'####################################')
        print(f'Initializing Planner with Model -- FlowMatchingPlanner')
        print(f'Algorithm -- FlowMatching')

        self.model_dir = model_dir
        self.planner_alg = planner_alg
        self.device = get_torch_device(device)
        self.tensor_args = tensor_args or {'device': self.device, 'dtype': torch.float32}
        self.results_dir = results_dir or "results"
        self.coord_scale = coord_scale  # >1 when environment is larger than training map

        args = load_params_from_yaml(os.path.join(model_dir, "args.yaml"))
        
        ####################################
        # Load dataset with env, robot, task. The TrajectoryDataset type is used here.
        
        train_subset, train_dataloader, val_subset, val_dataloader = get_dataset(
            dataset_class='TrajectoryDataset',
            use_extra_objects=True,
            obstacle_cutoff_margin=0.05,
            **args,
            tensor_args=self.tensor_args
        )
        
        # Extract objects from the dataset
        self.dataset = train_subset.dataset
        n_support_points = self.dataset.n_support_points
        self.env = self.dataset.env
        self.robot = self.dataset.robot
        self.task = self.dataset.task
        
        dt = trajectory_duration / n_support_points  # time interval for finite differences
        
        # Set robot's dt
        self.robot.dt = dt
        
        print(f"Loaded robot, task, and env from dataset")
        
        ####################################
        # Load Flow Matching model (matching MPD approach from line 149)
        
        # Flow matching configs (must include guidance parameters!)
        flow_matching_configs = dict(
            n_flow_steps=n_flow_steps,
            sigma_min=args.get('sigma_min', 1e-4),
            loss_type=args.get('loss_type', 'optimal_transport'),
            # Guidance parameters (critical!)
            use_guidance=use_guidance,
            n_guide_steps=n_guide_steps,
            start_guide_fraction=start_guide_fraction,
        )
        
        # UNet configs
        unet_configs = dict(
            state_dim=self.dataset.state_dim,
            n_support_points=self.dataset.n_support_points,
            unet_input_dim=args['unet_input_dim'],
            dim_mults=UNET_DIM_MULTS[args['unet_dim_mults_option']],
        )
        
      
       
        flow_matching_model = get_model(
            model_class='FlowMatchingModel',
            model=TemporalUnet(**unet_configs),
            tensor_args=self.tensor_args,
            **flow_matching_configs,
            **unet_configs
        )
        
        # Load model weights
        checkpoint_path = os.path.join(
            model_dir, 
            'checkpoints', 
            'ema_model_current_state_dict.pth' if args.get('use_ema', True) else 'model_current_state_dict.pth'
        )
        
        # Try to find the best checkpoint if current doesn't exist
        if not os.path.exists(checkpoint_path):
            checkpoint_dir = os.path.join(model_dir, 'checkpoints')
            if os.path.exists(checkpoint_dir):
                checkpoint_files = sorted([f for f in os.listdir(checkpoint_dir) 
                                         if 'ema_model' in f and f.endswith('.pth')])
                if checkpoint_files:
                    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_files[-1])
        
        print(f"Loading model from: {checkpoint_path}")
        flow_matching_model.load_state_dict(
            torch.load(checkpoint_path, map_location=self.tensor_args['device'])
        )
        flow_matching_model.eval()
        self.model = flow_matching_model    
        
        freeze_torch_model_params(self.model)
        # Warmup BEFORE compilation to ensure stable numerical behavior
        
         
        self.model.warmup(horizon=n_support_points, device=self.device)
        self.model = torch.compile(self.model)
         ####################################
        # If the args specify a test start and goal, use those.
        if start_state_pos is not None and goal_state_pos is not None:
            print(f'start_state_pos: {start_state_pos}')
            print(f'goal_state_pos: {goal_state_pos}')
        else:
            # Random initial and final positions
            n_tries = 100
            start_state_pos, goal_state_pos = None, None
            for _ in range(n_tries):
                q_free = task.random_coll_free_q(n_samples=2)
                start_state_pos = q_free[0]
                goal_state_pos = q_free[1]

                if torch.linalg.norm(start_state_pos - goal_state_pos) > self.dataset.threshold_start_goal_pos:
                    break

        if start_state_pos is None or goal_state_pos is None:
            raise ValueError(f"No collision free configuration was found\n"
                             f"start_state_pos: {start_state_pos}\n"
                             f"goal_state_pos:  {goal_state_pos}\n") 

        ####################################
        # Run motion planning inference setup 
        
        ########
        # Normalize start and goal positions
        # If coord_scale > 1 the env is larger than the training map: scale down to model space first.
        _start = start_state_pos / self.coord_scale
        _goal  = goal_state_pos  / self.coord_scale
        hard_conds = self.dataset.get_hard_conditions(torch.vstack((_start, _goal)), normalize=True)
        context = None
        
        ########
        # Set up the planning costs 
        # Cost collisions
        cost_collision_l = []
        weights_grad_cost_l = []  # for guidance, the weights_cost_l are the gradient multipliers (after gradient clipping)
        
        if params.use_guide_on_extra_objects_only:
            collision_fields = self.task.get_collision_fields_extra_objects()
        else:
            collision_fields = self.task.get_collision_fields()
        
        for collision_field in collision_fields:
            cost_collision_l.append(
                CostCollision(
                    self.robot, n_support_points,
                    field=collision_field,
                    sigma_coll=1.0,
                    tensor_args=self.tensor_args
                )
            )
            weights_grad_cost_l.append(weight_grad_cost_collision)

        # Cost smoothness
        cost_smoothness_l = [
            CostGPTrajectory(
                self.robot, n_support_points, dt, sigma_gp=1.0,
                tensor_args=self.tensor_args
            )
        ]
        weights_grad_cost_l.append(weight_grad_cost_smoothness)

        ####### Cost composition
        cost_func_list = [
            *cost_collision_l,
            *cost_smoothness_l,
        ]
        # A `*cost_constraints_l` will be added as "extra cost" and removed after each planning call.

        cost_composite = CostComposite(
            self.robot, n_support_points, cost_func_list,
            weights_cost_l=weights_grad_cost_l,
            tensor_args=self.tensor_args
        )
        
        ########
        # Guiding manager 
        guide = FlowMatchingGuideManager(
            dataset=self.dataset,
            cost=cost_composite,
            clip_grad=True,
            interpolate_trajectories_for_collision=True,
            num_interpolated_points_for_collision=ceil(n_support_points * factor_num_interpolated_points_for_collision),
            tensor_args=self.tensor_args,
        )
        
        # Attach guide manager to model (critical for guidance to work!)
        self.model.set_guide_manager(guide)
        
        t_start_guide = ceil(start_guide_fraction * self.model.n_flow_steps)
        
        ####################################
        # Store necessary attributes for planning 
        self.start_state_pos = torch.clone(start_state_pos)
        self.goal_state_pos = torch.clone(goal_state_pos)
        self.context = context
        self.hard_conds = hard_conds
        self.n_support_points = n_support_points
        self.dt = dt
        self.num_samples = n_samples
        # self.dataset, self.task, self.robot already set at lines 98-101
        self.results_dir = results_dir
        self.n_flow_steps = n_flow_steps
        self.sampling_method = sampling_method
        self.t_start_guide = t_start_guide
        self.n_guide_steps = n_guide_steps
        self.guide = guide
        
        # Cache of previous call data
        self.recent_call_data = PlannerOutput()
        
        print(f"FlowMatchingPlanner initialized successfully")

    def __call__(self, start_state_pos, goal_state_pos, constraints_l=None, experience: PathBatchExperience = None,
                 *args, **kwargs):
        """
        Call the model with the given parameters .
        :param start_state_pos: The start state of the robot.
        :param goal_state_pos: The goal state of the robot.
        :param constraints_l: A list of constraints.
        :param experience: Previous path experience (unused for now).
        """
        # Check that the requested start and goal states are similar to the ones stored
        if not torch.allclose(start_state_pos, self.start_state_pos):
            raise ValueError("The start state is different from the one stored in the planner.")
        if not torch.allclose(goal_state_pos, self.goal_state_pos):
            raise ValueError("The goal state is different from the one stored in the planner.")

        # Process the constraints
        if constraints_l is not None:
            print("Planning with " + str(len(constraints_l)) + " constraints.")
        else:
            print("Planning without constraints.")
        

        cost_constraints_l = []
        if constraints_l is not None:
            for c in constraints_l:
                cost_constraints_l.append(
                    CostConstraint(
                        self.robot,
                        self.n_support_points,
                        q_l=c.get_q_l(),
                        traj_range_l=c.get_t_range_l(),
                        radius_l=c.radius_l,
                        is_soft=c.is_soft,
                        tensor_args=self.tensor_args
                    )
                )

        # Carry out inference with the constraints. If there is no experience, inference from scratch.
        with TimerCUDA() as timer_inference:
            if experience is None:
                trajs_normalized_iters, _, _ = self.run_constrained_inference(
                    cost_constraints_l)  # Shape [B (n_samples), H, D]
            # Otherwise, use the experience path as a seed for a local inference call.
            else:
                trajs_normalized_iters, _, _ = self.run_constrained_local_inference(cost_constraints_l, experience)
        t_total = timer_inference.elapsed

        # Un-normalize trajectory samples from the models, then scale back to env space.
        trajs_iters = self.dataset.unnormalize_trajectories(trajs_normalized_iters) * self.coord_scale

        trajs_final = trajs_iters[-1]
        trajs_final_coll, trajs_final_coll_idxs, trajs_final_free, trajs_final_free_idxs, _ = (
            self.task.get_trajs_collision_and_free(trajs_final, return_indices=True))

        # Compute best traj
        idx_best_traj = None  # Index of the best trajectory in the list of all trajectories (trajs_final).
        idx_best_free_traj = None  # Index of the best trajectory in the list of all free trajs (trajs_final_free).
        cost_best_free_traj = None  # Cost of the best trajectory.
        cost_smoothness = None  # Cost of smoothness for all free trajectories.
        cost_path_length = None  # Cost of path length for all free trajectories.
        cost_all = None  # Cost of all factors for all free trajectories. This is a combination of some costs.
        variance_waypoint_trajs_final_free = None  # Variance of waypoints for all free trajectories.
        
        if trajs_final_free is not None:
            cost_smoothness = compute_smoothness(trajs_final_free, self.robot)
            print(f'cost smoothness: {cost_smoothness.mean():.4f}, {cost_smoothness.std():.4f}')

            cost_path_length = compute_path_length(trajs_final_free, self.robot)
            print(f'cost path length: {cost_path_length.mean():.4f}, {cost_path_length.std():.4f}')

            # Compute best trajectory.
            cost_all = cost_path_length + cost_smoothness
            idx_best_free_traj = torch.argmin(cost_all).item()
            idx_best_traj = trajs_final_free_idxs[idx_best_free_traj]
            cost_best_free_traj = torch.min(cost_all).item()
            print(f'cost best: {cost_best_free_traj:.3f}')

            variance_waypoint_trajs_final_free = compute_variance_waypoints(trajs_final_free, self.robot)

        self.recent_call_data = PlannerOutput()
        self.recent_call_data.trajs_iters = trajs_iters
        self.recent_call_data.trajs_final = trajs_final
        self.recent_call_data.trajs_final_coll = trajs_final_coll
        self.recent_call_data.trajs_final_coll_idxs = trajs_final_coll_idxs
        self.recent_call_data.trajs_final_free = trajs_final_free  # Shape [B, H, D]
        self.recent_call_data.t_total = t_total
        self.recent_call_data.trajs_final_free_idxs = trajs_final_free_idxs  # Shape [B]
        self.recent_call_data.idx_best_traj = idx_best_traj
        self.recent_call_data.idx_best_free_traj = idx_best_free_traj
        self.recent_call_data.cost_best_free_traj = cost_best_free_traj
        self.recent_call_data.cost_smoothness = cost_smoothness
        self.recent_call_data.cost_path_length = cost_path_length
        self.recent_call_data.cost_all = cost_all
        self.recent_call_data.variance_waypoint_trajs_final_free = variance_waypoint_trajs_final_free
        self.recent_call_data.constraints_l = constraints_l

       # Smooth the trajectories in trajs_final.
        if self.recent_call_data.trajs_final is not None:
            self.recent_call_data.trajs_final = smooth_trajs(self.recent_call_data.trajs_final)

        return self.recent_call_data


    def run_constrained_inference(self, cost_constraints_l: List[CostConstraint]):
        # Add these cost factors, alongside their weights as specified, to the `guide` object of the model.
        self.guide.add_extra_costs(cost_constraints_l,
                                   [self.weight_grad_cost_soft_constraints if c.is_soft else
                                    self.weight_grad_cost_constraints
                                    for c in cost_constraints_l])
        
        # Sample trajectories with flow matching model
        with TimerCUDA() as timer_model_sampling:
            trajs_normalized = self.model.run_inference(
                self.context, self.hard_conds,
                n_samples=self.num_samples, 
                horizon=self.n_support_points,
                return_chain=False,  
                sampling_method=self.sampling_method,
            )
        t_model_sampling = timer_model_sampling.elapsed
        print(f't_model_sampling: {t_model_sampling:.3f} sec')

        # Remove the extra cost (matching MPD line 456)
        self.guide.reset_extra_costs()

        # Wrap in an extra dimension to match MPD's return format (iters dimension)
        trajs_normalized_iters = trajs_normalized.unsqueeze(0)  # [1, B, H, D]

        return trajs_normalized_iters, t_model_sampling, 0.0

    def run_constrained_local_inference(self, cost_constraints_l: List, experience: PathBatchExperience):
        # Add these cost factors, alongside their weights as specified, to the `guide` object of the model.
        self.guide.add_extra_costs(cost_constraints_l,
                                   [self.weight_grad_cost_soft_constraints if c.is_soft else
                                    self.weight_grad_cost_constraints
                                    for c in cost_constraints_l])
        
        # Call model's run_local_inference to refine trajectories from experience
        with TimerCUDA() as timer_model_sampling:
            trajs_normalized = self.model.run_local_inference(
                seed_trajectory_b=experience.path_b,
                context=self.context,
                n_denoising_steps=20,  # NOTE: Misnomer from diffusion - actually n_refinement_steps for FM
                hard_conds=self.hard_conds,
                n_samples=self.num_samples,
                return_chain=False,
            )
        t_model_sampling = timer_model_sampling.elapsed
        print(f't_local_model_sampling: {t_model_sampling:.3f} sec')

        # Remove the extra cost (matching MPD line 506)
        self.guide.reset_extra_costs()

        # Wrap in an extra dimension to match MPD's return format (iters dimension)
        trajs_normalized_iters = trajs_normalized.unsqueeze(0)  # [1, B, H, D]

        return trajs_normalized_iters, t_model_sampling, 0.0

