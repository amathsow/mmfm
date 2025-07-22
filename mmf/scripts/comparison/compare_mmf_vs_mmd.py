#!/usr/bin/env python3
"""
Comprehensive Comparison: Flow Matching (MMF) vs Motion Matching Diffusion (MMD)

This script runs both MMD and MMF on the same planning problems and collects
detailed performance metrics for comparison.
"""
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple
import concurrent.futures
import multiprocessing as mp
import glob

# Add the root directory to the path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mmf.trainer.train_loaders import get_model

# Add paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
mmd_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd')
if mmd_path not in sys.path:
    sys.path.append(mmd_path)

# MMD imports
from mmd.planners.single_agent.mpd import MPD
from mmd.planners.single_agent.mpd_ensemble import MPDEnsemble
from mmd.common.experiments import MultiAgentPlanningSingleTrialConfig, MultiAgentPlanningSingleTrialResult
from mmd.common.experiments import TrialSuccessStatus
from mmd.common import get_start_goal_pos_circle, get_start_goal_pos_boundary, get_start_goal_pos_random_in_env
from mmd.common.pretty_print import GREEN, RED, RESET
from mmd.config.mmd_params import MMDParams as params

# MMF imports
from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner, FlowMatchingEnsemble

# Robotics imports
from torch_robotics.torch_utils.torch_utils import get_torch_device
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
from torch_robotics.environments.env_conveyor_2d import EnvConveyor2D
from torch_robotics.environments.env_highways_2d import EnvHighways2D
from torch_robotics.environments.env_drop_region_2d import EnvDropRegion2D
from torch_robotics.trajectory.metrics import compute_path_length_from_pos, compute_average_acceleration_from_pos_vel


class PlannerComparisonResult:
    """Results structure for comparing planners"""
    
    def __init__(self):
        # Problem specification
        self.problem_id = ""
        self.start_state_pos = None
        self.goal_state_pos = None
        self.environment_name = ""
        
        # Planner results
        self.mmd_result = None
        self.mmf_result = None
        
        # Comparison metrics
        self.success_comparison = ""
        self.planning_time_ratio = 0.0  # MMF_time / MMD_time
        self.path_length_ratio = 0.0
        self.smoothness_ratio = 0.0
        self.data_adherence_ratio = 0.0
        
        # Summary
        self.winner = ""  # "MMD", "MMF", or "TIE"
        self.comparison_notes = ""
    
    def save(self, results_dir: str):
        """Save comparison results"""
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        
        # Save pickle
        with open(os.path.join(results_dir, 'comparison_results.pkl'), 'wb') as f:
            pickle.dump(self, f)
        
        # Save human-readable
        with open(os.path.join(results_dir, 'comparison_results.txt'), 'w') as f:
            f.write(str(self))
    
    def __str__(self):
        return f"""
        Planner Comparison Results:
            Problem ID: {self.problem_id}
            Environment: {self.environment_name}
            Start: {self.start_state_pos}
            Goal: {self.goal_state_pos}
            
        MMD Results:
            Success: {self.mmd_result.success_status if self.mmd_result else 'N/A'}
            Planning Time: {self.mmd_result.planning_time if self.mmd_result else 'N/A'}
            Path Length: {self.mmd_result.path_length_per_agent if self.mmd_result else 'N/A'}
            Smoothness: {self.mmd_result.mean_path_acceleration_per_agent if self.mmd_result else 'N/A'}
            Data Adherence: {self.mmd_result.data_adherence if self.mmd_result else 'N/A'}
            
        MMF Results:
            Success: {self.mmf_result.success_status if self.mmf_result else 'N/A'}
            Planning Time: {self.mmf_result.planning_time if self.mmf_result else 'N/A'}
            Path Length: {self.mmf_result.path_length_per_agent if self.mmf_result else 'N/A'}
            Smoothness: {self.mmf_result.mean_path_acceleration_per_agent if self.mmf_result else 'N/A'}
            Data Adherence: {self.mmf_result.data_adherence if self.mmf_result else 'N/A'}
            
        Comparison:
            Winner: {self.winner}
            Planning Time Ratio (MMF/MMD): {self.planning_time_ratio:.3f}
            Path Length Ratio (MMF/MMD): {self.path_length_ratio:.3f}
            Smoothness Ratio (MMF/MMD): {self.smoothness_ratio:.3f}
            Data Adherence Ratio (MMF/MMD): {self.data_adherence_ratio:.3f}
            Notes: {self.comparison_notes}
        """


def create_single_agent_planner_result(planner_name: str, trajectory: torch.Tensor, 
                                     planning_time: float, start_pos: torch.Tensor, 
                                     goal_pos: torch.Tensor, environment_name: str,
                                     tensor_args: Dict) -> MultiAgentPlanningSingleTrialResult:
    """
    Create a result structure compatible with MMD's format
    
    Args:
        planner_name: Name of the planner ("MMD" or "MMF")
        trajectory: Planned trajectory [horizon, state_dim]
        planning_time: Time taken for planning
        start_pos: Start position
        goal_pos: Goal position
        environment_name: Name of environment
        tensor_args: Tensor arguments
        
    Returns:
        MultiAgentPlanningSingleTrialResult: Filled result structure
    """
    result = MultiAgentPlanningSingleTrialResult()
    
    # Basic info
    result.success_status = TrialSuccessStatus.SUCCESS
    result.planning_time = planning_time
    result.agent_path_l = [trajectory]
    result.num_collisions_in_solution = 0
    result.start_state_pos_l = [start_pos.cpu().numpy().tolist()]
    result.goal_state_pos_l = [goal_pos.cpu().numpy().tolist()]
    
    # Compute metrics
    if trajectory is not None and len(trajectory) > 0:
        # Path length
        agent_path_pos = trajectory[:, :2].unsqueeze(0)
        result.path_length_per_agent = compute_path_length_from_pos(agent_path_pos).item()
        
        # Smoothness (acceleration)
        agent_path_vel = trajectory[:, 2:4].unsqueeze(0)
        result.mean_path_acceleration_per_agent = compute_average_acceleration_from_pos_vel(
            agent_path_pos, agent_path_vel).item()
        
        # Data adherence (simplified)
        result.data_adherence = compute_data_adherence(trajectory, environment_name, tensor_args)
    else:
        result.success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
        result.path_length_per_agent = float('inf')
        result.mean_path_acceleration_per_agent = float('inf')
        result.data_adherence = 0.0
    
    return result


def compute_data_adherence(trajectory: torch.Tensor, environment_name: str, tensor_args: Dict) -> float:
    """
    Compute how well the trajectory adheres to the environment data
    
    Args:
        trajectory: Trajectory [horizon, state_dim]
        environment_name: Name of environment
        tensor_args: Tensor arguments
        
    Returns:
        float: Data adherence score
    """
    try:
        # Create environment
        if environment_name == "EnvConveyor2D":
            env = EnvConveyor2D(tensor_args=tensor_args)
        elif environment_name == "EnvHighways2D":
            env = EnvHighways2D(tensor_args=tensor_args)
        elif environment_name == "EnvDropRegion2D":
            env = EnvDropRegion2D(tensor_args=tensor_args)
        else:
            # Default to conveyor
            env = EnvConveyor2D(tensor_args=tensor_args)
        
        # Compute adherence
        path_pos = trajectory[:, :2]
        adherence = env.compute_traj_data_adherence(path_pos)
        return adherence.item() if hasattr(adherence, 'item') else float(adherence)
    except:
        # If computation fails, return 0
        return 0.0


def run_single_planner_trial(planner_type: str, planner_class: str, start_pos: torch.Tensor, 
                           goal_pos: torch.Tensor, environment_name: str, 
                           tensor_args: Dict, **kwargs) -> MultiAgentPlanningSingleTrialResult:
    """
    Run a single planning trial for either MMD or MMF
    
    Args:
        planner_type: "MMD" or "MMF"
        planner_class: Specific planner class name
        start_pos: Start position
        goal_pos: Goal position
        environment_name: Environment name
        tensor_args: Tensor arguments
        **kwargs: Additional parameters
        
    Returns:
        MultiAgentPlanningSingleTrialResult: Planning result
    """
    try:
        # Create planner
        if planner_type == "MMD":
            # Set up MMD-specific parameters
            mmd_trained_models_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd', 'data_trained_models')
            mmd_params = {
                'planner_alg': 'diffusion_prior',  # Use diffusion with guidance
                'model_id': f'{environment_name}-RobotPlanarDisk',
                'start_state_pos': start_pos,
                'goal_state_pos': goal_pos,
                'device': str(tensor_args['device']).split(':')[0],  # Use detected device (cpu/cuda)
                'trained_models_dir': mmd_trained_models_dir,
                'results_dir': './logs/mmd_results',
                'debug': kwargs.get('debug', False),
                'seed': kwargs.get('seed', 0),
                'n_samples': kwargs.get('n_samples', 64),
                # Enable MMD guidance for fair comparison
                'use_guide_on_extra_objects_only': False,
                'start_guide_steps_fraction': 0.8,  # Start guidance at 80% of steps
                'n_guide_steps': 2,                 # Use 2 guidance steps
                'n_diffusion_steps_without_noise': 0,
                'weight_grad_cost_collision': 1.0,      # Enable collision avoidance
                'weight_grad_cost_smoothness': 0.1,     # Enable smoothness
                'weight_grad_cost_constraints': 0.0,    # No hard constraints
                'weight_grad_cost_soft_constraints': 0.0,
                'factor_num_interpolated_points_for_collision': 8,
                'trajectory_duration': 10.0,
                'n_local_inference_noising_steps': 10,
                'n_local_inference_denoising_steps': 10,
            }
            
            if planner_class == "MPD":
                planner = MPD(**mmd_params)
            elif planner_class == "MPDEnsemble":
                # For ensemble, we need model_ids (tuple) and transforms
                mmd_params['model_ids'] = (f'{environment_name}-RobotPlanarDisk',)
                mmd_params['transforms'] = {0: torch.eye(4, device=tensor_args['device'])}
                del mmd_params['model_id']  # Remove single model_id
                planner = MPDEnsemble(**mmd_params)
            else:
                raise ValueError(f"Unknown MMD planner class: {planner_class}")
        
        elif planner_type == "MMF":
            # Set model directory dynamically to the latest training run
            log_dirs = glob.glob("logs/enhanced_flow_matching_*")
            if not log_dirs:
                raise FileNotFoundError("No MMF training logs found!")
            model_dir = max(log_dirs, key=os.path.getmtime)
            model_dir = os.path.join(model_dir, "42") # Assumes seed is 42
            print(f"✅ Using latest MMF model from: {model_dir}")
            
            # Use the detected device string
            device_str_mmf = str(tensor_args['device']).split(':')[0]  # Extract 'cpu' or 'cuda'
            
            # Create environment, robot, and task objects (same as MMD)
            if environment_name == "EnvConveyor2D":
                env = EnvConveyor2D(tensor_args=tensor_args)
            elif environment_name == "EnvHighways2D":
                env = EnvHighways2D(tensor_args=tensor_args)
            elif environment_name == "EnvDropRegion2D":
                env = EnvDropRegion2D(tensor_args=tensor_args)
            else:
                env = EnvConveyor2D(tensor_args=tensor_args)  # Default
            
            # Create robot (same as MMD)
            robot = RobotPlanarDisk(tensor_args=tensor_args)
            
            # Create task for collision detection (if available)
            try:
                from torch_robotics.tasks.tasks import PlanningTask
                task = PlanningTask(env=env, robot=robot, tensor_args=tensor_args)
                print("✅ Task class loaded successfully for collision detection")
            except ImportError as e:
                # If Task is not available, use a simple collision checker
                task = None
                print(f"⚠️  Task class not available, collision detection disabled: {e}")
            except Exception as e:
                task = None
                print(f"⚠️  Task creation failed, collision detection disabled: {e}")
            
            if planner_class == "FlowMatchingPlanner":
                try:
                    planner = FlowMatchingPlanner(
                        model_dir=model_dir,
                        planner_alg='flow_matching',
                        device=device_str_mmf,
                        tensor_args=tensor_args,
                        # Use conservative parameters for inference
                        use_guidance=True,
                        n_flow_steps=25,
                        n_guide_steps=2,
                        guide_scale=1.0,
                        start_guide_fraction=0.8,
                        # DISABLE advanced features for a fair speed comparison
                        use_adaptive_ode=False,
                        use_learnable_guidance=False,
                        use_guidance_scheduling=False,
                        env=env,
                        robot=robot,
                        task=task,
                        **kwargs
                    )
                except Exception as e:
                    print(f"Failed to initialize FlowMatchingPlanner: {e}")
                    # Try with minimal parameters that match our training setup
                    planner = FlowMatchingPlanner(
                        model_dir=model_dir,
                        planner_alg='flow_matching',
                        device=device_str_mmf,
                        tensor_args=tensor_args,
                        # Still use guidance parameters matching MMD
                        use_guidance=True,
                        n_flow_steps=25,
                        n_guide_steps=2,
                        guide_scale=1.0,
                        start_guide_fraction=0.8,
                        # DISABLE advanced features for a fair speed comparison
                        use_adaptive_ode=False,
                        use_learnable_guidance=False,
                        use_guidance_scheduling=False,
                        env=env,                        # ✅ Still pass environment
                        robot=robot,                    # ✅ Still pass robot
                        task=task,                      # ✅ Still pass task
                        **kwargs
                    )
                    
                    # Patch the _load_model method to use only simplified parameters
                    original_load_model = planner._load_model
                    def patched_load_model():
                        # Load training configuration
                        config_path = os.path.join(planner.model_dir, 'args.yaml')
                        if os.path.exists(config_path):
                            import yaml
                            with open(config_path, 'r') as f:
                                config = yaml.safe_load(f)
                            print(f"📋 Loaded training config: {config_path}")
                        else:
                            print(f"⚠️  Warning: No config file found at {config_path}, using defaults")
                            config = {}
                        
                        # Create model with simplified parameters only
                        model = get_model(
                            model_class='FlowMatchingModel',
                            checkpoint_path=None,  # Don't load checkpoint yet
                            tensor_args=planner.tensor_args,
                            # Only use parameters that exist in our training config
                            n_flow_steps=config.get('n_flow_steps', 25),
                            sigma_min=config.get('sigma_min', 1e-4),
                            loss_type=config.get('loss_type', 'flow_matching'),
                            # UNet parameters that match training
                            state_dim=4,  # Fixed for EnvConveyor2D-RobotPlanarDisk
                            n_support_points=64,  # Fixed for trajectory datasets
                            unet_input_dim=config.get('unet_input_dim', 32),
                            dim_mults_option=config.get('unet_dim_mults_option', 1),
                            # Guidance parameters
                            use_guidance=planner.use_guidance,
                            guide_scale=planner.guide_scale,
                            start_guide_fraction=planner.start_guide_fraction,
                        )
                        
                        # Load the actual checkpoint - find the latest one
                        def extract_iter_from_filename(filename):
                            """Extract iteration number from checkpoint filename"""
                            try:
                                # Handle format: model_epoch_XXXX_iter_YYYYYY.pth
                                if 'iter_' in filename:
                                    iter_part = filename.split('iter_')[1].split('.pth')[0]
                                    return int(iter_part)
                                # Handle format: model_current.pth (treat as latest)
                                elif 'current' in filename:
                                    return 999999  # High number to prioritize current
                                else:
                                    return 0
                            except:
                                return 0
                        
                        checkpoint_dir = os.path.join(planner.model_dir, 'checkpoints')
                        if os.path.exists(checkpoint_dir):
                            checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
                            if checkpoint_files:
                                # Find the latest checkpoint (prefer EMA if available, otherwise regular model)
                                ema_files = [f for f in checkpoint_files if f.startswith('ema_model_') and 'state_dict' not in f]
                                model_files = [f for f in checkpoint_files if f.startswith('model_') and 'state_dict' not in f]
                                
                                if ema_files:
                                    latest_checkpoint = max(ema_files, key=extract_iter_from_filename)
                                    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                                    print(f"📈 Loading EMA model from: {checkpoint_path}")
                                elif model_files:
                                    latest_checkpoint = max(model_files, key=extract_iter_from_filename)
                                    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                                    print(f"📊 Loading regular model from: {checkpoint_path}")
                                else:
                                    raise ValueError(f"No valid model files found in {checkpoint_dir}")
                                
                                # Load the checkpoint
                                checkpoint = torch.load(checkpoint_path, map_location=planner.device)
                                model.load_state_dict(checkpoint)
                                model.eval()
                                print(f"✅ Successfully loaded model from iteration {extract_iter_from_filename(latest_checkpoint)}")
                                
                            else:
                                raise ValueError(f"No checkpoint files found in {checkpoint_dir}")
                        else:
                            raise ValueError(f"Checkpoint directory not found: {checkpoint_dir}")
                        
                        return model
                    
                    planner._load_model = patched_load_model
                    planner.model = planner._load_model()  # Reload with patched method
            elif planner_class == "FlowMatchingEnsemble":
                planner = FlowMatchingEnsemble(
                    model_dir=model_dir,
                    planner_alg='flow_matching',
                    device=device_str_mmf,
                    tensor_args=tensor_args,
                    use_guidance=True,  # Enable guidance with proper environment
                    env=env,           # ✅ Pass environment
                    robot=robot,       # ✅ Pass robot
                    task=task,         # ✅ Pass task
                    **kwargs
                )
            else:
                raise ValueError(f"Unknown MMF planner class: {planner_class}")
        
        else:
            raise ValueError(f"Unknown planner type: {planner_type}")
        
        # Plan trajectory
        start_time = time.time()
        if planner_type == "MMD":
            # MMD planners use __call__ method
            result = planner(start_state_pos=start_pos, goal_state_pos=goal_pos)
            # Extract the best trajectory from the result
            if result.trajs_final_free is not None and len(result.trajs_final_free) > 0:
                if result.idx_best_free_traj is not None:
                    trajectory = result.trajs_final_free[result.idx_best_free_traj]
                else:
                    trajectory = result.trajs_final_free[0]  # Use first trajectory if no best found
            else:
                # If no collision-free trajectories, use the first trajectory
                trajectory = result.trajs_final[0] if result.trajs_final is not None else None
        else:
            # MMF planners use plan method
            result = planner.plan(start_state=start_pos, goal_state=goal_pos)
            # Extract the best trajectory from the result
            if result.trajs_final_coll_free is not None and len(result.trajs_final_coll_free) > 0:
                if result.idx_best_traj is not None:
                    trajectory = result.trajs_final_coll_free[result.idx_best_traj]
                else:
                    trajectory = result.trajs_final_coll_free[0]  # Use first trajectory if no best found
            else:
                # If no collision-free trajectories, use the first trajectory
                trajectory = result.trajs_final[0] if result.trajs_final is not None else None
        
        planning_time = time.time() - start_time
        
        # Create result
        result = create_single_agent_planner_result(
            planner_name=f"{planner_type}-{planner_class}",
            trajectory=trajectory,
            planning_time=planning_time,
            start_pos=start_pos,
            goal_pos=goal_pos,
            environment_name=environment_name,
            tensor_args=tensor_args
        )
        
        return result
        
    except Exception as e:
        # Create failure result
        result = MultiAgentPlanningSingleTrialResult()
        result.success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
        result.planning_time = float('inf')
        result.path_length_per_agent = float('inf')
        result.mean_path_acceleration_per_agent = float('inf')
        result.data_adherence = 0.0
        result.start_state_pos_l = [start_pos.cpu().numpy().tolist()]
        result.goal_state_pos_l = [goal_pos.cpu().numpy().tolist()]
        
        print(f"Error in {planner_type}-{planner_class}: {str(e)}")
        import traceback
        traceback.print_exc()
        return result


def compare_planners(comparison_config: Dict) -> PlannerComparisonResult:
    """
    Compare MMD and MMF planners on a single problem
    
    Args:
        comparison_config: Configuration dictionary
        
    Returns:
        PlannerComparisonResult: Comparison results
    """
    problem_id = comparison_config['problem_id']
    start_pos = comparison_config['start_pos']
    goal_pos = comparison_config['goal_pos']
    environment_name = comparison_config['environment_name']
    tensor_args = comparison_config['tensor_args']
    
    print(f"\n{GREEN}Running comparison for problem {problem_id}{RESET}")
    print(f"Start: {start_pos}")
    print(f"Goal: {goal_pos}")
    print(f"Environment: {environment_name}")
    
    # Run MMD planner
    print(f"Running MMD...")
    mmd_result = run_single_planner_trial(
        planner_type="MMD",
        planner_class=comparison_config.get('mmd_planner_class', 'MPDEnsemble'),
        start_pos=start_pos,
        goal_pos=goal_pos,
        environment_name=environment_name,
        tensor_args=tensor_args,
        **comparison_config.get('mmd_params', {})
    )
    
    # Run MMF planner
    print(f"Running MMF...")
    mmf_result = run_single_planner_trial(
        planner_type="MMF",
        planner_class=comparison_config.get('mmf_planner_class', 'FlowMatchingEnsemble'),
        start_pos=start_pos,
        goal_pos=goal_pos,
        environment_name=environment_name,
        tensor_args=tensor_args,
        **comparison_config.get('mmf_params', {})
    )
    
    # Create comparison result
    comparison_result = PlannerComparisonResult()
    comparison_result.problem_id = problem_id
    comparison_result.start_state_pos = start_pos.cpu().numpy().tolist()
    comparison_result.goal_state_pos = goal_pos.cpu().numpy().tolist()
    comparison_result.environment_name = environment_name
    comparison_result.mmd_result = mmd_result
    comparison_result.mmf_result = mmf_result
    
    # Compute comparison metrics
    if mmd_result.success_status and mmf_result.success_status:
        comparison_result.planning_time_ratio = mmf_result.planning_time / max(mmd_result.planning_time, 1e-6)
        comparison_result.path_length_ratio = mmf_result.path_length_per_agent / max(mmd_result.path_length_per_agent, 1e-6)
        comparison_result.smoothness_ratio = mmf_result.mean_path_acceleration_per_agent / max(mmd_result.mean_path_acceleration_per_agent, 1e-6)
        comparison_result.data_adherence_ratio = mmf_result.data_adherence / max(mmd_result.data_adherence, 1e-6)
        
        # Determine winner (simple scoring)
        mmf_score = 0
        mmd_score = 0
        
        # Prefer faster planning
        if mmf_result.planning_time < mmd_result.planning_time:
            mmf_score += 1
        else:
            mmd_score += 1
        
        # Prefer shorter paths
        if mmf_result.path_length_per_agent < mmd_result.path_length_per_agent:
            mmf_score += 1
        else:
            mmd_score += 1
        
        # Prefer smoother paths
        if mmf_result.mean_path_acceleration_per_agent < mmd_result.mean_path_acceleration_per_agent:
            mmf_score += 1
        else:
            mmd_score += 1
        
        # Prefer better data adherence
        if mmf_result.data_adherence > mmd_result.data_adherence:
            mmf_score += 1
        else:
            mmd_score += 1
        
        if mmf_score > mmd_score:
            comparison_result.winner = "MMF"
        elif mmd_score > mmf_score:
            comparison_result.winner = "MMD"
        else:
            comparison_result.winner = "TIE"
    
    elif mmd_result.success_status and not mmf_result.success_status:
        comparison_result.winner = "MMD"
        comparison_result.comparison_notes = "MMF failed to find solution"
    
    elif mmf_result.success_status and not mmd_result.success_status:
        comparison_result.winner = "MMF"
        comparison_result.comparison_notes = "MMD failed to find solution"
    
    else:
        comparison_result.winner = "BOTH_FAILED"
        comparison_result.comparison_notes = "Both planners failed"
    
    print(f"{GREEN}Comparison completed for problem {problem_id}{RESET}")
    print(f"Winner: {comparison_result.winner}")
    print(f"Planning time ratio (MMF/MMD): {comparison_result.planning_time_ratio:.3f}")
    
    return comparison_result


def run_comparison_experiment(num_problems: int = 10, 
                            environments: List[str] = None,
                            mmd_planner_classes: List[str] = None,
                            mmf_planner_classes: List[str] = None,
                            results_dir: str = "comparison_results"):
    """
    Run comprehensive comparison experiment
    
    Args:
        num_problems: Number of problems to test
        environments: List of environments to test
        mmd_planner_classes: List of MMD planner classes
        mmf_planner_classes: List of MMF planner classes
        results_dir: Directory to save results
    """
    # Set defaults
    if environments is None:
        environments = ["EnvConveyor2D", "EnvHighways2D", "EnvDropRegion2D"]
    if mmd_planner_classes is None:
        mmd_planner_classes = ["MPDEnsemble"]
    if mmf_planner_classes is None:
        mmf_planner_classes = ["FlowMatchingEnsemble"]
    
    # Setup
    device = get_torch_device('cpu' if not torch.cuda.is_available() else 'cuda')
    device_str = 'cpu' if not torch.cuda.is_available() else 'cuda'
    print(f"🖥️  Using device: {device}")
    tensor_args = {'device': device, 'dtype': torch.float32}
    fix_random_seed(42)
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    results_dir = os.path.join(results_dir, timestamp)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    
    # Store all results
    all_results = []
    
    # Generate test problems
    print(f"{GREEN}Generating {num_problems} test problems across {len(environments)} environments{RESET}")
    
    for env_name in environments:
        for problem_idx in range(num_problems):
            # Generate random start/goal
            start_pos_list, goal_pos_list = get_start_goal_pos_circle(1, 0.8)
            start_pos = start_pos_list[0]
            goal_pos = goal_pos_list[0]
            
            problem_id = f"{env_name}_{problem_idx:03d}"
            
            # Test all planner combinations
            for mmd_class in mmd_planner_classes:
                for mmf_class in mmf_planner_classes:
                    comparison_config = {
                        'problem_id': f"{problem_id}_{mmd_class}_vs_{mmf_class}",
                        'start_pos': start_pos,
                        'goal_pos': goal_pos,
                        'environment_name': env_name,
                        'tensor_args': tensor_args,
                        'mmd_planner_class': mmd_class,
                        'mmf_planner_class': mmf_class,
                        'mmd_params': {'n_samples': 64, 'debug': False},
                        'mmf_params': {'n_samples': 64, 'debug': False}
                    }
                    
                    # Run comparison
                    try:
                        result = compare_planners(comparison_config)
                        all_results.append(result)
                        
                        # Save individual result
                        problem_results_dir = os.path.join(results_dir, result.problem_id)
                        result.save(problem_results_dir)
                        
                    except Exception as e:
                        print(f"{RED}Error in comparison {comparison_config['problem_id']}: {str(e)}{RESET}")
                        continue
    
    # Save summary results
    save_summary_results(all_results, results_dir)
    
    # Create visualizations
    create_comparison_visualizations(all_results, results_dir)
    
    print(f"{GREEN}Comparison experiment completed!{RESET}")
    print(f"Results saved to: {results_dir}")


def save_summary_results(all_results: List[PlannerComparisonResult], results_dir: str):
    """Save summary of all comparison results"""
    
    # Create summary statistics
    summary_stats = {
        'total_problems': len(all_results),
        'mmf_wins': sum(1 for r in all_results if r.winner == "MMF"),
        'mmd_wins': sum(1 for r in all_results if r.winner == "MMD"),
        'ties': sum(1 for r in all_results if r.winner == "TIE"),
        'both_failed': sum(1 for r in all_results if r.winner == "BOTH_FAILED"),
    }
    
    # Compute average ratios for successful cases
    successful_results = [r for r in all_results if r.mmd_result.success_status and r.mmf_result.success_status]
    if successful_results:
        summary_stats['avg_planning_time_ratio'] = np.mean([r.planning_time_ratio for r in successful_results])
        summary_stats['avg_path_length_ratio'] = np.mean([r.path_length_ratio for r in successful_results])
        summary_stats['avg_smoothness_ratio'] = np.mean([r.smoothness_ratio for r in successful_results])
        summary_stats['avg_data_adherence_ratio'] = np.mean([r.data_adherence_ratio for r in successful_results])
    
    # Save summary
    with open(os.path.join(results_dir, 'summary_stats.pkl'), 'wb') as f:
        pickle.dump(summary_stats, f)
    
    with open(os.path.join(results_dir, 'summary_stats.txt'), 'w') as f:
        f.write("MMF vs MMD Comparison Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total Problems: {summary_stats['total_problems']}\n")
        f.write(f"MMF Wins: {summary_stats['mmf_wins']}\n")
        f.write(f"MMD Wins: {summary_stats['mmd_wins']}\n")
        f.write(f"Ties: {summary_stats['ties']}\n")
        f.write(f"Both Failed: {summary_stats['both_failed']}\n\n")
        
        if 'avg_planning_time_ratio' in summary_stats:
            f.write("Average Ratios (MMF/MMD):\n")
            f.write(f"  Planning Time: {summary_stats['avg_planning_time_ratio']:.3f}\n")
            f.write(f"  Path Length: {summary_stats['avg_path_length_ratio']:.3f}\n")
            f.write(f"  Smoothness: {summary_stats['avg_smoothness_ratio']:.3f}\n")
            f.write(f"  Data Adherence: {summary_stats['avg_data_adherence_ratio']:.3f}\n")
    
    print(f"{GREEN}Summary statistics saved{RESET}")


def create_comparison_visualizations(all_results: List[PlannerComparisonResult], results_dir: str):
    """Create visualization plots for comparison results"""
    
    # Filter successful results
    successful_results = [r for r in all_results if r.mmd_result.success_status and r.mmf_result.success_status]
    
    if not successful_results:
        print(f"{RED}No successful results to visualize{RESET}")
        return
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Planning Time Comparison
    ax = axes[0, 0]
    mmd_times = [r.mmd_result.planning_time for r in successful_results]
    mmf_times = [r.mmf_result.planning_time for r in successful_results]
    
    ax.scatter(mmd_times, mmf_times, alpha=0.7)
    ax.plot([0, max(max(mmd_times), max(mmf_times))], [0, max(max(mmd_times), max(mmf_times))], 'r--', label='Equal')
    ax.set_xlabel('MMD Planning Time (s)')
    ax.set_ylabel('MMF Planning Time (s)')
    ax.set_title('Planning Time Comparison')
    ax.legend()
    ax.grid(True)
    
    # Plot 2: Path Length Comparison
    ax = axes[0, 1]
    mmd_lengths = [r.mmd_result.path_length_per_agent for r in successful_results]
    mmf_lengths = [r.mmf_result.path_length_per_agent for r in successful_results]
    
    ax.scatter(mmd_lengths, mmf_lengths, alpha=0.7)
    ax.plot([0, max(max(mmd_lengths), max(mmf_lengths))], [0, max(max(mmd_lengths), max(mmf_lengths))], 'r--', label='Equal')
    ax.set_xlabel('MMD Path Length')
    ax.set_ylabel('MMF Path Length')
    ax.set_title('Path Length Comparison')
    ax.legend()
    ax.grid(True)
    
    # Plot 3: Smoothness Comparison
    ax = axes[1, 0]
    mmd_smoothness = [r.mmd_result.mean_path_acceleration_per_agent for r in successful_results]
    mmf_smoothness = [r.mmf_result.mean_path_acceleration_per_agent for r in successful_results]
    
    ax.scatter(mmd_smoothness, mmf_smoothness, alpha=0.7)
    ax.plot([0, max(max(mmd_smoothness), max(mmf_smoothness))], [0, max(max(mmd_smoothness), max(mmf_smoothness))], 'r--', label='Equal')
    ax.set_xlabel('MMD Smoothness (Acceleration)')
    ax.set_ylabel('MMF Smoothness (Acceleration)')
    ax.set_title('Smoothness Comparison')
    ax.legend()
    ax.grid(True)
    
    # Plot 4: Winner Distribution
    ax = axes[1, 1]
    winner_counts = {}
    for r in all_results:
        winner_counts[r.winner] = winner_counts.get(r.winner, 0) + 1
    
    winners = list(winner_counts.keys())
    counts = list(winner_counts.values())
    colors = ['blue', 'red', 'green', 'orange']
    
    ax.pie(counts, labels=winners, colors=colors[:len(winners)], autopct='%1.1f%%')
    ax.set_title('Winner Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'comparison_plots.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"{GREEN}Visualization plots saved{RESET}")


if __name__ == "__main__":
    # Run comparison experiment
    print(f"{GREEN}Starting MMF vs MMD Comparison Experiment{RESET}")
    
    # Configuration
    num_problems = 5  # Use 5 problems for a quick but meaningful comparison
    environments = ["EnvConveyor2D"]
    mmd_planner_classes = ["MPD"]
    mmf_planner_classes = ["FlowMatchingPlanner"]
    
    print(f"Configuration:")
    print(f"  Number of problems: {num_problems}")
    print(f"  Environments: {environments}")
    print(f"  MMD planners: {mmd_planner_classes}")
    print(f"  MMF planners: {mmf_planner_classes}")
    
    # Check if models exist
    mmd_trained_models_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd', 'data_trained_models')
    
    # Find the latest MMF checkpoint dynamically
    mmf_checkpoint_dir = "logs/enhanced_flow_matching_20250720_225252/42/checkpoints"
    mmf_model_path = None
    if os.path.exists(mmf_checkpoint_dir):
        checkpoint_files = [f for f in os.listdir(mmf_checkpoint_dir) if f.endswith('.pth')]
        if checkpoint_files:
            # Find the latest checkpoint (prefer EMA, otherwise regular model)
            def extract_iter_from_filename(filename):
                try:
                    if 'iter_' in filename:
                        iter_part = filename.split('iter_')[1].split('.pth')[0]
                        return int(iter_part)
                    elif 'current' in filename:
                        return 999999
                    else:
                        return 0
                except:
                    return 0
            
            ema_files = [f for f in checkpoint_files if f.startswith('ema_model_') and 'state_dict' not in f]
            model_files = [f for f in checkpoint_files if f.startswith('model_') and 'state_dict' not in f]
            
            if ema_files:
                latest_checkpoint = max(ema_files, key=extract_iter_from_filename)
                mmf_model_path = os.path.join(mmf_checkpoint_dir, latest_checkpoint)
            elif model_files:
                latest_checkpoint = max(model_files, key=extract_iter_from_filename)
                mmf_model_path = os.path.join(mmf_checkpoint_dir, latest_checkpoint)
    
    print(f"\nChecking for trained models...")
    print(f"MMD models directory: {mmd_trained_models_dir}")
    print(f"MMD models exist: {os.path.exists(mmd_trained_models_dir)}")
    print(f"MMF model path: {mmf_model_path}")
    print(f"MMF model exists: {os.path.exists(mmf_model_path) if mmf_model_path else False}")
    
    # Check specific MMD models
    for env in environments:
        mmd_model_path = os.path.join(mmd_trained_models_dir, f"{env}-RobotPlanarDisk")
        print(f"{env} MMD model exists: {os.path.exists(mmd_model_path)}")
    
    # Run experiment
    try:
        run_comparison_experiment(
            num_problems=num_problems,
            environments=environments,
            mmd_planner_classes=mmd_planner_classes,
            mmf_planner_classes=mmf_planner_classes,
            results_dir="comparison_results"
        )
        
        print(f"{GREEN}Comparison experiment completed successfully!{RESET}")
        
    except Exception as e:
        print(f"{RED}Comparison experiment failed: {e}{RESET}")
        import traceback
        traceback.print_exc()
        
        print(f"\n{RED}Troubleshooting suggestions:{RESET}")
        print("1. Check that both MMD and MMF models are available")
        print("2. Verify that training completed successfully")
        print("3. Check model paths and configurations") 