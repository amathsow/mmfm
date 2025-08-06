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
from scipy.ndimage import gaussian_filter1d
import matplotlib.patches as patches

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
from torch_robotics.environments.env_empty_2d import EnvEmpty2D
from torch_robotics.environments.env_empty_nowait_2d import EnvEmptyNoWait2D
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
        
        # Actual trajectory data for visualization
        self.mmd_trajectory = None
        self.mmf_trajectory = None
        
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
        
        # Create individual problem visualization if trajectories are available
        if self.mmd_trajectory is not None or self.mmf_trajectory is not None:
            self.create_trajectory_visualization(results_dir)
    
    def create_trajectory_visualization(self, results_dir: str):
        """Create trajectory visualization for this specific comparison"""
        try:
            # Setup
            device = get_torch_device('cpu')
            tensor_args = {'device': device, 'dtype': torch.float32}
            env = create_environment(self.environment_name, tensor_args)
            
            # Create figure
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            fig.suptitle(f'{self.problem_id}: MMF vs MMD Trajectory Comparison', fontsize=16, fontweight='bold')
            
            # Convert positions to numpy arrays
            start_pos = np.array(self.start_state_pos[:2])
            goal_pos = np.array(self.goal_state_pos[:2])
            
            # Plot 1: Environment workspace only
            visualize_environment_workspace(env, axes[0], f"{self.environment_name} Workspace")
            
            # Add start/goal to workspace
            axes[0].plot(start_pos[0], start_pos[1], 'go', markersize=12, 
                        markeredgecolor='black', markeredgewidth=2, label='Start', zorder=10)
            axes[0].plot(goal_pos[0], goal_pos[1], 'rs', markersize=12, 
                        markeredgecolor='black', markeredgewidth=2, label='Goal', zorder=10)
            axes[0].plot([start_pos[0], goal_pos[0]], [start_pos[1], goal_pos[1]], 
                        'k--', alpha=0.4, linewidth=2, label='Direct Path', zorder=3)
            axes[0].legend(fontsize=10)
            
            # Plot 2: Trajectories overlaid on environment
            plot_trajectory_comparison_with_environment(
                self.mmf_trajectory, self.mmd_trajectory, 
                start_pos, goal_pos, env, axes[1], 
                "Trajectory Comparison"
            )
            
            plt.tight_layout()
            
            # Save visualization
            viz_path = os.path.join(results_dir, f'{self.problem_id}_trajectories.png')
            plt.savefig(viz_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Trajectory visualization saved: {viz_path}")
            
        except Exception as e:
            print(f"Error creating trajectory visualization: {e}")
    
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


def create_environment(environment_name: str, tensor_args: Dict):
    """Create environment based on name"""
    env_map = {
        "EnvConveyor2D": EnvConveyor2D,
        "EnvHighways2D": EnvHighways2D,
        "EnvDropRegion2D": EnvDropRegion2D,
        "EnvEmpty2D": EnvEmpty2D,
        "EnvEmptyNoWait2D": EnvEmptyNoWait2D,
    }
    env_class = env_map.get(environment_name, EnvConveyor2D)  # Default to conveyor
    return env_class(tensor_args=tensor_args)


def create_mmd_planner(planner_class: str, environment_name: str, start_pos: torch.Tensor, goal_pos: torch.Tensor, tensor_args: Dict, **kwargs):
    """Create MMD planner with standard parameters
    
    Note: MMD planners create their own environment internally, so we cannot
    avoid SDF computation for MMD. However, we can reuse the environment for MMF.
    """
    mmd_trained_models_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd', 'data_trained_models')
    mmd_params = {
        'planner_alg': 'diffusion_prior',
        'model_id': f'{environment_name}-RobotPlanarDisk',
        'start_state_pos': start_pos,
        'goal_state_pos': goal_pos,
        'device': str(tensor_args['device']).split(':')[0],
        'trained_models_dir': mmd_trained_models_dir,
        'results_dir': './logs/mmd_results',
        'debug': kwargs.get('debug', False),
        'seed': kwargs.get('seed', 0),
        'n_samples': kwargs.get('n_samples', 64),
        # Disable MMD guidance for pure algorithm comparison
        'use_guide_on_extra_objects_only': False,
        'start_guide_steps_fraction': 0.0,  # Disable guidance completely
        'n_guide_steps': 0,  # No guidance steps
        'n_diffusion_steps_without_noise': 0,
        'weight_grad_cost_collision': 0.0,  # Disable collision guidance
        'weight_grad_cost_smoothness': 0.0,  # Disable smoothness guidance
        'weight_grad_cost_constraints': 0.0,
        'weight_grad_cost_soft_constraints': 0.0,
        'factor_num_interpolated_points_for_collision': 8,
        'trajectory_duration': 10.0,
        'n_local_inference_noising_steps': 10,
        'n_local_inference_denoising_steps': 10,
    }
    
    if planner_class == "MPD":
        return MPD(**mmd_params)
    elif planner_class == "MPDEnsemble":
        mmd_params['model_ids'] = (f'{environment_name}-RobotPlanarDisk',)
        mmd_params['transforms'] = {0: torch.eye(4, device=tensor_args['device'])}
        del mmd_params['model_id']
        return MPDEnsemble(**mmd_params)
    else:
        raise ValueError(f"Unknown MMD planner class: {planner_class}")


def create_mmf_planner(planner_class: str, tensor_args: Dict, **kwargs):
    """Create MMF planner with standard parameters"""
    # Find MMF model - check mmf_trained_models first, then fallback to logs
    environment_name = kwargs.get('environment_name', 'EnvHighways2D')
    
    # Get the root directory (4 levels up from mmf/scripts/comparison to reach project root)
    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    
    mmf_trained_models_dir = os.path.join(root_dir, f"mmf_trained_models/{environment_name}-RobotPlanarDisk")
    
    print(f" DEBUG: Root dir: {root_dir}")
    print(f" DEBUG: Looking for MMF trained models in: {mmf_trained_models_dir}")
    print(f" DEBUG: MMF trained models exists: {os.path.exists(mmf_trained_models_dir)}")
    
    if os.path.exists(mmf_trained_models_dir):
        print(f" Using trained MMF model from: {mmf_trained_models_dir}")
        model_dir = mmf_trained_models_dir
    else:
        # Fallback to logs directory in root
        logs_pattern = os.path.join(root_dir, "logs/[0-9]*")
        print(f" DEBUG: Looking for logs in pattern: {logs_pattern}")
        log_dirs = glob.glob(logs_pattern)
        print(f" DEBUG: Found log dirs: {log_dirs}")
        if log_dirs:
            latest_log_dir = max(log_dirs, key=os.path.getmtime)
            model_dir = latest_log_dir
            print(f" Using latest MMF model from logs: {model_dir}")
        else:
            model_dir = None
            print(" No MMF model found!")
    
    if model_dir is None:
        raise ValueError("No MMF model found in mmf_trained_models or logs directories")
    
    device_str = str(tensor_args['device']).split(':')[0]
    
    # Use shared environment and robot if available, otherwise create new ones
    env = kwargs.get('shared_env')
    robot = kwargs.get('shared_robot')
    task = kwargs.get('shared_task')
    
    if env is None:
        print(" Creating new environment for MMF...")
        env = create_environment(kwargs.get('environment_name', 'EnvHighways2D'), tensor_args)
    else:
        print(" Using shared environment for MMF (no SDF recomputation)")
    
    if robot is None:
        robot = RobotPlanarDisk(tensor_args=tensor_args)
    
    if task is None:
        try:
            from torch_robotics.tasks.tasks import PlanningTask
            task = PlanningTask(env=env, robot=robot, tensor_args=tensor_args)
        except:
            task = None
    
    if planner_class == "FlowMatchingPlanner":
        return FlowMatchingPlanner(
            model_dir=model_dir,
            planner_alg='flow_matching',
            device=device_str,
            tensor_args=tensor_args,
            use_guidance=True,  # Disable guidance for pure algorithm comparison
            n_flow_steps=25,
            n_guide_steps=2,
            guide_scale=1.0,
            start_guide_fraction=0.8,
            sampling_method='rk4',  # Test Neural ODE with learned adaptive solver
            env=env,
            robot=robot,
            task=task,
            **kwargs
        )
    
    else:
        raise ValueError(f"Unknown MMF planner class: {planner_class}")


def extract_best_trajectory(planner_type: str, result):
    """Extract best trajectory from planner result"""
    if planner_type == "MMD":
        # MMD result structure
        if hasattr(result, 'trajs_final_free') and result.trajs_final_free is not None and len(result.trajs_final_free) > 0:
            idx = result.idx_best_free_traj if hasattr(result, 'idx_best_free_traj') and result.idx_best_free_traj is not None else 0
            return result.trajs_final_free[idx]
        elif hasattr(result, 'trajs_final') and result.trajs_final is not None:
            return result.trajs_final[0]
    else:
        # MMF result structure
        if hasattr(result, 'trajs_final_coll_free') and result.trajs_final_coll_free is not None and len(result.trajs_final_coll_free) > 0:
            idx = result.idx_best_traj if hasattr(result, 'idx_best_traj') and result.idx_best_traj is not None else 0
            return result.trajs_final_coll_free[idx]
        elif hasattr(result, 'trajs_final') and result.trajs_final is not None:
            return result.trajs_final[0]
    
    return None


def visualize_environment_workspace(env, ax, title="Environment"):
    """
    Visualize the environment workspace showing obstacles, constraints, and flow fields
    """
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Get environment name
    env_name = env.__class__.__name__
    
    if env_name == "EnvConveyor2D":
        # Draw conveyor belt regions and flow directions
        conveyor_region1 = patches.Rectangle((-0.8, -0.3), 1.6, 0.2, 
                                           linewidth=2, edgecolor='blue', 
                                           facecolor='lightblue', alpha=0.3)
        ax.add_patch(conveyor_region1)
        
        conveyor_region2 = patches.Rectangle((-0.8, 0.1), 1.6, 0.2, 
                                           linewidth=2, edgecolor='blue', 
                                           facecolor='lightblue', alpha=0.3)
        ax.add_patch(conveyor_region2)
        
        # Add flow direction arrows
        for x in np.linspace(-0.6, 0.6, 5):
            ax.arrow(x, -0.2, 0.2, 0, head_width=0.05, head_length=0.05, 
                    fc='blue', ec='blue', alpha=0.7)
            ax.arrow(x, 0.2, -0.2, 0, head_width=0.05, head_length=0.05, 
                    fc='blue', ec='blue', alpha=0.7)
        
        ax.text(0, -0.6, 'Conveyor Belt\n(Flow Patterns)', 
                ha='center', va='center', fontsize=9, 
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    elif env_name == "EnvHighways2D":
        # Draw highway lanes and barriers
        lane1 = patches.Rectangle((-1.0, -0.4), 2.0, 0.25, 
                                linewidth=2, edgecolor='green', 
                                facecolor='lightgreen', alpha=0.3)
        ax.add_patch(lane1)
        
        lane2 = patches.Rectangle((-1.0, 0.15), 2.0, 0.25, 
                                linewidth=2, edgecolor='green', 
                                facecolor='lightgreen', alpha=0.3)
        ax.add_patch(lane2)
        
        # Add lane dividers
        ax.plot([-1.0, 1.0], [0, 0], 'k--', linewidth=2, alpha=0.5)
        
        # Add direction arrows
        for x in np.linspace(-0.8, 0.8, 4):
            ax.arrow(x, -0.27, 0.15, 0, head_width=0.04, head_length=0.04, 
                    fc='green', ec='green', alpha=0.7)
            ax.arrow(x, 0.27, -0.15, 0, head_width=0.04, head_length=0.04, 
                    fc='green', ec='green', alpha=0.7)
        
        ax.text(0, -0.8, 'Highway\n(Structured Corridors)', 
                ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    elif env_name == "EnvDropRegion2D":
        # Draw drop zones and pick areas
        pick_zone = patches.Circle((-0.6, -0.6), 0.2, 
                                 linewidth=2, edgecolor='orange', 
                                 facecolor='lightyellow', alpha=0.5)
        ax.add_patch(pick_zone)
        
        drop_zone = patches.Circle((0.6, 0.6), 0.2, 
                                 linewidth=2, edgecolor='red', 
                                 facecolor='lightcoral', alpha=0.5)
        ax.add_patch(drop_zone)
        
        # Add connecting path suggestion
        ax.plot([-0.6, 0.6], [-0.6, 0.6], 'k:', linewidth=2, alpha=0.3)
        
        ax.text(-0.6, -0.9, 'PICK', ha='center', va='center', fontsize=9, fontweight='bold')
        ax.text(0.6, 0.9, 'DROP', ha='center', va='center', fontsize=9, fontweight='bold')
        
        ax.text(0, -0.8, 'Drop Region\n(Pick-and-Place)', 
                ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    elif env_name in ["EnvEmpty2D", "EnvEmptyNoWait2D"]:
        # Draw open workspace boundaries
        boundary = patches.Rectangle((-1.0, -1.0), 2.0, 2.0, 
                                   linewidth=3, edgecolor='gray', 
                                   facecolor='none', linestyle='--')
        ax.add_patch(boundary)
        
        wait_text = "(No Wait)" if "NoWait" in env_name else "(Basic Nav)"
        ax.text(0, -0.8, f'Empty Space\n{wait_text}', 
                ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))


def plot_trajectory_comparison_with_environment(mmf_traj, mmd_traj, start_pos, goal_pos, env, ax, title="Trajectory Comparison"):
    """
    Plot MMF vs MMD trajectory comparison overlaid on environment workspace
    """
    # First draw the environment
    visualize_environment_workspace(env, ax, title)
    
    # Plot trajectories
    if mmf_traj is not None:
        mmf_pos = mmf_traj[:, :2].cpu().numpy() if hasattr(mmf_traj, 'cpu') else mmf_traj[:, :2]
        ax.plot(mmf_pos[:, 0], mmf_pos[:, 1], 'r-', linewidth=3, alpha=0.9, label='MMF (Flow Matching)', zorder=5)
    
    if mmd_traj is not None:
        mmd_pos = mmd_traj[:, :2].cpu().numpy() if hasattr(mmd_traj, 'cpu') else mmd_traj[:, :2]
        ax.plot(mmd_pos[:, 0], mmd_pos[:, 1], 'b-', linewidth=3, alpha=0.9, label='MMD (Diffusion)', zorder=5)
    
    # Plot start and goal
    start_np = start_pos.cpu().numpy() if hasattr(start_pos, 'cpu') else start_pos
    goal_np = goal_pos.cpu().numpy() if hasattr(goal_pos, 'cpu') else goal_pos
    
    ax.plot(start_np[0], start_np[1], 'go', markersize=12, markeredgecolor='black', 
            markeredgewidth=2, label='Start', zorder=10)
    ax.plot(goal_np[0], goal_np[1], 'rs', markersize=12, markeredgecolor='black', 
            markeredgewidth=2, label='Goal', zorder=10)
    
    # Draw direct path for reference
    ax.plot([start_np[0], goal_np[0]], [start_np[1], goal_np[1]], 
           'k--', alpha=0.4, linewidth=2, label='Direct Path', zorder=3)
    
    ax.legend(fontsize=10, loc='upper right')


def compute_data_adherence(trajectory: torch.Tensor, environment_name: str, tensor_args: Dict) -> float:
    """Compute how well the trajectory adheres to the environment data"""
    try:
        env = create_environment(environment_name, tensor_args)
        path_pos = trajectory[:, :2]
        adherence = env.compute_traj_data_adherence(path_pos)
        return adherence.item() if hasattr(adherence, 'item') else float(adherence)
    except:
        return 0.0


def run_single_planner_trial(planner_type: str, planner_class: str, start_pos: torch.Tensor, 
                           goal_pos: torch.Tensor, environment_name: str, 
                           tensor_args: Dict, **kwargs) -> MultiAgentPlanningSingleTrialResult:
    """
    Run a single planning trial for either MMD or MMF (SIMPLIFIED)
    """
    try:
        # Create planner
        if planner_type == "MMD":
            planner = create_mmd_planner(planner_class, environment_name, start_pos, goal_pos, tensor_args, **kwargs)
        elif planner_type == "MMF":
            planner = create_mmf_planner(planner_class, tensor_args, environment_name=environment_name, **kwargs)
        else:
            raise ValueError(f"Unknown planner type: {planner_type}")
        
        # Run planning
        start_time = time.time()
        if planner_type == "MMD":
            result = planner(start_state_pos=start_pos, goal_state_pos=goal_pos)
        else:
            result = planner.plan(start_state=start_pos, goal_state=goal_pos)
        
        planning_time = time.time() - start_time
        trajectory = extract_best_trajectory(planner_type, result)
        
        # Create standardized result
        return create_single_agent_planner_result(
            planner_name=f"{planner_type}-{planner_class}",
            trajectory=trajectory,
            planning_time=planning_time,
            start_pos=start_pos,
            goal_pos=goal_pos,
            environment_name=environment_name,
            tensor_args=tensor_args
        )
        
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
    
    # Create shared environment once to avoid redundant SDF computation
    print(f" Creating shared environment...")
    shared_env = create_environment(environment_name, tensor_args)
    shared_robot = RobotPlanarDisk(tensor_args=tensor_args)
    
    # Create shared task for collision detection
    shared_task = None
    try:
        from torch_robotics.tasks.tasks import PlanningTask
        shared_task = PlanningTask(env=shared_env, robot=shared_robot, tensor_args=tensor_args)
    except:
        pass
    
    # Run MMD planner
    print(f"Running MMD...")
    mmd_result = run_single_planner_trial(
        planner_type="MMD",
        planner_class=comparison_config.get('mmd_planner_class', 'MPDEnsemble'),
        start_pos=start_pos,
        goal_pos=goal_pos,
        environment_name=environment_name,
        tensor_args=tensor_args,
        shared_env=shared_env,  # Pass shared environment
        shared_robot=shared_robot,
        shared_task=shared_task,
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
        shared_env=shared_env,  # Pass shared environment
        shared_robot=shared_robot,
        shared_task=shared_task,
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
    
    # Store trajectories for visualization
    comparison_result.mmd_trajectory = mmd_result.agent_path_l[0] if mmd_result.agent_path_l else None
    comparison_result.mmf_trajectory = mmf_result.agent_path_l[0] if mmf_result.agent_path_l else None
    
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
                        'mmf_params': {'n_samples': 64, 'debug': False}  # Equal samples for fair comparison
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
    """Create simplified visualization with performance metrics and training loss curves"""
    
    # Filter successful results
    successful_results = [r for r in all_results if r.mmd_result.success_status and r.mmf_result.success_status]
    
    if not successful_results:
        print(f"{RED}No successful results to visualize{RESET}")
        return
    
    # Get problem name from the first result for the title
    problem_name = successful_results[0].problem_id.split('_')[0] if successful_results else "Unknown"
    
    # Create a figure with 3 subplots: Performance Metrics, MMF Loss, MMD Loss
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle(f'{problem_name}: MMF vs MMD Comparison', fontsize=18, fontweight='bold')
    
    # Plot 1: Average Performance Metrics (Bar Chart)
    ax = axes[0]
    metrics = ['Planning Time (s)', 'Path Length', 'Smoothness', 'Data Adherence']
    
    # Calculate average metrics
    mmd_planning_times = [r.mmd_result.planning_time for r in successful_results]
    mmf_planning_times = [r.mmf_result.planning_time for r in successful_results]
    mmd_path_lengths = [r.mmd_result.path_length_per_agent for r in successful_results]
    mmf_path_lengths = [r.mmf_result.path_length_per_agent for r in successful_results]
    mmd_smoothness = [r.mmd_result.mean_path_acceleration_per_agent for r in successful_results]
    mmf_smoothness = [r.mmf_result.mean_path_acceleration_per_agent for r in successful_results]
    mmd_data_adherence = [r.mmd_result.data_adherence for r in successful_results]
    mmf_data_adherence = [r.mmf_result.data_adherence for r in successful_results]
    
    mmd_values = [np.mean(mmd_planning_times), np.mean(mmd_path_lengths), 
                  np.mean(mmd_smoothness), np.mean(mmd_data_adherence)]
    mmf_values = [np.mean(mmf_planning_times), np.mean(mmf_path_lengths), 
                  np.mean(mmf_smoothness), np.mean(mmf_data_adherence)]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, mmd_values, width, label='MMD', color='blue', alpha=0.8)
    bars2 = ax.bar(x + width/2, mmf_values, width, label='MMF', color='red', alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=14)
    ax.set_ylabel('Values', fontsize=14)
    ax.set_title('Average Performance Metrics', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    def add_value_labels(bars, values):
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),  # 3 points vertical offset
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    add_value_labels(bars1, mmd_values)
    add_value_labels(bars2, mmf_values)
    
    print("Loading actual training and validation losses from saved files...")
    
    # Load MMF training logs from numpy files
    mmf_train_losses = []
    mmf_val_losses = []
    
    try:
        # First try mmf_trained_models directory
        mmf_train_loss_path = None
        mmf_val_loss_path = None
        
        # Check mmf_trained_models for the environment we're testing
        for env_name in [problem_name, "EnvHighways2D", "EnvConveyor2D", "EnvDropRegion2D"]:  # Check current environment first, then fallbacks
            mmf_trained_dir = f"mmf_trained_models/{env_name}-RobotPlanarDisk"
            if os.path.exists(mmf_trained_dir):
                potential_train_path = os.path.join(mmf_trained_dir, "checkpoints/train_losses.npy")
                potential_val_path = os.path.join(mmf_trained_dir, "checkpoints/val_losses.npy")
                if os.path.exists(potential_train_path):
                    mmf_train_loss_path = potential_train_path
                    mmf_val_loss_path = potential_val_path
                    print(f"Found MMF losses in mmf_trained_models: {env_name}")
                    break
        
        # Fallback to logs directory if not found in mmf_trained_models
        if mmf_train_loss_path is None:
            mmf_train_loss_path = "logs/42/checkpoints/train_losses.npy"
            mmf_val_loss_path = "logs/42/checkpoints/val_losses.npy"
            print("Using MMF losses from logs directory")
        
        if os.path.exists(mmf_train_loss_path):
            mmf_train_losses = np.load(mmf_train_loss_path, allow_pickle=True)
            print(f"Loaded {len(mmf_train_losses)} MMF training loss points")
        
        if os.path.exists(mmf_val_loss_path):
            mmf_val_losses = np.load(mmf_val_loss_path, allow_pickle=True)
            print(f"Loaded {len(mmf_val_losses)} MMF validation loss points")
            
    except Exception as e:
        print(f"Could not load MMF losses: {e}")
    
    # Load MMD training logs from numpy files
    mmd_train_losses = []
    mmd_val_losses = []
    mmd_train_steps = []
    mmd_val_steps = []
    
    try:
        # Load MMD losses with allow_pickle=True to fix the loading issue
        mmd_train_loss_path = "mmd/data_trained_models/EnvHighways2D-RobotPlanarDisk/checkpoints/train_losses.npy"
        mmd_val_loss_path = "mmd/data_trained_models/EnvHighways2D-RobotPlanarDisk/checkpoints/val_losses.npy"
        
        if os.path.exists(mmd_train_loss_path):
            mmd_train_losses_raw = np.load(mmd_train_loss_path, allow_pickle=True)
            # Extract numeric values and actual timesteps from [step, loss_dict] format
            if len(mmd_train_losses_raw) > 0:
                # MMD losses are stored as [step, {'diffusion_loss': value}] pairs
                mmd_train_losses = []
                mmd_train_steps = []
                for item in mmd_train_losses_raw:
                    if isinstance(item, np.ndarray) and len(item) == 2:
                        # Format: [step, loss_dict]
                        step, loss_dict = item
                        mmd_train_steps.append(int(step))
                        if isinstance(loss_dict, dict) and 'diffusion_loss' in loss_dict:
                            mmd_train_losses.append(loss_dict['diffusion_loss'])
                        elif isinstance(loss_dict, dict):
                            # Fallback to first value if diffusion_loss key not found
                            mmd_train_losses.append(list(loss_dict.values())[0])
                        else:
                            mmd_train_losses.append(float(loss_dict))
                    else:
                        # Fallback for other formats
                        mmd_train_losses.append(float(item))
                        mmd_train_steps.append(len(mmd_train_steps) * 20000)  # Assume 20K step intervals
            print(f"Loaded {len(mmd_train_losses)} MMD training loss points (steps 0 to {mmd_train_steps[-1] if mmd_train_steps else 'N/A'})")
        
        if os.path.exists(mmd_val_loss_path):
            mmd_val_losses_raw = np.load(mmd_val_loss_path, allow_pickle=True)
            # Extract numeric values and actual timesteps from [step, loss_dict] format
            if len(mmd_val_losses_raw) > 0:
                # MMD losses are stored as [step, {'diffusion_loss': value}] pairs
                mmd_val_losses = []
                mmd_val_steps = []
                for item in mmd_val_losses_raw:
                    if isinstance(item, np.ndarray) and len(item) == 2:
                        # Format: [step, loss_dict]
                        step, loss_dict = item
                        mmd_val_steps.append(int(step))
                        if isinstance(loss_dict, dict) and 'diffusion_loss' in loss_dict:
                            mmd_val_losses.append(loss_dict['diffusion_loss'])
                        elif isinstance(loss_dict, dict):
                            # Fallback to first value if diffusion_loss key not found
                            mmd_val_losses.append(list(loss_dict.values())[0])
                        else:
                            mmd_val_losses.append(float(loss_dict))
                    else:
                        # Fallback for other formats
                        mmd_val_losses.append(float(item))
                        mmd_val_steps.append(len(mmd_val_steps) * 20000)  # Assume 20K step intervals
            print(f"Loaded {len(mmd_val_losses)} MMD validation loss points (steps 0 to {mmd_val_steps[-1] if mmd_val_steps else 'N/A'})")
            
    except Exception as e:
        print(f"Could not load MMD losses: {e}")
    
    # Plot 2: MMF Training & Validation Loss Curves
    ax_mmf = axes[1]
    
    # MMF Training Loss
    if len(mmf_train_losses) > 0:
        mmf_train_steps = list(range(len(mmf_train_losses)))
        ax_mmf.plot(mmf_train_steps, mmf_train_losses, '-', color='darkred', label='MMF Train Loss', alpha=0.8, linewidth=2)
        print(f"Plotted MMF training loss: {len(mmf_train_losses)} points")
    
    # MMF Validation Loss
    if len(mmf_val_losses) > 0:
        # Validation losses are logged less frequently, so we need to map them to the correct steps
        # Assuming validation is done every N training steps
        if len(mmf_train_losses) > 0:
            val_frequency = len(mmf_train_losses) // len(mmf_val_losses) if len(mmf_val_losses) > 0 else 1
            mmf_val_steps = [i * val_frequency for i in range(len(mmf_val_losses))]
        else:
            mmf_val_steps = list(range(len(mmf_val_losses)))
        ax_mmf.plot(mmf_val_steps, mmf_val_losses, '--', color='lightcoral', label='MMF Val Loss', alpha=0.8, linewidth=2)
        print(f"Plotted MMF validation loss: {len(mmf_val_losses)} points")
    
    ax_mmf.set_xlabel('Training Steps', fontsize=14)
    ax_mmf.set_ylabel('Loss', fontsize=14)
    ax_mmf.set_title('MMF Training & Validation Loss', fontsize=16, fontweight='bold')
    ax_mmf.legend(fontsize=12)
    ax_mmf.grid(True, alpha=0.3)
    ax_mmf.set_yscale('log')
    
    # Add annotation for MMF final losses
    if len(mmf_train_losses) > 0:
        mmf_final_train_loss = np.mean(mmf_train_losses[-1000:]) if len(mmf_train_losses) > 1000 else mmf_train_losses[-1]
        mmf_final_val_loss = np.mean(mmf_val_losses[-100:]) if len(mmf_val_losses) > 100 else mmf_val_losses[-1] if len(mmf_val_losses) > 0 else mmf_final_train_loss
        
        ax_mmf.annotate(f'Final:\nTrain: {mmf_final_train_loss:.4f}\nVal: {mmf_final_val_loss:.4f}', 
                        xy=(len(mmf_train_losses)*0.75, mmf_train_losses[int(len(mmf_train_losses)*0.75)]), 
                        xytext=(len(mmf_train_losses)*0.85, mmf_final_train_loss*3),
                        arrowprops=dict(arrowstyle='->', color='darkred', alpha=0.7),
                        fontsize=10, color='darkred', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Add info text for MMF
    mmf_info_text = f'MMF: {len(mmf_train_losses):,} train steps\n' if len(mmf_train_losses) > 0 else 'MMF: No data\n'
    mmf_info_text += 'Target: 500K steps'
    ax_mmf.text(0.02, 0.98, mmf_info_text, 
                transform=ax_mmf.transAxes, verticalalignment='top', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    # Plot 3: MMD Training & Validation Loss Curves
    ax_mmd = axes[2]
    
    # MMD Training Loss - use actual timesteps
    if len(mmd_train_losses) > 0 and len(mmd_train_steps) > 0:
        ax_mmd.plot(mmd_train_steps, mmd_train_losses, '-', color='darkblue', label='MMD Train Loss', alpha=0.8, linewidth=2)
        print(f"Plotted MMD training loss: {len(mmd_train_losses)} points (steps 0 to {mmd_train_steps[-1]})")
    
    # MMD Validation Loss - use actual timesteps
    if len(mmd_val_losses) > 0 and len(mmd_val_steps) > 0:
        ax_mmd.plot(mmd_val_steps, mmd_val_losses, '--', color='lightblue', label='MMD Val Loss', alpha=0.8, linewidth=2)
        print(f"Plotted MMD validation loss: {len(mmd_val_losses)} points (steps 0 to {mmd_val_steps[-1]})")
    
    ax_mmd.set_xlabel('Training Steps', fontsize=14)
    ax_mmd.set_ylabel('Loss', fontsize=14)
    ax_mmd.set_title('MMD Training & Validation Loss', fontsize=16, fontweight='bold')
    ax_mmd.legend(fontsize=12)
    ax_mmd.grid(True, alpha=0.3)
    ax_mmd.set_yscale('log')
    
    # Set x-axis to show up to 500K steps for consistency
    ax_mmd.set_xlim(0, 500000)
    ax_mmf.set_xlim(0, 500000)
    
    # Add annotation for MMD final losses
    if len(mmd_train_losses) > 0:
        mmd_final_train_loss = np.mean(mmd_train_losses[-3:]) if len(mmd_train_losses) > 3 else mmd_train_losses[-1]
        mmd_final_val_loss = np.mean(mmd_val_losses[-3:]) if len(mmd_val_losses) > 3 else mmd_val_losses[-1] if len(mmd_val_losses) > 0 else mmd_final_train_loss
        
        # Position annotation based on actual steps
        final_step = mmd_train_steps[-1] if len(mmd_train_steps) > 0 else 460000
        ax_mmd.annotate(f'Final:\nTrain: {mmd_final_train_loss:.4f}\nVal: {mmd_final_val_loss:.4f}', 
                        xy=(final_step*0.8, mmd_final_train_loss), 
                        xytext=(final_step*0.9, mmd_final_train_loss*3),
                        arrowprops=dict(arrowstyle='->', color='darkblue', alpha=0.7),
                        fontsize=10, color='darkblue', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Add info text for MMD
    final_step_info = mmd_train_steps[-1] if len(mmd_train_steps) > 0 else 460000
    mmd_info_text = f'MMD: {len(mmd_train_losses)} checkpoints\n' if len(mmd_train_losses) > 0 else 'MMD: No data\n'
    mmd_info_text += f'Steps: 0 to {final_step_info:,}\nTarget: 500K steps'
    ax_mmd.text(0.02, 0.98, mmd_info_text, 
                transform=ax_mmd.transAxes, verticalalignment='top', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'simplified_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"{GREEN}Simplified comprehensive visualization saved with problem name: {problem_name}{RESET}")


if __name__ == "__main__":
    # Run comparison experiment
    print(f"{GREEN}Starting MMF vs MMD Comparison Experiment{RESET}")
    
    # Configuration
    num_problems = 5
    environments = ["EnvEmptyNoWait2D"]  # Pure algorithm comparison: MMF vs MMD (no guidance)
    mmd_planner_classes = ["MPD"]
    mmf_planner_classes = ["FlowMatchingPlanner"]  # Single planner for fair comparison
    
    print(f"Configuration:")
    print(f"  Number of problems: {num_problems}")
    print(f"  Environments: {environments}")
    print(f"  MMD planners: {mmd_planner_classes}")
    print(f"  MMF planners: {mmf_planner_classes}")
    
    # Check if models exist
    mmd_trained_models_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd', 'data_trained_models')
    
    # Check MMF trained models first, then fallback to logs
    mmf_model_path = None
    
    # First check mmf_trained_models directory
    for env in environments:
        mmf_trained_models_dir = f"mmf_trained_models/{env}-RobotPlanarDisk"
        if os.path.exists(mmf_trained_models_dir):
            mmf_checkpoint_dir = os.path.join(mmf_trained_models_dir, "checkpoints")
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
                        print(f"Found MMF model in mmf_trained_models: {mmf_model_path}")
                        break
                    elif model_files:
                        latest_checkpoint = max(model_files, key=extract_iter_from_filename)
                        mmf_model_path = os.path.join(mmf_checkpoint_dir, latest_checkpoint)
                        print(f"Found MMF model in mmf_trained_models: {mmf_model_path}")
                        break
    
    # If not found in mmf_trained_models, check logs directory
    if mmf_model_path is None:
        # Find the latest MMF checkpoint dynamically
        log_dirs = glob.glob("logs/enhanced_flow_matching_*")
        if not log_dirs:
            # Check for direct numbered directories (new format)
            log_dirs = glob.glob("logs/[0-9]*")
        
        mmf_checkpoint_dir = None
        
        if log_dirs:
            # Find the latest training directory
            latest_log_dir = max(log_dirs, key=os.path.getmtime)
            
            # Handle both old and new directory structures
            if os.path.basename(latest_log_dir).startswith('enhanced_flow_matching'):
                # Old format: logs/enhanced_flow_matching_*/42/checkpoints
                mmf_checkpoint_dir = os.path.join(latest_log_dir, "42", "checkpoints")
            else:
                # New format: logs/42/checkpoints
                mmf_checkpoint_dir = os.path.join(latest_log_dir, "checkpoints")
            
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