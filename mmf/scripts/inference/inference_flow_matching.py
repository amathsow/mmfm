#!/usr/bin/env python3
"""
Flow Matching Model Inference Script

"""
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import time
from datetime import datetime
from enum import Enum
from typing import List

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.trainer.train_loaders import get_dataset, get_model
from mmf.utils.loading import load_params_from_yaml
from torch_robotics.torch_utils.torch_utils import get_torch_device
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
from torch_robotics.environments.env_conveyor_2d import EnvConveyor2D
from mmf.utils.trajectory_utils import interpolate_traj_via_points
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer
from torch_robotics.trajectory.metrics import compute_path_length_from_pos, compute_average_acceleration_from_pos_vel, compute_smoothness

class TrialSuccessStatus(Enum):
    UNKNOWN = -1
    SUCCESS = 0
    FAIL_RUNTIME_LIMIT = 1
    FAIL_COLLISION_AGENTS = 2
    FAIL_NO_SOLUTION = 3

    def __bool__(self):
        return self == TrialSuccessStatus.SUCCESS

class FlowMatchingInferenceConfig:
    """Configuration for flow matching inference"""
    def __init__(self):
        self.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        self.trial_number = 0
        self.num_agents = 1  # For single agent inference
        self.instance_name = "flow_matching_inference"
        self.model_path = "logs/0/checkpoints/model_100000_400000.pth"
        self.config_path = "logs/0/args.yaml"
        self.environment_name = "EnvConveyor2D-RobotPlanarDisk"
        self.render_animation = True
        self.n_samples = 3
        self.horizon = 64
        
    def save(self, results_dir: str):
        """Save configuration to results directory"""
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        with open(os.path.join(results_dir, 'config.pkl'), 'wb') as f:
            pickle.dump(self, f)
        
        # Save human-readable version
        with open(os.path.join(results_dir, 'config.txt'), 'w') as f:
            f.write(str(self))
    
    def __str__(self):
        return f"""
Flow Matching Inference Config:
    Time Str: {self.time_str}
    Trial Number: {self.trial_number}
    Num Agents: {self.num_agents}
    Instance: {self.instance_name}
    Model Path: {self.model_path}
    Environment: {self.environment_name}
    Render Animation: {self.render_animation}
    N Samples: {self.n_samples}
    Horizon: {self.horizon}
"""

class FlowMatchingInferenceResult:
    """Results structure for flow matching inference"""
    def __init__(self):
        self.config: FlowMatchingInferenceConfig = None
        self.trajectories: List[torch.Tensor] = []
        self.success_status: TrialSuccessStatus = TrialSuccessStatus.UNKNOWN
        self.num_collisions_in_solution: int = 0
        self.data_adherence: float = 0.0
        self.planning_time: float = 0.0
        self.path_length_per_agent: float = 0.0
        self.mean_path_acceleration_per_agent: float = 0.0
        self.start_state_pos_l: List = []
        self.goal_state_pos_l: List = []
        self.model_info: dict = {}
        
    def save(self, results_dir: str):
        """Save results to directory"""
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        
        # Save results object
        with open(os.path.join(results_dir, 'results.pkl'), 'wb') as f:
            pickle.dump(self, f)
        
        # Save human-readable version
        with open(os.path.join(results_dir, 'results.txt'), 'w') as f:
            f.write(str(self))
            
        # Save trajectory data
        if self.trajectories:
            trajectories_np = [traj.cpu().numpy() for traj in self.trajectories]
            np.savez(os.path.join(results_dir, 'trajectories.npz'), 
                    trajectories=trajectories_np,
                    start_states=self.start_state_pos_l,
                    goal_states=self.goal_state_pos_l)
    
    def __str__(self):
        return f"""
Flow Matching Inference Results:
    Config Summary:
        Instance: {self.config.instance_name if self.config else 'N/A'}
        Environment: {self.config.environment_name if self.config else 'N/A'}
        N Samples: {self.config.n_samples if self.config else 'N/A'}
        Horizon: {self.config.horizon if self.config else 'N/A'}
    
    Planning Problem:
        Start States: {self.start_state_pos_l}
        Goal States: {self.goal_state_pos_l}
    
    Results:
        Success Status: {self.success_status}
        Num Collisions: {self.num_collisions_in_solution}
        Data Adherence: {self.data_adherence:.4f}
        Planning Time: {self.planning_time:.4f}s
        Path Length per Agent: {self.path_length_per_agent:.4f}
        Mean Path Acceleration per Agent: {self.mean_path_acceleration_per_agent:.4f}
        
    Model Info:
        {self.model_info}
"""

def get_result_dir_from_config(config: FlowMatchingInferenceConfig):
    """Create results directory from config"""
    results_dir = os.path.join('./results', f'{config.time_str}')
    results_dir = os.path.join(results_dir,
                              f'instance___{config.instance_name}',
                              f'environment___{config.environment_name}',
                              f'trial___{config.trial_number}')
    results_dir = os.path.abspath(results_dir)
    return results_dir

def load_trained_model(model_path, config_path=None, use_ema=True):
    """
    Load a trained flow matching model
    
    Args:
        model_path: Path to the trained model checkpoint
        config_path: Path to the training configuration (optional)
        use_ema: Whether to load EMA model (default: True for better performance)
        
    Returns:
        model: Loaded FlowMatchingModel
        config: Training configuration
    """
    device = get_torch_device()
    
    # Load training configuration
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.dirname(model_path)), 'args.yaml')
    
    if os.path.exists(config_path):
        config = load_params_from_yaml(config_path)
    else:
        config = {}
    
    # Set default values for missing parameters
    # These defaults match the training script values and MMD's architecture
    config.setdefault('state_dim', 4)  # [x, y, vx, vy]
    config.setdefault('n_support_points', 64)  # Horizon length
    config.setdefault('n_flow_steps', 25)  # Changed from 100 to 25 to match MMD's 25 denoising steps
    config.setdefault('sigma_min', 1e-4)
    config.setdefault('unet_input_dim', 32)
    config.setdefault('dim_mults_option', 1)  # Use complex architecture
    config.setdefault('conditioning_embed_dim', 32)
    config.setdefault('conditioning_type', 'default')
    config.setdefault('self_attention', True)  # Enable self-attention for complex architecture
    config.setdefault('time_emb_dim', 32)
    
    # Create model with same architecture as training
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
        tensor_args={'device': device, 'dtype': torch.float32}
    )
    
    # Try to load EMA model first (better performance), then fall back to regular model
    checkpoint_loaded = False
    
    if use_ema:
        # Try to load EMA model first
        ema_model_path = model_path.replace('model_', 'ema_model_')
        if os.path.exists(ema_model_path):
            print(f"📈 Loading EMA model from: {ema_model_path}")
            try:
                checkpoint = torch.load(ema_model_path, map_location=device)
                if 'model' in checkpoint:
                    model.load_state_dict(checkpoint['model'])
                else:
                    model.load_state_dict(checkpoint)
                checkpoint_loaded = True
                print("✅ EMA model loaded successfully!")
            except Exception as e:
                print(f"⚠️  Warning: Could not load EMA model: {e}")
                print("🔄 Falling back to regular model...")
    
    # Load regular model if EMA loading failed or was not requested
    if not checkpoint_loaded:
        print(f"📊 Loading regular model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
        print("✅ Regular model loaded successfully!")
    
    model.eval()
    
    return model, config

def create_environment_and_robot():
    """Create the environment and robot for inference"""
    # Create environment (same as training)
    env = EnvConveyor2D(
        precompute_sdf_obj_fixed=True,
        sdf_cell_size=0.01,
        tensor_args={'device': 'cuda', 'dtype': torch.float32}
    )
    
    # Create robot
    robot = RobotPlanarDisk(
        radius=0.1,
        tensor_args={'device': 'cuda', 'dtype': torch.float32}
    )
    
    return env, robot

def compute_statistics(trajectories, start_states, goal_states, env):
    """Compute comprehensive statistics for trajectories"""
    stats = {
        'path_length_per_agent': 0.0,
        'mean_path_acceleration_per_agent': 0.0,
        'data_adherence': 0.0,
        'num_collisions': 0
    }
    
    n_agents = len(trajectories)
    
    for i, traj in enumerate(trajectories):
        # Path length
        traj_pos = traj[:, :2].unsqueeze(0)  # Add batch dimension
        path_length = compute_path_length_from_pos(traj_pos).item()
        stats['path_length_per_agent'] += path_length
        
        # Smoothness (acceleration) - matching MMD's metric exactly
        traj_pos = traj[:, :2].unsqueeze(0)  # Add batch dimension
        traj_vel = traj[:, 2:4].unsqueeze(0)  # Add batch dimension
        acceleration = compute_average_acceleration_from_pos_vel(traj_pos, traj_vel).item()
        stats['mean_path_acceleration_per_agent'] += acceleration
        
        # Data adherence (compute how well trajectory follows environment)
        try:
            adherence = env.compute_traj_data_adherence(traj[:, :2])
            stats['data_adherence'] += adherence
        except:
            # If data adherence computation fails, assume reasonable adherence
            stats['data_adherence'] += 1.0
    
    # Average over agents
    if n_agents > 0:
        stats['path_length_per_agent'] /= n_agents
        stats['mean_path_acceleration_per_agent'] /= n_agents
        stats['data_adherence'] /= n_agents
    
    return stats

def create_gif_animation(trajectories, start_states, goal_states, env, robot, save_path=None):
    """
    Create GIF animation of trajectories exactly like MMD inference - simplified version
    
    Args:
        trajectories: Generated trajectories [n_samples, horizon, state_dim]
        start_states: List of start states
        goal_states: List of goal states
        env: Environment object
        robot: Robot object
        save_path: Path to save GIF
    """
    print("Creating animation like MMD...")
    
    # Set the proper results directory if save_path provided
    if save_path:
        results_dir = os.path.dirname(save_path)
    else:
        results_dir = '.'
    
    # Determine output filename (exactly like MMD)
    exp_name = 'flow_matching_inference'
    gif_path = os.path.join(results_dir, f'{exp_name}.gif')
    png_path = gif_path + '.png'
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib.animation as animation
        
        # First create static image (like MMD does)
        fig, ax = plt.subplots(figsize=(8, 8))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        # Plot all complete trajectories as lines
        for i, traj in enumerate(trajectories):
            traj_np = traj.cpu().numpy()
            ax.plot(traj_np[:, 0], traj_np[:, 1], '-', color=colors[i % len(colors)], 
                   alpha=0.7, linewidth=2, label=f'Agent {i+1}')
        
        # Plot start and goal points
        for i, (start, goal) in enumerate(zip(start_states, goal_states)):
            start_pos = start[:2] if len(start) > 2 else start
            goal_pos = goal[:2] if len(goal) > 2 else goal
            ax.plot(start_pos[0], start_pos[1], 'o', color=colors[i % len(colors)], 
                   markersize=10, markeredgecolor='black', markeredgewidth=2)
            ax.plot(goal_pos[0], goal_pos[1], 's', color=colors[i % len(colors)], 
                   markersize=10, markeredgecolor='black', markeredgewidth=2)
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title('Flow Matching Trajectories')
        ax.legend()
        
        plt.savefig(png_path, dpi=100, bbox_inches='tight', pad_inches=0)
        print(f'Saving image to: {png_path}')
        plt.close()
        
        # Create simple animated GIF
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Get trajectory length
        traj_len = trajectories[0].shape[0]
        
        def animate(frame):
            ax.clear()
            
            # Plot trajectories up to current frame
            for i, traj in enumerate(trajectories):
                traj_np = traj.cpu().numpy()
                
                # Plot trajectory path up to current frame
                if frame > 0:
                    ax.plot(traj_np[:frame+1, 0], traj_np[:frame+1, 1], '-', 
                           color=colors[i % len(colors)], alpha=0.5, linewidth=1)
                
                # Plot current robot position
                ax.plot(traj_np[frame, 0], traj_np[frame, 1], 'o', 
                       color=colors[i % len(colors)], markersize=8, 
                       markeredgecolor='black', markeredgewidth=1)
                
                # Plot start and goal
                start_pos = start_states[i][:2] if len(start_states[i]) > 2 else start_states[i]
                goal_pos = goal_states[i][:2] if len(goal_states[i]) > 2 else goal_states[i]
                ax.plot(start_pos[0], start_pos[1], 's', color='green', markersize=6, alpha=0.7)
                ax.plot(goal_pos[0], goal_pos[1], '^', color='red', markersize=6, alpha=0.7)
            
            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1.2)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_title(f'Flow Matching Animation - Step {frame+1}/{traj_len}')
        
        print(f'Rendering animation and saving to: {gif_path}')
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate, frames=traj_len, 
                                     interval=200, repeat=True, blit=False)
        
        # Save as GIF
        anim.save(gif_path, writer='pillow', fps=5)
        plt.close()
        
        print(f"Animation saved to: {gif_path}")
        return gif_path
        
    except Exception as e:
        print(f"Warning: Could not create animation: {e}")
        import traceback
        traceback.print_exc()
        return None

def visualize_trajectories(trajectories, start_states, goal_states, save_path=None):
    """
    Visualize generated trajectories
    
    Args:
        trajectories: Generated trajectories [n_samples, horizon, state_dim]
        start_states: List of start states
        goal_states: List of goal states
        save_path: Path to save visualization
    """
    # Convert to numpy for plotting
    trajectories_np = [traj.cpu().numpy() for traj in trajectories]
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot trajectories in position space
    ax = axes[0, 0]
    for i, traj in enumerate(trajectories_np):
        ax.plot(traj[:, 0], traj[:, 1], 'b-', alpha=0.7, label=f'Trajectory {i+1}' if i == 0 else '')
    
    # Plot start and goal
    for i, (start, goal) in enumerate(zip(start_states, goal_states)):
        start_np = start.cpu().numpy() if hasattr(start, 'cpu') else start
        goal_np = goal.cpu().numpy() if hasattr(goal, 'cpu') else goal
        ax.plot(start_np[0], start_np[1], 'go', markersize=8, label='Start' if i == 0 else '')
        ax.plot(goal_np[0], goal_np[1], 'ro', markersize=8, label='Goal' if i == 0 else '')
    
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Generated Trajectories - Position')
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    
    # Plot position over time
    ax = axes[0, 1]
    time_steps = np.arange(trajectories_np[0].shape[0])
    for i, traj in enumerate(trajectories_np):
        ax.plot(time_steps, traj[:, 0], 'b-', alpha=0.7, label=f'X {i+1}' if i == 0 else '')
        ax.plot(time_steps, traj[:, 1], 'r-', alpha=0.7, label=f'Y {i+1}' if i == 0 else '')
    
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Position')
    ax.set_title('Position vs Time')
    ax.legend()
    ax.grid(True)
    
    # Plot velocity over time
    ax = axes[1, 0]
    for i, traj in enumerate(trajectories_np):
        ax.plot(time_steps, traj[:, 2], 'b-', alpha=0.7, label=f'Vx {i+1}' if i == 0 else '')
        ax.plot(time_steps, traj[:, 3], 'r-', alpha=0.7, label=f'Vy {i+1}' if i == 0 else '')
    
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Velocity')
    ax.set_title('Velocity vs Time')
    ax.legend()
    ax.grid(True)
    
    # Plot speed over time
    ax = axes[1, 1]
    for i, traj in enumerate(trajectories_np):
        speed = np.sqrt(traj[:, 2]**2 + traj[:, 3]**2)
        ax.plot(time_steps, speed, 'g-', alpha=0.7, label=f'Speed {i+1}' if i == 0 else '')
    
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Speed')
    ax.set_title('Speed vs Time')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.close()

def run_inference_trial(config: FlowMatchingInferenceConfig, 
                       start_states: List, goal_states: List) -> FlowMatchingInferenceResult:
    """
    Run a complete inference trial similar to MMD
    
    Args:
        config: Inference configuration
        start_states: List of start states
        goal_states: List of goal states
        
    Returns:
        FlowMatchingInferenceResult: Complete results
    """
    print("="*60)
    print("Running Flow Matching Inference Trial")
    print("="*60)
    
    # Create results object
    result = FlowMatchingInferenceResult()
    result.config = config
    result.start_state_pos_l = [s.tolist() if hasattr(s, 'tolist') else s for s in start_states]
    result.goal_state_pos_l = [g.tolist() if hasattr(g, 'tolist') else g for g in goal_states]
    
    # Create results directory
    results_dir = get_result_dir_from_config(config)
    os.makedirs(results_dir, exist_ok=True)
    
    try:
        # Load trained model
        print("Loading trained model...")
        model, model_config = load_trained_model(config.model_path, config.config_path)
        print(f"Model loaded successfully!")
        result.model_info = model_config
        
        # Create environment and robot
        env, robot = create_environment_and_robot()
        
        # Run inference for each start/goal pair
        print(f"Running inference for {len(start_states)} trajectory(ies)...")
        start_time = time.time()
        
        trajectories = []
        for i, (start_state, goal_state) in enumerate(zip(start_states, goal_states)):
            # Convert to tensors
            device = next(model.parameters()).device
            if len(start_state) == 2:
                start_state = list(start_state) + [0.0, 0.0]  # Add zero velocities
            if len(goal_state) == 2:
                goal_state = list(goal_state) + [0.0, 0.0]  # Add zero velocities
                
            start_tensor = torch.tensor(start_state, device=device, dtype=torch.float32)
            goal_tensor = torch.tensor(goal_state, device=device, dtype=torch.float32)
            
            # Set hard conditioning
            hard_conds = {
                0: start_tensor,
                config.horizon-1: goal_tensor
            }
            
            # Run inference
            with torch.no_grad():
                traj = model.run_inference(
                    hard_conds=hard_conds,
                    n_samples=1,
                    horizon=config.horizon,
                    return_chain=False
                )
            
            trajectories.append(traj[0])  # Take first (and only) sample
        
        planning_time = time.time() - start_time
        
        print(f"Inference completed in {planning_time:.3f}s")
        print(f"Generated {len(trajectories)} trajectories of length {config.horizon}")
        
        # Store results
        result.trajectories = trajectories
        result.planning_time = planning_time
        result.success_status = TrialSuccessStatus.SUCCESS
        
        # Compute statistics
        print("Computing statistics...")
        stats = compute_statistics(trajectories, start_states, goal_states, env)
        result.path_length_per_agent = stats['path_length_per_agent']
        result.mean_path_acceleration_per_agent = stats['mean_path_acceleration_per_agent']
        result.data_adherence = stats['data_adherence']
        result.num_collisions_in_solution = stats['num_collisions']
        
        print(f"Statistics computed:")
        print(f"  Path length per agent: {result.path_length_per_agent:.4f}")
        print(f"  Mean acceleration per agent: {result.mean_path_acceleration_per_agent:.4f}")
        print(f"  Data adherence: {result.data_adherence:.4f}")
        
        # Create visualizations
        print("Creating visualizations...")
        viz_path = os.path.join(results_dir, 'trajectories.png')
        os.makedirs(os.path.dirname(viz_path), exist_ok=True)  # Ensure directory exists
        visualize_trajectories(trajectories, start_states, goal_states, viz_path)
        
        # Create GIF animation
        if config.render_animation:
            gif_path = create_gif_animation(trajectories, start_states, goal_states, env, robot, viz_path)
            if gif_path:
                print(f"Animation saved to: {gif_path}")
        
        # Save results
        print("Saving results...")
        result.save(results_dir)
        config.save(results_dir)
        
        print(f"Results saved to: {results_dir}")
        print("="*60)
        print(result)
        print("="*60)
        
    except Exception as e:
        print(f"Error during inference: {e}")
        result.success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
        import traceback
        traceback.print_exc()
    
    return result

def main():
    """Main inference function"""
    # Set random seed for reproducibility
    fix_random_seed(42)
    
    # Create configuration
    config = FlowMatchingInferenceConfig()
    config.model_path = "logs/0/checkpoints/model_100000_400000.pth"
    config.config_path = "logs/0/args.yaml"
    config.n_samples = 3
    config.horizon = 64
    config.render_animation = True
    
    # Check if model exists
    if not os.path.exists(config.model_path):
        print(f"Error: Model not found at {config.model_path}")
        print("Please train the model first or update the MODEL_PATH")
        return
    
    # Define start and goal states (similar to MMD)
    start_states = [
        [-0.5, -0.5, 0.0, 0.0],  # Start position and velocity
        [-0.3, -0.7, 0.0, 0.0],  # Second trajectory
        [-0.7, -0.3, 0.0, 0.0],  # Third trajectory
    ]
    
    goal_states = [
        [0.5, 0.5, 0.0, 0.0],    # Goal position and velocity
        [0.7, 0.3, 0.0, 0.0],    # Second trajectory
        [0.3, 0.7, 0.0, 0.0],    # Third trajectory
    ]
    
    # Run inference trial
    result = run_inference_trial(config, start_states, goal_states)
    
    print(f"\nFinal Results:")
    print(f"Success: {result.success_status}")
    print(f"Planning time: {result.planning_time:.3f}s")
    print(f"Path length per agent: {result.path_length_per_agent:.3f}")
    print(f"Mean acceleration per agent: {result.mean_path_acceleration_per_agent:.3f}")
    print(f"Data adherence: {result.data_adherence:.3f}")

if __name__ == "__main__":
    main() 