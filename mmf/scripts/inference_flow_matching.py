#!/usr/bin/env python3
"""
Flow Matching Model Inference Script
Similar to MMD inference but adapted for flow matching
"""
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.trainer.train_loaders import get_dataset, get_model
from mmf.utils.loading import load_params_from_yaml
from torch_robotics.torch_utils.torch_utils import get_torch_device
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
from torch_robotics.environments.env_conveyor_2d import EnvConveyor2D
from torch_robotics.trajectory.utils import interpolate_traj_via_points
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer

def load_trained_model(model_path, config_path=None):
    """
    Load a trained flow matching model
    
    Args:
        model_path: Path to the trained model checkpoint
        config_path: Path to the training configuration (optional)
        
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
    
    # Load trained weights
    checkpoint = torch.load(model_path, map_location=device)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    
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

def run_inference_single_trajectory(model, start_state, goal_state, n_samples=1, 
                                   horizon=64, visualize=True, save_path=None):
    """
    Run inference to generate a single trajectory
    
    Args:
        model: Trained FlowMatchingModel
        start_state: Start state [x, y, vx, vy] or [x, y]
        goal_state: Goal state [x, y, vx, vy] or [x, y]
        n_samples: Number of trajectory samples to generate
        horizon: Trajectory length
        visualize: Whether to create visualization
        save_path: Path to save visualization
        
    Returns:
        trajectories: Generated trajectories [n_samples, horizon, state_dim]
    """
    device = next(model.parameters()).device
    
    # Convert states to tensors
    if len(start_state) == 2:
        start_state = list(start_state) + [0.0, 0.0]  # Add zero velocities
    if len(goal_state) == 2:
        goal_state = list(goal_state) + [0.0, 0.0]  # Add zero velocities
        
    start_state = torch.tensor(start_state, device=device, dtype=torch.float32)
    goal_state = torch.tensor(goal_state, device=device, dtype=torch.float32)
    
    # Set hard conditioning (start and goal states)
    hard_conds = {
        0: start_state,  # First waypoint
        horizon-1: goal_state  # Last waypoint
    }
    
    print(f"Generating {n_samples} trajectory(ies)...")
    print(f"Start state: {start_state}")
    print(f"Goal state: {goal_state}")
    print(f"Horizon: {horizon}")
    
    # Run inference
    with torch.no_grad():
        trajectories = model.run_inference(
            hard_conds=hard_conds,
            n_samples=n_samples,
            horizon=horizon,
            return_chain=False
        )
    
    print(f"Generated trajectories shape: {trajectories.shape}")
    
    # Visualize if requested
    if visualize:
        visualize_trajectories(trajectories, start_state, goal_state, save_path)
    
    return trajectories

def visualize_trajectories(trajectories, start_state, goal_state, save_path=None):
    """
    Visualize generated trajectories
    
    Args:
        trajectories: Generated trajectories [n_samples, horizon, state_dim]
        start_state: Start state
        goal_state: Goal state  
        save_path: Path to save visualization
    """
    # Convert to numpy for plotting
    trajectories_np = trajectories.cpu().numpy()
    start_np = start_state.cpu().numpy()
    goal_np = goal_state.cpu().numpy()
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot trajectories in position space
    ax = axes[0, 0]
    for i in range(trajectories_np.shape[0]):
        traj = trajectories_np[i]
        ax.plot(traj[:, 0], traj[:, 1], 'b-', alpha=0.7, label=f'Trajectory {i+1}' if i == 0 else '')
    
    # Plot start and goal
    ax.plot(start_np[0], start_np[1], 'go', markersize=10, label='Start')
    ax.plot(goal_np[0], goal_np[1], 'ro', markersize=10, label='Goal')
    
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Generated Trajectories - Position')
    ax.legend()
    ax.grid(True)
    ax.axis('equal')
    
    # Plot position over time
    ax = axes[0, 1]
    time_steps = np.arange(trajectories_np.shape[1])
    for i in range(trajectories_np.shape[0]):
        traj = trajectories_np[i]
        ax.plot(time_steps, traj[:, 0], 'b-', alpha=0.7, label=f'X {i+1}' if i == 0 else '')
        ax.plot(time_steps, traj[:, 1], 'r-', alpha=0.7, label=f'Y {i+1}' if i == 0 else '')
    
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Position')
    ax.set_title('Position vs Time')
    ax.legend()
    ax.grid(True)
    
    # Plot velocity over time
    ax = axes[1, 0]
    for i in range(trajectories_np.shape[0]):
        traj = trajectories_np[i]
        ax.plot(time_steps, traj[:, 2], 'b-', alpha=0.7, label=f'Vx {i+1}' if i == 0 else '')
        ax.plot(time_steps, traj[:, 3], 'r-', alpha=0.7, label=f'Vy {i+1}' if i == 0 else '')
    
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Velocity')
    ax.set_title('Velocity vs Time')
    ax.legend()
    ax.grid(True)
    
    # Plot speed over time
    ax = axes[1, 1]
    for i in range(trajectories_np.shape[0]):
        traj = trajectories_np[i]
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
    
    plt.show()

def main():
    """Main inference function"""
    # Set random seed for reproducibility
    fix_random_seed(42)
    
    # Configuration
    MODEL_PATH = "logs/0/checkpoints/model_2_31.pth"  # Path to your trained model
    CONFIG_PATH = "logs/0/args.yaml"  # Path to training config
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Please train the model first or update the MODEL_PATH")
        return
    
    # Load trained model
    print("Loading trained model...")
    model, config = load_trained_model(MODEL_PATH, CONFIG_PATH)
    print(f"Model loaded successfully!")
    print(f"Model configuration: {config}")
    
    # Create environment and robot
    env, robot = create_environment_and_robot()
    
    # Define start and goal states
    # Format: [x, y, vx, vy] or [x, y] (velocities will be set to 0)
    start_state = [-0.5, -0.5, 0.0, 0.0]  # Start position and velocity
    goal_state = [0.5, 0.5, 0.0, 0.0]     # Goal position and velocity
    
    # Run inference
    print("\n" + "="*50)
    print("Running Flow Matching Inference")
    print("="*50)
    
    trajectories = run_inference_single_trajectory(
        model=model,
        start_state=start_state,
        goal_state=goal_state,
        n_samples=3,  # Generate 3 trajectory samples
        horizon=64,   # Trajectory length
        visualize=True,
        save_path="flow_matching_trajectories.png"
    )
    
    print(f"\nInference completed successfully!")
    print(f"Generated {trajectories.shape[0]} trajectories of length {trajectories.shape[1]}")
    
    # Print some statistics
    print("\nTrajectory Statistics:")
    for i in range(trajectories.shape[0]):
        traj = trajectories[i].cpu().numpy()
        
        # Path length
        path_length = np.sum(np.sqrt(np.sum(np.diff(traj[:, :2], axis=0)**2, axis=1)))
        
        # Average speed
        speeds = np.sqrt(traj[:, 2]**2 + traj[:, 3]**2)
        avg_speed = np.mean(speeds)
        
        print(f"  Trajectory {i+1}: Path length = {path_length:.3f}, Avg speed = {avg_speed:.3f}")

if __name__ == "__main__":
    main() 