"""
Summary utilities for training flow matching models
"""
import torch
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class SummaryTrajectoryGeneration:
    """Summary for trajectory generation training"""
    
    @staticmethod
    def write_summary(model, train_dataloader, val_dataloader, 
                     train_subset, val_subset, 
                     model_dir, step, epoch, 
                     loss_dict, **kwargs):
        """
        Write training summary with trajectory generation examples
        
        Args:
            model: Trained model
            train_dataloader: Training dataloader
            val_dataloader: Validation dataloader
            train_subset: Training subset
            val_subset: Validation subset
            model_dir: Model directory
            step: Training step
            epoch: Training epoch
            loss_dict: Loss dictionary
            **kwargs: Additional arguments
        """
        # Create summary directory
        summary_dir = os.path.join(model_dir, 'summaries')
        os.makedirs(summary_dir, exist_ok=True)
        
        # Write loss summary
        loss_file = os.path.join(summary_dir, f'loss_step_{step}.txt')
        with open(loss_file, 'w') as f:
            f.write(f"Step: {step}\n")
            f.write(f"Epoch: {epoch}\n")
            for key, value in loss_dict.items():
                f.write(f"{key}: {value:.6f}\n")
        
        # Generate sample trajectories
        try:
            _generate_sample_trajectories(model, val_dataloader, summary_dir, step)
        except Exception as e:
            print(f"Warning: Could not generate sample trajectories: {e}")
        
        # Print progress
        print(f"📊 Step {step}: Loss = {loss_dict.get('flow_matching_loss', 0.0):.6f}")


def _generate_sample_trajectories(model, val_dataloader, summary_dir, step):
    """Generate sample trajectories for visualization"""
    model.eval()
    
    # Get a batch of validation data
    val_batch = next(iter(val_dataloader))
    trajectories = val_batch['trajectory']
    
    # Get a few samples
    n_samples = min(4, trajectories.shape[0])
    sample_trajectories = trajectories[:n_samples]
    
    # Generate trajectories with the model
    with torch.no_grad():
        # Extract start and goal states
        start_states = sample_trajectories[:, 0]  # First timestep
        goal_states = sample_trajectories[:, -1]  # Last timestep
        
        # Create hard conditioning
        horizon = sample_trajectories.shape[1]
        hard_conds = {}
        for i in range(n_samples):
            # Create separate conditioning for each sample
            hard_conds_i = {
                0: start_states[i],      # Start state
                horizon-1: goal_states[i] # Goal state
            }
            
            # Generate trajectory
            generated_traj = model.run_inference(
                hard_conds=hard_conds_i,
                n_samples=1,
                horizon=horizon,
                return_chain=False
            )
            
            if i == 0:
                generated_trajectories = generated_traj
            else:
                generated_trajectories = torch.cat([generated_trajectories, generated_traj], dim=0)
    
    # Plot trajectories
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Flow Matching Trajectory Generation - Step {step}', fontsize=16)
    
    for i in range(n_samples):
        row = i // 2
        col = i % 2
        ax = axes[row, col]
        
        # Plot ground truth trajectory
        gt_traj = sample_trajectories[i, :, :2].cpu().numpy()  # Position only
        ax.plot(gt_traj[:, 0], gt_traj[:, 1], 'b-', linewidth=2, label='Ground Truth', alpha=0.8)
        
        # Plot generated trajectory
        gen_traj = generated_trajectories[i, :, :2].cpu().numpy()  # Position only
        ax.plot(gen_traj[:, 0], gen_traj[:, 1], 'r--', linewidth=2, label='Generated', alpha=0.8)
        
        # Plot start and goal points
        ax.plot(gt_traj[0, 0], gt_traj[0, 1], 'go', markersize=8, label='Start')
        ax.plot(gt_traj[-1, 0], gt_traj[-1, 1], 'ro', markersize=8, label='Goal')
        
        ax.set_title(f'Trajectory {i+1}')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    # Save plot
    plot_path = os.path.join(summary_dir, f'trajectories_step_{step}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save trajectory data
    data_path = os.path.join(summary_dir, f'trajectory_data_step_{step}.npz')
    np.savez(data_path,
             ground_truth=sample_trajectories.cpu().numpy(),
             generated=generated_trajectories.cpu().numpy(),
             step=step)
    
    model.train()


class SummaryLogger:
    """Logger for training metrics"""
    
    def __init__(self, log_dir):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.metrics = {
            'step': [],
            'epoch': [],
            'loss': [],
            'lr': [],
            'grad_norm': []
        }
    
    def log_metrics(self, step, epoch, loss, lr=None, grad_norm=None):
        """Log training metrics"""
        self.metrics['step'].append(step)
        self.metrics['epoch'].append(epoch)
        self.metrics['loss'].append(loss)
        self.metrics['lr'].append(lr)
        self.metrics['grad_norm'].append(grad_norm)
        
        # Write to file
        log_file = os.path.join(self.log_dir, 'training_log.txt')
        with open(log_file, 'a') as f:
            f.write(f"Step: {step}, Epoch: {epoch}, Loss: {loss:.6f}")
            if lr is not None:
                f.write(f", LR: {lr:.6f}")
            if grad_norm is not None:
                f.write(f", Grad Norm: {grad_norm:.6f}")
            f.write('\n')
    
    def plot_metrics(self):
        """Plot training metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Loss plot
        axes[0, 0].plot(self.metrics['step'], self.metrics['loss'])
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Learning rate plot
        if any(lr is not None for lr in self.metrics['lr']):
            axes[0, 1].plot(self.metrics['step'], self.metrics['lr'])
            axes[0, 1].set_title('Learning Rate')
            axes[0, 1].set_xlabel('Step')
            axes[0, 1].set_ylabel('LR')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Gradient norm plot
        if any(gn is not None for gn in self.metrics['grad_norm']):
            axes[1, 0].plot(self.metrics['step'], self.metrics['grad_norm'])
            axes[1, 0].set_title('Gradient Norm')
            axes[1, 0].set_xlabel('Step')
            axes[1, 0].set_ylabel('Grad Norm')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Step vs Epoch plot
        axes[1, 1].plot(self.metrics['step'], self.metrics['epoch'])
        axes[1, 1].set_title('Training Progress')
        axes[1, 1].set_xlabel('Step')
        axes[1, 1].set_ylabel('Epoch')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(self.log_dir, 'training_metrics.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def save_metrics(self):
        """Save metrics to file"""
        metrics_path = os.path.join(self.log_dir, 'metrics.npz')
        np.savez(metrics_path, **self.metrics) 