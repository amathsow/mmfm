"""
Trainer utilities for training flow matching models
"""
import torch
import os
import yaml
import numpy as np
from pathlib import Path


def save_checkpoint(model, optimizer, epoch, step, loss, model_dir):
    """Save model checkpoint"""
    checkpoint_dir = os.path.join(model_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'step': step,
        'loss': loss,
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, f'model_{epoch}_{step}.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Also save as current state
    current_path = os.path.join(checkpoint_dir, 'model_current_state_dict.pth')
    torch.save(model.state_dict(), current_path)
    
    return checkpoint_path


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    epoch = checkpoint.get('epoch', 0)
    step = checkpoint.get('step', 0)
    loss = checkpoint.get('loss', 0.0)
    
    return epoch, step, loss


def save_config(config_dict, model_dir):
    """Save training configuration"""
    config_path = os.path.join(model_dir, 'args.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)
    return config_path


def load_config(config_path):
    """Load training configuration"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_learning_rate(optimizer):
    """Get current learning rate from optimizer"""
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def adjust_learning_rate(optimizer, lr):
    """Adjust learning rate in optimizer"""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def count_parameters(model):
    """Count total and trainable parameters in model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def create_model_directory(results_dir, experiment_name=None):
    """Create model directory structure"""
    if experiment_name:
        model_dir = os.path.join(results_dir, experiment_name)
    else:
        # Find next available directory
        i = 0
        while True:
            model_dir = os.path.join(results_dir, str(i))
            if not os.path.exists(model_dir):
                break
            i += 1
    
    # Create directories
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(os.path.join(model_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(model_dir, 'summaries'), exist_ok=True)
    
    return model_dir


def format_time(seconds):
    """Format seconds into human readable time"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{int(minutes)}m {int(seconds)}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        seconds = seconds % 60
        return f"{int(hours)}h {int(minutes)}m {int(seconds)}s"


def compute_grad_norm(model):
    """Compute gradient norm of model parameters"""
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    return total_norm


def clip_grad_norm(model, max_norm):
    """Clip gradient norm of model parameters"""
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


class EarlyStopper:
    """Early stopping utility"""
    
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
    
    def early_stop(self, val_loss):
        """Check if early stopping should be triggered"""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        
        return self.counter >= self.patience 