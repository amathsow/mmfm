"""
Utility functions for loading model parameters and configurations
"""
import yaml
import torch
import os

def load_params_from_yaml(yaml_path):
    """
    Load parameters from a YAML file
    
    Args:
        yaml_path: Path to the YAML configuration file
        
    Returns:
        dict: Loaded parameters
    """
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    
    with open(yaml_path, 'r') as f:
        params = yaml.safe_load(f)
    
    return params

def load_model_checkpoint(checkpoint_path, model=None, device='cuda'):
    """
    Load a model checkpoint
    
    Args:
        checkpoint_path: Path to the checkpoint file
        model: Model instance to load weights into (optional)
        device: Device to load checkpoint on
        
    Returns:
        checkpoint: Loaded checkpoint dictionary
        model: Model with loaded weights (if provided)
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if model is not None:
        # Try to load model state dict
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            # Assume the checkpoint is the state dict itself
            model.load_state_dict(checkpoint)
        
        model.eval()
        return checkpoint, model
    
    return checkpoint 