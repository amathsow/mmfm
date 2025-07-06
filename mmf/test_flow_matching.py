#!/usr/bin/env python3
"""
Test script for the FlowMatchingModel implementation
"""
import torch
import sys
import os

# Add mmf to path
sys.path.append(os.path.dirname(__file__))

from mmf.trainer.train_loaders import get_model


def test_flow_matching_model():
    """Test basic FlowMatchingModel functionality"""
    print("Testing FlowMatchingModel...")
    
    # Set up basic parameters
    tensor_args = {'device': 'cpu', 'dtype': torch.float32}
    
    # Model parameters
    model_config = {
        'model_class': 'FlowMatchingModel',
        'state_dim': 4,  # [x, y, vx, vy]
        'n_support_points': 32,
        'n_flow_steps': 10,  # Reduced for testing
        'sigma_min': 1e-4,
        'unet_input_dim': 16,  # Reduced for testing
        'dim_mults_option': 0,
        'conditioning_embed_dim': 16,
        'conditioning_type': 'default',
        'self_attention': False,
        'time_emb_dim': 16,
        'use_context': False,
        'tensor_args': tensor_args,
    }
    
    try:
        # Create model
        print("Creating FlowMatchingModel...")
        model = get_model(**model_config)
        print(f"✓ Model created successfully: {type(model)}")
        
        # Test basic forward pass
        print("Testing forward pass...")
        batch_size, horizon, state_dim = 2, 32, 4
        dummy_input = torch.randn(batch_size, horizon, state_dim)
        
        output = model(dummy_input)
        print(f"✓ Forward pass successful. Input shape: {dummy_input.shape}, Output shape: {output.shape}")
        
        # Test inference
        print("Testing inference...")
        hard_conds = {
            0: torch.randn(state_dim),    # Start state
            -1: torch.randn(state_dim)    # Goal state
        }
        
        trajectories = model.run_inference(
            hard_conds=hard_conds,
            n_samples=2,
            horizon=horizon,
            n_flow_steps=5  # Reduced for testing
        )
        print(f"✓ Inference successful. Generated trajectories shape: {trajectories.shape}")
        
        # Test loss computation
        print("Testing loss computation...")
        target_trajs = torch.randn(batch_size, horizon, state_dim)
        loss, info = model.loss(target_trajs)
        print(f"✓ Loss computation successful. Loss: {loss.item():.4f}")
        print(f"  Info: {info}")
        
        print("\n🎉 All tests passed! FlowMatchingModel is working correctly.")
        return True
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_flow_matching_model()
    if success:
        print("\n✅ FlowMatchingModel implementation is ready!")
    else:
        print("\n❌ FlowMatchingModel has issues that need to be fixed.")
        sys.exit(1) 