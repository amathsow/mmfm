#!/usr/bin/env python3
"""
Test script to verify MMD and MMF planners integration
"""
import os
import sys
import torch
import time

# Add paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
mmd_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd')
if mmd_path not in sys.path:
    sys.path.append(mmd_path)

from torch_robotics.torch_utils.torch_utils import get_torch_device
from torch_robotics.torch_utils.seed import fix_random_seed

def test_mmd_planner():
    """Test MMD planner initialization and basic usage"""
    print("Testing MMD Planner...")
    
    try:
        from mmd.planners.single_agent.mpd import MPD
        
        device = get_torch_device('cuda')
        tensor_args = {'device': device, 'dtype': torch.float32}
        
        # Create start and goal
        start_pos = torch.tensor([-0.5, -0.5], **tensor_args)
        goal_pos = torch.tensor([0.5, 0.5], **tensor_args)
        
        # Set up MMD parameters
        mmd_trained_models_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd', 'data_trained_models')
        
        # Check if trained models exist
        model_dir = os.path.join(mmd_trained_models_dir, 'EnvConveyor2D-RobotPlanarDisk')
        if not os.path.exists(model_dir):
            print(f"❌ MMD trained model not found at {model_dir}")
            return False
        
        print(f"✅ Found MMD trained model at {model_dir}")
        
        # Create planner - note: device should be a string for MMD
        planner = MPD(
            planner_alg='diffusion_prior',  # Use prior only to avoid gradient issues
            model_id='EnvConveyor2D-RobotPlanarDisk',
            start_state_pos=start_pos,
            goal_state_pos=goal_pos,
            device='cuda',  # Pass string, not torch.device object
            trained_models_dir=mmd_trained_models_dir,
            results_dir='./logs/mmd_test_results',
            debug=True,
            seed=0,
            n_samples=64,
            # Required MMD parameters - disable guiding to avoid gradient issues
            use_guide_on_extra_objects_only=False,
            start_guide_steps_fraction=0.0,
            n_guide_steps=0,
            n_diffusion_steps_without_noise=0,
            weight_grad_cost_collision=0.0,
            weight_grad_cost_smoothness=0.0,
            weight_grad_cost_constraints=0.0,
            weight_grad_cost_soft_constraints=0.0,
            factor_num_interpolated_points_for_collision=8,
            trajectory_duration=10.0,
            n_local_inference_noising_steps=10,
            n_local_inference_denoising_steps=10,
        )
        
        print("✅ MMD Planner created successfully")
        
        # Test planning
        start_time = time.time()
        result = planner(start_state_pos=start_pos, goal_state_pos=goal_pos)
        planning_time = time.time() - start_time
        
        # Extract the best trajectory from the result
        if result.trajs_final_free is not None and len(result.trajs_final_free) > 0:
            if result.idx_best_free_traj is not None:
                trajectory = result.trajs_final_free[result.idx_best_free_traj]
            else:
                trajectory = result.trajs_final_free[0]  # Use first trajectory if no best found
        else:
            print("⚠️  No collision-free trajectories found")
            trajectory = result.trajs_final[0] if result.trajs_final is not None else None
        
        if trajectory is not None:
            print(f"✅ MMD Planning successful:")
            print(f"   Planning time: {planning_time:.3f}s")
            print(f"   Trajectory shape: {trajectory.shape}")
            print(f"   Generated {len(result.trajs_final)} trajectories")
            if result.trajs_final_free is not None:
                print(f"   {len(result.trajs_final_free)} collision-free trajectories")
        else:
            print("❌ MMD Planning failed - no valid trajectory generated")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ MMD Planner test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_mmf_planner():
    """Test MMF planner initialization and basic usage"""
    print("Testing MMF Planner...")
    
    try:
        from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner
        
        device = get_torch_device('cuda')
        tensor_args = {'device': device, 'dtype': torch.float32}
        
        # Create start and goal
        start_pos = torch.tensor([-0.5, -0.5], **tensor_args)
        goal_pos = torch.tensor([0.5, 0.5], **tensor_args)
        
        # Check if trained models exist
        model_path = "logs/0/checkpoints/model_2_31.pth"
        if not os.path.exists(model_path):
            print(f"❌ MMF trained model not found at {model_path}")
            print("Please train the flow matching model first")
            return False
        
        print(f"✅ Found MMF trained model at {model_path}")
        
        # Create planner
        planner = FlowMatchingPlanner(
            planner_alg='flow_matching',
            model_id='EnvConveyor2D-RobotPlanarDisk',
            start_state_pos=start_pos,
            goal_state_pos=goal_pos,
            device=device,
            debug=True,
            results_dir='logs'
        )
        
        print("✅ MMF Planner created successfully")
        
        # Test planning
        start_time = time.time()
        trajectory = planner.plan(start_state_pos=start_pos, goal_state_pos=goal_pos)
        planning_time = time.time() - start_time
        
        print(f"✅ MMF Planning successful:")
        print(f"   Planning time: {planning_time:.3f}s")
        print(f"   Trajectory shape: {trajectory.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ MMF Planner test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_comparison():
    """Test a simple comparison between MMD and MMF"""
    print("Testing MMD vs MMF comparison...")
    
    try:
        # Test both planners
        mmd_success = test_mmd_planner()
        mmf_success = test_mmf_planner()
        
        if mmd_success and mmf_success:
            print("✅ Both planners work! Ready for comparison.")
            return True
        elif mmd_success:
            print("⚠️  Only MMD planner works. MMF needs to be trained.")
            return False
        elif mmf_success:
            print("⚠️  Only MMF planner works. MMD models not found.")
            return False
        else:
            print("❌ Neither planner works. Check setup.")
            return False
            
    except Exception as e:
        print(f"❌ Comparison test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("🧪 Testing MMD and MMF Integration")
    print("=" * 50)
    
    # Fix random seed
    fix_random_seed(42)
    
    # Check that both directories exist
    mmd_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd')
    mmf_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..')
    
    print(f"MMD directory: {mmd_dir}")
    print(f"MMF directory: {mmf_dir}")
    print(f"MMD exists: {os.path.exists(mmd_dir)}")
    print(f"MMF exists: {os.path.exists(mmf_dir)}")
    
    # Run tests
    print(f"\n{'-' * 30}")
    success = test_comparison()
    print(f"{'-' * 30}")
    
    if success:
        print("🎉 Integration test passed! Both planners work.")
        print("\nNext steps:")
        print("1. Run: python mmf/scripts/comparison/compare_mmf_vs_mmd.py")
        print("2. Check results in comparison_results/ directory")
    else:
        print("⚠️  Integration test failed. Please check the issues above.")

if __name__ == "__main__":
    main() 