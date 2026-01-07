#!/usr/bin/env python3
"""
Single GLIDE trial for hyperparameter tuning.
Reads GLIDE_* environment variables for parameters.
"""
import argparse
import os
import sys
import torch
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from torch_robotics.torch_utils.torch_utils import get_torch_device
from mmf.common import get_start_goal_pos_circle, get_start_goal_pos_random_in_env
from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig
from torch_robotics.environments import *

# Import run_multi_agent_trial
from mmf.scripts.inference.inference_multi_agent import run_multi_agent_trial

device = 'cuda'
device = get_torch_device(device)
tensor_args = {'device': device, 'dtype': torch.float32}


def main():
    parser = argparse.ArgumentParser(description='Run single GLIDE trial for tuning')
    parser.add_argument('--env', type=str, default='EnvConveyor2D', 
                        help='Environment name (e.g., EnvConveyor2D, EnvEmpty2D)')
    parser.add_argument('--agents', type=int, default=20, help='Number of agents')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--formation', type=str, default='circle', 
                        choices=['circle', 'random'], help='Start/goal formation')
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Create test config
    config = MultiAgentPlanningSingleTrialConfig()
    config.num_agents = args.agents
    config.instance_name = f"tune_{args.env}_{args.agents}a_s{args.seed}"
    config.multi_agent_planner_class = "GLIDE"
    config.single_agent_planner_class = "FlowMatching"
    config.stagger_start_time_dt = 0
    config.runtime_limit = 60 * 5  # 5 minutes max
    config.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    config.render_animation = False  # No rendering for tuning
    
    # Environment setup
    config.global_model_ids = [[f'{args.env}-RobotPlanarDisk']]
    config.agent_skeleton_l = [[[0, 0]]] * config.num_agents
    
    # Start/goal positions
    if args.formation == 'circle':
        config.start_state_pos_l, config.goal_state_pos_l = \
            get_start_goal_pos_circle(config.num_agents, 0.8)
    else:
        env_class = eval(args.env)
        config.start_state_pos_l, config.goal_state_pos_l = \
            get_start_goal_pos_random_in_env(
                config.num_agents, env_class, tensor_args,
                margin=0.2, obstacle_margin=0.11
            )
    
    # Print current GLIDE parameters (from env vars)
    print(f"GLIDE Parameters:")
    print(f"  pressure_k = {os.environ.get('GLIDE_PRESSURE_K', '10.0')}")
    print(f"  pressure_lambda = {os.environ.get('GLIDE_PRESSURE_LAMBDA', '0.15')}")
    print(f"  mass_ratio = {os.environ.get('GLIDE_MASS_RATIO', '10.0')}")
    print(f"  collision_factor = {os.environ.get('GLIDE_COLLISION_FACTOR', '2.4')}")
    print(f"  pressure_gamma = {os.environ.get('GLIDE_PRESSURE_GAMMA', '2.5')}")
    print(f"  lookahead = {os.environ.get('GLIDE_LOOKAHEAD', '5')}")
    
    # Run trial
    try:
        run_multi_agent_trial(config)
    except Exception as e:
        print(f"Trial failed: {e}")
        # Print failure markers for parsing
        print("Collisions: -1")
        print("Goals: 0/0")
        print("Success: false")
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

