"""
Quick Test Script: GLIDE vs GLIDE-MPC Comparison

Usage:
    python test_glide_mpc.py

This script runs both GLIDE and GLIDE-MPC on the same scenario for easy comparison.
"""

import os
import sys
import torch
from datetime import datetime

# Import from mmf
from mmf.scripts.inference.inference_multi_agent import run_multi_agent_trial
from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig
from mmf.common import get_start_goal_pos_circle
from torch_robotics.torch_utils.torch_utils import get_torch_device

# Colors
CYAN = '\033[96m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'

def main():
    # Setup
    device = get_torch_device('cuda')
    tensor_args = {'device': device, 'dtype': torch.float32}

    print(f"\n{CYAN}{'='*80}{RESET}")
    print(f"{CYAN}GLIDE vs GLIDE-MPC Comparison Test{RESET}")
    print(f"{CYAN}{'='*80}{RESET}\n")

    # Test scenarios
    scenarios = [
        {"name": "Easy (4 agents)", "num_agents": 4, "radius": 0.8},
        {"name": "Medium (8 agents)", "num_agents": 8, "radius": 0.8},
    ]

    for scenario in scenarios:
        print(f"\n{CYAN}{'='*80}{RESET}")
        print(f"{CYAN}Scenario: {scenario['name']}{RESET}")
        print(f"{CYAN}{'='*80}{RESET}\n")

        # Create config
        test_config = MultiAgentPlanningSingleTrialConfig()
        test_config.num_agents = scenario["num_agents"]
        test_config.instance_name = f"test_{scenario['num_agents']}_agents"
        test_config.single_agent_planner_class = "FlowMatching"
        test_config.stagger_start_time_dt = 0
        test_config.runtime_limit = 60 * 10
        test_config.render_animation = False  # Speed up testing
        test_config.generate_paper_figures = False

        # Environment
        test_config.global_model_ids = [['EnvEmpty2D-RobotPlanarDisk']]
        test_config.agent_skeleton_l = [[[0, 0]]] * test_config.num_agents

        # Generate starts/goals (deterministic)
        torch.manual_seed(42)
        test_config.start_state_pos_l, test_config.goal_state_pos_l = \
            get_start_goal_pos_circle(test_config.num_agents, scenario["radius"])

        print("Starts:", [f"({s[0]:.2f}, {s[1]:.2f})" for s in test_config.start_state_pos_l])
        print("Goals:", [f"({g[0]:.2f}, {g[1]:.2f})" for g in test_config.goal_state_pos_l])
        print()

        results = {}

        # Test GLIDE
        for planner_name in ["GLIDE", "GLIDE-MPC"]:
            print(f"{CYAN}--- Testing {planner_name} ---{RESET}")

            test_config.multi_agent_planner_class = planner_name
            test_config.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

            try:
                run_multi_agent_trial(test_config)
                print(f"{GREEN}{planner_name} completed successfully!{RESET}\n")
            except Exception as e:
                print(f"{YELLOW}Warning: {planner_name} failed with error: {e}{RESET}\n")

    print(f"\n{CYAN}{'='*80}{RESET}")
    print(f"{GREEN}Testing Complete!{RESET}")
    print(f"{CYAN}{'='*80}{RESET}\n")
    print("Check the results/ directory for outputs and visualizations.")
    print("Compare planning times, collisions, and success rates between GLIDE and GLIDE-MPC.")
    print()

if __name__ == '__main__':
    main()
