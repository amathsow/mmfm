"""
MIT License

Copyright (c) 2024 Yorai Shaoul

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
# Standard imports.
import os
import sys
import pickle
from datetime import datetime
import time
from math import ceil
from pathlib import Path

import einops
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from einops._torch_specific import allow_ops_in_compiled_graph  # requires einops>=0.6.1
from typing import Tuple, List
import concurrent.futures
import multiprocessing as mp

# Add MMD to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..', 'mmd'))

# Project includes.
from mmd.common.experiments import MultiAgentPlanningExperimentConfig
from mmd.common.experiments.experiment_utils import *


if __name__ == "__main__":
    # General experiment settings
    stagger_start_time_dt = 0
    runtime_limit = 60 * 3  # 3 minutes
    num_trials_per_combination = 10
    render_animation = False
    experiment_instance_names = [
        "EnvEmpty2DRobotPlanarDiskRandom",
        "EnvHighways2DRobotPlanarDiskRandom",
        "EnvConveyor2DRobotPlanarDiskRandom",
        "EnvDropRegion2DRobotPlanarDiskRandom",
    ]

    # Single agent planners to compare
    single_agent_planners = ["MPD", "FlowMatching"]

    # Run experiments for each single agent planner
    for single_agent_planner in single_agent_planners:
        print(f"\n{'='*80}")
        print(f"Running experiments with PP+{single_agent_planner}")
        print(f"{'='*80}\n")

        # Import the appropriate modules based on the planner
        if single_agent_planner == "MPD":
            # Use MMD's inference module
            import mmd.scripts.inference.inference_multi_agent as inference_module
            from mmd.scripts.inference.launch_multi_agent_experiment import run_multi_agent_experiment
            
            # Set the correct trained models directory for MMD
            mmd_trained_models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..', 'mmd', 'data_trained_models'))
            inference_module.TRAINED_MODELS_DIR = mmd_trained_models_dir
            print(f"Using MMD trained models from: {mmd_trained_models_dir}")
            
        else:  # FlowMatching
            # Use MMF's inference module
            import mmf.scripts.inference.inference_multi_agent as inference_module
            from mmf.scripts.inference.launch_multi_agent_experiment import run_multi_agent_experiment
            print("Using MMF (Flow Matching) planner")

        # Run experiments for each environment
        for instance_name in experiment_instance_names:
            print(f"\n--- Running {instance_name} with PP+{single_agent_planner} ---")
            
            # Set the torch random seed for reproducibility
            torch.manual_seed(0)
            
            # Create an experiment config
            experiment_config = MultiAgentPlanningExperimentConfig()
            
            # Set the experiment config
            experiment_config.num_agents_l = [3, 6, 9, 12, 15, 20]
            experiment_config.instance_name = instance_name
            experiment_config.stagger_start_time_dt = stagger_start_time_dt
            experiment_config.multi_agent_planner_class_l = ["PP"]  # Only PP for comparison
            experiment_config.single_agent_planner_class = single_agent_planner
            experiment_config.runtime_limit = runtime_limit
            experiment_config.num_trials_per_combination = num_trials_per_combination
            experiment_config.render_animation = render_animation
            
            # Run the experiment
            try:
                run_multi_agent_experiment(experiment_config)
                print(f"✓ Completed {instance_name} with PP+{single_agent_planner}")
            except Exception as e:
                print(f"✗ Error running {instance_name} with PP+{single_agent_planner}: {e}")
                continue

    print(f"\n{'='*80}")
    print("All experiments completed!")
    print(f"{'='*80}\n")
    print("Results are saved in the 'results/' directory.")
    print("Each experiment run has its own timestamped subdirectory with aggregated results.")