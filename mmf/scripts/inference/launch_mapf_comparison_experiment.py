"""
Comparison experiment: PP+MPD vs PP+FlowMatching

This script compares Prioritized Planning with two single-agent planners:
- MPD (Motion Policy Diffusion) from MMD
- FlowMatching from MMF

Run from MMFM root: python mmf/scripts/inference/launch_mapf_comparison_experiment.py
"""
# Standard imports.
import os
import sys
import pickle
from datetime import datetime
import time
from math import ceil
from pathlib import Path
import subprocess
import json

import einops
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from einops._torch_specific import allow_ops_in_compiled_graph  # requires einops>=0.6.1
from typing import Tuple, List
import concurrent.futures
import multiprocessing as mp

# Get absolute paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MMFM_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '../../..'))
MMD_ROOT = os.path.join(MMFM_ROOT, 'mmd')
MMF_ROOT = os.path.join(MMFM_ROOT, 'mmf')

# Add MMFM_ROOT to path so both mmd and mmf can be imported
sys.path.insert(0, MMFM_ROOT)

# Project includes.
from mmd.common.experiments import MultiAgentPlanningExperimentConfig
from mmd.common.experiments.experiment_utils import *


def run_mmd_experiment(experiment_config):
    """Run MMD experiment by calling it as a subprocess in the correct directory"""
    
    # Create a temporary Python script that will run in MMD's directory
    temp_script = f"""
import sys
import os

# Change to MMD scripts/inference directory
mmd_inference_dir = '{os.path.join(MMD_ROOT, "scripts", "inference")}'
os.chdir(mmd_inference_dir)

# Add parent directories to path for imports
sys.path.insert(0, '{os.path.join(MMD_ROOT, "scripts")}')  # For relative imports within scripts
sys.path.insert(0, '{MMD_ROOT}')  # For mmd package imports
sys.path.insert(0, '{MMFM_ROOT}')  # For root level imports

# Now we can import - using direct file import since we're in the right directory
import launch_multi_agent_experiment

# Also import the config class
sys.path.insert(0, '{os.path.join(MMD_ROOT, "common")}')
from mmd.common.experiments import MultiAgentPlanningExperimentConfig

# Create experiment config
experiment_config = MultiAgentPlanningExperimentConfig()
experiment_config.num_agents_l = {experiment_config.num_agents_l}
experiment_config.instance_name = '{experiment_config.instance_name}'
experiment_config.stagger_start_time_dt = {experiment_config.stagger_start_time_dt}
experiment_config.multi_agent_planner_class_l = {experiment_config.multi_agent_planner_class_l}
experiment_config.single_agent_planner_class = '{experiment_config.single_agent_planner_class}'
experiment_config.runtime_limit = {experiment_config.runtime_limit}
experiment_config.num_trials_per_combination = {experiment_config.num_trials_per_combination}
experiment_config.render_animation = {experiment_config.render_animation}

# Run the experiment
launch_multi_agent_experiment.run_multi_agent_experiment(experiment_config)
"""
    
    # Run as subprocess with real-time output
    print(f"Starting MMD subprocess...")
    process = subprocess.Popen([sys.executable, '-c', temp_script], 
                             stdout=subprocess.PIPE, 
                             stderr=subprocess.STDOUT,
                             text=True,
                             bufsize=1,
                             cwd=os.path.join(MMD_ROOT, 'scripts', 'inference'))
    
    # Stream output in real-time
    for line in iter(process.stdout.readline, ''):
        if line:
            print(line.rstrip())
    
    # Wait for process to complete
    process.wait()
    
    if process.returncode != 0:
        raise RuntimeError(f"MMD experiment failed with return code {process.returncode}")


if __name__ == "__main__":
    # Check if running in test mode
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='Run quick test with minimal settings')
    args = parser.parse_args()
    
    # General experiment settings
    stagger_start_time_dt = 0
    
    if args.test:
        # Test mode: minimal settings for quick verification
        runtime_limit = 30  # 30 seconds
        num_trials_per_combination = 1  # Just 1 trial
        render_animation = False
        experiment_instance_names = ["EnvEmpty2DRobotPlanarDiskRandom"]  # Just one environment
        single_agent_planners = ["MPD", "FlowMatching"]
        num_agents_test = [3]  # Just 3 agents
        print("🧪 Running in TEST MODE - minimal settings for quick verification")
    else:
        # Full experiment settings
        runtime_limit = 60 * 3  # 3 minutes
        num_trials_per_combination = 10
        render_animation = False
        experiment_instance_names = [
            "EnvEmpty2DRobotPlanarDiskRandom",
            "EnvEmptyNoWait2DRobotPlanarDiskRandom",
            "EnvHighways2DRobotPlanarDiskRandom",
            "EnvConveyor2DRobotPlanarDiskRandom",
            "EnvDropRegion2DRobotPlanarDiskRandom",
        ]
        single_agent_planners = ["MPD", "FlowMatching"]
        num_agents_test = [3, 6, 9, 12, 15, 20]
    
    # For MMF, we can import directly
    from mmf.scripts.inference.launch_multi_agent_experiment import run_multi_agent_experiment
    import mmf.scripts.inference.inference_multi_agent as mmf_inference
    
    # Set MMF trained models directory
    mmf_trained_models_dir = os.path.join(MMFM_ROOT, 'mmf_trained_models')
    mmf_inference.TRAINED_MODELS_DIR = mmf_trained_models_dir
    
    # Run experiments for each single agent planner
    for single_agent_planner in single_agent_planners:
        print(f"\n{'='*80}")
        print(f"Running experiments with PP+{single_agent_planner}")
        print(f"{'='*80}\n")

        # Run experiments for each environment
        for instance_name in experiment_instance_names:
            print(f"\n--- Running {instance_name} with PP+{single_agent_planner} ---")
            
            # Set the torch random seed for reproducibility
            torch.manual_seed(0)
            
            # Create an experiment config
            experiment_config = MultiAgentPlanningExperimentConfig()
            
            # Set the experiment config
            experiment_config.num_agents_l = num_agents_test
            experiment_config.instance_name = instance_name
            experiment_config.stagger_start_time_dt = stagger_start_time_dt
            experiment_config.multi_agent_planner_class_l = ["PP"]  # Only PP for comparison
            experiment_config.single_agent_planner_class = single_agent_planner
            experiment_config.runtime_limit = runtime_limit
            experiment_config.num_trials_per_combination = num_trials_per_combination
            experiment_config.render_animation = render_animation
            
            # Run the experiment
            try:
                if single_agent_planner == "MPD":
                    # Run MMD in subprocess with correct directory
                    print(f"Running MMD from: {os.path.join(MMD_ROOT, 'scripts', 'inference')}")
                    run_mmd_experiment(experiment_config)
                else:  # FlowMatching
                    # Run MMF directly
                    print(f"Running MMF with models from: {mmf_trained_models_dir}")
                    run_multi_agent_experiment(experiment_config)
                    
                print(f"✓ Completed {instance_name} with PP+{single_agent_planner}")
            except Exception as e:
                print(f"✗ Error running {instance_name} with PP+{single_agent_planner}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"\n{'='*80}")
    print("All experiments completed!")
    print(f"{'='*80}\n")
    
    # Collect and aggregate results
    print("\n📊 Collecting results...")
    
    # Results are saved in different locations for MMD and MMF
    mmd_results_dir = os.path.join(MMD_ROOT, 'scripts', 'inference', 'results')
    mmf_results_dir = os.path.join(MMFM_ROOT, 'results')
    
    # Create a combined results directory
    combined_results_dir = os.path.join(MMFM_ROOT, 'comparison_results')
    os.makedirs(combined_results_dir, exist_ok=True)
    
    # Create timestamp for this comparison
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    comparison_file = os.path.join(combined_results_dir, f'comparison_{timestamp}.csv')
    
    print(f"\nResults locations:")
    print(f"  MMD results: {mmd_results_dir}")
    print(f"  MMF results: {mmf_results_dir}")
    print(f"  Combined comparison: {comparison_file}")
    
    # Find the most recent results from each planner
    all_results = []
    
    # Helper function to find CSV files
    def find_recent_csv_files(base_dir, planner_name, hours_back=24):
        csv_files = []
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if file.endswith('aggregated_results_all_agents.csv'):
                    full_path = os.path.join(root, file)
                    # Check if file was created recently (within specified hours)
                    if os.path.exists(full_path):
                        file_time = os.path.getmtime(full_path)
                        current_time = time.time()
                        if current_time - file_time < hours_back * 3600:  # Within specified hours
                            csv_files.append(full_path)
                            # Extract environment name from path for clarity
                            if 'instance_name___' in full_path:
                                env_name = full_path.split('instance_name___')[1].split('/')[0]
                                print(f"  Found {planner_name} results for {env_name}")
                            else:
                                print(f"  Found {planner_name} results: {full_path}")
        return csv_files
    
    # Collect MMD results
    mmd_csv_files = find_recent_csv_files(mmd_results_dir, "MPD")
    
    # Collect MMF results  
    mmf_csv_files = find_recent_csv_files(mmf_results_dir, "FlowMatching")
    
    # Combine all CSV files
    all_csv_files = []
    
    # Process MMD files and add planner label
    for csv_file in mmd_csv_files:
        try:
            df = pd.read_csv(csv_file)
            df['single_agent_planner'] = 'MPD'  # Add planner label
            df['comparison_method'] = 'PP+MPD'  # Add combined label
            # Extract environment from path
            if 'instance_name___' in csv_file:
                env_name = csv_file.split('instance_name___')[1].split('/')[0]
                df['environment'] = env_name
            all_csv_files.append(df)
        except Exception as e:
            print(f"  Warning: Could not read {csv_file}: {e}")
    
    # Process MMF files and add planner label
    for csv_file in mmf_csv_files:
        try:
            df = pd.read_csv(csv_file)
            df['single_agent_planner'] = 'FlowMatching'  # Add planner label
            df['comparison_method'] = 'PP+FlowMatching'  # Add combined label
            # Extract environment from path
            if 'instance_name___' in csv_file:
                env_name = csv_file.split('instance_name___')[1].split('/')[0]
                df['environment'] = env_name
            all_csv_files.append(df)
        except Exception as e:
            print(f"  Warning: Could not read {csv_file}: {e}")
    
    if all_csv_files:
        combined_df = pd.concat(all_csv_files, ignore_index=True)
        combined_df.to_csv(comparison_file, index=False)
        print(f"\n✅ Combined results saved to: {comparison_file}")
        
        # Print summary statistics
        print("\n📈 Summary Statistics:")
        print("="*60)
        
        # Check available columns
        print("\nAvailable columns:", combined_df.columns.tolist()[:10], "...")
        
        # Try to identify the right columns for grouping
        group_cols = []
        if 'comparison_method' in combined_df.columns:
            group_cols.append('comparison_method')
        elif 'single_agent_planner' in combined_df.columns:
            group_cols.append('single_agent_planner')
        
        if 'num_agents' in combined_df.columns:
            group_cols.append('num_agents')
        
        # Compute summary statistics
        if group_cols:
            print(f"\nGrouping by: {group_cols}")
            
            # Check which metric columns are available
            available_metrics = {}
            if 'success_rate' in combined_df.columns:
                available_metrics['success_rate'] = 'mean'
            if 'avg_planning_time' in combined_df.columns:
                available_metrics['avg_planning_time'] = 'mean'
            elif 'planning_time' in combined_df.columns:
                available_metrics['planning_time'] = 'mean'
            if 'avg_num_collisions_in_solution' in combined_df.columns:
                available_metrics['avg_num_collisions_in_solution'] = 'mean'
            elif 'num_collisions_in_solution' in combined_df.columns:
                available_metrics['num_collisions_in_solution'] = 'mean'
            if 'avg_path_length_per_agent' in combined_df.columns:
                available_metrics['avg_path_length_per_agent'] = 'mean'
            elif 'path_length_per_agent' in combined_df.columns:
                available_metrics['path_length_per_agent'] = 'mean'
            
            if available_metrics:
                summary = combined_df.groupby(group_cols).agg(available_metrics).round(3)
                print("\n" + "="*80)
                print("COMPARISON RESULTS: PP+MPD vs PP+FlowMatching")
                print("="*80)
                print(summary.to_string())
                print("="*80)
                
                # Create a side-by-side comparison if both planners are present
                if 'comparison_method' in group_cols:
                    mmd_data = combined_df[combined_df['comparison_method'] == 'PP+MPD']
                    mmf_data = combined_df[combined_df['comparison_method'] == 'PP+FlowMatching']
                    
                    if not mmd_data.empty and not mmf_data.empty:
                        print("\n📊 SIDE-BY-SIDE COMPARISON")
                        print("-"*60)
                        
                        # Get unique environments
                        all_envs = combined_df['environment'].unique() if 'environment' in combined_df.columns else []
                        
                        for env in all_envs:
                            print(f"\n🌍 Environment: {env}")
                            mmd_env = mmd_data[mmd_data['environment'] == env] if 'environment' in mmd_data.columns else pd.DataFrame()
                            mmf_env = mmf_data[mmf_data['environment'] == env] if 'environment' in mmf_data.columns else pd.DataFrame()
                            
                            if not mmd_env.empty and not mmf_env.empty:
                                print(f"  PP+MPD: {len(mmd_env)} trials")
                                print(f"  PP+FlowMatching: {len(mmf_env)} trials")
                    
                    print("\n📈 KEY METRICS COMPARISON")
                    print("-"*60)
                    
                    # Calculate overall statistics for each planner
                    for method in ['PP+MPD', 'PP+FlowMatching']:
                        method_data = combined_df[combined_df['comparison_method'] == method]
                        if not method_data.empty:
                            print(f"\n{method}:")
                            if 'success_rate' in method_data.columns:
                                print(f"  Overall Success Rate: {method_data['success_rate'].mean():.2%}")
                            if 'avg_planning_time' in method_data.columns:
                                print(f"  Avg Planning Time: {method_data['avg_planning_time'].mean():.2f}s")
                            elif 'planning_time' in method_data.columns:
                                print(f"  Avg Planning Time: {method_data['planning_time'].mean():.2f}s")
                            if 'avg_path_length_per_agent' in method_data.columns:
                                print(f"  Avg Path Length: {method_data['avg_path_length_per_agent'].mean():.3f}")
            else:
                print("\nRaw data preview:")
                print(combined_df.head())
        else:
            print("\nCould not find appropriate columns for grouping")
            print("First few rows of data:")
            print(combined_df.head())
    else:
        print("\n⚠️ No recent results found to combine")
        print("  Make sure experiments completed successfully")