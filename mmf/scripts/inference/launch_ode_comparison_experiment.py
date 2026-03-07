"""
ODE Solver Comparison Experiment (GLIDE):

Compare different ODE integration methods for the Flow Matching single-agent planner
used within GLIDE across multiple environments and agent counts.

ODE solvers tested:
  - 'euler'  : Euler method (fast, low accuracy)
  - 'kar'    : Kinematically-Anchored Residual (KAR) - novel adaptive solver
  - 'rk4'    : Runge-Kutta 4th order (balanced accuracy/speed)
  - 'rkf45'  : Runge-Kutta-Fehlberg (high accuracy)

Run from MMFM root:
  python mmf/scripts/inference/launch_ode_comparison_experiment.py
  python mmf/scripts/inference/launch_ode_comparison_experiment.py --test
  python mmf/scripts/inference/launch_ode_comparison_experiment.py --solvers euler,kar
  python mmf/scripts/inference/launch_ode_comparison_experiment.py --agents 5,10,20
"""

import os
import sys
import copy
import time
import importlib.util
from datetime import datetime
from pathlib import Path

# Absolute paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MMFM_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '../../..'))
MMF_ROOT = os.path.join(MMFM_ROOT, 'mmf')
MMD_ROOT = os.path.join(MMFM_ROOT, 'mmd')

sys.path.insert(0, MMFM_ROOT)
sys.path.insert(0, MMD_ROOT)
sys.path.insert(0, MMF_ROOT)

from mmd.common.experiments import MultiAgentPlanningExperimentConfig


def _load_module_from_path(module_name, file_path, extra_sys_path=None):
    if extra_sys_path:
        for p in extra_sys_path:
            if p not in sys.path:
                sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _run_with_cwd(cwd, func, *args, **kwargs):
    prev_cwd = os.getcwd()
    try:
        os.chdir(cwd)
        return func(*args, **kwargs)
    finally:
        os.chdir(prev_cwd)


def _set_trial_seed(num_agents, trial_idx):
    seed = num_agents * 1000 + trial_idx
    try:
        import torch
        import numpy as np
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    return seed


def run_ode_comparison(
    ode_solvers,
    experiment_instance_names,
    num_agents_test,
    num_trials_per_combination,
    runtime_limit,
    render_animation,
    stagger_start_time_dt,
    gpu_id=0,
):
    """
    Run GLIDE with each ODE solver across all environments and agent counts.
    Returns a dict: {solver: {instance_name: experiment_config}} for result collection.
    """
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    # Load inference module once
    mmf_inference_dir = os.path.join(MMFM_ROOT, 'mmf', 'scripts', 'inference')
    mmf_inference_path = os.path.join(mmf_inference_dir, 'inference_multi_agent.py')
    mmf_module = _load_module_from_path(
        'mmf_inference_multi_agent',
        mmf_inference_path,
        extra_sys_path=[mmf_inference_dir, os.path.join(MMFM_ROOT, 'mmf', 'scripts'), MMF_ROOT, MMFM_ROOT],
    )
    run_mmf_trial = mmf_module.run_multi_agent_trial

    # Import MMFParams for monkey-patching the sampling method
    from mmf.config.mmf_params import MMFParams

    # Import MMF experiment infrastructure
    from mmf.common.experiments import MultiAgentPlanningExperimentConfig as MMFExperimentConfig
    from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig as MMFTrialConfig
    from mmf.common.experiments.experiment_utils import combine_and_save_results_for_experiment as combine_mmf_results
    from mmf.common import get_start_goal_pos_circle, get_start_goal_pos_random_in_env
    from torch_robotics.environments.env_highways_2d import EnvHighways2D
    from torch_robotics.environments.env_drop_region_2d import EnvDropRegion2D
    import torch
    _tensor_args = {'dtype': torch.float32, 'device': 'cuda'}

    # Circle formation: instance name = model ID, matching inference_multi_agent.py convention
    ENV_MODEL_MAP = {
        'EnvEmpty2D-RobotPlanarDisk':      [['EnvEmpty2D-RobotPlanarDisk']],
        'EnvHighways2D-RobotPlanarDisk':   [['EnvHighways2D-RobotPlanarDisk']],
        'EnvConveyor2D-RobotPlanarDisk':   [['EnvConveyor2D-RobotPlanarDisk']],
        'EnvDropRegion2D-RobotPlanarDisk': [['EnvDropRegion2D-RobotPlanarDisk']],
    }
    # Environments where circle placement works (open space at radius 0.8)
    CIRCLE_ENVS = {'EnvEmpty2D-RobotPlanarDisk', 'EnvConveyor2D-RobotPlanarDisk'}
    # Environments with interior obstacles — must use random collision-free placement (matching MMD convention)
    ENV_CLASS_MAP = {
        'EnvHighways2D-RobotPlanarDisk':   EnvHighways2D,
        'EnvDropRegion2D-RobotPlanarDisk': EnvDropRegion2D,
    }
    CIRCLE_RADIUS = 0.8

    base_time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    solver_experiment_configs = {}  # solver -> {instance_name -> experiment_config}

    for solver in ode_solvers:
        print(f"\n{'='*70}")
        print(f"  ODE Solver: {solver.upper()}")
        print(f"{'='*70}")

        # Unique time_str per solver so results go to separate directories
        solver_time_str = f"{solver}_{base_time_str}"

        # Monkey-patch sampling method — read lazily inside run_multi_agent_trial
        original_sampling_method = MMFParams.sampling_method
        MMFParams.sampling_method = solver
        print(f"  [Patched] MMFParams.sampling_method = '{MMFParams.sampling_method}'")

        solver_experiment_configs[solver] = {}

        for instance_name in experiment_instance_names:
            print(f"\n  Environment: {instance_name}")

            experiment_config = MMFExperimentConfig()
            experiment_config.time_str = solver_time_str
            experiment_config.num_agents_l = num_agents_test
            experiment_config.instance_name = instance_name
            experiment_config.stagger_start_time_dt = stagger_start_time_dt
            experiment_config.multi_agent_planner_class_l = ['GLIDE']
            experiment_config.single_agent_planner_class = 'FlowMatching'
            experiment_config.runtime_limit = runtime_limit
            experiment_config.num_trials_per_combination = num_trials_per_combination
            experiment_config.render_animation = render_animation

            for num_agents in num_agents_test:
                for trial_idx in range(num_trials_per_combination):
                    _set_trial_seed(num_agents, trial_idx)
                    global_model_ids = ENV_MODEL_MAP[instance_name]
                    agent_skeleton_l = [[[0, 0]]] * num_agents
                    if instance_name in CIRCLE_ENVS:
                        start_state_pos_l, goal_state_pos_l = get_start_goal_pos_circle(num_agents, CIRCLE_RADIUS)
                    else:
                        env_class = ENV_CLASS_MAP[instance_name]
                        start_state_pos_l, goal_state_pos_l = get_start_goal_pos_random_in_env(
                            num_agents=num_agents,
                            env_class=env_class,
                            tensor_args=_tensor_args,
                            margin=0.15,
                        )

                    trial_config = MMFTrialConfig()
                    trial_config.time_str = solver_time_str
                    trial_config.trial_number = trial_idx
                    trial_config.num_agents = num_agents
                    trial_config.stagger_start_time_dt = stagger_start_time_dt
                    trial_config.multi_agent_planner_class = 'GLIDE'
                    trial_config.single_agent_planner_class = 'FlowMatching'
                    trial_config.instance_name = instance_name
                    trial_config.runtime_limit = runtime_limit
                    trial_config.render_animation = render_animation
                    trial_config.start_state_pos_l = [s.clone() for s in start_state_pos_l]
                    trial_config.goal_state_pos_l = [g.clone() for g in goal_state_pos_l]
                    trial_config.global_model_ids = copy.deepcopy(global_model_ids)
                    trial_config.agent_skeleton_l = copy.deepcopy(agent_skeleton_l)

                    print(f"    [GLIDE/{solver}] {instance_name} | N={num_agents} | trial={trial_idx}")
                    try:
                        _run_with_cwd(MMFM_ROOT, run_mmf_trial, trial_config)
                    except Exception as e:
                        print(f"    ERROR: {e}")

            # Aggregate this solver+env
            try:
                _run_with_cwd(MMFM_ROOT, combine_mmf_results, experiment_config)
                print(f"  ✓ Aggregated: {solver}/{instance_name}")
            except Exception as e:
                print(f"  ✗ Aggregation failed for {solver}/{instance_name}: {e}")

            solver_experiment_configs[solver][instance_name] = experiment_config

        # Restore original sampling method
        MMFParams.sampling_method = original_sampling_method

    return solver_experiment_configs


def collect_and_combine_results(solver_experiment_configs, hours_back=2):
    """Read per-solver aggregated CSVs and combine into a single comparison CSV."""
    import pandas as pd

    mmf_results_dir = os.path.join(MMFM_ROOT, 'results')
    combined_results_dir = os.path.join(MMFM_ROOT, 'ode_comparison_results')
    os.makedirs(combined_results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    comparison_file = os.path.join(combined_results_dir, f'ode_comparison_{timestamp}.csv')

    all_dfs = []

    for solver, env_configs in solver_experiment_configs.items():
        for instance_name, experiment_config in env_configs.items():
            solver_time_str = experiment_config.time_str
            # Path: results/{time_str}/instance_name___{instance_name}/aggregated_results_all_agents.csv
            csv_path = os.path.join(
                mmf_results_dir,
                solver_time_str,
                f'instance_name___{instance_name}',
                'aggregated_results_all_agents.csv',
            )
            if not os.path.exists(csv_path):
                print(f"  Warning: No results found for {solver}/{instance_name} at {csv_path}")
                continue
            try:
                df = pd.read_csv(csv_path)
                df['solver'] = solver
                df['environment'] = instance_name
                all_dfs.append(df)
                print(f"  Loaded: {solver}/{instance_name} ({len(df)} rows)")
            except Exception as e:
                print(f"  Warning: Could not read {csv_path}: {e}")

    if not all_dfs:
        print("\n⚠️  No results found to combine.")
        return

    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv(comparison_file, index=False)
    print(f"\n✅ Combined results saved to: {comparison_file}")

    # Print summary table
    print("\n" + "=" * 80)
    print("ODE SOLVER COMPARISON — SUMMARY")
    print("=" * 80)

    # Key metrics: success_rate, avg_planning_time, avg_path_length_per_agent
    metric_cols = [c for c in ['success_rate', 'avg_planning_time', 'avg_path_length_per_agent',
                                'avg_num_collisions_in_solution']
                   if c in combined_df.columns]

    if not metric_cols:
        print("Available columns:", combined_df.columns.tolist())
        print(combined_df.head())
        return

    group_cols = ['solver']
    if 'num_agents' in combined_df.columns:
        group_cols.append('num_agents')

    summary = combined_df.groupby(group_cols)[metric_cols].mean().round(4)
    print(summary.to_string())
    print("=" * 80)
    print(f"\nFull results: {comparison_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='ODE Solver Comparison for GLIDE')
    parser.add_argument('--test', action='store_true',
                        help='Quick test: 1 trial, fewer agents, 2 solvers')
    parser.add_argument('--solvers', type=str, default=None,
                        help='Comma-separated solvers (default: euler,kar,rk4,rkf45)')
    parser.add_argument('--agents', type=str, default=None,
                        help='Comma-separated agent counts (e.g., "5,10,20")')
    parser.add_argument('--envs', type=str, default=None,
                        help='Comma-separated environment names')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU ID to use (default: 0)')
    args = parser.parse_args()

    stagger_start_time_dt = 0

    # Same model IDs as inference_multi_agent.py, circle formation (radius 0.8).
    ALL_ENVS = [
        'EnvEmpty2D-RobotPlanarDisk',
        'EnvHighways2D-RobotPlanarDisk',
        'EnvConveyor2D-RobotPlanarDisk', 
        'EnvDropRegion2D-RobotPlanarDisk',
    ]

    if args.test:
        ode_solvers = ['euler', 'rk4']
        experiment_instance_names = ALL_ENVS
        num_agents_test = [5, 10]
        num_trials_per_combination = 1
        runtime_limit = 60 * 5   # 5 minutes
        render_animation = False
        print("=" * 60)
        print("    TEST MODE — Quick verification")
        print(f"  Solvers: {ode_solvers}")
        print(f"  Environments: {experiment_instance_names}")
        print(f"  Agents: {num_agents_test}")
        print(f"  Trials: {num_trials_per_combination}")
        print("=" * 60)
    else:
        ode_solvers = ['euler', 'rk4', 'rkf45']
        experiment_instance_names = ALL_ENVS
        num_agents_test = [5, 10, 15, 20, 25]
        num_trials_per_combination = 5
        runtime_limit = 60 * 20  # 20 minutes
        render_animation = False

    # Command-line overrides
    if args.solvers:
        ode_solvers = [s.strip() for s in args.solvers.split(',')]
    if args.agents:
        num_agents_test = [int(a.strip()) for a in args.agents.split(',')]
    if args.envs:
        experiment_instance_names = [e.strip() for e in args.envs.split(',')]

    print(f"\n{'='*80}")
    print("ODE Solver Comparison Experiment — GLIDE")
    print(f"{'='*80}")
    print(f"  Solvers:      {ode_solvers}")
    print(f"  Environments: {experiment_instance_names}")
    print(f"  Agent counts: {num_agents_test}")
    print(f"  Trials/combo: {num_trials_per_combination}")
    print(f"  Runtime limit:{runtime_limit}s ({runtime_limit // 60}min)")
    print(f"  GPU:          {args.gpu}")
    print(f"{'='*80}\n")

    solver_experiment_configs = run_ode_comparison(
        ode_solvers=ode_solvers,
        experiment_instance_names=experiment_instance_names,
        num_agents_test=num_agents_test,
        num_trials_per_combination=num_trials_per_combination,
        runtime_limit=runtime_limit,
        render_animation=render_animation,
        stagger_start_time_dt=stagger_start_time_dt,
        gpu_id=args.gpu,
    )

    print(f"\n{'='*80}")
    print("All ODE solver experiments complete. Collecting results...")
    print(f"{'='*80}")
    collect_and_combine_results(solver_experiment_configs)
