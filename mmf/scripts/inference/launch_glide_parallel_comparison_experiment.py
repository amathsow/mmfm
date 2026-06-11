"""
GLIDE vs GLIDE-Parallel Comparison Experiment.

Compares the sequential and vectorized GLIDE planners across:
  - EnvConveyor2D  (random placement)
  - EnvHighways2D  (circle / small-circle placement)

Agent counts: 10, 20, 30, 40, 50

Run from MMFM root:
  python mmf/scripts/inference/launch_glide_parallel_comparison_experiment.py
  python mmf/scripts/inference/launch_glide_parallel_comparison_experiment.py --test
  python mmf/scripts/inference/launch_glide_parallel_comparison_experiment.py --agents 10,20,30
  python mmf/scripts/inference/launch_glide_parallel_comparison_experiment.py --planners GLIDE-Parallel
"""

import os
import sys
import copy
import importlib.util
from datetime import datetime

# Absolute paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MMFM_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, '../../..'))
MMF_ROOT   = os.path.join(MMFM_ROOT, 'mmf')
MMD_ROOT   = os.path.join(MMFM_ROOT, 'mmd')

sys.path.insert(0, MMFM_ROOT)
sys.path.insert(0, MMD_ROOT)
sys.path.insert(0, MMF_ROOT)


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_module_from_path(module_name, file_path, extra_sys_path=None):
    if extra_sys_path:
        for p in extra_sys_path:
            if p not in sys.path:
                sys.path.insert(0, p)
    spec   = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _run_with_cwd(cwd, func, *args, **kwargs):
    prev = os.getcwd()
    try:
        os.chdir(cwd)
        return func(*args, **kwargs)
    finally:
        os.chdir(prev)


def _set_trial_seed(num_agents, trial_idx):
    seed = num_agents * 1000 + trial_idx
    try:
        import torch, numpy as np
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    return seed


# ── experiment ────────────────────────────────────────────────────────────────

# Environment definitions:
#   key          : used as label in results CSV
#   'model_ids'  : global_model_ids passed to trial_config
#   'placement'  : 'random' or 'circle'
#   'env_class'  : Python class name (for random placement)
#   'radius'     : circle radius (for circle placement)
ENV_CONFIGS = {
    'EnvEmpty2D-RobotPlanarDisk': {
        'model_ids': [['EnvEmpty2D-RobotPlanarDisk']],
        'placement': 'random',
        'env_class': 'EnvEmpty2D',
    },
    'EnvConveyor2D-RobotPlanarDisk': {
        'model_ids': [['EnvConveyor2D-RobotPlanarDisk']],
        'placement': 'random',
        'env_class': 'EnvConveyor2D',
    },
    'EnvHighways2D-RobotPlanarDisk': {
        'model_ids': [['EnvHighways2D-RobotPlanarDisk']],
        'placement': 'circle',
        'radius': 0.5,
    },
}


def run_glide_comparison(
    planners,
    experiment_instance_names,
    num_agents_test,
    num_trials_per_combination,
    runtime_limit,
    render_animation,
    stagger_start_time_dt,
    gpu_id=0,
):
    """
    Run GLIDE and GLIDE-Parallel across all environments and agent counts.
    Returns {planner: {instance_name: experiment_config}} for result collection.
    """
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    # Load inference module once
    mmf_inference_dir  = os.path.join(MMFM_ROOT, 'mmf', 'scripts', 'inference')
    mmf_inference_path = os.path.join(mmf_inference_dir, 'inference_multi_agent.py')
    mmf_module = _load_module_from_path(
        'mmf_inference_multi_agent',
        mmf_inference_path,
        extra_sys_path=[
            mmf_inference_dir,
            os.path.join(MMFM_ROOT, 'mmf', 'scripts'),
            MMF_ROOT,
            MMFM_ROOT,
        ],
    )
    run_mmf_trial = mmf_module.run_multi_agent_trial

    from mmf.common.experiments import MultiAgentPlanningExperimentConfig as MMFExperimentConfig
    from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig as MMFTrialConfig
    from mmf.common.experiments.experiment_utils import combine_and_save_results_for_experiment as combine_mmf_results
    from mmf.common import get_start_goal_pos_circle, get_start_goal_pos_random_in_env
    from torch_robotics.environments.env_empty_2d     import EnvEmpty2D
    from torch_robotics.environments.env_conveyor_2d  import EnvConveyor2D
    from torch_robotics.environments.env_highways_2d  import EnvHighways2D
    import torch

    _tensor_args = {'dtype': torch.float32, 'device': 'cuda'}

    ENV_CLASS_LOOKUP = {
        'EnvEmpty2D':    EnvEmpty2D,
        'EnvConveyor2D': EnvConveyor2D,
        'EnvHighways2D': EnvHighways2D,
    }

    base_time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    planner_experiment_configs = {}  # planner -> {instance_name -> experiment_config}

    for planner in planners:
        print(f"\n{'='*70}")
        print(f"  Planner: {planner}")
        print(f"{'='*70}")

        planner_time_str = f"{planner.replace('-', '_')}_{base_time_str}"
        planner_experiment_configs[planner] = {}

        for instance_name in experiment_instance_names:
            env_cfg = ENV_CONFIGS[instance_name]
            print(f"\n  Environment: {instance_name}  [{env_cfg['placement']} placement]")

            experiment_config = MMFExperimentConfig()
            experiment_config.time_str                   = planner_time_str
            experiment_config.num_agents_l               = num_agents_test
            experiment_config.instance_name              = instance_name
            experiment_config.stagger_start_time_dt      = stagger_start_time_dt
            experiment_config.multi_agent_planner_class_l = [planner]
            experiment_config.single_agent_planner_class = 'FlowMatching'
            experiment_config.runtime_limit              = runtime_limit
            experiment_config.num_trials_per_combination = num_trials_per_combination
            experiment_config.render_animation           = render_animation

            for num_agents in num_agents_test:
                for trial_idx in range(num_trials_per_combination):
                    _set_trial_seed(num_agents, trial_idx)

                    global_model_ids  = env_cfg['model_ids']
                    agent_skeleton_l  = [[[0, 0]]] * num_agents

                    if env_cfg['placement'] == 'circle':
                        start_state_pos_l, goal_state_pos_l = get_start_goal_pos_circle(
                            num_agents, env_cfg['radius']
                        )
                    else:  # random
                        env_class = ENV_CLASS_LOOKUP[env_cfg['env_class']]
                        start_state_pos_l, goal_state_pos_l = get_start_goal_pos_random_in_env(
                            num_agents=num_agents,
                            env_class=env_class,
                            tensor_args=_tensor_args,
                            margin=0.15,
                        )

                    trial_config = MMFTrialConfig()
                    trial_config.time_str                = planner_time_str
                    trial_config.trial_number            = trial_idx
                    trial_config.num_agents              = num_agents
                    trial_config.stagger_start_time_dt   = stagger_start_time_dt
                    trial_config.multi_agent_planner_class = planner
                    trial_config.single_agent_planner_class = 'FlowMatching'
                    trial_config.instance_name           = instance_name
                    trial_config.runtime_limit           = runtime_limit
                    trial_config.render_animation        = render_animation
                    trial_config.start_state_pos_l       = [s.clone() for s in start_state_pos_l]
                    trial_config.goal_state_pos_l        = [g.clone() for g in goal_state_pos_l]
                    trial_config.global_model_ids        = copy.deepcopy(global_model_ids)
                    trial_config.agent_skeleton_l        = copy.deepcopy(agent_skeleton_l)

                    print(f"    [{planner}] {instance_name} | N={num_agents} | trial={trial_idx}")
                    try:
                        _run_with_cwd(MMFM_ROOT, run_mmf_trial, trial_config)
                    except Exception as e:
                        print(f"    ERROR: {e}")

            # Aggregate this planner + env
            try:
                _run_with_cwd(MMFM_ROOT, combine_mmf_results, experiment_config)
                print(f"  ✓ Aggregated: {planner}/{instance_name}")
            except Exception as e:
                print(f"  ✗ Aggregation failed for {planner}/{instance_name}: {e}")

            planner_experiment_configs[planner][instance_name] = experiment_config

    return planner_experiment_configs


# ── results collection ────────────────────────────────────────────────────────

def collect_and_combine_results(planner_experiment_configs):
    """Read per-planner aggregated CSVs and combine into a single comparison CSV."""
    import pandas as pd

    mmf_results_dir    = os.path.join(MMFM_ROOT, 'results')
    out_dir            = os.path.join(MMFM_ROOT, 'glide_parallel_comparison_results')
    os.makedirs(out_dir, exist_ok=True)
    timestamp          = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    comparison_file    = os.path.join(out_dir, f'glide_parallel_comparison_{timestamp}.csv')

    all_dfs = []

    for planner, env_configs in planner_experiment_configs.items():
        for instance_name, experiment_config in env_configs.items():
            csv_path = os.path.join(
                mmf_results_dir,
                experiment_config.time_str,
                f'instance_name___{instance_name}',
                'aggregated_results_all_agents.csv',
            )
            if not os.path.exists(csv_path):
                print(f"  Warning: no results for {planner}/{instance_name} at {csv_path}")
                continue
            try:
                df = pd.read_csv(csv_path)
                df['planner']     = planner
                df['environment'] = instance_name
                all_dfs.append(df)
                print(f"  Loaded: {planner}/{instance_name} ({len(df)} rows)")
            except Exception as e:
                print(f"  Warning: could not read {csv_path}: {e}")

    if not all_dfs:
        print("\n⚠  No results found to combine.")
        return

    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv(comparison_file, index=False)
    print(f"\n✅ Combined results saved to: {comparison_file}")

    # Summary table
    metric_cols = [c for c in [
        'success_rate', 'avg_planning_time', 'avg_data_adherence',
        'avg_num_collisions_in_solution',
    ] if c in combined_df.columns]

    group_cols = ['planner', 'environment']
    if 'num_agents' in combined_df.columns:
        group_cols.append('num_agents')

    if metric_cols:
        print("\n" + "=" * 80)
        print("GLIDE vs GLIDE-Parallel — SUMMARY")
        print("=" * 80)
        summary = combined_df.groupby(group_cols)[metric_cols].mean().round(4)
        print(summary.to_string())
        print("=" * 80)

    print(f"\nFull results: {comparison_file}")
    return comparison_file


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='GLIDE vs GLIDE-Parallel comparison')
    parser.add_argument('--test',    action='store_true',
                        help='Quick test: 2 trials, agents 10,20, 1 env')
    parser.add_argument('--planners', type=str, default=None,
                        help='Comma-separated planners (default: GLIDE,GLIDE-Parallel)')
    parser.add_argument('--agents',  type=str, default=None,
                        help='Comma-separated agent counts (e.g., "10,20,30")')
    parser.add_argument('--envs',    type=str, default=None,
                        help='Comma-separated environment keys')
    parser.add_argument('--gpu',     type=int, default=0,
                        help='GPU ID (default: 0)')
    args = parser.parse_args()

    stagger_start_time_dt = 0

    ALL_ENVS    = list(ENV_CONFIGS.keys())
    ALL_PLANNERS = ['GLIDE', 'GLIDE-Parallel']

    if args.test:
        planners                 = ALL_PLANNERS
        experiment_instance_names = ['EnvConveyor2D-RobotPlanarDisk']
        num_agents_test          = [10, 20]
        num_trials_per_combination = 2
        runtime_limit            = 60 * 10   # 10 min
        render_animation         = False
        print("=" * 60)
        print("    TEST MODE — Quick verification")
        print(f"  Planners:  {planners}")
        print(f"  Envs:      {experiment_instance_names}")
        print(f"  Agents:    {num_agents_test}")
        print(f"  Trials:    {num_trials_per_combination}")
        print("=" * 60)
    else:
        planners                  = ALL_PLANNERS
        experiment_instance_names = ['EnvEmpty2D-RobotPlanarDisk', 'EnvConveyor2D-RobotPlanarDisk']
        num_agents_test           = [10, 20, 30, 40, 45]
        num_trials_per_combination = 10
        runtime_limit             = 60 * 15  # 15 min per trial (N=50 can be slow)
        render_animation          = False

    # CLI overrides
    if args.planners:
        planners = [p.strip() for p in args.planners.split(',')]
    if args.agents:
        num_agents_test = [int(a.strip()) for a in args.agents.split(',')]
    if args.envs:
        experiment_instance_names = [e.strip() for e in args.envs.split(',')]

    print(f"\n{'='*80}")
    print("GLIDE vs GLIDE-Parallel Comparison Experiment")
    print(f"{'='*80}")
    print(f"  Planners:     {planners}")
    print(f"  Environments: {experiment_instance_names}")
    print(f"  Agent counts: {num_agents_test}")
    print(f"  Trials/combo: {num_trials_per_combination}")
    print(f"  Runtime limit:{runtime_limit}s ({runtime_limit//60}min)")
    print(f"  GPU:          {args.gpu}")
    print(f"{'='*80}\n")

    planner_experiment_configs = run_glide_comparison(
        planners=planners,
        experiment_instance_names=experiment_instance_names,
        num_agents_test=num_agents_test,
        num_trials_per_combination=num_trials_per_combination,
        runtime_limit=runtime_limit,
        render_animation=render_animation,
        stagger_start_time_dt=stagger_start_time_dt,
        gpu_id=args.gpu,
    )

    print(f"\n{'='*80}")
    print("All experiments complete. Collecting results...")
    print(f"{'='*80}")
    collect_and_combine_results(planner_experiment_configs)
