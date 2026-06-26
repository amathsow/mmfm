"""
GLIDE Ablation Study Experiment.

Compares four variants of GLIDE on EnvHighways2D (random placement)
to isolate the contribution of each coordination component:

  - GLIDE (full)   : mass_ratio=10, SCP on, certifier on
  - Uniform Mass   : mass_ratio=1,  SCP on, certifier on
  - No SCP         : mass_ratio=10, SCP off, certifier on
  - No Certifier   : mass_ratio=10, SCP on, certifier off

Agent counts: 5, 10, 15, 20, 25, 30 (20 trials each)

Run from MMFM root:
  python mmf/scripts/inference/launch_ablation_experiment.py
  python mmf/scripts/inference/launch_ablation_experiment.py --test
  python mmf/scripts/inference/launch_ablation_experiment.py --agents 10,20,30
  python mmf/scripts/inference/launch_ablation_experiment.py --variants GLIDE,Uniform-Mass
"""

import os
import sys
import copy
import importlib.util
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MMFM_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, '../../..'))
MMF_ROOT   = os.path.join(MMFM_ROOT, 'mmf')
MMD_ROOT   = os.path.join(MMFM_ROOT, 'mmd')

sys.path.insert(0, MMFM_ROOT)
sys.path.insert(0, MMD_ROOT)
sys.path.insert(0, MMF_ROOT)


# ── ablation variant definitions ──────────────────────────────────────────────
# Each variant overrides specific GLIDE kwargs (mass_ratio, use_scp, use_certifier)
ABLATION_VARIANTS = {
    'GLIDE': {
        'mass_ratio':              10.0,
        'use_scp':                 True,
        'use_certifier':           True,
        'certifier_iter_push':     True,
        'use_obstacle_mass_boost': True,
    },
    # Uniform-Mass: disables BOTH goal-distance modulation AND obstacle-proximity
    # boost so mass is genuinely constant across all agents.
    'Uniform-Mass': {
        'mass_ratio':              1.0,    # m_min = m_max -> base mass uniform
        'use_scp':                 True,
        'use_certifier':           True,
        'certifier_iter_push':     True,
        'use_obstacle_mass_boost': False,  # also disable obstacle-aware boost
    },
    # No-SCP: truly removes ALL iterative inter-agent coordination.
    # SCP layer skipped AND certifier's 30-round iterative push disabled,
    # leaving only obstacle backtrack + freeze fallback in the certifier.
    'No-SCP': {
        'mass_ratio':              10.0,
        'use_scp':                 False,
        'use_certifier':           True,
        'certifier_iter_push':     False,  # critical: no iterative push in certifier either
        'use_obstacle_mass_boost': True,
    },
    # No-Certifier: SCP runs; certifier is fully removed (no obstacle backtrack,
    # no iterative push, no freeze). SCP candidate positions are executed directly.
    'No-Certifier': {
        'mass_ratio':              10.0,
        'use_scp':                 True,
        'use_certifier':           False,
        'certifier_iter_push':     True,   # ignored when use_certifier=False
        'use_obstacle_mass_boost': True,
    },
}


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

# Placement configurations:
#   - random   -> Conveyor, random start/goal sampling
#   - circle   -> Empty, tight circle (r=0.6) to stress symmetric swap
PLACEMENT_CONFIGS = {
    'random': {
        'instance_name':    'EnvHighways2D-RobotPlanarDisk',
        'env_class_name':   'EnvHighways2D',
        'global_model_ids': [['EnvHighways2D-RobotPlanarDisk']],
    },
    'circle': {
        'instance_name':    'EnvConveyor2D-RobotPlanarDisk',
        'env_class_name':   'EnvConveyor2D',
        'global_model_ids': [['EnvConveyor2D-RobotPlanarDisk']],
        # r=0.85: spacing at N=35 is 0.152 > 0.15 validation threshold,
        # while MMD uses 0.8 (which caps at N=33).
        'radius':           0.85,
    },
}


def run_ablation(
    variants,
    num_agents_test,
    num_trials_per_combination,
    runtime_limit,
    render_animation,
    stagger_start_time_dt,
    placement='random',
    gpu_id=0,
):
    """
    Run all ablation variants on the configured environment + placement.
    Returns {variant: experiment_config} for result collection.
    """
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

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
    from mmf.common import get_start_goal_pos_random_in_env, get_start_goal_pos_circle
    from torch_robotics.environments.env_highways_2d    import EnvHighways2D
    from torch_robotics.environments.env_empty_2d       import EnvEmpty2D
    from torch_robotics.environments.env_conveyor_2d    import EnvConveyor2D
    from torch_robotics.environments.env_drop_region_2d import EnvDropRegion2D
    import torch

    _tensor_args = {'dtype': torch.float32, 'device': 'cuda'}
    ENV_CLASS_LOOKUP = {
        'EnvHighways2D':   EnvHighways2D,
        'EnvEmpty2D':      EnvEmpty2D,
        'EnvConveyor2D':   EnvConveyor2D,
        'EnvDropRegion2D': EnvDropRegion2D,
    }

    pcfg = PLACEMENT_CONFIGS[placement]
    instance_name    = pcfg['instance_name']
    env_class        = ENV_CLASS_LOOKUP[pcfg['env_class_name']]
    global_model_ids = pcfg['global_model_ids']
    circle_radius    = pcfg.get('radius', 0.8)
    inner_radius     = pcfg.get('inner_radius', None)
    outer_radius     = pcfg.get('outer_radius', None)

    base_time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    variant_experiment_configs = {}

    for variant in variants:
        if variant not in ABLATION_VARIANTS:
            print(f"  Unknown variant '{variant}', skipping.")
            continue

        cfg = ABLATION_VARIANTS[variant]
        print(f"\n{'='*70}")
        print(f"  Variant: {variant}")
        print(f"  Kwargs:  {cfg}")
        print(f"{'='*70}")

        variant_time_str = f"ablation_{variant.replace('-', '_')}_{base_time_str}"

        experiment_config = MMFExperimentConfig()
        experiment_config.time_str                    = variant_time_str
        experiment_config.num_agents_l                = num_agents_test
        experiment_config.instance_name               = instance_name
        experiment_config.stagger_start_time_dt       = stagger_start_time_dt
        experiment_config.multi_agent_planner_class_l = ['GLIDE']  # all variants use the GLIDE class
        experiment_config.single_agent_planner_class  = 'FlowMatching'
        experiment_config.runtime_limit               = runtime_limit
        experiment_config.num_trials_per_combination  = num_trials_per_combination
        experiment_config.render_animation            = render_animation

        for num_agents in num_agents_test:
            for trial_idx in range(num_trials_per_combination):
                _set_trial_seed(num_agents, trial_idx)

                if placement == 'circle':
                    if inner_radius is not None and outer_radius is not None:
                        # Dual-ring placement: first 10 agents on inner ring, rest on outer ring
                        start_state_pos_l, goal_state_pos_l = get_start_goal_pos_circle(
                            min(num_agents, 10), radius=inner_radius,
                        )
                        if num_agents > 10:
                            more_s, more_g = get_start_goal_pos_circle(
                                num_agents - 10, radius=outer_radius,
                            )
                            start_state_pos_l += more_s
                            goal_state_pos_l  += more_g
                    else:
                        start_state_pos_l, goal_state_pos_l = get_start_goal_pos_circle(
                            num_agents, circle_radius,
                        )
                else:
                    start_state_pos_l, goal_state_pos_l = get_start_goal_pos_random_in_env(
                        num_agents=num_agents,
                        env_class=env_class,
                        tensor_args=_tensor_args,
                        margin=0.15,
                    )

                trial_config = MMFTrialConfig()
                trial_config.time_str                   = variant_time_str
                trial_config.trial_number               = trial_idx
                trial_config.num_agents                 = num_agents
                trial_config.stagger_start_time_dt      = stagger_start_time_dt
                trial_config.multi_agent_planner_class  = 'GLIDE'
                trial_config.single_agent_planner_class = 'FlowMatching'
                trial_config.instance_name              = instance_name
                trial_config.runtime_limit              = runtime_limit
                trial_config.render_animation           = render_animation
                trial_config.start_state_pos_l          = [s.clone() for s in start_state_pos_l]
                trial_config.goal_state_pos_l           = [g.clone() for g in goal_state_pos_l]
                trial_config.global_model_ids           = copy.deepcopy(global_model_ids)
                trial_config.agent_skeleton_l           = [[[0, 0]]] * num_agents

                # Ablation knobs (picked up by inference_multi_agent.py via getattr)
                trial_config.mass_ratio              = cfg['mass_ratio']
                trial_config.use_scp                 = cfg['use_scp']
                trial_config.use_certifier           = cfg['use_certifier']
                trial_config.certifier_iter_push     = cfg['certifier_iter_push']
                trial_config.use_obstacle_mass_boost = cfg['use_obstacle_mass_boost']

                print(f"    [{variant}] N={num_agents} | trial={trial_idx}")
                try:
                    _run_with_cwd(MMFM_ROOT, run_mmf_trial, trial_config)
                except Exception as e:
                    print(f"    ERROR (saved as FAIL_NO_SOLUTION): {e}")
                    # Persist the failure so aggregation includes it as a failed trial
                    # rather than silently dropping it from the success-rate denominator.
                    try:
                        from mmf.common.experiments import MultiAgentPlanningSingleTrialResult
                        from mmf.common.experiments import TrialSuccessStatus
                        from mmf.common.experiments.experiments import get_result_dir_from_trial_config
                        res = MultiAgentPlanningSingleTrialResult()
                        res.trial_config       = trial_config
                        res.success_status     = TrialSuccessStatus.FAIL_NO_SOLUTION
                        res.start_state_pos_l  = trial_config.start_state_pos_l
                        res.goal_state_pos_l   = trial_config.goal_state_pos_l
                        res.global_model_ids   = trial_config.global_model_ids
                        res.agent_skeleton_l   = trial_config.agent_skeleton_l
                        res.agent_path_l       = []
                        res_dir = get_result_dir_from_trial_config(
                            trial_config, trial_config.time_str, trial_config.trial_number)
                        os.makedirs(res_dir, exist_ok=True)
                        res.save(res_dir)
                    except Exception as save_err:
                        print(f"    (could not persist failure record: {save_err})")

        try:
            _run_with_cwd(MMFM_ROOT, combine_mmf_results, experiment_config)
            print(f"  ✓ Aggregated: {variant}")
        except Exception as e:
            print(f"  ✗ Aggregation failed for {variant}: {e}")

        variant_experiment_configs[variant] = experiment_config

    return variant_experiment_configs


# ── results collection ────────────────────────────────────────────────────────

def collect_and_combine_results(variant_experiment_configs, run_dir, instance_name):
    """Read per-variant aggregated CSVs and combine into a single ablation CSV
    inside the dedicated run folder. Per-variant CSVs are also copied into the
    run folder for self-contained archiving.
    """
    import pandas as pd
    import shutil

    mmf_results_dir = os.path.join(MMFM_ROOT, 'results')
    os.makedirs(run_dir, exist_ok=True)
    out_csv = os.path.join(run_dir, 'ablation_combined.csv')

    all_dfs = []
    for variant, experiment_config in variant_experiment_configs.items():
        csv_path = os.path.join(
            mmf_results_dir,
            experiment_config.time_str,
            f'instance_name___{instance_name}',
            'aggregated_results_all_agents.csv',
        )
        if not os.path.exists(csv_path):
            print(f"  Warning: no results for {variant} at {csv_path}")
            continue
        try:
            df = pd.read_csv(csv_path)
            df['variant']     = variant
            df['environment'] = instance_name
            all_dfs.append(df)
            # Copy the per-variant aggregated CSV into the run folder
            shutil.copy(csv_path, os.path.join(run_dir, f'{variant}_aggregated.csv'))
            print(f"  Loaded: {variant} ({len(df)} rows)")
        except Exception as e:
            print(f"  Warning: could not read {csv_path}: {e}")

    if not all_dfs:
        print("\n⚠  No results found to combine.")
        return None

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(out_csv, index=False)
    print(f"\n✅ Combined results: {out_csv}")

    # Report how many trials were actually evaluated per (variant, N) so the
    # denominator behind every success rate is explicit.
    print("\n" + "=" * 80)
    print("EVALUATED TRIAL COUNT per (variant, N)")
    print("=" * 80)
    mmf_results_dir2 = os.path.join(MMFM_ROOT, 'results')
    for variant, experiment_config in variant_experiment_configs.items():
        root = os.path.join(
            mmf_results_dir2, experiment_config.time_str,
            f'instance_name___{instance_name}',
        )
        counts = []
        for N in experiment_config.num_agents_l:
            td = os.path.join(root, f'num_agents___{N}',
                              'planner___GLIDE',
                              'single_agent_planner___FlowMatching')
            if not os.path.isdir(td):
                counts.append((N, 0))
                continue
            n = sum(1 for t in os.listdir(td)
                    if t.isdigit() and os.path.isfile(os.path.join(td, t, 'results.txt')))
            counts.append((N, n))
        print(f"  {variant:<14}: " + ", ".join(f"N={N}:{c}" for N, c in counts))

    metric_cols = [c for c in [
        'success_rate', 'fail_rate_collision_agents', 'fail_rate_runtime_limit',
        'fail_rate_no_solution', 'avg_planning_time', 'avg_data_adherence',
    ] if c in combined.columns]

    group_cols = ['variant']
    if 'num_agents' in combined.columns:
        group_cols.append('num_agents')

    if metric_cols:
        print("\n" + "=" * 80)
        print("ABLATION — SUMMARY")
        print("=" * 80)
        print(combined.groupby(group_cols)[metric_cols].mean().round(4).to_string())
        print("=" * 80)

    return out_csv


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='GLIDE ablation study')
    parser.add_argument('--test',     action='store_true',
                        help='Quick test: 2 trials, agents 10,20')
    parser.add_argument('--variants', type=str, default=None,
                        help=f'Comma-separated variant names (default: all). '
                             f'Available: {",".join(ABLATION_VARIANTS.keys())}')
    parser.add_argument('--agents',   type=str, default=None,
                        help='Comma-separated agent counts (e.g., "10,20,30")')
    parser.add_argument('--placement', type=str, default='random',
                        choices=list(PLACEMENT_CONFIGS.keys()),
                        help='Start/goal placement: random (Highways) or circle (Empty)')
    parser.add_argument('--gpu',      type=int, default=0, help='GPU ID')
    args = parser.parse_args()

    stagger_start_time_dt = 0
    ALL_VARIANTS = list(ABLATION_VARIANTS.keys())

    if args.test:
        variants                  = ALL_VARIANTS
        num_agents_test           = [10, 20]
        num_trials_per_combination = 2
        runtime_limit              = 60 * 5     # 5 min
        render_animation           = False
        print("=" * 60)
        print("    TEST MODE — Quick verification")
        print("=" * 60)
    else:
        variants                   = ALL_VARIANTS
        num_agents_test            = [5, 10, 15, 20, 25, 30, 35, 40]
        num_trials_per_combination = 10
        runtime_limit              = 60 * 10    # 10 min per trial
        render_animation           = False

    if args.variants:
        variants = [v.strip() for v in args.variants.split(',')]
    if args.agents:
        num_agents_test = [int(a.strip()) for a in args.agents.split(',')]

    placement = args.placement
    pcfg = PLACEMENT_CONFIGS[placement]

    print(f"\n{'='*80}")
    print(f"GLIDE Ablation Experiment — {pcfg['instance_name']}, {placement} placement")
    print(f"{'='*80}")
    print(f"  Variants:     {variants}")
    print(f"  Agent counts: {num_agents_test}")
    print(f"  Trials/combo: {num_trials_per_combination}")
    print(f"  Runtime limit:{runtime_limit}s ({runtime_limit//60}min)")
    print(f"  Placement:    {placement}")
    print(f"  GPU:          {args.gpu}")
    print(f"{'='*80}\n")

    # Create a dedicated folder for this ablation run
    run_timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = os.path.join(MMFM_ROOT, 'ablation_results', f'ablation_{placement}_{run_timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    print(f"  Output folder: {run_dir}\n")

    cfgs = run_ablation(
        variants=variants,
        num_agents_test=num_agents_test,
        num_trials_per_combination=num_trials_per_combination,
        runtime_limit=runtime_limit,
        render_animation=render_animation,
        stagger_start_time_dt=stagger_start_time_dt,
        placement=placement,
        gpu_id=args.gpu,
    )

    print(f"\n{'='*80}")
    print("All variants complete. Collecting results...")
    print(f"{'='*80}")
    collect_and_combine_results(cfgs, run_dir, pcfg['instance_name'])
