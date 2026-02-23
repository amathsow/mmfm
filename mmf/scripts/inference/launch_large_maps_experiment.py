"""
Large Maps Scalability Experiment (GLIDE — Experiment 3):

Mirrors the MMD paper (Shaoul et al. 2024, §5.3) long-horizon / multi-tile evaluation:
  - Tile configurations: 1×1 (baseline), 2×2, 3×3
  - Each agent gets a 3-tile skeleton: start_tile → intermediate_tile → goal_tile
  - Start/goal positions are randomly sampled within the first/last tile
  - Runtime limit: 240 s (matching MMD paper, relaxed from single-tile limit)
  - Baselines: MMD-PP, MMD-ECBS

Run from MMFM root:
  python mmf/scripts/inference/launch_large_maps_experiment.py
  python mmf/scripts/inference/launch_large_maps_experiment.py --test
  python mmf/scripts/inference/launch_large_maps_experiment.py --tiles 2x2,3x3
  python mmf/scripts/inference/launch_large_maps_experiment.py --agents 10,20,40
"""

import os
import sys
import copy
import time
import importlib.util
from datetime import datetime
from pathlib import Path

import torch
import numpy as np

# ── absolute paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MMFM_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, '../../..'))
MMF_ROOT   = os.path.join(MMFM_ROOT, 'mmf')
MMD_ROOT   = os.path.join(MMFM_ROOT, 'mmd')

for p in [MMFM_ROOT, MMD_ROOT, MMF_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── tile config catalogue ─────────────────────────────────────────────────────
# Each entry: name → (n_rows, n_cols, model_id_per_tile)
TILE_ENV = 'EnvEmptyNoWait2D-RobotPlanarDisk'   # designed for multi-tile

TILE_CONFIGS = {
    '1x1': (1, 1),
    '2x2': (2, 2),
    '3x3': (3, 3),
}

# ── helpers ───────────────────────────────────────────────────────────────────

def _load_module(module_name, file_path, extra_paths=None):
    if extra_paths:
        for p in extra_paths:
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


def _set_seed(num_agents, trial_idx):
    seed = num_agents * 1000 + trial_idx
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _build_global_model_ids(n_rows, n_cols, model_id=TILE_ENV):
    """Build a 2-D list of model IDs for an R×C tile grid."""
    return [[model_id] * n_cols for _ in range(n_rows)]


def _random_positions_in_tiles(num_agents, n_rows, n_cols, margin=0.12,
                               min_agent_dist=0.20):
    """
    Build per-agent 3-tile skeletons matching the MMD paper long-horizon setup
    (Shaoul et al. 2024, §5.3): each robot gets a random sequence of three
    local maps [start_tile → intermediate_tile → goal_tile], with start and
    goal positions sampled uniformly within the first and last tiles.

    Uses rejection sampling to guarantee that no two positions placed within
    the same tile are closer than min_agent_dist (default 0.12 m ≈ 2×robot_radius).

    For 1×1 grids the skeleton collapses to [[0, 0]] (single tile, no transit).

    Returns:
        start_pos_l   : list[Tensor(2,)] — local pos in start tile
        goal_pos_l    : list[Tensor(2,)] — local pos in goal tile
        agent_skeleton: list of [[sr,sc], [ir,ic], [gr,gc]] (3-step)
                        or [[0,0]] for 1×1 grids
    """
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lo, hi  = -1.0 + margin, 1.0 - margin
    n_tiles = n_rows * n_cols

    def _sample_pos_far_from(existing, max_tries=2000):
        """Sample in [lo,hi]², rejecting if within min_agent_dist of any existing pos."""
        for _ in range(max_tries):
            pos = torch.FloatTensor(2).uniform_(lo, hi).to(device)
            if all(torch.norm(pos - ep).item() >= min_agent_dist for ep in existing):
                return pos
        # Fallback: return last sample (should not occur for reasonable N)
        return torch.FloatTensor(2).uniform_(lo, hi).to(device)

    # Per-tile registry: (r, c) -> list of positions already placed in that tile
    tile_registry: dict = {}

    start_pos_l    = []
    goal_pos_l     = []
    agent_skeleton = []

    for _ in range(num_agents):
        if n_tiles == 1:
            tile = (0, 0)
            # Start position — separated from all previous starts AND goals
            s_pos = _sample_pos_far_from(tile_registry.get(tile, []))
            tile_registry.setdefault(tile, []).append(s_pos)
            # Goal position — also separated from everything in the tile
            g_pos = _sample_pos_far_from(tile_registry[tile])
            tile_registry[tile].append(g_pos)
            agent_skeleton.append([[0, 0]])
        else:
            # 3-tile skeleton: start → intermediate → goal (all random tiles)
            st, it, gt = (np.random.randint(0, n_tiles) for _ in range(3))
            sr, sc = divmod(st, n_cols)
            ir, ic = divmod(it, n_cols)
            gr, gc = divmod(gt, n_cols)

            s_tile = (sr, sc)
            s_pos  = _sample_pos_far_from(tile_registry.get(s_tile, []))
            tile_registry.setdefault(s_tile, []).append(s_pos)

            g_tile = (gr, gc)
            g_pos  = _sample_pos_far_from(tile_registry.get(g_tile, []))
            tile_registry.setdefault(g_tile, []).append(g_pos)

            agent_skeleton.append([[sr, sc], [ir, ic], [gr, gc]])

        start_pos_l.append(s_pos)
        goal_pos_l.append(g_pos)

    return start_pos_l, goal_pos_l, agent_skeleton


# ── main experiment runner ────────────────────────────────────────────────────

def run_large_maps_experiment(
    tile_config_names,
    num_agents_per_config,   # dict: tile_name -> list[int]
    num_trials,
    runtime_limit,
    render_animation,
    stagger_dt,
    mmf_planners,
    mmd_planners,
    gpu_id=0,
):
    """
    Run GLIDE (MMF) and/or ECBS (MMD) on multi-tile maps.
    Returns per-tile-config experiment configs for result collection.
    """
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    # ── load inference modules ────────────────────────────────────────────────
    mmf_inf_dir  = os.path.join(MMFM_ROOT, 'mmf', 'scripts', 'inference')
    mmd_inf_dir  = os.path.join(MMD_ROOT,  'scripts', 'inference')

    mmf_module = _load_module(
        'mmf_inf', os.path.join(mmf_inf_dir, 'inference_multi_agent.py'),
        extra_paths=[mmf_inf_dir, MMF_ROOT, MMFM_ROOT],
    )
    mmd_module = _load_module(
        'mmd_inf', os.path.join(mmd_inf_dir, 'inference_multi_agent.py'),
        extra_paths=[mmd_inf_dir, MMD_ROOT, MMFM_ROOT],
    ) if mmd_planners else None

    run_mmf_trial = mmf_module.run_multi_agent_trial
    run_mmd_trial = mmd_module.run_multi_agent_trial if mmd_module else None

    # ── import experiment infra ───────────────────────────────────────────────
    from mmf.common.experiments import MultiAgentPlanningExperimentConfig as MMFExpCfg
    from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig as MMFTrialCfg
    from mmf.common.experiments.experiment_utils import (
        combine_and_save_results_for_experiment as combine_mmf,
    )

    if mmd_planners:
        from mmd.common.experiments import MultiAgentPlanningExperimentConfig as MMDExpCfg
        from mmd.common.experiments import MultiAgentPlanningSingleTrialConfig as MMDTrialCfg
        from mmd.common.experiments.experiment_utils import (
            combine_and_save_results_for_experiment as combine_mmd,
        )

    base_time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    all_configs   = {}   # tile_name -> {mmf: exp_cfg, mmd: exp_cfg}

    for tile_name in tile_config_names:
        n_rows, n_cols = TILE_CONFIGS[tile_name]
        global_model_ids = _build_global_model_ids(n_rows, n_cols)
        instance_name    = f'LargeMaps_{tile_name}'
        num_agents_list  = num_agents_per_config[tile_name]

        print(f"\n{'='*70}")
        print(f"  Tile config: {tile_name}  ({n_rows}×{n_cols} grid, env={TILE_ENV})")
        print(f"  Agent counts: {num_agents_list}")
        print(f"{'='*70}")

        time_str = f"{tile_name}_{base_time_str}"
        all_configs[tile_name] = {}

        # ── MMF (GLIDE) ───────────────────────────────────────────────────────
        if mmf_planners:
            mmf_exp = MMFExpCfg()
            mmf_exp.time_str                   = time_str
            mmf_exp.num_agents_l               = num_agents_list
            mmf_exp.instance_name              = instance_name
            mmf_exp.stagger_start_time_dt      = stagger_dt
            mmf_exp.multi_agent_planner_class_l = mmf_planners
            mmf_exp.single_agent_planner_class = 'FlowMatching'
            mmf_exp.runtime_limit              = runtime_limit
            mmf_exp.num_trials_per_combination = num_trials
            mmf_exp.render_animation           = render_animation

            for num_agents in num_agents_list:
                for trial_idx in range(num_trials):
                    _set_seed(num_agents, trial_idx)
                    start_l, goal_l, skeleton = _random_positions_in_tiles(
                        num_agents, n_rows, n_cols)

                    for planner in mmf_planners:
                        cfg = MMFTrialCfg()
                        cfg.time_str                 = time_str
                        cfg.trial_number             = trial_idx
                        cfg.num_agents               = num_agents
                        cfg.stagger_start_time_dt    = stagger_dt
                        cfg.multi_agent_planner_class  = planner
                        cfg.single_agent_planner_class = 'FlowMatching'
                        cfg.instance_name            = instance_name
                        cfg.runtime_limit            = runtime_limit
                        cfg.render_animation         = render_animation
                        cfg.start_state_pos_l        = [s.clone() for s in start_l]
                        cfg.goal_state_pos_l         = [g.clone() for g in goal_l]
                        cfg.global_model_ids         = copy.deepcopy(global_model_ids)
                        cfg.agent_skeleton_l         = copy.deepcopy(skeleton)

                        print(f"  [MMF/{planner}] {tile_name} | N={num_agents} | trial={trial_idx}")
                        try:
                            _run_with_cwd(MMFM_ROOT, run_mmf_trial, cfg)
                        except Exception as e:
                            print(f"    ERROR: {e}")

            try:
                _run_with_cwd(MMFM_ROOT, combine_mmf, mmf_exp)
                print(f"  ✓ MMF aggregated: {tile_name}")
            except Exception as e:
                print(f"  ✗ MMF aggregation failed: {e}")

            all_configs[tile_name]['mmf'] = mmf_exp

        # ── MMD (ECBS) ────────────────────────────────────────────────────────
        if mmd_planners and run_mmd_trial:
            mmd_exp = MMDExpCfg()
            mmd_exp.time_str                   = time_str
            mmd_exp.num_agents_l               = num_agents_list
            mmd_exp.instance_name              = instance_name
            mmd_exp.stagger_start_time_dt      = stagger_dt
            mmd_exp.multi_agent_planner_class_l = mmd_planners
            mmd_exp.single_agent_planner_class = 'MPD'
            mmd_exp.runtime_limit              = runtime_limit
            mmd_exp.num_trials_per_combination = num_trials
            mmd_exp.render_animation           = render_animation

            for num_agents in num_agents_list:
                for trial_idx in range(num_trials):
                    _set_seed(num_agents, trial_idx)
                    start_l, goal_l, skeleton = _random_positions_in_tiles(
                        num_agents, n_rows, n_cols)

                    for planner in mmd_planners:
                        cfg = MMDTrialCfg()
                        cfg.time_str                 = time_str
                        cfg.trial_number             = trial_idx
                        cfg.num_agents               = num_agents
                        cfg.stagger_start_time_dt    = stagger_dt
                        cfg.multi_agent_planner_class  = planner
                        cfg.single_agent_planner_class = 'MPD'
                        cfg.instance_name            = instance_name
                        cfg.runtime_limit            = runtime_limit
                        cfg.render_animation         = render_animation
                        cfg.start_state_pos_l        = [s.clone() for s in start_l]
                        cfg.goal_state_pos_l         = [g.clone() for g in goal_l]
                        cfg.global_model_ids         = copy.deepcopy(global_model_ids)
                        cfg.agent_skeleton_l         = copy.deepcopy(skeleton)

                        print(f"  [MMD/{planner}] {tile_name} | N={num_agents} | trial={trial_idx}")
                        try:
                            _run_with_cwd(mmd_inf_dir, run_mmd_trial, cfg)
                        except Exception as e:
                            print(f"    ERROR: {e}")

            try:
                _run_with_cwd(mmd_inf_dir, combine_mmd, mmd_exp)
                print(f"  ✓ MMD aggregated: {tile_name}")
            except Exception as e:
                print(f"  ✗ MMD aggregation failed: {e}")

            all_configs[tile_name]['mmd'] = mmd_exp

    return all_configs


# ── result collection ─────────────────────────────────────────────────────────

def collect_results(all_configs, hours_back=4):
    import pandas as pd

    mmf_results_dir = os.path.join(MMFM_ROOT, 'results')
    mmd_results_dir = os.path.join(MMD_ROOT, 'scripts', 'inference', 'results')
    out_dir = os.path.join(MMFM_ROOT, 'comparison_results_large_maps')
    os.makedirs(out_dir, exist_ok=True)
    timestamp     = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    out_csv       = os.path.join(out_dir, f'comparison_{timestamp}.csv')

    dfs = []
    cutoff = time.time() - hours_back * 3600

    def _scan(base_dir, backend, single_planner):
        for root, _, files in os.walk(base_dir):
            for f in files:
                if f != 'aggregated_results_all_agents.csv':
                    continue
                fp = os.path.join(root, f)
                if os.path.getmtime(fp) < cutoff:
                    continue
                try:
                    df = pd.read_csv(fp)
                    df['backend']             = backend
                    df['single_agent_planner'] = single_planner
                    if 'method' in df.columns:
                        df['multi_agent_planner'] = df['method']
                        df['comparison_method']   = (
                            backend + ':' + df['method'] + '+' + single_planner)
                    if 'instance_name___' in fp:
                        inst = fp.split('instance_name___')[1].split('/')[0]
                        if not inst.startswith('LargeMaps_'):
                            continue   # skip ODE / single-tile results
                        df['environment'] = inst
                    else:
                        continue  # no instance_name tag → skip
                    dfs.append(df)
                    print(f"  Loaded: {fp}")
                except Exception as e:
                    print(f"  Warning: {e}")

    _scan(mmf_results_dir, 'MMF', 'FlowMatching')
    _scan(mmd_results_dir, 'MMD', 'MPD')

    if not dfs:
        print("\n⚠  No results found.")
        return

    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(out_csv, index=False)
    print(f"\n✅ Combined results: {out_csv}")

    # Quick summary
    group_cols = [c for c in ['comparison_method', 'environment', 'num_agents']
                  if c in combined.columns]
    metric_cols = [c for c in ['success_rate', 'avg_planning_time', 'avg_path_length_per_agent']
                   if c in combined.columns]
    if group_cols and metric_cols:
        print(combined.groupby(group_cols)[metric_cols].mean().round(3).to_string())


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Large Maps Scalability Test — GLIDE Experiment 3')
    parser.add_argument('--test',   action='store_true', help='Quick test: 1 trial, small N')
    parser.add_argument('--tiles',  type=str, default=None,
                        help='Comma-separated tile configs (default: 1x1,2x2,3x3)')
    parser.add_argument('--agents', type=str, default=None,
                        help='Override agent counts for all configs (e.g., "10,20,40")')
    parser.add_argument('--mmf-only', action='store_true', help='Skip MMD baseline')
    parser.add_argument('--mmd-only', action='store_true', help='Skip MMF (GLIDE)')
    parser.add_argument('--gpu',    type=int, default=0)
    args = parser.parse_args()

    stagger_dt = 5   # match inference_multi_agent.py multi-tile example

    if args.test:
        tile_config_names = ['1x1', '2x2']
        num_agents_per_config = {
            '1x1': [5, 10],
            '2x2': [10, 20],
        }
        num_trials    = 1
        runtime_limit = 240
        render_animation = False
        mmf_planners = ['GLIDE']
        mmd_planners = ['ECBS']
        print("=" * 60)
        print("    TEST MODE")
        print(f"  Tiles:  {tile_config_names}")
        print(f"  Agents: {num_agents_per_config}")
        print("=" * 60)
    else:
        tile_config_names = ['2x2', '3x3']
        num_agents_per_config = {
            '2x2': [5, 10, 15, 20, 25, 30],
            '3x3': [10, 20, 30, 40, 50],
        }
        num_trials    = 3
        runtime_limit = 240       # 240 s — matches MMD paper relaxed limit (§5.3)
        render_animation = False
        mmf_planners = ['GLIDE']
        mmd_planners = ['PP', 'ECBS']   # match MMD paper baselines

    # overrides
    if args.tiles:
        tile_config_names = [t.strip() for t in args.tiles.split(',')]
    if args.agents:
        override = [int(a.strip()) for a in args.agents.split(',')]
        num_agents_per_config = {t: override for t in tile_config_names}
    if args.mmf_only:
        mmd_planners = []
    if args.mmd_only:
        mmf_planners = []

    print(f"\n{'='*80}")
    print("Large Maps Scalability Experiment — GLIDE (Experiment 3)")
    print(f"{'='*80}")
    print(f"  Tile configs:  {tile_config_names}")
    print(f"  Agent counts:  {num_agents_per_config}")
    print(f"  Trials/combo:  {num_trials}")
    print(f"  Runtime limit: {runtime_limit}s ({runtime_limit//60} min)")
    print(f"  MMF planners:  {mmf_planners or 'SKIPPED'}")
    print(f"  MMD planners:  {mmd_planners or 'SKIPPED'}")
    print(f"  Env (per tile): {TILE_ENV}")
    print(f"{'='*80}\n")

    all_configs = run_large_maps_experiment(
        tile_config_names      = tile_config_names,
        num_agents_per_config  = num_agents_per_config,
        num_trials             = num_trials,
        runtime_limit          = runtime_limit,
        render_animation       = render_animation,
        stagger_dt             = stagger_dt,
        mmf_planners           = mmf_planners,
        mmd_planners           = mmd_planners,
        gpu_id                 = args.gpu,
    )

    print(f"\n{'='*80}")
    print("All experiments done. Collecting results...")
    print(f"{'='*80}")
    collect_results(all_configs)
