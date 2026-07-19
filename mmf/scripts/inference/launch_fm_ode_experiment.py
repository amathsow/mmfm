"""
FM ODE Solver Ablation + FM vs DDPM — Single-Agent Experiment.

Compares three FM ODE solvers and DDPM at equivalent step budgets:

  FM Solvers : Euler, RK4, RK45  (swept over n_flow_steps = 5,10,15,25)
  DDPM       : run at its trained n_diffusion_steps (equivalent step count)
  Metrics    : Success Rate (SR) and Planning Time
  Envs       : EnvEmpty2D, EnvConveyor2D, EnvHighways2D

Key hypotheses:
  1. FM Euler matches RK4/RK45 at every step budget (OT-CFM near-straight paths).
  2. FM outperforms DDPM at the same number of steps.

Usage (from MMFM root):
  python mmf/scripts/inference/launch_fm_ode_experiment.py
  python mmf/scripts/inference/launch_fm_ode_experiment.py --test
  python mmf/scripts/inference/launch_fm_ode_experiment.py --pairs 100
  python mmf/scripts/inference/launch_fm_ode_experiment.py --no-ddpm
  python mmf/scripts/inference/launch_fm_ode_experiment.py --plot
"""

import os
import sys
import time
import argparse
from datetime import datetime

import numpy as np
import torch

# ── paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MMFM_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, '../../..'))
MMF_ROOT   = os.path.join(MMFM_ROOT, 'mmf')

sys.path.insert(0, MMFM_ROOT)
sys.path.insert(0, MMF_ROOT)

FM_TRAINED_MODELS_DIR  = os.path.join(MMFM_ROOT, 'mmf_trained_models')
MMD_TRAINED_MODELS_DIR = os.path.join(MMFM_ROOT, 'mmd', 'data_trained_models')
RESULTS_DIR            = os.path.join(MMFM_ROOT, 'fm_ode_results')

sys.path.insert(0, os.path.join(MMFM_ROOT, 'mmd'))

# ── experiment config ──────────────────────────────────────────────────────────

ENVIRONMENTS = [
    'EnvEmpty2D-RobotPlanarDisk',
    'EnvConveyor2D-RobotPlanarDisk',
    'EnvHighways2D-RobotPlanarDisk',
]

SOLVERS       = ['euler', 'rk4', 'rkf45']
DEFAULT_STEPS = [5, 10, 15, 25]
DEFAULT_PAIRS = 50
N_SAMPLES     = 64


# ── FM model loading ───────────────────────────────────────────────────────────

def _find_model_dir(env_name: str) -> str:
    model_env = env_name.split('-')[0]
    if not os.path.isdir(FM_TRAINED_MODELS_DIR):
        raise FileNotFoundError(f"FM models dir not found: {FM_TRAINED_MODELS_DIR}")
    for d in os.listdir(FM_TRAINED_MODELS_DIR):
        if model_env in d:
            return os.path.join(FM_TRAINED_MODELS_DIR, d)
    raise FileNotFoundError(f"No FM model for '{model_env}' in {FM_TRAINED_MODELS_DIR}")


def _load_resources(env_name: str, tensor_args: dict):
    """Load FM model, dataset, and task for one environment."""
    from math import ceil
    from mmf.trainer.train_loaders import get_dataset, get_model
    from mmf.utils.loading import load_params_from_yaml
    from mmf.models import TemporalUnet, UNET_DIM_MULTS
    from mmf.models.flow_matching.flow_matching_guides import FlowMatchingGuideManager
    from mmf.config.mmf_params import MMFParams as params
    from mp_baselines.planners.costs.cost_functions import (
        CostCollision, CostGPTrajectory, CostComposite,
    )
    from torch_robotics.torch_utils.torch_utils import freeze_torch_model_params

    model_dir = _find_model_dir(env_name)
    args = load_params_from_yaml(os.path.join(model_dir, 'args.yaml'))

    train_subset, _, _, _ = get_dataset(
        dataset_class='TrajectoryDataset',
        use_extra_objects=True,
        obstacle_cutoff_margin=0.05,
        **args,
        tensor_args=tensor_args,
    )
    dataset = train_subset.dataset
    task    = dataset.task
    robot   = dataset.robot
    n_sup   = dataset.n_support_points
    dt      = params.trajectory_duration / n_sup
    robot.dt = dt

    unet_cfg = dict(
        state_dim=dataset.state_dim,
        n_support_points=n_sup,
        unet_input_dim=args['unet_input_dim'],
        dim_mults=UNET_DIM_MULTS[args['unet_dim_mults_option']],
    )
    model = get_model(
        model_class='FlowMatchingModel',
        model=TemporalUnet(**unet_cfg),
        tensor_args=tensor_args,
        n_flow_steps=25,
        sigma_min=args.get('sigma_min', 1e-4),
        loss_type=args.get('loss_type', 'optimal_transport'),
        use_guidance=True,
        n_guide_steps=params.n_guide_steps,
        start_guide_fraction=params.start_guide_fraction,
        **unet_cfg,
    )

    ckpt_dir = os.path.join(model_dir, 'checkpoints')
    ckpt = os.path.join(model_dir, 'checkpoints', 'ema_model_current_state_dict.pth')
    if not os.path.isfile(ckpt):
        cands = sorted(f for f in os.listdir(ckpt_dir)
                       if 'ema_model' in f and f.endswith('.pth'))
        if not cands:
            raise FileNotFoundError(f"No checkpoint in {ckpt_dir}")
        ckpt = os.path.join(ckpt_dir, cands[-1])
    model.load_state_dict(torch.load(ckpt, map_location=tensor_args['device']))
    model.eval()
    freeze_torch_model_params(model)

    coll_fields = task.get_collision_fields()
    weights = [params.weight_grad_cost_collision] * len(coll_fields) + [0.0]
    cost = CostComposite(
        robot, n_sup,
        [CostCollision(robot, n_sup, field=cf, sigma_coll=1.0,
                       tensor_args=tensor_args) for cf in coll_fields]
        + [CostGPTrajectory(robot, n_sup, dt, sigma_gp=1.0,
                            tensor_args=tensor_args)],
        weights_cost_l=weights,
        tensor_args=tensor_args,
    )
    guide = FlowMatchingGuideManager(
        dataset=dataset, cost=cost, clip_grad=True,
        interpolate_trajectories_for_collision=True,
        num_interpolated_points_for_collision=ceil(
            n_sup * params.factor_num_interpolated_points_for_collision),
        tensor_args=tensor_args,
    )
    model.set_guide_manager(guide)
    print(f"  Loaded {env_name}")
    return model, dataset, task


# ── single-pair inference ──────────────────────────────────────────────────────

def _run_one_pair(model, dataset, task, start, goal,
                  solver: str, n_steps: int, n_samples: int,
                  tensor_args: dict):
    """Run FM inference for one start/goal pair. Returns (success, t, n_free)."""
    model.n_flow_steps = n_steps
    hard_conds = dataset.get_hard_conditions(
        torch.vstack([start, goal]), normalize=True)
    t0 = time.perf_counter()
    with torch.no_grad():
        trajs_norm = model.run_inference(
            context=None, hard_conds=hard_conds,
            n_samples=n_samples, horizon=dataset.n_support_points,
            sampling_method=solver,
        )
    t_elapsed = time.perf_counter() - t0
    trajs = dataset.unnormalize_trajectories(trajs_norm.unsqueeze(0))[0]
    _, _, free, _, _ = task.get_trajs_collision_and_free(trajs, return_indices=True)
    n_free = 0 if free is None else len(free)
    return n_free > 0, t_elapsed, n_free


# ── DDPM loading + inference ───────────────────────────────────────────────────

def _load_ddpm_resources(env_name: str, tensor_args: dict):
    """Load DDPM (MMD diffusion) model, dataset, task and guide."""
    from math import ceil
    from mmd.trainer import get_dataset as mmd_get_dataset, get_model as mmd_get_model
    from mmd.utils.loading import load_params_from_yaml as mmd_load_params
    from mmd.models import TemporalUnet as MMDUnet, UNET_DIM_MULTS as MMD_MULTS
    from mmd.models.diffusion_models.guides import GuideManagerTrajectoriesWithVelocity
    from mp_baselines.planners.costs.cost_functions import (
        CostCollision, CostGPTrajectory, CostComposite,
    )
    from torch_robotics.torch_utils.torch_utils import freeze_torch_model_params
    from mmf.config.mmf_params import MMFParams as params

    model_dir = os.path.join(MMD_TRAINED_MODELS_DIR, env_name)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"No DDPM model at {model_dir}")

    prev_cwd = os.getcwd()
    try:
        os.chdir(os.path.join(MMFM_ROOT, 'mmd', 'scripts', 'inference'))
        args = mmd_load_params(os.path.join(model_dir, 'args.yaml'))
        train_subset, _, _, _ = mmd_get_dataset(
            dataset_class='TrajectoryDataset',
            use_extra_objects=True,
            obstacle_cutoff_margin=0.05,
            **args,
            tensor_args=tensor_args,
        )
    finally:
        os.chdir(prev_cwd)

    dataset = train_subset.dataset
    task    = dataset.task
    robot   = dataset.robot
    n_sup   = dataset.n_support_points
    dt      = params.trajectory_duration / n_sup
    robot.dt = dt

    unet_cfg = dict(
        state_dim=dataset.state_dim,
        n_support_points=n_sup,
        unet_input_dim=args['unet_input_dim'],
        dim_mults=MMD_MULTS[args['unet_dim_mults_option']],
    )
    model = mmd_get_model(
        model_class=args.get('diffusion_model_class', 'GaussianDiffusionModel'),
        model=MMDUnet(**unet_cfg),
        tensor_args=tensor_args,
        n_diffusion_steps=args['n_diffusion_steps'],
        predict_epsilon=args.get('predict_epsilon', True),
        variance_schedule=args.get('variance_schedule', 'exponential'),
        **unet_cfg,
    )
    ckpt_dir = os.path.join(model_dir, 'checkpoints')
    ckpt = os.path.join(model_dir, 'checkpoints', 'ema_model_current_state_dict.pth')
    if not os.path.isfile(ckpt):
        cands = sorted(f for f in os.listdir(ckpt_dir)
                       if 'ema_model' in f and f.endswith('.pth'))
        if not cands:
            raise FileNotFoundError(f"No checkpoint in {ckpt_dir}")
        ckpt = os.path.join(ckpt_dir, cands[-1])
    model.load_state_dict(torch.load(ckpt, map_location=tensor_args['device']))
    model.eval()
    freeze_torch_model_params(model)

    coll_fields = task.get_collision_fields()
    weights = [params.weight_grad_cost_collision] * len(coll_fields) + [0.0]
    cost = CostComposite(
        robot, n_sup,
        [CostCollision(robot, n_sup, field=cf, sigma_coll=1.0,
                       tensor_args=tensor_args) for cf in coll_fields]
        + [CostGPTrajectory(robot, n_sup, dt, sigma_gp=1.0,
                            tensor_args=tensor_args)],
        weights_cost_l=weights,
        tensor_args=tensor_args,
    )
    guide = GuideManagerTrajectoriesWithVelocity(
        dataset=dataset, cost=cost, clip_grad=True,
        interpolate_trajectories_for_collision=True,
        num_interpolated_points_for_collision=ceil(
            n_sup * params.factor_num_interpolated_points_for_collision),
        tensor_args=tensor_args,
    )
    print(f"  Loaded DDPM {env_name}  (n_diffusion_steps={model.n_diffusion_steps})")
    return model, dataset, task, guide


def _run_one_pair_ddpm(model, dataset, task, guide, start, goal,
                       n_samples: int, tensor_args: dict):
    """DDPM inference for one start/goal pair. Returns (success, t, n_free)."""
    from math import ceil
    from mmf.config.mmf_params import MMFParams as params
    hard_conds = dataset.get_hard_conditions(
        torch.vstack([start, goal]), normalize=True)
    n_guide_steps = params.n_guide_steps
    t_start_guide = ceil(params.start_guide_fraction * model.n_diffusion_steps)
    t0 = time.perf_counter()
    trajs_norm = model.run_inference(
        context=None, hard_conds=hard_conds,
        n_samples=n_samples, horizon=dataset.n_support_points,
        guide=guide, n_guide_steps=n_guide_steps,
        t_start_guide=t_start_guide,
        noise_std_extra_schedule_fn=lambda x: 0.5,
    )
    t_elapsed = time.perf_counter() - t0
    trajs = dataset.unnormalize_trajectories(trajs_norm.unsqueeze(0))[0]
    _, _, free, _, _ = task.get_trajs_collision_and_free(trajs, return_indices=True)
    n_free = 0 if free is None else len(free)
    return n_free > 0, t_elapsed, n_free


# ── main experiment ────────────────────────────────────────────────────────────

def run_experiment(environments, solvers, n_steps_list, run_ddpm,
                   n_pairs, n_samples, seed: int = 42):
    import pandas as pd
    from torch_robotics.torch_utils.seed import fix_random_seed

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    csv_path  = os.path.join(RESULTS_DIR, f'fm_ode_{timestamp}.csv')
    print(f"Results saved incrementally to: {csv_path}\n")

    rows = []

    def _flush(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    tensor_args = {'device': torch.device('cuda'), 'dtype': torch.float32}

    for env_name in environments:
        print(f"\n{'='*60}\n  {env_name}\n{'='*60}")

        model, dataset, task = _load_resources(env_name, tensor_args)

        # DDPM (optional)
        ddpm_model = ddpm_dataset = ddpm_task = ddpm_guide = None
        if run_ddpm:
            try:
                ddpm_model, ddpm_dataset, ddpm_task, ddpm_guide = \
                    _load_ddpm_resources(env_name, tensor_args)
            except Exception as e:
                print(f"  Warning: could not load DDPM for {env_name}: {e}")

        # Shared start/goal pairs for all solver/step combinations
        fix_random_seed(seed)
        pairs, n_tries = [], 0
        while len(pairs) < n_pairs and n_tries < n_pairs * 20:
            n_tries += 1
            q = task.random_coll_free_q(n_samples=2)
            s, g = q[0], q[1]
            if torch.linalg.norm(s - g) > dataset.threshold_start_goal_pos:
                pairs.append((s.clone(), g.clone()))
        if len(pairs) < n_pairs:
            print(f"  Warning: only {len(pairs)}/{n_pairs} valid pairs")
        print(f"  {len(pairs)} start/goal pairs generated\n")

        for solver in solvers:
            for n_steps in n_steps_list:
                ok_l, t_l, nf_l = [], [], []
                print(f"  [{solver.upper():6s}] steps={n_steps:2d} ...",
                      end='', flush=True)
                for s, g in pairs:
                    try:
                        ok, t, nf = _run_one_pair(
                            model, dataset, task, s, g,
                            solver, n_steps, n_samples, tensor_args)
                        ok_l.append(float(ok))
                        t_l.append(t)
                        nf_l.append(nf)
                    except Exception as e:
                        print(f"\n    ERROR: {e}")
                if ok_l:
                    row = dict(
                        environment=env_name,
                        solver=solver,
                        n_steps=n_steps,
                        success_rate=float(np.mean(ok_l)),
                        avg_planning_time=float(np.mean(t_l)),
                        std_planning_time=float(np.std(t_l)),
                        avg_n_free_trajs=float(np.mean(nf_l)),
                        n_pairs=len(ok_l),
                    )
                    _flush(row)
                    print(f"  SR={row['success_rate']:.3f}"
                          f"  t={row['avg_planning_time']:.3f}s"
                          f"  free={row['avg_n_free_trajs']:.1f}/{n_samples}")

        # ── DDPM at its trained step count ────────────────────────
        if ddpm_model is not None:
            n_steps_ddpm = ddpm_model.n_diffusion_steps
            ok_l, t_l, nf_l = [], [], []
            print(f"  [DDPM  ] steps={n_steps_ddpm:2d} ...", end='', flush=True)
            for s, g in pairs:
                try:
                    ok, t, nf = _run_one_pair_ddpm(
                        ddpm_model, ddpm_dataset, ddpm_task, ddpm_guide,
                        s, g, n_samples, tensor_args)
                    ok_l.append(float(ok)); t_l.append(t); nf_l.append(nf)
                except Exception as e:
                    print(f"\n    ERROR: {e}")
            if ok_l:
                row = dict(
                    environment=env_name,
                    solver='ddpm',
                    n_steps=n_steps_ddpm,
                    success_rate=float(np.mean(ok_l)),
                    avg_planning_time=float(np.mean(t_l)),
                    std_planning_time=float(np.std(t_l)),
                    avg_n_free_trajs=float(np.mean(nf_l)),
                    n_pairs=len(ok_l),
                )
                _flush(row)
                print(f"  SR={row['success_rate']:.3f}"
                      f"  t={row['avg_planning_time']:.3f}s"
                      f"  free={row['avg_n_free_trajs']:.1f}/{n_samples}")

    print(f"\nDone. Results: {csv_path}")
    return csv_path


# ── plotting ───────────────────────────────────────────────────────────────────

def plot_results(csv_path: str, out_png: str = ''):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    out_png = out_png or csv_path.replace('.csv', '_grid.png')

    envs = [e for e in ENVIRONMENTS if e in df['environment'].unique()]
    ENV_LABELS = {
        'EnvEmpty2D-RobotPlanarDisk':    'Empty',
        'EnvConveyor2D-RobotPlanarDisk': 'Conveyor',
        'EnvHighways2D-RobotPlanarDisk': 'Highways',
    }
    _icon_dir = os.path.dirname(csv_path)
    ENV_ICONS = {
        'EnvEmpty2D-RobotPlanarDisk':    os.path.join(_icon_dir, 'empty_map.png'),
        'EnvConveyor2D-RobotPlanarDisk': os.path.join(_icon_dir, 'conveyor_map.png'),
        'EnvHighways2D-RobotPlanarDisk': os.path.join(_icon_dir, 'highways_map.png'),
    }
    SOLVER_STYLES = {
        'euler': dict(color='#4C72B0', marker='o', linestyle='-',
                      linewidth=2.0, label='Euler'),
        'rk4':   dict(color='#DD8452', marker='s', linestyle='--',
                      linewidth=2.0, label='RK4'),
        'rkf45': dict(color='#55A868', marker='^', linestyle=':',
                      linewidth=2.0, label='RK45'),
    }

    metrics = [
        ('success_rate',      'Success Rate',     'SR',       (0.0, 1.05)),
        ('avg_planning_time', 'Planning Time (s)', 'Time (s)', None),
    ]

    n_rows = len(envs)
    n_cols = len(metrics)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.5 * n_cols, 1.8 * n_rows),
                             squeeze=False)

    for row, env in enumerate(envs):
        df_env = df[df['environment'] == env]

        for col, (metric, col_title, ylabel, ylim) in enumerate(metrics):
            ax = axes[row][col]

            for solver, style in SOLVER_STYLES.items():
                df_s = df_env[df_env['solver'] == solver].sort_values('n_steps')
                if df_s.empty:
                    continue
                st = style.copy()
                label = st.pop('label')
                ax.plot(df_s['n_steps'], df_s[metric], label=label, **st)

            # DDPM: horizontal dashed line at its fixed step count
            df_ddpm = df_env[df_env['solver'] == 'ddpm']
            if not df_ddpm.empty:
                val      = df_ddpm[metric].mean()
                n_ddpm   = int(df_ddpm['n_steps'].iloc[0])
                ax.axhline(val, color='#C44E52', linestyle='--',
                           linewidth=1.8, zorder=4,
                           label=f'DDPM ({n_ddpm} steps)')
                ax.axvline(n_ddpm, color='#C44E52', linestyle=':',
                           linewidth=1.0, alpha=0.4)

            if ylim:
                ax.set_ylim(*ylim)
            if metric == 'success_rate':
                ax.axhline(1.0, color='green', ls=':', lw=1.0, alpha=0.4)
            if row == n_rows - 1:
                ax.set_xlabel('Flow Integration Steps', fontsize=6, fontweight='bold')
            else:
                ax.set_xlabel('')
                ax.tick_params(labelbottom=False)
            ax.tick_params(labelsize=6)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            if row == 0:
                ax.set_title(col_title, fontsize=7, fontweight='bold', pad=4)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=6)
                # embed map icon in the centre of the SR subplot
                icon_path = ENV_ICONS.get(env, '')
                if metric == 'success_rate' and icon_path and os.path.exists(icon_path):
                    from matplotlib.image import imread
                    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
                    img = imread(icon_path)
                    axins = inset_axes(ax, width='65%', height='65%',
                                       loc='lower center',
                                       bbox_to_anchor=(0, -0.02, 1, 1),
                                       bbox_transform=ax.transAxes)
                    axins.imshow(img)
                    axins.axis('off')
                    axins.set_title(f"{ENV_LABELS.get(env, env)} Map",
                                    fontsize=7, fontweight='bold', pad=2)

    # Shared legend — collect FM handles + DDPM if present
    handles = []
    for solver, style in SOLVER_STYLES.items():
        st = style.copy(); label = st.pop('label')
        handles.append(plt.Line2D([0], [0], label=label, **st))
    # Add DDPM entry if it appears in any env
    if 'ddpm' in df['solver'].values:
        n_ddpm = int(df[df['solver'] == 'ddpm']['n_steps'].iloc[0])
        handles.append(plt.Line2D([0], [0], color='#C44E52', linestyle='--',
                                   linewidth=1.8, label='DDPM'))

    leg = fig.legend(handles, [h.get_label() for h in handles],
               loc='upper center', ncol=len(handles),
               bbox_to_anchor=(0.5, 1.03), fontsize=7, frameon=True)
    for text in leg.get_texts():
        text.set_fontweight('bold')

    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.4)
    fig.subplots_adjust(top=0.95)
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f"Saved: {out_png}")


# ── entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='FM ODE solver ablation: Euler vs RK4 vs RK45')
    parser.add_argument('--test',   action='store_true',
                        help='Quick smoke-test: 1 env, 2 pairs, steps=5,10')
    parser.add_argument('--pairs',  type=int, default=DEFAULT_PAIRS,
                        help=f'Start/goal pairs per combination (default {DEFAULT_PAIRS})')
    parser.add_argument('--steps',  type=str, default='',
                        help='Comma-separated n_flow_steps (default: 5,10,15,25)')
    parser.add_argument('--solvers', type=str, default='',
                        help='Comma-separated solvers (default: euler,rk4,rkf45)')
    parser.add_argument('--envs',    type=str, default='',
                        help='Comma-separated environment names')
    parser.add_argument('--no-ddpm', action='store_true',
                        help='Skip DDPM comparison, run FM only')
    parser.add_argument('--seed',    type=int, default=42)
    parser.add_argument('--plot',   action='store_true',
                        help='Plot latest CSV instead of running experiment')
    parser.add_argument('--csv',    type=str, default='',
                        help='Specific CSV path for --plot')
    args = parser.parse_args()

    # ── plot-only mode ─────────────────────────────────────────────────────────
    if args.plot:
        import glob as _glob
        csv_path = args.csv
        if not csv_path:
            cands = sorted(_glob.glob(os.path.join(RESULTS_DIR, 'fm_ode_*.csv')))
            if not cands:
                raise FileNotFoundError(f"No fm_ode_*.csv in {RESULTS_DIR}")
            csv_path = cands[-1]
        plot_results(csv_path)
        return

    # ── experiment config ──────────────────────────────────────────────────────
    run_ddpm = not args.no_ddpm

    if args.test:
        environments = ['EnvConveyor2D-RobotPlanarDisk']
        solvers      = ['euler', 'rk4']
        n_steps_l    = [5, 10]
        n_pairs      = 2
        print("[ TEST MODE ]")
    else:
        environments = ENVIRONMENTS
        solvers      = SOLVERS
        n_steps_l    = DEFAULT_STEPS
        n_pairs      = args.pairs

    if args.envs:
        environments = [e.strip() for e in args.envs.split(',')]
    if args.solvers:
        solvers = [s.strip() for s in args.solvers.split(',')]
    if args.steps:
        n_steps_l = [int(s) for s in args.steps.split(',')]

    total = len(environments) * len(solvers) * len(n_steps_l) * n_pairs
    print(f"\n{'='*60}")
    print(f"  FM ODE Solver Ablation + DDPM")
    print(f"  Environments   : {environments}")
    print(f"  FM solvers     : {solvers}")
    print(f"  Flow steps     : {n_steps_l}")
    print(f"  DDPM           : {'yes' if run_ddpm else 'no (--no-ddpm)'}")
    print(f"  Pairs/combo    : {n_pairs}")
    print(f"  Total trials   : {total}")
    print(f"{'='*60}\n")

    csv_path = run_experiment(
        environments=environments,
        solvers=solvers,
        n_steps_list=n_steps_l,
        run_ddpm=run_ddpm,
        n_pairs=n_pairs,
        n_samples=N_SAMPLES,
        seed=args.seed,
    )

    print("\nGenerating plot...")
    plot_results(csv_path)


if __name__ == '__main__':
    main()
