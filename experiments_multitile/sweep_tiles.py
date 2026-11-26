"""
Sweep over composed (multi-tile) maps for the GLIDE variants.

Runs in one process so the per-tile planner cache is paid once, then every
trial reuses it. Writes one CSV row per trial.

usage: python sweep_tiles.py <2x2|3x3> <n_seeds> <N ...>
env:   START_SEED, GLIDE_VARIANT, STAGGER, ADH_CANDIDATES,
       BOUNDARY_RETRIES, BOUNDARY_CANDIDATES, CUDA_VISIBLE_DEVICES
"""
import csv
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmf.scripts.inference.inference_multi_agent import run_multi_agent_trial, tensor_args
from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig
from mmf.common.experiments.experiments import get_result_dir_from_trial_config
from mmf.config.mmf_experiment_configs import (
    EnvTestTwoByTwoRobotPlanarDiskRandom, EnvTestThreeByThreeRobotPlanarDiskRandom)

from torch_robotics.environments.env_highways_2d import EnvHighways2D
GRIDS = {'2x2': EnvTestTwoByTwoRobotPlanarDiskRandom,
         '3x3': EnvTestThreeByThreeRobotPlanarDiskRandom}


def _sample_in_tile(env_sdf, n, taken_margin=0.2, obstacle_margin=0.2, tries=20000):
    """Positions inside one tile, clear of obstacles and of each other."""
    pts = None
    for _ in range(n):
        for _ in range(tries):
            q = (torch.rand(1, 2) * 1.9 - 0.95).to(**tensor_args)
            if not bool(torch.all(env_sdf(q) > obstacle_margin)):
                continue
            if pts is not None and not bool(
                    torch.all(torch.norm(q - pts, dim=1) > taken_margin)):
                continue
            pts = q if pts is None else torch.cat([pts, q], dim=0)
            break
        else:
            raise RuntimeError(f"could not place {n} agents in one tile")
    return [p for p in pts]


def build_problem(problem, n_agents):
    """
    The shipped configs cap out well below the team sizes we want: they index a
    fixed list of hand-written skeletons (24 for the 3x3) and rejection-sample
    every agent into a single tile's box, which saturates and then never
    terminates.

    Past the list, reuse the route patterns cyclically. Sample positions per
    tile rather than globally: an agent's start is offset by the transform of
    the first tile of its skeleton, so agents starting in different tiles do not
    need to be separated from each other. Goals follow the last tile likewise.
    """
    opts = problem.agent_skeleton_options
    if n_agents <= len(opts):
        return problem.get_planning_problem(n_agents)

    skeletons = [opts[i % len(opts)] for i in range(n_agents)]
    env_sdf = EnvHighways2D(tensor_args=tensor_args).grid_map_sdf_obj_fixed

    def grouped(pick):
        groups = {}
        for i, sk in enumerate(skeletons):
            groups.setdefault(tuple(pick(sk)), []).append(i)
        out = [None] * n_agents
        for tile, idxs in groups.items():
            for i, p in zip(idxs, _sample_in_tile(env_sdf, len(idxs))):
                out[i] = p
        return out

    starts = grouped(lambda sk: sk[0])
    goals = grouped(lambda sk: sk[-1])
    return starts, goals, problem.global_model_ids, skeletons


_start_seed = int(os.environ.get("START_SEED", "0"))
grid = sys.argv[1]
n_seeds = int(sys.argv[2])
agent_counts = [int(a) for a in sys.argv[3:]] or [5, 10, 15]

out_csv = (f"comparison_results/revision/cmp_{os.environ.get('GLIDE_VARIANT','GLIDE')}"
           f"_{grid}_{datetime.now():%Y%m%d-%H%M%S}.csv")
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
rows = []

for n_agents in agent_counts:
    for seed in range(_start_seed, _start_seed + n_seeds):
        torch.random.manual_seed(seed)
        problem = GRIDS[grid]()
        starts, goals, model_ids, skeletons = build_problem(problem, n_agents)

        cfg = MultiAgentPlanningSingleTrialConfig()
        cfg.num_agents = n_agents
        cfg.instance_name = f"tiles_{grid}_N{n_agents}_s{seed}"
        cfg.multi_agent_planner_class = os.environ.get("GLIDE_VARIANT", "GLIDE")
        cfg.single_agent_planner_class = "FlowMatching"
        cfg.stagger_start_time_dt = int(os.environ.get("STAGGER", "0"))
        # Coordination cost grows faster than linearly with team size; a flat
        # cap would truncate the large runs and read as a failure.
        cfg.runtime_limit = max(60 * 60, 90 * n_agents)
        cfg.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
        cfg.render_animation = False
        cfg.generate_paper_figures = False
        cfg.paper_figures_dir = None
        cfg.global_model_ids = model_ids
        cfg.agent_skeleton_l = skeletons
        cfg.start_state_pos_l = starts
        cfg.goal_state_pos_l = goals

        t0 = time.time()
        status, ncoll, adherence = "EXCEPTION", -1, float('nan')
        ptime = float('nan')
        try:
            run_multi_agent_trial(cfg)
            import pickle
            rd = get_result_dir_from_trial_config(cfg, cfg.time_str, 0)
            with open(os.path.join(rd, 'results.pkl'), 'rb') as fh:
                res = pickle.load(fh)
            status = str(getattr(res, 'success_status', 'NONE')).split('.')[-1]
            ncoll = getattr(res, 'num_collisions_in_solution', -1)
            adherence = getattr(res, 'data_adherence', float('nan'))
            ptime = getattr(res, 'planning_time', float('nan'))
        except Exception:
            traceback.print_exc()
        elapsed = time.time() - t0

        row = dict(grid=grid, planner=os.environ.get("GLIDE_VARIANT", "GLIDE"),
                   num_agents=n_agents, seed=seed, status=status,
                   num_collisions=ncoll, data_adherence=adherence,
                   planning_time_s=ptime, wall_time_s=round(elapsed, 1))
        rows.append(row)
        print(f"RESULT {row}", flush=True)

        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

print(f"\nWROTE {out_csv}")
