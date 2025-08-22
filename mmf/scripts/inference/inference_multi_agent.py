"""
MMF Multi-agent inference runner using MMF+PP vector-field corrections.

License: MIT (c) 2025, Amath SOW
"""
# Standard imports.
import os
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

# Project imports.
from experiment_launcher import single_experiment_yaml, run_experiment
from mp_baselines.planners.costs.cost_functions import CostCollision, CostComposite, CostGPTrajectory, CostConstraint
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel
from mmf.trainer.train_loaders import get_dataset, get_model
from mmf.utils.loading import load_params_from_yaml
from torch_robotics.robots import *
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.torch_utils.torch_timer import TimerCUDA
from torch_robotics.torch_utils.torch_utils import get_torch_device, freeze_torch_model_params
from torch_robotics.trajectory.metrics import compute_smoothness, compute_path_length, compute_variance_waypoints, \
    compute_average_acceleration, compute_average_acceleration_from_pos_vel, compute_path_length_from_pos
from torch_robotics.trajectory.utils import interpolate_traj_via_points
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer
from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
from mmf.planners.multi_agent import CBS, PrioritizedPlanning, PIBT
from mmf.planners.single_agent import FlowMatchingPlanner, FlowMatchingEnsemble
from mmf.common.constraints import MultiPointConstraint, VertexConstraint, EdgeConstraint
from mmf.common.conflicts import VertexConflict, PointConflict, EdgeConflict
from mmf.common.trajectory_utils import smooth_trajs, densify_trajs
from mmf.common import compute_collision_intensity, is_multi_agent_start_goal_states_valid, global_pad_paths, \
    get_start_goal_pos_circle, get_state_pos_column, get_start_goal_pos_boundary, get_start_goal_pos_random_in_env
from mmf.common.pretty_print import *
from mmf.config.mmf_params import MMFParams as params
from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig, MultiAgentPlanningSingleTrialResult, \
    get_result_dir_from_trial_config, TrialSuccessStatus
from torch_robotics.environments import *

allow_ops_in_compiled_graph()

TRAINED_MODELS_DIR = 'mmf_trained_models/'
device = 'cuda'
device = get_torch_device(device)
tensor_args = {'device': device, 'dtype': torch.float32}


def run_multi_agent_trial(test_config: MultiAgentPlanningSingleTrialConfig):
    # ============================
    # Start time per agent.
    # ============================
    start_time_l = [i * test_config.stagger_start_time_dt for i in range(test_config.num_agents)]

    # ============================
    # Arguments for the high/low level planner.
    # ============================
    # Base low-level planner args
    low_level_planner_model_args = {
        'planner_alg': 'flow_matching',
        'n_samples': getattr(params, 'n_samples', 64),
        'n_flow_steps': 25,
        'use_guidance': True,
        'n_guide_steps': 2,
        'guide_scale': 5.0,
        'start_guide_fraction': 0.8,
        'sampling_method': 'rkf45',
        'trajectory_duration': getattr(params, 'trajectory_duration', 1.0),
        'device': params.device if hasattr(params, 'device') else device,
        'debug': False,
        'seed': getattr(params, 'seed', 0),
        'results_dir': getattr(params, 'results_dir', 'results'),
        'tensor_args': tensor_args,
    }

    # Detect OT model
    is_ot_model = False
    if test_config.single_agent_planner_class == "FlowMatching":
        model_env_name = test_config.global_model_ids[0][0].split('-')[0]
        model_dir = None
        if os.path.exists(TRAINED_MODELS_DIR):
            for subdir in os.listdir(TRAINED_MODELS_DIR):
                if model_env_name in subdir:
                    model_dir = os.path.join(TRAINED_MODELS_DIR, subdir)
                    break
        if model_dir and os.path.exists(os.path.join(model_dir, 'args.yaml')):
            try:
                import yaml
                with open(os.path.join(model_dir, 'args.yaml'), 'r') as f:
                    training_config = yaml.safe_load(f)
                    is_ot_model = training_config.get('loss_type', '') == 'optimal_transport'
            except Exception:
                is_ot_model = False

    if is_ot_model:
        print(CYAN + "Detected OT Flow Matching model - using OT-optimized planner defaults" + RESET)
        low_level_planner_model_args.update({
            'n_flow_steps': 32,
            'n_guide_steps': 4,
            'guide_scale': 10.0,
            'start_guide_fraction': 0.6,
            'sampling_method': 'rkf45',
        })

    # MMF+PP constraints defaults
    mmf_pp_constraint_params = {
        'lambda_repulsion_base': 2.0,
        'lambda_goal_attraction': 0.1,
        'priority_lambda_multiplier': 0.5,
        'influence_radius_multiplier': 4.0,
        'constraint_epsilon': 1e-4,
        'use_priority_scaling': True,
        'constraint_integration_method': 'rkf45',
        'adaptive_lambda_scaling': True,
        'smooth_repulsion_falloff': True,
    }
    low_level_planner_model_args.update(mmf_pp_constraint_params)

    print(CYAN + "Low-level planner default args:" + RESET)
    for k in ['n_flow_steps', 'n_samples', 'use_guidance', 'guide_scale', 'sampling_method']:
        print(f"  - {k}: {low_level_planner_model_args.get(k)}")
    print(CYAN + "MMF+PP constraints (defaults):" + RESET)
    print(f"  - lambda_repulsion_base: {mmf_pp_constraint_params['lambda_repulsion_base']}")
    print(f"  - lambda_goal_attraction: {mmf_pp_constraint_params['lambda_goal_attraction']}")
    print(f"  - priority_lambda_multiplier: {mmf_pp_constraint_params['priority_lambda_multiplier']}")
    print(f"  - influence_radius_multiplier: {mmf_pp_constraint_params['influence_radius_multiplier']}")
    print(f"  - integration: {mmf_pp_constraint_params['constraint_integration_method']}")

    # ============================
    # High-level planner args
    # ============================
    high_level_planner_model_args = {
        'is_xcbs': True if test_config.multi_agent_planner_class in ["XECBS", "XCBS"] else False,
        'is_ecbs': True if test_config.multi_agent_planner_class in ["ECBS", "XECBS"] else False,
        'start_time_l': start_time_l,
        'runtime_limit': test_config.runtime_limit,
        'conflict_type_to_constraint_types': {PointConflict: {MultiPointConstraint}},
    }

    # ============================
    # Create results dir
    # ============================
    results_dir = get_result_dir_from_trial_config(test_config, test_config.time_str, test_config.trial_number)
    os.makedirs(results_dir, exist_ok=True)
    num_agents = test_config.num_agents

    # ============================
    # Problem start / goal
    # ============================
    start_l = test_config.start_state_pos_l
    goal_l = test_config.goal_state_pos_l
    global_model_ids = test_config.global_model_ids
    agent_skeleton_l = test_config.agent_skeleton_l

    # ============================
    # Build reference transforms & model ids
    # ============================
    reference_agent_skeleton = [[r, c] for r in range(len(global_model_ids))
                                for c in range(len(global_model_ids[0]))]

    tile_width = 2.0
    tile_height = 2.0
    global_model_transforms = [[torch.tensor([x * tile_width, -y * tile_height], **tensor_args)
                                for x in range(len(global_model_ids[0]))] for y in range(len(global_model_ids))]

    # ============================
    # choose low-level planner class
    # ============================
    if test_config.single_agent_planner_class == "FlowMatching":
        low_level_planner_class = FlowMatchingPlanner
    elif test_config.single_agent_planner_class == "FlowMatchingEnsemble":
        low_level_planner_class = FlowMatchingEnsemble
    else:
        raise ValueError(f'Unknown single agent planner class: {test_config.single_agent_planner_class}')

    # ============================
    # Create reference agent planner (for robot/task)
    # ============================
    reference_agent_transforms = {}
    reference_agent_model_ids = {}
    for skeleton_step in range(len(reference_agent_skeleton)):
        coord = reference_agent_skeleton[skeleton_step]
        reference_agent_transforms[skeleton_step] = global_model_transforms[coord[0]][coord[1]]
        reference_agent_model_ids[skeleton_step] = global_model_ids[coord[0]][coord[1]]
    reference_agent_model_ids = [reference_agent_model_ids[i] for i in range(len(reference_agent_model_ids))]

    low_level_planner_model_args['start_state_pos'] = torch.tensor([0.5, 0.9], **tensor_args)
    low_level_planner_model_args['goal_state_pos'] = torch.tensor([-0.5, 0.9], **tensor_args)
    low_level_planner_model_args['model_ids'] = reference_agent_model_ids
    low_level_planner_model_args['transforms'] = reference_agent_transforms

    if test_config.single_agent_planner_class == "FlowMatching":
        model_env_name = reference_agent_model_ids[0].split('-')[0]
        model_dir = None
        if os.path.exists(TRAINED_MODELS_DIR):
            for subdir in os.listdir(TRAINED_MODELS_DIR):
                if model_env_name in subdir:
                    model_dir = os.path.join(TRAINED_MODELS_DIR, subdir)
                    break
        if model_dir is None:
            raise ValueError(f"Could not find trained model for environment: {model_env_name}")
        low_level_planner_model_args['model_dir'] = model_dir

    reference_low_level_planner = low_level_planner_class(**low_level_planner_model_args)
    reference_task = reference_low_level_planner.task
    reference_robot = reference_low_level_planner.robot

    # ============================
    # Convert starts/goals to global
    # ============================
    start_l = [start_l[i] + global_model_transforms[agent_skeleton_l[i][0][0]][agent_skeleton_l[i][0][1]]
               for i in range(num_agents)]
    goal_l = [goal_l[i] + global_model_transforms[agent_skeleton_l[i][-1][0]][agent_skeleton_l[i][-1][1]]
              for i in range(num_agents)]

    # ============================
    # Build per-agent transforms & model ids
    # ============================
    agent_model_transforms_l = []
    agent_model_ids_l = []
    for agent_id in range(num_agents):
        agent_model_transforms = {}
        agent_model_ids = {}
        for skeleton_step in range(len(agent_skeleton_l[agent_id])):
            skeleton_model_coord = agent_skeleton_l[agent_id][skeleton_step]
            agent_model_transforms[skeleton_step] = global_model_transforms[skeleton_model_coord[0]][skeleton_model_coord[1]]
            agent_model_ids[skeleton_step] = global_model_ids[skeleton_model_coord[0]][skeleton_model_coord[1]]
        agent_model_transforms_l.append(agent_model_transforms)
        agent_model_ids_l.append(agent_model_ids)
    agent_model_ids_l = [[agent_model_ids_l[i][j] for j in range(len(agent_model_ids_l[i]))] for i in range(num_agents)]

    # ============================
    # Create low-level planners for each agent
    # ============================
    planners_creation_start_time = time.time()
    low_level_planner_l = []
    for i in range(num_agents):
        args_i = low_level_planner_model_args.copy()
        args_i['start_state_pos'] = start_l[i]
        args_i['goal_state_pos'] = goal_l[i]
        args_i['model_ids'] = agent_model_ids_l[i]
        args_i['transforms'] = agent_model_transforms_l[i]

        model_env_name = agent_model_ids_l[i][0].split('-')[0]
        model_dir = None
        if os.path.exists(TRAINED_MODELS_DIR):
            for subdir in os.listdir(TRAINED_MODELS_DIR):
                if model_env_name in subdir:
                    model_dir = os.path.join(TRAINED_MODELS_DIR, subdir)
                    break
        if model_dir is None:
            raise ValueError(f"Could not find trained model for environment: {model_env_name}")
        args_i['model_dir'] = model_dir

        low_level_planner_l.append(low_level_planner_class(**args_i))

    print('Planners creation time:', time.time() - planners_creation_start_time)
    print("\n\n")

    # ============================
    # Create the multi agent planner.
    # ============================
    if (test_config.multi_agent_planner_class in ["XECBS", "ECBS", "XCBS", "CBS"]):
        multi_agent_planner_class = CBS
    elif test_config.multi_agent_planner_class == "PP":
        multi_agent_planner_class = PrioritizedPlanning
    elif test_config.multi_agent_planner_class == "PIBT":
        multi_agent_planner_class = PIBT
    else:
        raise ValueError(f'Unknown multi agent planner class: {test_config.multi_agent_planner_class}')

    planner = multi_agent_planner_class(low_level_planner_l,
                                        start_l,
                                        goal_l,
                                        reference_task=reference_task,
                                        reference_robot=reference_robot,
                                        **high_level_planner_model_args)

    # ============================
    # Plan.
    # ============================
    startt = time.time()
    if test_config.multi_agent_planner_class == "PP":
        print(CYAN + "Using True MMF+PP with constraint vector fields for PP" + RESET)
        paths_l, num_ct_expansions, trial_success_status, num_collisions_in_solution = \
            planner.plan_mmf_pp(runtime_limit=test_config.runtime_limit)
    else:
        paths_l, num_ct_expansions, trial_success_status, num_collisions_in_solution = \
            planner.plan(runtime_limit=test_config.runtime_limit)
    planning_time = time.time() - startt
    print(GREEN, 'Planning times:', planning_time, RESET)

    # ============================
    # Gather stats and save.
    # ============================
    single_trial_result = MultiAgentPlanningSingleTrialResult()
    single_trial_result.trial_config = test_config
    single_trial_result.start_state_pos_l = [start_l[i].cpu().numpy().tolist() for i in range(num_agents)]
    single_trial_result.goal_state_pos_l = [goal_l[i].cpu().numpy().tolist() for i in range(num_agents)]
    single_trial_result.global_model_ids = global_model_ids
    single_trial_result.agent_skeleton_l = agent_skeleton_l
    single_trial_result.agent_path_l = paths_l
    single_trial_result.success_status = trial_success_status
    single_trial_result.num_collisions_in_solution = num_collisions_in_solution
    single_trial_result.planning_time = planning_time

    # collision checks in solution
    if paths_l and trial_success_status:
        single_trial_result.num_collisions_in_solution = single_trial_result.num_collisions_in_solution or 0
        for t in range(len(paths_l[0])):
            for i in range(num_agents):
                for j in range(i + 1, num_agents):
                    if torch.norm(paths_l[i][t, :2] - paths_l[j][t, :2]) < 2.0 * params.robot_planar_disk_radius:
                        print(RED, 'Collision in solution:', i, j, t, paths_l[i][t, :2], paths_l[j][t, :2], RESET)
                        single_trial_result.num_collisions_in_solution += 1
        if single_trial_result.num_collisions_in_solution > 0:
            single_trial_result.success_status = TrialSuccessStatus.FAIL_COLLISION_AGENTS

    if trial_success_status:
        # compute metrics (data_adherence, path length, smoothness)
        single_trial_result.data_adherence = 0.0
        for agent_id in range(num_agents):
            agent_data_adherence = 0.0
            for skeleton_step, agent_model_id in enumerate(agent_model_ids_l[agent_id]):
                agent_model_transform = agent_model_transforms_l[agent_id][skeleton_step]
                agent_start_time = start_time_l[agent_id]
                single_tile_traj_len = params.horizon
                agent_path_in_model_frame = (paths_l[agent_id].clone()[
                                             agent_start_time + skeleton_step * single_tile_traj_len:
                                             agent_start_time + (skeleton_step + 1) * single_tile_traj_len, :2] -
                                             agent_model_transform)
                model_env_name = agent_model_id.split('-')[0]
                kwargs = {'tensor_args': tensor_args}
                env_object = eval(model_env_name)(**kwargs)
                agent_data_adherence += env_object.compute_traj_data_adherence(agent_path_in_model_frame)
            agent_data_adherence /= len(agent_model_ids_l[agent_id])
            single_trial_result.data_adherence += agent_data_adherence
        single_trial_result.data_adherence /= num_agents

        single_trial_result.num_ct_expansions = num_ct_expansions

        single_trial_result.path_length_per_agent = 0.0
        for agent_id in range(num_agents):
            agent_path_pos = paths_l[agent_id][:, :2].unsqueeze(0)
            single_trial_result.path_length_per_agent += compute_path_length_from_pos(agent_path_pos).item()
        single_trial_result.path_length_per_agent /= num_agents

        single_trial_result.mean_path_acceleration_per_agent = 0.0
        for agent_id in range(num_agents):
            agent_path_pos = paths_l[agent_id][:, :2].unsqueeze(0)
            agent_path_vel = paths_l[agent_id][:, 2:].unsqueeze(0)
            if agent_path_vel.shape[-1] == 0:
                agent_path_vel = low_level_planner_l[agent_id].robot.get_velocity(paths_l[agent_id]).unsqueeze(0)
            single_trial_result.mean_path_acceleration_per_agent += (
                compute_average_acceleration_from_pos_vel(agent_path_pos, agent_path_vel).item())
        single_trial_result.mean_path_acceleration_per_agent /= num_agents

    print(GREEN, single_trial_result, RESET)
    results_dir_uri = f'file://{os.path.abspath(results_dir)}'
    print('Results dir:', results_dir_uri)
    single_trial_result.save(results_dir)
    test_config.save(results_dir)

    # Render
    if trial_success_status and paths_l:
        planner.render_paths(paths_l,
                             output_fpath=os.path.join(results_dir, f'mmf_single_trial.png'),
                             animation_duration=0,
                             plot_trajs=True,
                             show_robot_in_image=True)
        if test_config.render_animation:
            paths_l = densify_trajs(paths_l, 1)
            planner.render_paths(paths_l,
                                 output_fpath=os.path.join(results_dir, f'mmf_single_trial.gif'),
                                 plot_trajs=True,
                                 animation_duration=10)


if __name__ == '__main__':
    test_config_single_tile = MultiAgentPlanningSingleTrialConfig()
    test_config_single_tile.num_agents = 5
    test_config_single_tile.instance_name = "test"
    test_config_single_tile.multi_agent_planner_class = "PP"
    test_config_single_tile.single_agent_planner_class = "FlowMatching"
    test_config_single_tile.stagger_start_time_dt = 0
    test_config_single_tile.runtime_limit = 60 * 5
    test_config_single_tile.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    test_config_single_tile.render_animation = True

    example_type = "single_tile"
    if example_type == "single_tile":
        test_config_single_tile.global_model_ids = [['EnvEmptyNoWait2D-RobotPlanarDisk']]
        test_config_single_tile.agent_skeleton_l = [[[0, 0]]] * test_config_single_tile.num_agents
        torch.random.manual_seed(10)
        test_config_single_tile.start_state_pos_l, test_config_single_tile.goal_state_pos_l = \
            get_start_goal_pos_circle(test_config_single_tile.num_agents, 0.8)
        print("Starts:", test_config_single_tile.start_state_pos_l)
        print("Goals:", test_config_single_tile.goal_state_pos_l)

        run_multi_agent_trial(test_config_single_tile)
        print(GREEN, 'OK.', RESET)
