"""
License: MIT (c) 2025, Amath SOW
"""
import os
import time
from pathlib import Path

import torch
from einops._torch_specific import allow_ops_in_compiled_graph
from torch_robotics import environments
from torch_robotics.torch_utils.torch_utils import get_torch_device
from torch_robotics.trajectory.metrics import (
    compute_average_acceleration_from_pos_vel,
    compute_path_length_from_pos,
)

from mmf.common.experiments import (
    MultiAgentPlanningSingleTrialConfig,
    MultiAgentPlanningSingleTrialResult,
    get_result_dir_from_trial_config,
)
from mmf.common.pretty_print import GREEN, RESET, YELLOW
from mmf.common.trajectory_utils import densify_trajs
from mmf.config.mmf_params import MMFParams as mmf_params
from mmf.planners.multi_agent import GLIDEParallelPlanner, GLIDEPlanner, ORCAPlanner, PrioritizedPlanning
from mmf.planners.single_agent import FlowMatchingEnsemblePlanner, FlowMatchingPlanner

allow_ops_in_compiled_graph()
TRAINED_MODELS_DIR = 'mmf_trained_models/'


def _resolve_model_dir(model_id):
    """Directory of the trained model for a model id such as 'EnvEmpty2D-RobotPlanarDisk'."""
    exact_dir = Path(TRAINED_MODELS_DIR) / model_id
    if exact_dir.is_dir():
        return str(exact_dir)

    # Keep support for older checkpoints that use a different robot suffix.
    env_name = model_id.split('-')[0]
    if exact_dir.parent.is_dir():
        for candidate in sorted(exact_dir.parent.iterdir()):
            if candidate.is_dir() and candidate.name.split('-')[0] == env_name:
                return str(candidate)
    raise FileNotFoundError(f"Could not find model {model_id} under {exact_dir.parent}")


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
    uses_path_constraints = test_config.multi_agent_planner_class == "PP"

    low_level_planner_model_args = {
        'planner_alg': 'flow_matching',
        'n_samples': mmf_params.n_samples,
        'n_flow_steps': mmf_params.n_flow_steps,
        'use_guidance': mmf_params.use_guidance,
        'n_guide_steps': mmf_params.n_guide_steps,
        'start_guide_fraction': mmf_params.start_guide_fraction,
        'weight_grad_cost_collision': mmf_params.weight_grad_cost_collision,
        'weight_grad_cost_smoothness': mmf_params.weight_grad_cost_smoothness if uses_path_constraints else 0.0,
        'weight_grad_cost_constraints': mmf_params.weight_grad_cost_constraints if uses_path_constraints else 0.0,
        'weight_grad_cost_soft_constraints': mmf_params.weight_grad_cost_soft_constraints if uses_path_constraints else 0.0,
        'factor_num_interpolated_points_for_collision': mmf_params.factor_num_interpolated_points_for_collision,
        'sampling_method': mmf_params.sampling_method,
        'trajectory_duration': mmf_params.trajectory_duration,
        'device': mmf_params.device,
        'debug': mmf_params.debug,
        'seed': mmf_params.seed,
        'results_dir': mmf_params.results_dir,
        'tensor_args': tensor_args,
        'coord_scale': getattr(test_config, 'coord_scale', 1.0),
    }


    # ============================
    # High-level planner args
    # ============================
    high_level_planner_model_args = {
        'start_time_l': start_time_l,
        'runtime_limit': test_config.runtime_limit,
        # Paper figure generation (for GLIDE)
        'generate_paper_figures': getattr(test_config, 'generate_paper_figures', False),
        'paper_figures_dir': getattr(test_config, 'paper_figures_dir', None),
        # GLIDE ablation knobs
        'mass_ratio':              getattr(test_config, 'mass_ratio',              10.0),
        'scp_iters':               getattr(test_config, 'scp_iters',               4),
        'use_scp':                 getattr(test_config, 'use_scp',                 True),
        'use_certifier':           getattr(test_config, 'use_certifier',           True),
        'certifier_iter_push':     getattr(test_config, 'certifier_iter_push',     True),
        'use_obstacle_mass_boost': getattr(test_config, 'use_obstacle_mass_boost', True),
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
    if test_config.single_agent_planner_class not in ("FlowMatching", "FlowMatchingEnsemble"):
        raise ValueError(f'Unknown single agent planner class: {test_config.single_agent_planner_class}')
    # ============================
    # Create reference agent planner (for robot/task)
    # ============================
    reference_task = None
    reference_robot = None
    reference_agent_transforms = {}
    reference_agent_model_ids = {}
    for skeleton_step in range(len(reference_agent_skeleton)):
        skeleton_model_coord = reference_agent_skeleton[skeleton_step]
        reference_agent_transforms[skeleton_step] = global_model_transforms[skeleton_model_coord[0]][
            skeleton_model_coord[1]]
        reference_agent_model_ids[skeleton_step] = global_model_ids[skeleton_model_coord[0]][
            skeleton_model_coord[1]]
    reference_agent_model_ids = [reference_agent_model_ids[i] for i in range(len(reference_agent_model_ids))]
    model_dir = getattr(test_config, 'model_dir', None)
    if model_dir is not None and len(reference_agent_model_ids) != 1:
        raise ValueError('A custom model directory requires a single-map trial.')
    model_dirs_by_id = {
        model_id: model_dir or _resolve_model_dir(model_id)
        for model_id in dict.fromkeys(reference_agent_model_ids)
    }

    # Create the reference low level planner.
    print("Creating reference agent stuff.")
    low_level_planner_model_args['start_state_pos'] = torch.tensor([0.5, 0.9], **tensor_args)  # This does not matter.
    low_level_planner_model_args['goal_state_pos'] = torch.tensor([-0.5, 0.9], **tensor_args)  # This does not matter.
    low_level_planner_model_args['model_ids'] = reference_agent_model_ids  # This matters.
    low_level_planner_model_args['transforms'] = reference_agent_transforms  # This matters.
    
    # The reference planner supplies the robot and the task used for every
    # collision check. On a composed map that task has to span the whole tile
    # grid: points outside the tiles it knows about are reported as being in
    # collision, which would freeze any agent leaving them.
    if len(reference_agent_model_ids) > 1:
        low_level_planner_model_args['model_dirs'] = [
            model_dirs_by_id[mid] for mid in reference_agent_model_ids]
        reference_low_level_planner = FlowMatchingEnsemblePlanner(**low_level_planner_model_args)
        low_level_planner_model_args.pop('model_dirs', None)
    else:
        low_level_planner_model_args['model_dir'] = model_dirs_by_id[reference_agent_model_ids[0]]
        reference_low_level_planner = FlowMatchingPlanner(**low_level_planner_model_args)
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

        # One trained model per tile in this agent's skeleton. A single-tile
        # skeleton uses the plain planner; a composed map needs the ensemble,
        # which ties the per-tile segments together at their shared boundaries.
        model_dirs_i = [model_dirs_by_id[mid] for mid in agent_model_ids_l[i]]

        if len(model_dirs_i) > 1:
            args_i.pop('model_ids', None)
            args_i['model_dirs'] = model_dirs_i
            low_level_planner_l.append(FlowMatchingEnsemblePlanner(**args_i))
        else:
            args_i['model_dir'] = model_dirs_i[0]
            low_level_planner_l.append(FlowMatchingPlanner(**args_i))
    print('Planners creation time:', time.time() - planners_creation_start_time)
    print("\n\n")
    # ============================
    # Create the multi agent planner.
    # ============================
    if test_config.multi_agent_planner_class == "PP":
        multi_agent_planner_class = PrioritizedPlanning
    elif test_config.multi_agent_planner_class == "GLIDE":
        multi_agent_planner_class = GLIDEPlanner
    elif test_config.multi_agent_planner_class == "GLIDE-Parallel":
        multi_agent_planner_class = GLIDEParallelPlanner
    elif test_config.multi_agent_planner_class == "GLIDE-RRT":
        # Classical sampling-based prior: same coordinator, RRT-Connect rails.
        multi_agent_planner_class = GLIDEPlanner
        high_level_planner_model_args['rail_source'] = 'rrt'
    elif test_config.multi_agent_planner_class == "ORCA":
        # Reactive baseline: no prior, no trajectory optimisation.
        multi_agent_planner_class = ORCAPlanner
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


    # If not successful, return here.
    if trial_success_status:
        # Our metric for determining how well a path is adhering to the data.
        # Computed by the environment. If it is a single map, the score is the adherence there.
        # If it is a multi-tile map, the score is the average adherence over all tiles.
        single_trial_result.data_adherence = 0.0
        TILE_HALF = 1.0  # each trained tile spans [-1, 1] in both axes
        for agent_id in range(num_agents):
            agent_data_adherence = 0.0
            agent_tiles_scored = 0
            transforms_a = agent_model_transforms_l[agent_id]
            n_steps_a = len(agent_model_ids_l[agent_id])
            pos_all = paths_l[agent_id][:, :2]
            # Segment the executed path by which tile of the skeleton the agent
            # is actually in. Fixed `params.horizon` windows assume every tile
            # takes exactly that many execution steps, which holds only when the
            # planner steps its trajectory one-to-one. GLIDE tracks its rail at
            # its own pace -- three tiles can take 250-580 steps -- so fixed
            # windows score the wrong stretch of path entirely. Tile membership
            # also handles skeletons that revisit a tile, where the points
            # belonging to one tile are not contiguous.
            seg_start = [0] * n_steps_a
            seg_end = [0] * n_steps_a
            k = 0
            for t in range(pos_all.shape[0]):
                if k + 1 < n_steps_a:
                    nxt = transforms_a[k + 1][:2]
                    if bool((torch.abs(pos_all[t] - nxt) <= TILE_HALF).all()):
                        seg_end[k] = t
                        k += 1
                        seg_start[k] = t
            seg_end[k] = pos_all.shape[0]
            for skeleton_step, agent_model_id in enumerate(agent_model_ids_l[agent_id]):
                agent_model_transform = agent_model_transforms_l[agent_id][skeleton_step]
                agent_path_in_model_frame = (
                    paths_l[agent_id].clone()[seg_start[skeleton_step]:seg_end[skeleton_step], :2]
                    - agent_model_transform)
                if agent_path_in_model_frame.shape[0] < 2:
                    continue
                model_env_name = agent_model_id.split('-')[0]
                kwargs = {'tensor_args': tensor_args}
                env_object = getattr(environments, model_env_name)(**kwargs)
                try:
                    agent_data_adherence += env_object.compute_traj_data_adherence(
                        agent_path_in_model_frame)
                    agent_tiles_scored += 1
                except Exception as e:
                    # Adherence is a reported metric, not part of the solution.
                    # A failure here must not discard an otherwise valid trial.
                    print(f"  (adherence skipped for agent {agent_id} tile "
                          f"{skeleton_step}: {e})")
            agent_data_adherence /= max(agent_tiles_scored, 1)
            single_trial_result.data_adherence += agent_data_adherence
        single_trial_result.data_adherence /= num_agents
        # CT nodes expanded.
        single_trial_result.num_ct_expansions = num_ct_expansions
        # Path length. Hack for experiments.
        single_trial_result.path_length_per_agent = 0.0
        for agent_id in range(num_agents):
            # agent_path_pos = low_level_planner_l[agent_id].robot.get_position(paths_l[agent_id]).unsqueeze(0)
            agent_path_pos = paths_l[agent_id][:, :2].unsqueeze(0)
            single_trial_result.path_length_per_agent += compute_path_length_from_pos(agent_path_pos).item()
        single_trial_result.path_length_per_agent /= num_agents
        # Path smoothness.
        single_trial_result.mean_path_acceleration_per_agent = 0.0
        for agent_id in range(num_agents):
            # agent_path_pos = low_level_planner_l[agent_id].robot.get_position(paths_l[agent_id]).unsqueeze(0)
            # agent_path_vel = low_level_planner_l[agent_id].robot.get_velocity(paths_l[agent_id]).unsqueeze(0)
            agent_path_pos = paths_l[agent_id][:, :2].unsqueeze(0)
            agent_path_vel = paths_l[agent_id][:, 2:].unsqueeze(0)
            if agent_path_vel.shape[-1] == 0:
                agent_path_vel = low_level_planner_l[agent_id].robot.get_velocity(paths_l[agent_id]).unsqueeze(0)

            single_trial_result.mean_path_acceleration_per_agent += (
                compute_average_acceleration_from_pos_vel(agent_path_pos, agent_path_vel).item())
        single_trial_result.mean_path_acceleration_per_agent /= num_agents

    # ============================
    # Save the results and config.
    # ============================
    print(GREEN, single_trial_result, RESET)
    results_dir_uri = f'file://{os.path.abspath(results_dir)}'
    print('Results dir:', results_dir_uri)
    single_trial_result.save(results_dir)
    test_config.save(results_dir)

    # ============================
    # Render.
    # ============================
    exp_name = f'mmf_single_trial'
    # Only render if we have paths for ALL agents (avoid partial path render crash)
    if len(paths_l) == num_agents:
        planner.render_paths(paths_l,
                             output_fpath=os.path.join(results_dir, f'{exp_name}.gif'),
                             animation_duration=0,
                             plot_trajs=True,
                             show_robot_in_image=True)
        if test_config.render_animation:
            paths_l_densified = densify_trajs(paths_l, 1)  # Densify trajectories for smoother animation
            planner.render_paths(paths_l_densified,
                                 output_fpath=os.path.join(results_dir, f'{exp_name}.gif'),
                                 plot_trajs=True,
                                 animation_duration=10)
    elif len(paths_l) > 0:
        print(f"{YELLOW}Skipping render: only {len(paths_l)}/{num_agents} agents have paths{RESET}")

    return single_trial_result


def main():
    import argparse
    from datetime import datetime

    from mmf.common.multi_agent_utils import get_start_goal_pos_random_in_env
    from mmf.datasets.mmd_trajectories import dataset_base_dir
    from mmf.utils.loading import load_params_from_yaml

    parser = argparse.ArgumentParser(description='Run one GLIDE trial with a trained model.')
    parser.add_argument('--model-dir', type=Path,
                        default=Path(TRAINED_MODELS_DIR) / 'EnvEmpty2D-RobotPlanarDisk',
                        help='Directory containing args.yaml and checkpoints/')
    parser.add_argument('--agents', type=int, default=2, help='Number of robots (default: 2)')
    parser.add_argument('--seed', type=int, default=0, help='Start and goal sampling seed (default: 0)')
    parser.add_argument('--animate', action='store_true', help='Save an animated GIF as well as a PNG')
    args = parser.parse_args()
    if args.agents < 1:
        parser.error('--agents must be positive')

    model_args_path = args.model_dir / 'args.yaml'
    if not model_args_path.is_file():
        parser.error(f'Model configuration not found at {model_args_path}')
    dataset_subdir = load_params_from_yaml(model_args_path)['dataset_subdir']
    dataset_args_path = dataset_base_dir / dataset_subdir / '0' / 'args.yaml'
    if not dataset_args_path.is_file():
        parser.error(f'Trajectory dataset configuration not found at {dataset_args_path}')
    dataset_args = load_params_from_yaml(dataset_args_path)
    env_name = dataset_args['env_id']
    robot_name = dataset_args['robot_id']
    env_class = getattr(environments, env_name)

    torch.manual_seed(args.seed)
    config = MultiAgentPlanningSingleTrialConfig()
    config.time_str = datetime.now().strftime('%Y-%m-%d-%H-%M-%S-%f')
    config.instance_name = f'{env_name}{robot_name}Random'
    config.num_agents = args.agents
    config.multi_agent_planner_class = 'GLIDE'
    config.single_agent_planner_class = 'FlowMatching'
    config.model_dir = str(args.model_dir)
    config.global_model_ids = [[f'{env_name}-{robot_name}']]
    config.agent_skeleton_l = [[[0, 0]] for _ in range(args.agents)]
    config.start_state_pos_l, config.goal_state_pos_l = get_start_goal_pos_random_in_env(
        args.agents, env_class, tensor_args,
    )
    config.runtime_limit = mmf_params.runtime_limit
    config.render_animation = args.animate

    return 0 if run_multi_agent_trial(config).success_status else 1


if __name__ == '__main__':
    raise SystemExit(main())
