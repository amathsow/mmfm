"""
MAPF comparison experiment (MMFM):

Compare multiple multi-agent planners using Flow Matching (MMF) against MMD baselines.

MMF planners: GLIDE, GLIDE-Parallel, PP, GLIDE-RRT and ORCA.

MMD planners: PP, ECBS and GLIDE with diffusion rails.

Run from MMFM root:
  python mmf/scripts/inference/launch_mapf_comparison_experiment.py
  python mmf/scripts/inference/launch_mapf_comparison_experiment.py --test
  python mmf/scripts/inference/launch_mapf_comparison_experiment.py --parallel 4  # Run 4 environments in parallel
  python mmf/scripts/inference/launch_mapf_comparison_experiment.py --parallel 2 --gpus 0,1  # Use 2 GPUs
"""
# Standard imports (keep this script lightweight: it just launches experiments and aggregates CSVs).
import os
import sys
import textwrap
from datetime import datetime
from pathlib import Path
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import importlib.util

# Get absolute paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MMFM_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '../../..'))
MMD_ROOT = os.path.join(MMFM_ROOT, 'mmd')
MMF_ROOT = os.path.join(MMFM_ROOT, 'mmf')

# Add paths so both mmd and mmf can be imported regardless of cwd
# - mmd package root lives under MMFM_ROOT/mmd
# - mmf package root lives under MMFM_ROOT/mmf
sys.path.insert(0, MMFM_ROOT)
sys.path.insert(0, MMD_ROOT)
sys.path.insert(0, MMF_ROOT)

def run_mmd_experiment(experiment_config):
    """Run MMD experiment by calling it as a subprocess in the correct directory"""
    
    mmd_inference_dir = os.path.join(MMD_ROOT, "scripts", "inference")
    launch_script_path = os.path.join(mmd_inference_dir, "launch_multi_agent_experiment.py")
    
    # Create a temporary Python script that will run in MMD's directory
    # Dedent: the literal is indented inside this function, and `python -c`
    # rejects a leading indent on the first statement.
    temp_script = textwrap.dedent(f"""
    import sys
    import os
    import importlib.util

    # Run inside MMD scripts/inference directory (same behavior as running manually there)
    mmd_inference_dir = '{mmd_inference_dir}'
    os.chdir(mmd_inference_dir)

    # Add parent directories to path for imports
    sys.path.insert(0, '{os.path.join(MMD_ROOT, "scripts")}')
    sys.path.insert(0, '{MMD_ROOT}')
    sys.path.insert(0, '{MMFM_ROOT}')

    # Load the module directly from file path
    spec = importlib.util.spec_from_file_location("launch_multi_agent_experiment", "{launch_script_path}")
    launch_multi_agent_experiment = importlib.util.module_from_spec(spec)
    sys.modules["launch_multi_agent_experiment"] = launch_multi_agent_experiment
    spec.loader.exec_module(launch_multi_agent_experiment)

    # Import the config class
    from mmd.common.experiments import MultiAgentPlanningExperimentConfig

    # Create experiment config
    experiment_config = MultiAgentPlanningExperimentConfig()
    experiment_config.time_str = {experiment_config.time_str!r}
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
    """)

    # Run as subprocess with real-time output
    print(f"Starting MMD subprocess...")
    process = subprocess.Popen([sys.executable, '-c', temp_script], 
                             stdout=subprocess.PIPE, 
                             stderr=subprocess.STDOUT,
                             text=True,
                             bufsize=1,
                             cwd=mmd_inference_dir)
    
    # Stream output in real-time
    for line in iter(process.stdout.readline, ''):
        if line:
            print(line.rstrip())
    
    # Wait for process to complete
    process.wait()
    
    if process.returncode != 0:
        raise RuntimeError(f"MMD experiment failed with return code {process.returncode}")


def _run_with_cwd(cwd, func, *args, **kwargs):
    """Run a function with a temporary working directory."""
    prev_cwd = os.getcwd()
    try:
        os.chdir(cwd)
        return func(*args, **kwargs)
    finally:
        os.chdir(prev_cwd)

def _load_module_from_path(module_name, file_path, extra_sys_path=None):
    """Load a module directly from a file path."""
    if extra_sys_path:
        for p in extra_sys_path:
            if p not in sys.path:
                sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _set_trial_seed(num_agents, trial_idx):
    """Deterministic seed shared by MMD/MMF for a given trial."""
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


def run_single_environment_experiment(env_config):
    """
    Run all experiments for a single environment (both MMD and MMF).
    This function is designed to be called in parallel.
    
    NOTE: Both MMD and MMF use the SAME seed-based scenario generation:
    - Seed = num_agents * 1000 + trial_idx
    - This is set in mmd.common.experiments.experiments.get_single_trial_configs_from_experiment_config()
    - As long as both use mmd.common.experiments, they get identical scenarios
    """
    instance_name = env_config['instance_name']
    num_agents_test = env_config['num_agents_test']
    runtime_limit = env_config['runtime_limit']
    num_trials_per_combination = env_config['num_trials_per_combination']
    render_animation = env_config['render_animation']
    stagger_start_time_dt = env_config['stagger_start_time_dt']
    time_str = env_config['time_str']
    mmf_multi_agent_planners = env_config['mmf_multi_agent_planners']
    mmd_multi_agent_planners = env_config['mmd_multi_agent_planners']
    gpu_id = env_config.get('gpu_id', 0)
    
    # Set GPU for this process
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    results = {'instance_name': instance_name, 'mmd_ok': False, 'mmf_ok': False, 'errors': []}
    
    print(f"\n[GPU {gpu_id}] Starting {instance_name}...")
    
    try:
        import torch
        torch.manual_seed(0)
    except Exception:
        pass
    
    # If both MMD and MMF are requested, interleave per-trial to ensure same seed order.
    if mmd_multi_agent_planners and mmf_multi_agent_planners:
        try:
            import copy
            from mmd.common.experiments import MultiAgentPlanningExperimentConfig as MMDExperimentConfig
            from mmd.common.experiments import MultiAgentPlanningSingleTrialConfig as MMDTrialConfig
            from mmd.common.experiments.experiment_utils import combine_and_save_results_for_experiment as combine_mmd_results
            from mmf.common.experiments import MultiAgentPlanningExperimentConfig as MMFExperimentConfig
            from mmf.common.experiments import MultiAgentPlanningSingleTrialConfig as MMFTrialConfig
            from mmf.common.experiments.experiment_utils import combine_and_save_results_for_experiment as combine_mmf_results
            from mmd.config.mmd_experiment_configs import get_planning_problem as mmd_get_planning_problem
            
            mmd_inference_dir = os.path.join(MMD_ROOT, "scripts", "inference")
            mmf_inference_dir = os.path.join(MMFM_ROOT, "mmf", "scripts", "inference")
            mmd_inference_path = os.path.join(mmd_inference_dir, "inference_multi_agent.py")
            mmf_inference_path = os.path.join(mmf_inference_dir, "inference_multi_agent.py")
            
            mmd_module = _load_module_from_path(
                "mmd_inference_multi_agent",
                mmd_inference_path,
                extra_sys_path=[mmd_inference_dir, os.path.join(MMD_ROOT, "scripts"), MMD_ROOT, MMFM_ROOT],
            )
            mmf_module = _load_module_from_path(
                "mmf_inference_multi_agent",
                mmf_inference_path,
                extra_sys_path=[mmf_inference_dir, os.path.join(MMFM_ROOT, "mmf", "scripts"), MMF_ROOT, MMFM_ROOT],
            )
            
            run_mmd_trial = mmd_module.run_multi_agent_trial
            run_mmf_trial = mmf_module.run_multi_agent_trial
        except Exception as e:
            results['errors'].append(f"Interleave imports failed: {e}")
            print(f"[GPU {gpu_id}] ✗ {instance_name} interleave setup failed: {e}")
            return results

        print(f"[GPU {gpu_id}] Interleaving trials (MMD + MMF) for {instance_name}")

        # Create experiment configs for aggregation
        mmd_experiment_config = MMDExperimentConfig()
        mmd_experiment_config.time_str = time_str
        mmd_experiment_config.num_agents_l = num_agents_test
        mmd_experiment_config.instance_name = instance_name
        mmd_experiment_config.stagger_start_time_dt = stagger_start_time_dt
        mmd_experiment_config.multi_agent_planner_class_l = mmd_multi_agent_planners
        mmd_experiment_config.single_agent_planner_class = "MPD"
        mmd_experiment_config.runtime_limit = runtime_limit
        mmd_experiment_config.num_trials_per_combination = num_trials_per_combination
        mmd_experiment_config.render_animation = render_animation

        mmf_experiment_config = MMFExperimentConfig()
        mmf_experiment_config.time_str = time_str
        mmf_experiment_config.num_agents_l = num_agents_test
        mmf_experiment_config.instance_name = instance_name
        mmf_experiment_config.stagger_start_time_dt = stagger_start_time_dt
        mmf_experiment_config.multi_agent_planner_class_l = mmf_multi_agent_planners
        mmf_experiment_config.single_agent_planner_class = "FlowMatching"
        mmf_experiment_config.runtime_limit = runtime_limit
        mmf_experiment_config.num_trials_per_combination = num_trials_per_combination
        mmf_experiment_config.render_animation = render_animation

        for num_agents in num_agents_test:
            for trial_idx in range(num_trials_per_combination):
                _set_trial_seed(num_agents, trial_idx)
                start_state_pos_l, goal_state_pos_l, global_model_ids, agent_skeleton_l = \
                    mmd_get_planning_problem(instance_name, num_agents)

                # MMD trial(s) for this seed
                for planner_name in mmd_multi_agent_planners:
                    trial_config = MMDTrialConfig()
                    trial_config.time_str = time_str
                    trial_config.trial_number = trial_idx
                    trial_config.num_agents = num_agents
                    trial_config.stagger_start_time_dt = stagger_start_time_dt
                    trial_config.multi_agent_planner_class = planner_name
                    trial_config.single_agent_planner_class = "MPD"
                    trial_config.instance_name = instance_name
                    trial_config.runtime_limit = runtime_limit
                    trial_config.render_animation = render_animation
                    trial_config.start_state_pos_l = [s.clone() for s in start_state_pos_l]
                    trial_config.goal_state_pos_l = [g.clone() for g in goal_state_pos_l]
                    trial_config.global_model_ids = copy.deepcopy(global_model_ids)
                    trial_config.agent_skeleton_l = copy.deepcopy(agent_skeleton_l)

                    print(f"[GPU {gpu_id}] [MMD] {instance_name} | N={num_agents} | trial={trial_idx} | {planner_name}")
                    try:
                        _run_with_cwd(mmd_inference_dir, run_mmd_trial, trial_config)
                    except Exception as e:
                        results['errors'].append(f"MMD trial failed: {e}")

                # MMF trial(s) for this seed
                for planner_name in mmf_multi_agent_planners:
                    trial_config = MMFTrialConfig()
                    trial_config.time_str = time_str
                    trial_config.trial_number = trial_idx
                    trial_config.num_agents = num_agents
                    trial_config.stagger_start_time_dt = stagger_start_time_dt
                    trial_config.multi_agent_planner_class = planner_name
                    trial_config.single_agent_planner_class = "FlowMatching"
                    trial_config.instance_name = instance_name
                    trial_config.runtime_limit = runtime_limit
                    trial_config.render_animation = render_animation
                    trial_config.start_state_pos_l = [s.clone() for s in start_state_pos_l]
                    trial_config.goal_state_pos_l = [g.clone() for g in goal_state_pos_l]
                    trial_config.global_model_ids = copy.deepcopy(global_model_ids)
                    trial_config.agent_skeleton_l = copy.deepcopy(agent_skeleton_l)

                    print(f"[GPU {gpu_id}] [MMF] {instance_name} | N={num_agents} | trial={trial_idx} | {planner_name}")
                    try:
                        _run_with_cwd(MMFM_ROOT, run_mmf_trial, trial_config)
                    except Exception as e:
                        results['errors'].append(f"MMF trial failed: {e}")

        # Aggregate results for both backends
        try:
            _run_with_cwd(mmd_inference_dir, combine_mmd_results, mmd_experiment_config)
            results['mmd_ok'] = True
            print(f"[GPU {gpu_id}] ✓ {instance_name} MMD complete (interleaved)")
        except Exception as e:
            results['errors'].append(f"MMD aggregate failed: {e}")
            print(f"[GPU {gpu_id}] ✗ {instance_name} MMD aggregate failed: {e}")

        try:
            _run_with_cwd(MMFM_ROOT, combine_mmf_results, mmf_experiment_config)
            results['mmf_ok'] = True
            print(f"[GPU {gpu_id}] ✓ {instance_name} MMF complete (interleaved)")
        except Exception as e:
            results['errors'].append(f"MMF aggregate failed: {e}")
            print(f"[GPU {gpu_id}] ✗ {instance_name} MMF aggregate failed: {e}")

        return results

    # -----------------------
    # MMD baseline: MPD + (PP, ECBS)
    # -----------------------
    if mmd_multi_agent_planners:
        try:
            from mmd.common.experiments import MultiAgentPlanningExperimentConfig
            experiment_config = MultiAgentPlanningExperimentConfig()
            experiment_config.time_str = time_str
            experiment_config.num_agents_l = num_agents_test
            experiment_config.instance_name = instance_name
            experiment_config.stagger_start_time_dt = stagger_start_time_dt
            experiment_config.multi_agent_planner_class_l = mmd_multi_agent_planners
            experiment_config.single_agent_planner_class = "MPD"
            experiment_config.runtime_limit = runtime_limit
            experiment_config.num_trials_per_combination = num_trials_per_combination
            experiment_config.render_animation = render_animation

            print(f"[GPU {gpu_id}] [MMD] {instance_name}: Running MPD with {mmd_multi_agent_planners}")
            run_mmd_experiment(experiment_config)
            results['mmd_ok'] = True
            print(f"[GPU {gpu_id}] ✓ {instance_name} MMD complete")
        except Exception as e:
            results['errors'].append(f"MMD: {e}")
            print(f"[GPU {gpu_id}] ✗ {instance_name} MMD failed: {e}")
    else:
        results['mmd_ok'] = True  # Skipped, not failed
        print(f"[GPU {gpu_id}] [MMD] {instance_name}: Skipped (no MMD planners specified)")

    # -----------------------
    # MMF planners
    # -----------------------
    if mmf_multi_agent_planners:
        try:
            from mmf.scripts.inference.launch_multi_agent_experiment import run_multi_agent_experiment
            from mmf.common.experiments import MultiAgentPlanningExperimentConfig
            
            experiment_config = MultiAgentPlanningExperimentConfig()
            experiment_config.time_str = time_str
            experiment_config.num_agents_l = num_agents_test
            experiment_config.instance_name = instance_name
            experiment_config.stagger_start_time_dt = stagger_start_time_dt
            experiment_config.multi_agent_planner_class_l = mmf_multi_agent_planners
            experiment_config.single_agent_planner_class = "FlowMatching"
            experiment_config.runtime_limit = runtime_limit
            experiment_config.num_trials_per_combination = num_trials_per_combination
            experiment_config.render_animation = render_animation

            print(f"[GPU {gpu_id}] [MMF] {instance_name}: Running FlowMatching with {mmf_multi_agent_planners}")
            run_multi_agent_experiment(experiment_config)
            results['mmf_ok'] = True
            print(f"[GPU {gpu_id}] ✓ {instance_name} MMF complete")
        except Exception as e:
            results['errors'].append(f"MMF: {e}")
            print(f"[GPU {gpu_id}] ✗ {instance_name} MMF failed: {e}")
    else:
        results['mmf_ok'] = True  # Skipped, not failed
        print(f"[GPU {gpu_id}] [MMF] {instance_name}: Skipped (no MMF planners specified)")
    
    return results


if __name__ == "__main__":
    # Check if running in test mode
    import argparse
    parser = argparse.ArgumentParser(description='MAPF Comparison: MMF (Flow Matching) vs MMD (Diffusion)')
    parser.add_argument('--test', action='store_true', help='Run quick test with minimal settings')
    parser.add_argument('--hours_back', type=int,
                        help='Include results from the past N hours (default: current invocation)')
    parser.add_argument('--parallel', type=int, default=1, help='Number of environments to run in parallel (default: 1 = sequential)')
    parser.add_argument('--gpus', type=str, default='0', help='Comma-separated GPU IDs to use (e.g., "0,1")')
    parser.add_argument('--mmf-planners', type=str, default=None,
                        help='Comma-separated MMF planners (default: GLIDE,GLIDE-Parallel,PP). '
                             'Classical baselines: GLIDE-RRT,ORCA')
    parser.add_argument('--mmd-planners', type=str, default=None,
                        help='Comma-separated MMD planners (default: ECBS,PP). Use GLIDE for MMD+SCP')
    parser.add_argument('--trials', type=int,
                        help='Trials per combination (default: 10, or 1 with --test)')
    parser.add_argument('--agents', type=str, default=None,
                        help='Comma-separated agent counts (e.g., "5,10,20,30")')
    parser.add_argument('--envs', type=str, default=None,
                        help='Comma-separated environment names (e.g., "EnvEmpty2DRobotPlanarDiskRandom")')
    parser.add_argument('--placement', type=str, default='circle', choices=['circle', 'random'],
                        help='Start/goal placement type: circle (default) or random')
    parser.add_argument('--mmf-only', action='store_true', help='Run only MMF planners (skip MMD)')
    parser.add_argument('--mmd-only', action='store_true', help='Run only MMD planners (skip MMF)')
    args = parser.parse_args()
    if args.trials is not None and args.trials < 1:
        parser.error('--trials must be positive')
    
    # Parse GPU IDs
    gpu_ids = [int(g.strip()) for g in args.gpus.split(',')]
    
    # General experiment settings
    stagger_start_time_dt = 0
    
    if args.test:
        # Test mode: minimal settings for quick verification
        runtime_limit = 60 * 10  # 10 minutes
        num_trials_per_combination = 1
        render_animation = False  # Disable GIF for faster comparison runs
        # Use Random pattern for easier test (agents spread out)
        experiment_instance_names = ["EnvConveyor2DRobotPlanarDiskRandom"]
        num_agents_test = [5]
        # Test with subset of planners
        mmf_multi_agent_planners = ["GLIDE"]
        mmd_multi_agent_planners = ["ECBS"]  # Quick MMD baseline
        print("=" * 60)
        print("    TEST MODE - Quick verification")
        print(f"   Environments: {experiment_instance_names}")
        print(f"   Agents: {num_agents_test}")
        print(f"   MMF planners: {mmf_multi_agent_planners}")
        print(f"   MMD planners: {mmd_multi_agent_planners}")
        print("=" * 60)
    else:
        # Full experiment settings
        runtime_limit = 60 * 15  # 15 minutes per trial
        num_trials_per_combination = 10
        render_animation = False

        # Circle: symmetric swap placement (Empty, Conveyor, DropRegion)
        circle_envs = [
            "EnvEmpty2DRobotPlanarDiskCircle",
            "EnvConveyor2DRobotPlanarDiskCircle",
            "EnvDropRegion2DRobotPlanarDiskCircle",
        ]
        # Random: Empty, Highways, Conveyor with random placement
        random_envs = [
            "EnvEmpty2DRobotPlanarDiskRandom",
            "EnvHighways2DRobotPlanarDiskRandom",
            "EnvConveyor2DRobotPlanarDiskRandom",
        ]
        experiment_instance_names = circle_envs if args.placement == 'circle' else random_envs

        num_agents_test = [5, 10, 15, 20, 25, 30]

        # MMF: Flow Matching planners
        mmf_multi_agent_planners = ["GLIDE", "GLIDE-Parallel", "PP"]
        # MMD: Diffusion (MPD) planners
        mmd_multi_agent_planners = ["ECBS", "PP"]

        print("=" * 60)
        print(f" FULL EXPERIMENT MODE  [{args.placement.upper()} placement]")
        print("=" * 60)
    
    # Override with command line arguments if provided
    if args.mmf_planners:
        mmf_multi_agent_planners = [p.strip() for p in args.mmf_planners.split(',')]
    if args.mmd_planners:
        mmd_multi_agent_planners = [p.strip() for p in args.mmd_planners.split(',')]
    if args.agents:
        num_agents_test = [int(a.strip()) for a in args.agents.split(',')]
    if args.envs:
        experiment_instance_names = [e.strip() for e in args.envs.split(',')]
    if args.trials is not None:
        num_trials_per_combination = args.trials
    
    # Handle --mmf-only and --mmd-only flags
    if args.mmf_only:
        mmd_multi_agent_planners = []
    if args.mmd_only:
        mmf_multi_agent_planners = []

    print(f"\n{'='*80}")
    print("MAPF Comparison Experiment")
    print(f"{'='*80}")
    print(f"  Environments: {experiment_instance_names}")
    print(f"  Agent counts: {num_agents_test}")
    print(f"  Trials per combo: {num_trials_per_combination}")
    print(f"  Runtime limit: {runtime_limit}s ({runtime_limit//60}min)")
    print(f"  Parallel workers: {args.parallel}")
    print(f"  GPUs: {gpu_ids}")
    print(f"\n  MMF planners (FlowMatching): {mmf_multi_agent_planners if mmf_multi_agent_planners else 'SKIPPED'}")
    print(f"  MMD planners (Diffusion/MPD): {mmd_multi_agent_planners if mmd_multi_agent_planners else 'SKIPPED'}")
    print(f"{'='*80}\n")

    # Create configs for each environment
    time_str = datetime.now().strftime('%Y-%m-%d-%H-%M-%S-%f')
    env_configs = []
    for i, instance_name in enumerate(experiment_instance_names):
        gpu_id = gpu_ids[i % len(gpu_ids)]  # Round-robin GPU assignment
        env_configs.append({
            'instance_name': instance_name,
            'time_str': time_str,
            'num_agents_test': num_agents_test,
            'runtime_limit': runtime_limit,
            'num_trials_per_combination': num_trials_per_combination,
            'render_animation': render_animation,
            'stagger_start_time_dt': stagger_start_time_dt,
            'mmf_multi_agent_planners': mmf_multi_agent_planners,
            'mmd_multi_agent_planners': mmd_multi_agent_planners,
            'gpu_id': gpu_id,
        })

    # Run experiments
    all_results = []
    
    if args.parallel > 1:
        print(f" Running {len(env_configs)} environments in parallel (max {args.parallel} workers)...\n")
        
        with ProcessPoolExecutor(max_workers=args.parallel,
                                 mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = {executor.submit(run_single_environment_experiment, cfg): cfg['instance_name'] 
                      for cfg in env_configs}
            
            for future in as_completed(futures):
                env_name = futures[future]
                try:
                    result = future.result()
                    all_results.append(result)
                    status = "✓" if (result['mmd_ok'] and result['mmf_ok']) else "⚠️"
                    print(f"{status} Finished: {env_name}")
                except Exception as e:
                    print(f"✗ Exception in {env_name}: {e}")
                    all_results.append({'instance_name': env_name, 'mmd_ok': False, 'mmf_ok': False, 'errors': [str(e)]})
    else:
        # Sequential execution (original behavior)
        print("Running experiments sequentially...\n")
        for cfg in env_configs:
            result = run_single_environment_experiment(cfg)
            all_results.append(result)

    # Print summary
    print(f"\n{'='*80}")
    print("All experiments completed!")
    print(f"{'='*80}")
    for r in all_results:
        mmd_status = "✓" if r['mmd_ok'] else "✗"
        mmf_status = "✓" if r['mmf_ok'] else "✗"
        print(f"  {r['instance_name']}: MMD {mmd_status} | MMF {mmf_status}")
        for err in r.get('errors', []):
            print(f"    └─ {err}")
    print()
    
    # Collect and aggregate results
    print("\n Collecting results...")
    
    # Results are saved in different locations for MMD and MMF
    mmd_results_dir = os.path.join(MMD_ROOT, 'scripts', 'inference', 'results')
    mmf_results_dir = os.path.join(MMFM_ROOT, 'results')
    
    # Create a combined results directory
    combined_results_dir = os.path.join(MMFM_ROOT, 'comparison_results')
    os.makedirs(combined_results_dir, exist_ok=True)
    
    # Create timestamp for this comparison
    comparison_file = os.path.join(combined_results_dir, f'comparison_{time_str}.csv')
    
    print(f"\nResults locations:")
    print(f"  MMD results: {mmd_results_dir}")
    print(f"  MMF results: {mmf_results_dir}")
    print(f"  Combined comparison: {comparison_file}")
    
    # Find the most recent results from each planner
    all_results = []
    
    # Helper function to find CSV files
    def find_recent_csv_files(base_dir, planner_name, since):
        csv_files = []
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if file.endswith('aggregated_results_all_agents.csv'):
                    full_path = os.path.join(root, file)
                    # Check if file was created recently (within specified hours)
                    if os.path.exists(full_path):
                        file_time = os.path.getmtime(full_path)
                        if file_time >= since:  # Within specified hours
                            csv_files.append(full_path)
                            # Extract environment name from path for clarity
                            if 'instance_name___' in full_path:
                                env_name = full_path.split('instance_name___')[1].split('/')[0]
                                print(f"  Found {planner_name} results for {env_name}")
                            else:
                                print(f"  Found {planner_name} results: {full_path}")
        return csv_files
    
    if args.hours_back is None:
        mmd_csv_files = sorted(Path(mmd_results_dir, time_str).glob(
            'instance_name___*/aggregated_results_all_agents.csv'))
        mmf_csv_files = sorted(Path(mmf_results_dir, time_str).glob(
            'instance_name___*/aggregated_results_all_agents.csv'))
    else:
        since = time.time() - args.hours_back * 3600
        mmd_csv_files = find_recent_csv_files(mmd_results_dir, "MMD/MPD", since)
        mmf_csv_files = find_recent_csv_files(mmf_results_dir, "MMF/FlowMatching", since)

    # Combine all CSV files
    all_csv_files = []
    
    # Process MMD files and add labels
    for csv_file in map(str, mmd_csv_files):
        try:
            import pandas as pd
            df = pd.read_csv(csv_file)
            df['backend'] = 'MMD'
            df['single_agent_planner'] = 'MPD'
            # "method" column is the multi-agent planner name (PP/CBS/...)
            if 'method' in df.columns:
                df['multi_agent_planner'] = df['method']
                df['comparison_method'] = df['backend'] + ':' + df['multi_agent_planner'] + '+' + df['single_agent_planner']
            # Extract environment from path
            if 'instance_name___' in csv_file:
                env_name = csv_file.split('instance_name___')[1].split('/')[0]
                df['environment'] = env_name
            all_csv_files.append(df)
        except Exception as e:
            print(f"  Warning: Could not read {csv_file}: {e}")
    
    # Process MMF files and add labels
    for csv_file in map(str, mmf_csv_files):
        try:
            import pandas as pd
            df = pd.read_csv(csv_file)
            df['backend'] = 'MMF'
            df['single_agent_planner'] = 'FlowMatching'
            if 'method' in df.columns:
                df['multi_agent_planner'] = df['method']
                df['comparison_method'] = df['backend'] + ':' + df['multi_agent_planner'] + '+' + df['single_agent_planner']
            # Extract environment from path
            if 'instance_name___' in csv_file:
                env_name = csv_file.split('instance_name___')[1].split('/')[0]
                df['environment'] = env_name
            all_csv_files.append(df)
        except Exception as e:
            print(f"  Warning: Could not read {csv_file}: {e}")
    
    if all_csv_files:
        import pandas as pd
        combined_df = pd.concat(all_csv_files, ignore_index=True)
        combined_df.to_csv(comparison_file, index=False)
        print(f"\n✅ Combined results saved to: {comparison_file}")
        print("\nℹ️ Plots are generated by a separate script now: `mmf/scripts/inference/plot_mapf_comparison.py`")
        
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
                print("COMPARISON RESULTS")
                print("="*80)
                print(summary.to_string())
                print("="*80)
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
