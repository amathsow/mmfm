# GLIDE: Generative Learned Inertial Decoupled Execution for Multi-Robot Motion Planning

This repository provides the official codebase for GLIDE, a flow-matching-based framework for scalable multi-robot motion planning. It includes single-robot rail generation, multi-agent coordination (`GLIDE` and `GLIDE-Parallel`), and scripts for dataset preparation, training, and evaluation.

## 1) Installation

### 1.1 Clone this repository

```bash
git clone https://github.com/amathsow/mmfm.git
cd mmfm
```

### 1.2 Create and activate environment

```bash
conda env create -f environment.yml
conda activate mmd
```

Install PyTorch for your hardware. The release smoke tests used PyTorch
2.4.1 and ran on the CPU.

```bash
python -m pip install torch==2.4.1
```

### 1.3 Install local MMF dependencies

```bash
pip install -e mmf/deps/torch_robotics
pip install -e mmf/deps/motion_planning_baselines
```

### 1.4 Install MMD

GLIDE uses MMD's Temporal U-Net. Clone MMD as a sibling of the `mmf`
package, then apply the benchmark patch to the pinned revision.

```bash
git clone https://github.com/yoraish/mmd.git mmd
git -C mmd checkout 5c2597eb3e2def9f0a87d7972811d340343c0738
git -C mmd apply ../patches/mmd-glide.patch
```

Install MMD and launcher:

```bash
pip install -e mmd
pip install -e mmd/deps/experiment_launcher
```

### 1.5 Set `PYTHONPATH`

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Optional import check:

```bash
python -c "import mmf; import mmd; import torch_robotics; import experiment_launcher; print('OK')"
```

The MMD patch adds the revised benchmark configurations and allows the GLIDE
coordinator to use diffusion rails. The ORCA baseline also requires the
Python-RVO2 bindings, which provide `import rvo2`.

## 2) Dataset Preparation

MMF training expects trajectories under:

```text
mmf/data_trajectories/<DATASET_SUBDIR>/<CONTEXT_ID>/
```

Each context directory should include:
- `trajs-free.pt`
- `args.yaml`
- `metadata.yaml`

Example:

```text
mmf/data_trajectories/EnvEmpty2D-RobotPlanarDisk/0/
mmf/data_trajectories/EnvEmpty2D-RobotPlanarDisk/1/
...
```

### 2.1 Generate data (using MMD scripts)

```bash
cd mmd/scripts/generate_data
python launch_generate_trajectories.py
```

Generation outputs are saved under MMD logs. After generation, copy/move the numeric context folders (the ones containing `trajs-free.pt`) into:

```text
mmf/data_trajectories/<DATASET_SUBDIR>/
```

### 2.2 Alternative: reuse existing MMD datasets

If you already have MMD datasets, place or symlink them into `mmf/data_trajectories/` using the same dataset subdirectory names (e.g., `EnvEmpty2D-RobotPlanarDisk`).

## 3) Training

### Quick start

```bash
bash train_flow_matching.sh
```

This runs `mmf/scripts/train_flow_matching/train.py` and saves outputs to `logs/`.

### Custom training

```bash
python mmf/scripts/train_flow_matching/train.py \
  --dataset_subdir EnvDropRegion2D-RobotPlanarDisk \
  --model_class FlowMatchingModel \
  --loss_class FlowMatchingLoss \
  --loss_type optimal_transport \
  --batch_size 128 \
  --lr 3e-4 \
  --num_train_steps 500000 \
  --device cuda \
  --results_dir logs
```

## 4) Evaluation

Run the commands below from the repository root. GLIDE inference loads the
trajectory dataset listed in each model's `args.yaml` and its weights from
`mmf_trained_models/<MODEL_ID>/checkpoints/`. Each released checkpoint is named
`ema_model_current_state_dict.pth`. For diffusion baselines, place the MMD
models under `mmd/data_trained_models/` following the MMD layout. The repository
ships with the five flow-matching EMA checkpoints used for inference. Place
the trajectory datasets in the paths in Section 2.

A small GLIDE run on the Empty map uses one two-robot trial.

```bash
python mmf/scripts/inference/launch_mapf_comparison_experiment.py \
  --test --mmf-only --envs EnvEmpty2DRobotPlanarDiskCircle --agents 2
```

### Experiment 1 — FM and ODE solver ablation

Run `launch_fm_ode_experiment.py` for Euler, RK4, and RK45 on Empty and
Highways. The default uses 50 start–goal pairs, 64 candidates per pair,
step budgets of 5, 10, 15, and 25, and the 25-step DDPM reference. The
runner saves the CSV and figure under `fm_ode_results/`.

```bash
python mmf/scripts/inference/launch_fm_ode_experiment.py
```

### Experiment 2 — Mass, SCP, and safety certifier

Run all four coordination variants on Conveyor with 20 trials per setting
and a 600-second limit. The agent counts below match the plotted panels.

```bash
python mmf/scripts/inference/launch_ablation_experiment.py \
  --placement random --agents 5,10,20,25,30
python mmf/scripts/inference/launch_ablation_experiment.py \
  --placement circle --agents 5,10,15,20,25,30
```

Use `plot_ablation.py --csv PATH` on each run's `ablation_combined.csv`
under `ablation_results/`.

### Experiment 3 — GLIDE variants and composed maps

Run the single-map variant comparison on Empty and Conveyor with 10, 20,
30, 40, and 45 robots, 20 trials per setting, and a 900-second limit.

```bash
python mmf/scripts/inference/launch_glide_parallel_comparison_experiment.py
python mmf/scripts/inference/plot_glide_parallel_comparison.py --latest
```

Run the 3×3 composed-map comparison for seeds 0–4 and fleets of 20, 30,
and 50 robots.

```bash
for agents in 20 30 50; do
  for seed in 0 1 2 3 4; do
    START_SEED="$seed" GLIDE_VARIANT=GLIDE \
      python experiments_multitile/sweep_tiles.py 3x3 1 "$agents"
    START_SEED="$seed" GLIDE_VARIANT=GLIDE-Parallel \
      python experiments_multitile/sweep_tiles.py 3x3 1 "$agents"
    START_SEED="$seed" python experiments_multitile/sweep_mmd_tiles.py 3x3 ECBS 1 "$agents"
  done
done
```

Use the per-trial CSVs under `comparison_results/revision/` for the
composed-map table. Report success over all five seeds and the mean and sample
standard deviation of planning time for settings where every seed succeeds.

### Experiment 4 — Learned and classical baselines

Run the learned comparison for 5–30 robots in increments of five, with 20
trials per setting and a 900-second limit. The MMD planner named `GLIDE`
pairs diffusion rails with the SCP coordinator.

```bash
python mmf/scripts/inference/launch_mapf_comparison_experiment.py \
  --placement random --trials 20 \
  --mmf-planners GLIDE,GLIDE-Parallel,PP --mmd-planners ECBS,PP,GLIDE
python mmf/scripts/inference/launch_mapf_comparison_experiment.py \
  --placement circle --trials 20 \
  --envs EnvEmpty2DRobotPlanarDiskCircle,EnvConveyor2DRobotPlanarDiskCircle \
  --mmf-planners GLIDE,GLIDE-Parallel,PP --mmd-planners ECBS,PP,GLIDE
```

Use `plot_mapf_comparison.py --csv PATH` on each placement's CSV in
`comparison_results/`. For the classical table, run 30 robots over 10 trials
on Empty, Highways, and Conveyor with random placement, plus Conveyor with
circle placement.

```bash
python mmf/scripts/inference/launch_mapf_comparison_experiment.py \
  --mmf-only --placement random --agents 30 --trials 10 \
  --mmf-planners GLIDE,GLIDE-Parallel,GLIDE-RRT,ORCA
python mmf/scripts/inference/launch_mapf_comparison_experiment.py \
  --mmf-only --placement circle --agents 30 --trials 10 \
  --envs EnvConveyor2DRobotPlanarDiskCircle \
  --mmf-planners GLIDE,GLIDE-Parallel,GLIDE-RRT,ORCA
```

The comparison launcher saves trial outputs in `results/` and, for diffusion
baselines, in `mmd/scripts/inference/results/`. It writes aggregate CSVs to
`comparison_results/`.

## 5) Credits and References

This implementation is built on top of ideas and code paths from prior work, especially the MMD codebase and related diffusion/planning literature. We gratefully acknowledge these foundations.

Key references used by this repository:

- Shaoul et al., *Multi-Robot Motion Planning with Diffusion Models*, The Thirteenth International Conference on Learning Representations (ICLR 2025).
- Ho et al., *Denoising Diffusion Probabilistic Models*, Advances in Neural Information Processing Systems (NeurIPS 2020).
- Janner et al., *Planning with Diffusion*, Proceedings of the 39th International Conference on Machine Learning (ICML 2022).
- Lipman et al., *Flow Matching for Generative Modeling*, The Eleventh International Conference on Learning Representations (ICLR 2023).
- Tong et al., *Improving and Generalizing Flow-Matching for Generative Modeling*, Proceedings of the 41st International Conference on Machine Learning (ICML 2024).
- Bonalli et al., *GuSTO: Guaranteed Sequential Trajectory Optimization via Sequential Convex Programming*, Proceedings of the IEEE International Conference on Robotics and Automation (ICRA 2019).

