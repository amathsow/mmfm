# GLIDE: Generative Learned Inertial Decoupled Execution for Multi-Robot Motion Planning

This repository contains the MMF/GLIDE code for flow-matching-based multi-robot motion planning.

Main components:
- flow-matching single-agent trajectory generation,
- multi-agent coordination (`GLIDE`, `GLIDE-Parallel`, and baselines),
- training and evaluation scripts used for the paper experiments.

## 1) Installation

### 1.1 Clone this repository

```bash
git clone git@github.com:amathsow/mmfm.git
cd mmfm
```

### 1.2 Create and activate environment

```bash
conda env create -f environment.yml
conda activate mmd
```

Install PyTorch for your CUDA/CPU setup (example):

```bash
conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.8 -c pytorch -c nvidia
```

### 1.3 Install local MMF dependencies

```bash
pip install -e mmf/deps/torch_robotics
pip install -e mmf/deps/motion_planning_baselines
```

### 1.4 Install MMD as external dependency (not tracked in this repo)

MMF currently imports modules from `mmd` (e.g., experiment config and `TemporalUnet`).

Recommended layout:

```bash
cd /path/to/mmfm
git clone https://github.com/yoraish/mmd.git mmd
```

Install MMD and launcher:

```bash
pip install -e mmd
pip install -e mmd/deps/experiment_launcher
```

### 1.5 Set `PYTHONPATH`

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

Optional import check:

```bash
python -c "import mmf; import mmd; import torch_robotics; import experiment_launcher; print('OK')"
```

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

### 4.1 GLIDE vs GLIDE-Parallel

```bash
python mmf/scripts/inference/launch_glide_parallel_comparison_experiment.py --test
```

Outputs:
- `results/`
- `glide_parallel_comparison_results/`

### 4.2 FM ODE solver ablation

```bash
python mmf/scripts/inference/launch_fm_ode_experiment.py --test --no-ddpm
```

Outputs:
- `fm_ode_results/`

### 4.3 MAPF comparison (MMF + MMD baselines)

```bash
python mmf/scripts/inference/launch_mapf_comparison_experiment.py --test
```

This requires MMD installed and accessible (Section 1.4).

## 5) Credits and References

This implementation is built on top of ideas and code paths from prior work, especially the MMD codebase and related diffusion/planning literature. We gratefully acknowledge these foundations.

Key references used by this repository:

- Shaoul et al., *Multi-Robot Motion Planning with Diffusion Models*, The Thirteenth International Conference on Learning Representations (ICLR 2025).
- Ho et al., *Denoising Diffusion Probabilistic Models*, Advances in Neural Information Processing Systems (NeurIPS 2020).
- Janner et al., *Planning with Diffusion*, Proceedings of the 39th International Conference on Machine Learning (ICML 2022).
- Lipman et al., *Flow Matching for Generative Modeling*, The Eleventh International Conference on Learning Representations (ICLR 2023).
- Tong et al., *Improving and Generalizing Flow-Matching for Generative Modeling*, Proceedings of the 41st International Conference on Machine Learning (ICML 2024).
- Bonalli et al., *GuSTO: Guaranteed Sequential Trajectory Optimization via Sequential Convex Programming*, Proceedings of the IEEE International Conference on Robotics and Automation (ICRA 2019).

