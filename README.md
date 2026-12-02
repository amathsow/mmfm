# GLIDE: Generative Learned Inertial Decoupled Execution for Multi-Robot Motion Planning

GLIDE plans motion for robot teams in two stages. Optimal-transport flow matching generates an obstacle-aware reference trajectory for each robot. Mass-weighted sequential convex programming (SCP) adjusts those trajectories to resolve conflicts between robots.

## GLIDE in action

![GLIDE execution figure from the paper showing five robots generating reference rails and coordinating a circle swap](demos/glide2.png)

These animations show GLIDE on three maps with random starts and goals or a symmetric circle swap.

| Empty · Random placement | Conveyor · Circle swap |
| :---: | :---: |
| <img src="demos/empty_random.gif" width="400" alt="GLIDE on the Empty map with random starts and goals"> | <img src="demos/conveyor_circle.gif" width="400" alt="GLIDE on the Conveyor map in a circle swap"> |
| **Highways · Random placement** | **Highways · Circle swap** |
| <img src="demos/highway_random.gif" width="400" alt="GLIDE on the Highways map with random starts and goals"> | <img src="demos/highway_circle.gif" width="400" alt="GLIDE on the Highways map in a circle swap"> |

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
# Use the upstream MMD revision that the GLIDE benchmark patch was tested against.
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

Download `glide-trajectories.zip` from the [GLIDE trajectory dataset release](https://github.com/amathsow/mmfm/releases/tag/glide-data-v1).
Place it in the repository root and extract it to install the datasets for all five maps.

```bash
unzip glide-trajectories.zip
```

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

### Test a trained checkpoint

From the repository root, run one two-robot GLIDE trial before launching the
paper benchmarks. Point `--model-dir` to the training run directory that
contains `args.yaml` and `checkpoints/`. The command below uses `logs/0`,
the output directory for the custom training example above.

```bash
python mmf/scripts/inference/inference_multi_agent.py --model-dir logs/0 --agents 2
```

GLIDE uses the map from the checkpoint's training dataset and saves the trial
results and a trajectory image under `results/`. Add `--animate` for a GIF.
Omit `--model-dir` to use the released Empty-map checkpoint.

## 4) Evaluation

Run these commands from the repository root. Set up the trajectory datasets as
described in Section 2. Diffusion baselines also need the MMD checkpoints under
`mmd/data_trained_models/`. Run a launcher with `--help` to see its options.

### Experiment 1 — ODE solver ablation

Compares Euler, RK4, and RK45 for flow matching, with DDPM as a reference.

```bash
python mmf/scripts/inference/launch_fm_ode_experiment.py
```

### Experiment 2 — Coordination ablation

Tests the effects of dynamic mass, SCP, and the safety certifier. Choose
`random` or `circle` with `--placement`.

```bash
python mmf/scripts/inference/launch_ablation_experiment.py --placement random
```

### Experiment 3 — GLIDE variants and composed maps

Compare GLIDE and GLIDE-Parallel on single maps.

```bash
python mmf/scripts/inference/launch_glide_parallel_comparison_experiment.py
```

Compare the two variants with MMD-ECBS on a composed map. Adjust the final
arguments to choose the number of seeds and robots.

```bash
GLIDE_VARIANT=GLIDE python experiments_multitile/sweep_tiles.py 3x3 1 20
GLIDE_VARIANT=GLIDE-Parallel python experiments_multitile/sweep_tiles.py 3x3 1 20
python experiments_multitile/sweep_mmd_tiles.py 3x3 ECBS 1 20
```

### Experiment 4 — Planner comparison

Compare GLIDE and GLIDE-Parallel with learned baselines, including
MMD+SCP (`GLIDE` in the MMD planner list). The second command selects
the classical baselines RRT+SCP and ORCA.

```bash
python mmf/scripts/inference/launch_mapf_comparison_experiment.py --mmd-planners ECBS,PP,GLIDE
python mmf/scripts/inference/launch_mapf_comparison_experiment.py --mmf-only --mmf-planners GLIDE,GLIDE-Parallel,GLIDE-RRT,ORCA
```

## 5) Credits and References

This implementation is built on top of ideas and code paths from prior work, especially the MMD codebase and related diffusion/planning literature. We gratefully acknowledge these foundations.

Key references used by this repository:

- Shaoul et al., *Multi-Robot Motion Planning with Diffusion Models*, The Thirteenth International Conference on Learning Representations (ICLR 2025).
- Ho et al., *Denoising Diffusion Probabilistic Models*, Advances in Neural Information Processing Systems (NeurIPS 2020).
- Janner et al., *Planning with Diffusion*, Proceedings of the 39th International Conference on Machine Learning (ICML 2022).
- Lipman et al., *Flow Matching for Generative Modeling*, The Eleventh International Conference on Learning Representations (ICLR 2023).
- Tong et al., *Improving and Generalizing Flow-Matching for Generative Modeling*, Proceedings of the 41st International Conference on Machine Learning (ICML 2024).
- Bonalli et al., *GuSTO: Guaranteed Sequential Trajectory Optimization via Sequential Convex Programming*, Proceedings of the IEEE International Conference on Robotics and Automation (ICRA 2019).

