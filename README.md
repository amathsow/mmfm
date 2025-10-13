# MMF - Multi-robot Motion Planning with Flow Matching

This is a Flow Matching approach for robot motion planning that can handle both single robots and multi-robot teams. MMF learns to generate smooth, collision-free trajectories and can coordinate multiple robots using conflict-based search and prioritized planning.

## What MMF Does

MMF trains neural networks to plan robot trajectories using flow matching. Think of it as learning to transform random noise into smooth robot paths that avoid obstacles and reach goals. For multiple robots, it uses advanced coordination algorithms like CBS (Conflict-Based Search) and Prioritized Planning to ensure collision-free multi-agent navigation.

## Complete Setup Guide

### Prerequisites

- Linux system (tested on Ubuntu)
- Conda/Miniconda installed
- CUDA-capable GPU (recommended)
- Git

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd mmfm
```

### Step 2: Create Conda Environment

The project includes an `environment.yml` file that defines all basic dependencies:

```bash
# Create the conda environment named 'mmd'
conda env create -f environment.yml

# Activate the environment
conda activate mmd
```

This creates a Python 3.8 environment with essential packages like PyTorch, matplotlib, and PyYAML.

### Step 3: Install Core Packages

Install all the required packages in the correct order:

```bash
# 1. Install the MMD (Motion Matching Diffusion) package
cd mmd
pip install -e .
cd ..

# 2. Install torch_robotics dependency
pip install -e mmf/deps/torch_robotics/

# 3. Install motion planning baselines
pip install -e mmf/deps/motion_planning_baselines/

# 4. Install experiment launcher
pip install -e mmd/deps/experiment_launcher/
```

### Step 4: Set Up Python Path

Add the project root to your Python path so the `mmf` module can be imported:

```bash
# For current session
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# To make it permanent, add to your ~/.bashrc
echo 'export PYTHONPATH="${PYTHONPATH}:/path/to/your/mmfm"' >> ~/.bashrc
```

Replace `/path/to/your/mmfm` with the actual path to your project directory.

### Step 5: Verify Installation

Test that everything is installed correctly:

```bash
# Test core imports
python -c "import mmf; print('MMF module imported successfully!')"
python -c "import mmd; print('MMD module imported successfully!')"
python -c "import torch_robotics; print('torch_robotics imported successfully!')"
python -c "from experiment_launcher import single_experiment_yaml; print('experiment_launcher imported successfully!')"
```

If all imports succeed, your installation is complete! 

##  Project Structure

```
mmfm/
├── mmf/                                    # Main MMF package
│   ├── models/                            # Neural network models
│   │   └── flow_matching/                 # Flow matching models
│   │       ├── flow_matching_model.py     # Core flow matching model
│   │       └── flow_matching_guides.py    # Physics-based guidance system
│   ├── planners/                          # Motion planners
│   │   ├── single_agent/                  # Single robot planners
│   │   │   ├── flow_matching_planner.py   # Main MMF planner
│   │   │   └── common.py                  # Shared planner utilities
│   │   └── multi_agent/                   # Multi-robot coordination
│   │       ├── cbs.py                     # Conflict-Based Search
│   │       └── prioritized_planning.py    # Priority-based coordination
│   ├── scripts/                           # Executable scripts
│   │   ├── train_flow_matching/           # Training scripts
│   │   │   ├── train.py                   # Main training script
│   │   │   └── launch_train_01.py         # Batch training launcher
│   │   ├── inference/                     # Inference scripts
│   │   │   ├── inference_flow_matching.py # Single robot inference
│   │   │   └── inference_multi_agent.py   # Multi-robot inference
│   │   └── comparison/                    # Performance comparison
│   │       └── compare_mmf_vs_mmd.py      # MMF vs MMD benchmarks
│   ├── datasets/                          # Data loading and processing
│   ├── trainer/                           # Training infrastructure
│   ├── utils/                             # Utility functions
│   └── deps/                              # Dependencies
│       ├── torch_robotics/                # Robotics utilities
│       ├── motion_planning_baselines/     # Planning algorithms
│       └── experiment_launcher/           # Experiment management
├── mmd/                                   # MMD dependency package
├── mmf_trained_models/                    # Pre-trained models
├── environment.yml                        # Conda environment definition
├── train_flow_matching.sh                # Training script
└── README.md                             # This file
```

##  Usage Guide

### Training a Model

Train a flow matching model on trajectory data:

```bash
# Make sure you're in the project root and environment is activated
conda activate mmd

# Run training (uses EnvEmptyNoWait2D-RobotPlanarDisk by default)
./train_flow_matching.sh
```

The training script will:
- Load trajectory datasets
- Train a flow matching model
- Save checkpoints to `mmf_trained_models/`
- Log training progress with wandb

### Single Robot Inference

Plan trajectories for a single robot:

```bash
python mmf/scripts/inference/inference_flow_matching.py
```

This script:
- Loads a pre-trained flow matching model
- Generates trajectories from start to goal positions
- Saves visualizations and results

### Multi-Robot Planning

Coordinate multiple robots with collision avoidance:

```bash
python mmf/scripts/inference/inference_multi_agent.py
```

This script:
- Runs 4 robots by default using Prioritized Planning
- Loads trained MMF models for each robot
- Generates collision-free coordinated trajectories
- Creates animations showing the multi-robot solution
- Saves results to `results/` directory

**Example output:**
```
 No continuous conflicts found in solution!
Planning times: 4.22s
Final conflicts: 0
MMF+PP succeeded: All conflicts resolved!
```

### Performance Comparison

Compare MMF against MMD (diffusion-based) methods:

```bash
python mmf/scripts/comparison/compare_mmf_vs_mmd.py
```

##  Available Planners

### Single-Agent Planners
- **FlowMatchingPlanner**: Core flow matching trajectory planner
- **FlowMatchingEnsemble**: Runs multiple planners and selects best result

### Multi-Agent Planners  
- **CBS**: Conflict-Based Search for optimal multi-robot coordination
- **PrioritizedPlanning**: Priority-based coordination (faster, good performance)

##  Supported Environments

- **EnvEmpty2D-RobotPlanarDisk**: Open space with no obstacles
- **EnvEmptyNoWait2D-RobotPlanarDisk**: Open space, robots don't wait at goals
- **EnvConveyor2D-RobotPlanarDisk**: Industrial conveyor belt scenarios
- **EnvHighways2D-RobotPlanarDisk**: Corridor and highway navigation
- **EnvDropRegion2D-RobotPlanarDisk**: Pick and place task environments

##  What's Working

- ✅ Single robot trajectory generation with flow matching
- ✅ Multi-robot coordination with CBS and Prioritized Planning
- ✅ Training on 2D robotic environments
- ✅ Real-time visualization of planning results
- ✅ Performance comparison with diffusion-based methods (MMD)
- ✅ Collision-free trajectory generation
- ✅ GPU acceleration support

##  Configuration

### Model Parameters
- **Flow steps**: 25 (matching MMD's denoising steps)
- **Sampling method**: RK45 (Runge-Kutta 4th/5th order)
- **Loss type**: Optimal Transport Flow Matching (recommended)
- **Architecture**: UNet with temporal attention

### Multi-Agent Parameters
- **Robot radius**: 0.05m (collision detection)
- **Time horizon**: 1.0s (64 timesteps)
- **Safety margin**: 0.01m
- **Priority update interval**: 2 steps

##  Future Work

- [ ] Integration with PIBT for larger robot teams (>10 agents)
- [ ] 3D environment support
- [ ] Real-time replanning capabilities
- [ ] Advanced obstacle avoidance
- [ ] ROS integration for real robots

##  Results

The system generates comprehensive results including:
- **Trajectory visualizations** (PNG images)
- **Multi-robot animations** (GIF videos)
- **Performance metrics** (planning time, path length, collisions)
- **Success statistics** (completion rate, data adherence)

Results are saved to timestamped directories in `results/`.

##  Troubleshooting

### Common Issues

1. **ModuleNotFoundError: No module named 'mmf'**
   ```bash
   export PYTHONPATH="${PYTHONPATH}:$(pwd)"
   ```

2. **ModuleNotFoundError: No module named 'experiment_launcher'**
   ```bash
   pip install -e mmd/deps/experiment_launcher/
   ```

3. **CUDA out of memory**
   - Reduce batch size in training scripts
   - Use fewer samples in inference (`n_samples=4`)

4. **Import errors with torch_robotics**
   ```bash
   pip install -e mmf/deps/torch_robotics/
   ```

### Getting Help

If you encounter issues:
1. Check that all installation steps were completed
2. Verify conda environment is activated: `conda activate mmd`
3. Ensure PYTHONPATH includes project root
4. Check CUDA availability: `python -c "import torch; print(torch.cuda.is_available())"`

##  Citation

If you use this work, please cite:
```bibtex
@article{mmf2024,
  title={Multi-robot Motion Planning with Flow Matching},
  author={Your Name},
  journal={Your Journal},
  year={2025}
}
```

##  License

This project is licensed under the MIT License - see the LICENSE file for details.


