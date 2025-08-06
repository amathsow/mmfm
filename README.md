# MMF - Multi-robot Motion Planning with Flow Matching

This is a Flow Matching approach for robot motion planning that can handle both single robots and multi-robot teams. MMF learns to generate smooth, collision-free trajectories and can coordinate multiple robots using conflict-based search.

## What MMF Does

MMF trains neural networks to plan robot trajectories using flow matching. Think of it as learning to transform random noise into smooth robot paths that avoid obstacles and reach goals. For multiple robots, it uses CBS (Conflict-Based Search) to coordinate them without collisions.

## Project Structure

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
│   │   ├── mmd_trajectories.py           # Trajectory dataset (copied from MMD)
│   │   └── normalization.py              # Data normalization utilities
│   ├── trainer/                           # Training infrastructure
│   │   └── train_loaders.py              # Model and dataset loaders
│   └── utils/                             # Utility functions
│       └── loading.py                     # Configuration loading
├── train_flow_matching.sh                 # Training script
├── mmf_trained_models/                    # Saved trained models
└── README.md                              # This file
```

## How to Use MMF

### Training a Model

First, you need to train a model on trajectory data:

```bash
# Navigate to MMF directory
cd mmfm

# Activate the environment (you need the mmd conda environment)
conda activate mmd

# Train on a specific environment
./train_flow_matching.sh
```

The training script will train on `EnvEmptyNoWait2D-RobotPlanarDisk` by default. You can edit the script to change the environment or parameters.

### Single Robot Inference

To plan trajectories for one robot:

```bash
python mmf/scripts/inference/inference_flow_matching.py
```

This loads a trained model and generates trajectories from start to goal positions.

### Multi-Robot Planning

To coordinate multiple robots:

```bash
python mmf/scripts/inference/inference_multi_agent.py
```

This runs 3 robots by default using CBS coordination. The script will:
- Load trained MMF models for each robot
- Use CBS to find conflict-free paths
- Generate visualizations showing the coordinated trajectories

## Available Planners

### Single-Agent Planners
- **FlowMatchingPlanner**: Basic flow matching planner
- **FlowMatchingEnsemble**: Runs multiple planners and picks the best result

### Multi-Agent Planners  
- **CBS**: Conflict-Based Search for multi-robot coordination
- **PrioritizedPlanning**: Priority-based coordination (simpler than CBS)

## Environments You Can Use

- `EnvEmpty2D-RobotPlanarDisk`: Open space with no obstacles
- `EnvEmptyNoWait2D-RobotPlanarDisk`: Open space, robots don't wait
- `EnvConveyor2D-RobotPlanarDisk`: Industrial conveyor belts
- `EnvHighways2D-RobotPlanarDisk`: Corridor navigation
- `EnvDropRegion2D-RobotPlanarDisk`: Pick and place tasks

## What's Working

- Single robot trajectory generation
- Multi-robot coordination with CBS
- Training on 2D environments
- Visualization of results
- Comparison with diffusion-based methods (MMD)

## What's Still To Do

- Integration with PIBT (Priority-Based Search) for larger robot teams
- More complex multi-robot scenarios
- Better visualization for multi-robot cases
- Performance optimization for real-time use

## Quick Setup

You need the MMD repository as a dependency:

```bash
# Clone MMD first (required dependency)
git clone https://github.com/yoraish/mmd.git
cd mmd
# Follow MMD setup instructions to get the conda environment

# Then clone MMF
cd ..
git clone https://github.com/your-username/mmfm.git
cd mmfm

# Use MMD's environment
conda activate mmd
```


