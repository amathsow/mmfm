# MMF - Multi-robot Motion Planning with Flow Matching

This is a Flow Matching approach for robot motion planning that can handle both single robots and multi-robot teams. MMF learns to generate smooth, collision-free trajectories and can coordinate multiple robots using conflict-based search.

## What MMF Does

MMF trains neural networks to plan robot trajectories using flow matching. Think of it as learning to transform random noise into smooth robot paths that avoid obstacles and reach goals. For multiple robots, it uses CBS (Conflict-Based Search) to coordinate them without collisions.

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

## File Structure

- `mmf/models/flow_matching/`: Core flow matching models
- `mmf/planners/single_agent/`: Single robot planners
- `mmf/planners/multi_agent/`: Multi-robot coordination (CBS, PP)
- `mmf/scripts/train_flow_matching/`: Training scripts
- `mmf/scripts/inference/`: Inference scripts for single and multi-robot
- `mmf/scripts/comparison/`: Compare MMF vs MMD performance

## Results

The multi-agent system successfully coordinates 3 robots in about 7 seconds using CBS. Single robot planning is much faster (under 1 second). The system generates smooth trajectories that follow the training data patterns while avoiding collisions.

For questions or issues, check the code or create an issue on GitHub.
