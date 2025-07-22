# MMF (Multi-robot Motion planning with Flow matching) 


This project implements an advanced flow matching approach for multi-robot motion planning that learns to generate collision-free, smooth trajectories. MMF provides a more efficient alternative to diffusion-based methods (MMD) with enhanced physics-based guidance and adaptive ODE integration.

## What's New in MMF

- **25 Flow Steps**: Efficient generation matching MMD performance
- **Adaptive ODE Integration**: Dopri5, Heun, RK4 solvers with error control
- **Physics-Based Guidance**: Real-time collision avoidance + trajectory smoothing
- **Architecture**: MMD-compatible TemporalUNet with attention mechanisms
- **Learnable Guidance**: Neural network-based constraint scaling (optional)

## What You Can Do

- **Train Enhanced MMF models** with GPU acceleration or CPU
- **Compare MMF vs MMD** performance with detailed metrics
- **Generate high-quality trajectories** with physics constraints
- **Track experiments** with WandB integration
- **Deploy trained models** for real-time motion planning

## Installation & Setup

### 1. Prerequisites
```bash
# Ensure you have:
# - NVIDIA GPU with drivers installed
# - CUDA 12.1+ compatible PyTorch
# - Git for cloning repositories
```

### 2. Clone Dependencies
```bash
# NOTE: Replace 'your-username' with actual GitHub usernames/organizations

# 1. Clone the MMD repository (required dependency)
git clone git@github.com:yoraish/mmd.git
cd mmd

# 2. Clone this MMF repository in the same parent directory
cd ..
git clone https://github.com/amathsow/mmfm.git
cd mmfm

# Your directory structure should look like:
# parent_directory/
# ├── mmd/           # MMD repository (required)
# └── mmfm/          # This MMF repository
```

**Why MMD is Required:**
- MMF uses MMD's `TemporalUNet` architecture as its neural network backbone
- Training infrastructure and experiment launcher from MMD
- Shared conda environment and dependencies
- For comparison experiments (MMF vs MMD performance)

### 3. Environment Setup
```bash
# Activate the mmd conda environment (shared with MMD)
conda activate mmd

# Verify GPU is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 4. Path Configuration
```bash
# Add to your ~/.bashrc or run each time:
export PYTHONPATH=/path/to/your/mmfm:$PYTHONPATH

# For example:
export PYTHONPATH=/home/amath/Documents/challenges/mmfm:$PYTHONPATH
```

### 5. WandB Setup (Recommended)
```bash
# Install wandb if needed
pip install wandb

# Login with your API key
wandb login
```

## Quick Start Training

### Option 1: Enhanced Training Script (Recommended)
```bash
# Use the optimized shell script with all enhancements
./train_enhanced_flow_matching.sh

# This automatically sets:
# - 25 flow steps (optimal efficiency)
# - GPU acceleration
# - Adaptive ODE integration
# - Physics-based guidance
# - EMA training with proper decay
# - WandB logging
```

### Option 2: Custom Training
```bash
python mmf/scripts/train_flow_matching/train.py \
    --dataset_subdir="EnvConveyor2D-RobotPlanarDisk" \
    --n_flow_steps=25 \
    --sigma_min=0.001 \
    --batch_size=128 \
    --lr=3e-4 \
    --use_adaptive_ode=true \
    --use_guidance=true \
    --num_train_steps=500000 \
    --wandb_mode=online \
    --wandb_project=mmf
```



## Inference & Generation

### Generate Trajectories
```bash
python mmf/scripts/inference_flow_matching.py \
    --model_path="logs/enhanced_flow_matching_*/model_current.pth" \
    --n_trajectories=10 \
    --n_flow_steps=25
```

### Direct Model Usage
```python
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel

# Load trained model
model = FlowMatchingModel.load_from_checkpoint("path/to/checkpoint")

# Generate trajectory
trajectory = model.generate_trajectory(
    start_state=[0, 0, 0, 0],
    goal_state=[5, 5, 0, 0], 
    n_flow_steps=25
)
```

## Comparison with MMD

### Run Full Comparison
```bash
python mmf/scripts/comparison/compare_mmf_vs_mmd.py

# This compares:
# - Planning time (MMF vs MMD)
# - Trajectory quality (smoothness, collision-free)
# - Success rates
# - Physics compliance
```

### Expected Results

For now MMF perform slighly better but we still doing some hyper parameter tuning

## Key Configuration Options

### Enhanced Features
```bash
# Adaptive ODE Integration
--use_adaptive_ode=true
--ode_solver_method="dopri5"      # or "adaptive_heun", "rk4"
--ode_rtol=1e-5 --ode_atol=1e-7

# Physics-Based Guidance
--use_guidance=true
--guidance_collision_weight=1.0
--guidance_smoothness_weight=0.1
--guidance_goal_weight=1.0

# Learnable Guidance (Optional)
--use_learnable_guidance=true
--guidance_hidden_dim=64

# Enhanced Training
--use_ema=true --ema_decay=0.995
--batch_size=128 --lr=3e-4
```

### Dataset Options
- `EnvConveyor2D-RobotPlanarDisk` - Industrial conveyor environment
- `EnvEmpty2D-RobotPlanarDisk` - Open space navigation  
- `EnvHighways2D-RobotPlanarDisk` - Corridor/highway navigation
- `EnvDropRegion2D-RobotPlanarDisk` - Pick-and-place scenarios

We will generate more scenarios dataset with longer horizon and more complex



## Project Structure

```
mmfm/
├── train_enhanced_flow_matching.sh    # Main training script
├── mmf/
│   ├── models/flow_matching/          # Enhanced flow matching models
│   │   ├── flow_matching_model.py     # Core MMF model
│   │   ├── adaptive_ode_solver.py     # Advanced ODE integration
│   │   ├── learnable_guidance.py      # Neural guidance scaling
│   │   └── flow_matching_guides.py    # Physics constraints
│   ├── scripts/
│   │   ├── train_flow_matching/       # Training infrastructure
│   │   └── comparison/                # MMF vs MMD comparisons
│   └── datasets/                      # Data loading & processing
└── logs/                              # Training outputs & checkpoints
```


## What's Next?

Future enhancements planned:
- **Multi-robot coordination**: Simultaneous planning for robot teams
- **Integration of PIBT** multi robot coordination large scale
- **3D environments**: Extension beyond 2D planar robots 
- **Real-time replanning**: Dynamic obstacle avoidance (maybe another paper)
- **Hardware integration**: Direct robot control system deployment(maybe another paper)

---

## Quick Start Summary

```bash
# 1. Clone Dependencies (one-time setup)
# NOTE: Replace 'your-username' with actual GitHub usernames
git clone git@github.com:yoraish/mmd.git ../mmd
git clone https://github.com/amathsow/mmfm.git .

# 2. Setup Environment
conda activate mmd
export PYTHONPATH=/path/to/mmfm:$PYTHONPATH

# 3. Train (GPU accelerated)
./train_enhanced_flow_matching.sh



# 5. Compare
python mmf/scripts/comparison/compare_mmf_vs_mmd.py
```


*Need help? Check the [Flow Matching README](mmf/FLOW_MATCHING_README.md) for detailed technical information or create an issue.*
