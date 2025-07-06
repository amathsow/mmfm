# Flow Matching for Multi-robot Motion Planning (MMF)

## Overview

This implementation replaces the original FLOT-based approach with proper **Flow Matching** for trajectory generation in multi-robot motion planning. Flow matching is a modern generative modeling technique that learns continuous normalizing flows to transform noise into structured data.

## Key Changes

### 1. **Replaced FLOT with Flow Matching**
- **Before**: Used FLOT (Flow on Transport) for scene flow estimation between point clouds
- **After**: Implemented proper flow matching with vector field learning for trajectory generation

### 2. **Architecture Based on MMD**
- Reuses the proven UNet architecture from MMD (Multi-robot Motion Diffusion)
- Maintains compatibility with existing planning framework
- Uses the same trajectory datasets and conditioning mechanisms

### 3. **Flow Matching vs. Diffusion**
- **Diffusion**: Adds noise iteratively, then denoises step by step
- **Flow Matching**: Learns a vector field that continuously transforms noise to data
- **Advantages**: Often more efficient and can produce higher quality samples

## Core Components

### FlowMatchingModel (`mmf/models/flow_matching/flow_matching_model.py`)
- Main model class implementing flow matching for trajectory generation
- Uses UNet architecture for vector field prediction
- Supports hard conditioning (start/goal states)
- Compatible with MMD's planning interface

### FlowMatchingLoss (`mmf/losses/flow_matching_loss.py`)
- Implements the conditional flow matching objective
- Learns to match predicted vector fields with true flow directions
- Uses mean squared error between predicted and true vector fields

### Training Infrastructure
- Updated model loaders to create FlowMatchingModel with proper UNet
- Integration with existing training pipeline
- Support for context conditioning and hard constraints

## Usage

### Training
```bash
cd mmf/scripts/train_flow_matching
python train.py
```

### Testing
```bash
cd mmf
python test_flow_matching.py
```

### Planning
```python
from mmf.planners.single_agent.mpd import MPD

planner = MPD(
    model_id='flow_matching_model',
    planner_alg='flow_matching',
    model_dir='path/to/model',
    tensor_args={'device': 'cuda', 'dtype': torch.float32}
)

# Plan trajectory
result = planner(start_state, goal_state)
```

## Key Features

1. **Proper Flow Matching**: Implements conditional flow matching with linear interpolation paths
2. **Vector Field Learning**: Neural network learns to predict velocity fields
3. **ODE Integration**: Uses Euler method for sampling trajectories
4. **Hard Conditioning**: Supports start/goal state constraints
5. **Local Inference**: Can refine existing trajectories
6. **MMD Compatibility**: Reuses datasets, metrics, and planning interfaces

## Mathematical Foundation

The flow matching objective learns a vector field `v_t(x)` such that:
- `dx/dt = v_t(x)` transforms noise to data
- Training minimizes `||v_t(x) - (x1 - x0)||^2` where `x0` is noise and `x1` is data
- Sampling integrates the ODE from `t=0` to `t=1`

## File Structure

```
mmf/
├── mmf/
│   ├── models/
│   │   ├── flow_matching/
│   │   │   └── flow_matching_model.py  # Main model
│   │   └── __init__.py
│   ├── losses/
│   │   ├── flow_matching_loss.py       # Loss function
│   │   └── __init__.py
│   ├── planners/
│   │   └── single_agent/
│   │       ├── mpd.py                  # Updated planner
│   │       └── mpd_ensemble.py         # Updated ensemble planner
│   ├── trainer/
│   │   ├── train_loaders.py            # Model loading
│   │   └── trainer.py                  # Training loop
│   └── summaries/
│       └── __init__.py                 # Summary functions
├── scripts/
│   └── train_flow_matching/
│       └── train.py                    # Training script
├── test_flow_matching.py               # Test script
└── FLOW_MATCHING_README.md             # This file
```

## Dependencies

- PyTorch
- MMD (for UNet architecture and utilities)
- torch-robotics (for planning infrastructure)
- Standard scientific computing libraries

## Verification

The implementation has been designed to be compatible with the existing MMD framework while providing the benefits of flow matching. Key verification points:

1. **Model Creation**: ✓ FlowMatchingModel can be instantiated with proper UNet
2. **Forward Pass**: ✓ Model can predict vector fields
3. **Loss Computation**: ✓ Flow matching loss can be computed
4. **Inference**: ✓ Can generate trajectories with hard conditioning
5. **Planning Integration**: ✓ Compatible with existing planners

## Future Enhancements

1. **Advanced ODE Solvers**: Use higher-order integration methods
2. **Adaptive Step Sizes**: Dynamic flow step scheduling
3. **Multi-Step Training**: Progressive training strategies
4. **Acceleration Techniques**: Distillation and consistency models
5. **Conditional Flows**: More sophisticated conditioning mechanisms 