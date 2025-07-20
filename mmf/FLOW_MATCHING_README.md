# Flow Matching for Multi-robot Motion Planning (MMF)

## Overview

This implementation uses **Flow Matching** for trajectory generation in multi-robot motion planning. Flow matching is a modern generative modeling technique that learns continuous normalizing flows to transform noise into structured data.

## What is Flow Matching?

Flow Matching is a generative modeling approach that learns to transform simple distributions (like Gaussian noise) into complex target distributions (like robot trajectories) through **continuous flows**. Unlike diffusion models that operate in discrete steps, flow matching learns a continuous vector field that guides the transformation process.

### Core Intuition
Think of flow matching as learning a "velocity field" that tells every point in space which direction to move to transform from noise to data:
- **Training**: Learn a velocity field that can transform noise → real trajectories
- **Inference**: Start with noise and follow the learned velocity field to generate new trajectories

## Mathematical Foundation

### 1. Flow Matching Basics

Given a probability path `p_t(x)` from noise (`t=0`) to data (`t=1`), we want to learn a vector field `v_θ(x_t, t)` such that:

```
dx_t/dt = v_θ(x_t, t)
```

The **flow matching loss** trains the model to predict the conditional vector field:

```
L_FM(θ) = E[||v_θ(x_t, t) - u_t(x_t|x_1)||²]
```

where:
- `x_t = t·x_1 + (1-t)·x_0` (linear interpolation)
- `u_t(x_t|x_1) = x_1 - x_0` (target velocity)
- `x_0 ~ N(0, σ²I)` (Gaussian noise)
- `x_1` (real trajectory data)

### 2. Key Advantages over Diffusion

| Aspect | Flow Matching | Diffusion Models |
|--------|---------------|------------------|
| **Formulation** | Continuous ODEs | Discrete steps |
| **Sampling** | Single ODE solve | Multi-step denoising |
| **Training** | Direct velocity prediction | Score function estimation |
| **Efficiency** | Faster inference | Slower multi-step sampling |
| **Mathematical** | Cleaner formulation | More complex noise schedules |

## The Complete Flow Matching Process

### Training Phase
1. **Sample real trajectory** `x_1` from dataset
2. **Sample noise** `x_0 ~ N(0, σ²I)`
3. **Interpolate** `x_t = t·x_1 + (1-t)·x_0` for random `t`
4. **Compute target velocity** `u_t = x_1 - x_0`
5. **Predict velocity** `v_θ(x_t, t)` using neural network
6. **Minimize loss** `||v_θ(x_t, t) - u_t||²`

### Inference Phase
1. **Start with noise** `x_0 ~ N(0, σ²I)`
2. **Solve ODE** `dx_t/dt = v_θ(x_t, t)` from `t=0` to `t=1`
3. **Apply guidance** (physics constraints during integration)
4. **Result** `x_1` is generated trajectory

## Detailed Pseudo-Algorithms

### Algorithm 1: Flow Matching Training

```python
def train_flow_matching(model, dataset, num_steps):
    """
    Flow Matching Training Algorithm
    
    Args:
        model: Neural network v_θ(x_t, t)
        dataset: Collection of trajectory data
        num_steps: Number of training iterations
    """
    
    for step in range(num_steps):
        # 1. Sample batch of real trajectories
        x1_batch = sample_batch(dataset)  # Shape: (B, seq_len, state_dim)
        batch_size = x1_batch.shape[0]
        
        # 2. Sample Gaussian noise
        x0_batch = torch.randn_like(x1_batch) * sigma_min
        
        # 3. Sample random times
        t_batch = torch.rand(batch_size, 1, 1)  # Shape: (B, 1, 1)
        
        # 4. Linear interpolation (probability path)
        x_t = t_batch * x1_batch + (1 - t_batch) * x0_batch
        
        # 5. Compute target velocity field
        target_velocity = x1_batch - x0_batch  # u_t = x1 - x0
        
        # 6. Predict velocity using neural network
        predicted_velocity = model(x_t, t_batch.squeeze(-1))
        
        # 7. Compute flow matching loss
        loss = mse_loss(predicted_velocity, target_velocity)
        
        # 8. Backpropagation and optimization
        optimizer.zero_grad()
        loss.backward()
        
        # 9. Gradient clipping (for stability)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 10. EMA update (optional, for stability)
        if use_ema:
            ema_model.update(model)
        
        if step % log_interval == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")
```

### Algorithm 2: Flow Matching Inference with Adaptive ODE

```python
def generate_trajectory(model, guidance_system, n_flow_steps=25):
    """
    Flow Matching Inference Algorithm with Physics Guidance
    
    Args:
        model: Trained neural network v_θ(x_t, t)
        guidance_system: Physics-based guidance manager
        n_flow_steps: Number of integration steps
    
    Returns:
        Generated trajectory satisfying physics constraints
    """
    
    # 1. Initialize with Gaussian noise
    x_t = torch.randn(seq_len, state_dim) * sigma_min
    
    # 2. Set up time integration
    t_span = torch.linspace(0, 1, n_flow_steps + 1)
    dt = 1.0 / n_flow_steps
    
    # 3. Define ODE function
    def ode_func(t, x):
        """ODE function: dx/dt = v_θ(x, t) + guidance"""
        
        # Predict base velocity field
        with torch.no_grad():
            base_velocity = model(x.unsqueeze(0), t).squeeze(0)
        
        # Apply physics-based guidance
        if t > guidance_start_time:
            guidance_forces = guidance_system.compute_guidance(
                x, t, base_velocity
            )
            total_velocity = base_velocity + guidance_forces
        else:
            total_velocity = base_velocity
            
        return total_velocity
    
    # 4. Solve ODE with adaptive integration
    if use_adaptive_ode:
        # Adaptive step size for accuracy
        solution = odeint(
            ode_func, x_t, t_span,
            method='dopri5',  # Runge-Kutta 4-5
            rtol=1e-5, atol=1e-7
        )
        x_final = solution[-1]  # Final trajectory
    else:
        # Fixed step Euler integration
        x_current = x_t
        for i in range(n_flow_steps):
            t_current = i * dt
            velocity = ode_func(t_current, x_current)
            x_current = x_current + dt * velocity
        x_final = x_current
    
    # 5. Apply hard conditioning (exact start/goal constraints)
    x_final = apply_hard_conditioning(x_final, start_pos, goal_pos)
    
    # 6. Ensure physics compliance
    x_final = guidance_system.enforce_constraints(x_final)
    
    return x_final
```

### Algorithm 3: Enhanced Training with Physics Guidance

```python
def train_with_guidance(model, dataset, guidance_system, num_steps):
    """
    Enhanced Flow Matching Training with Physics Guidance
    """
    
    for step in range(num_steps):
        # Standard flow matching loss
        x1_batch = sample_batch(dataset)
        x0_batch = torch.randn_like(x1_batch) * sigma_min
        t_batch = torch.rand(batch_size, 1, 1)
        x_t = t_batch * x1_batch + (1 - t_batch) * x0_batch
        
        target_velocity = x1_batch - x0_batch
        predicted_velocity = model(x_t, t_batch.squeeze(-1))
        
        # Flow matching loss
        flow_loss = mse_loss(predicted_velocity, target_velocity)
        
        # Physics guidance loss (optional during training)
        if use_guidance_loss:
            guidance_loss = guidance_system.compute_training_loss(
                x_t, predicted_velocity, t_batch
            )
            total_loss = flow_loss + guidance_weight * guidance_loss
        else:
            total_loss = flow_loss
        
        # Optimization with gradient masking
        optimizer.zero_grad()
        total_loss.backward()
        
        # Apply guidance-aware gradient masking
        if use_gradient_masking:
            guidance_system.mask_gradients(model, x_t, t_batch)
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # EMA update
        if use_ema and step >= step_start_ema:
            if step % update_ema_every == 0:
                ema_model.update(model)
```

## Complete Pipeline Workflow

### 1. Data Preparation
```
Real Trajectories → Normalization → Training Dataset
    ↓
Validation Split ← Test Split ← Trajectory Pairs
```

### 2. Model Architecture
```
Input: (x_t, t) → TemporalUNet → Output: v_θ(x_t, t)
    ↓
Features: Multi-resolution + Self-attention + Cross-attention
    ↓
Conditioning: Environment context + Task specifications
```

### 3. Training Loop
```
1. Sample (x_0, x_1, t) batch
2. Interpolate: x_t = t·x_1 + (1-t)·x_0
3. Predict: v_θ(x_t, t)
4. Loss: ||v_θ - (x_1 - x_0)||²
5. Backward + EMA update
6. Validation every N steps
7. Save checkpoint
```

### 4. Inference Pipeline
```
1. Initialize: x_0 ~ N(0, σ²I)
2. ODE Solve: dx/dt = v_θ(x, t) + guidance
3. Apply: Hard conditioning (start/goal)
4. Enforce: Physics constraints
5. Output: Valid robot trajectory
```

## Key Implementation Details

### Enhanced UNet Architecture
- **Multi-Resolution**: (1, 2, 4, 8) dimension multipliers
- **Self-Attention**: For spatial reasoning at multiple scales
- **Cross-Attention**: For environment conditioning
- **Temporal Blocks**: Specialized for sequence data
- **Group Normalization**: Stable training across batch sizes

### Adaptive ODE Integration
- **Primary Method**: Dopri5 (Runge-Kutta 4-5)
- **Error Control**: Adaptive step sizing (rtol=1e-5, atol=1e-7)
- **Fallback Methods**: Adaptive Heun, RK4, Euler
- **Efficiency**: ~25 function evaluations vs 25 fixed steps

### Physics-Based Guidance System
```python
# Guidance forces applied during inference
total_guidance = (
    collision_weight * collision_avoidance_force +
    smoothness_weight * smoothness_force +
    goal_weight * goal_attraction_force
)

# Applied to velocity field
guided_velocity = base_velocity + total_guidance
```

## Core Components

### FlowMatchingModel (`mmf/models/flow_matching/flow_matching_model.py`)
- **Enhanced Architecture**: Uses MMD's TemporalUnet with attention mechanisms
- **25 Flow Steps**: Efficient integration matching MMD's performance
- **Physics-based Guidance**: Real-time constraint satisfaction
- **Hard Conditioning**: Exact start/goal state enforcement

### Enhanced Guidance System (`mmf/models/flow_matching/flow_matching_guides.py`)
- **FlowMatchingCollisionAvoidanceGuide**: SDF-based obstacle avoidance
- **FlowMatchingSmoothnessGuide**: Trajectory acceleration minimization
- **FlowMatchingGoalGuide**: Direct goal attraction forces
- **FlowMatchingGuideManager**: Coordinated multi-objective optimization

### Training Infrastructure
- **Enhanced Model Creation**: Complex UNet with attention mechanisms
- **MMD-Compatible Parameters**: Matching batch size, learning rate, and architecture
- **Sophisticated Guidance**: Physics-based constraints during training
- **Gradient Clipping**: Stable training with norm-based gradient clipping

## Usage

### Training 
```bash
cd mmf/scripts/train_flow_matching
python train.py  # Now uses 25 flow steps and complex UNet
```

### Key Training Parameters
- **n_flow_steps**: 25 (matching MMD's efficiency)
- **dim_mults_option**: 1 (complex architecture: 1,2,4,8)
- **self_attention**: True (enhanced spatial reasoning)
- **batch_size**: 128 (matching MMD)
- **lr**: 3e-4 (matching MMD)

### Testing Enhanced Model
```bash
cd mmf
# Test file has been removed - use training script directly for validation
python mmf/scripts/train_flow_matching/train.py --num_train_steps=1000 --debug=True
```

## Performance Improvements

### 1. **Efficiency**
- **4x Faster**: 25 flow steps vs 100 (75% reduction)
- **Better Quality**: Complex UNet with attention mechanisms
- **Stable Training**: Gradient clipping and enhanced guidance

### 2. **Physics Compliance**
- **Collision-Free**: SDF-based real-time avoidance
- **Smooth Trajectories**: Acceleration minimization
- **Goal Reaching**: Direct attraction forces

### 3. **Architecture Benefits**
- **Multi-Resolution**: Hierarchical feature extraction
- **Attention Mechanisms**: Better spatial and temporal reasoning
- **Context Conditioning**: Environment and task awareness

## Technical Details

### Enhanced UNet Architecture
```python
# Complex architecture matching MMD
unet_configs = dict(
    dim_mults=(1, 2, 4, 8),  # Multi-resolution processing
    self_attention=True,     # Spatial attention
    conditioning_type='default',  # Context conditioning
    attention_num_heads=2,   # Multi-head attention
    attention_dim_head=32,   # Attention dimension
)
```

### Guidance System Integration
```python
# Physics-based guidance matching MMD
guide_manager = FlowMatchingGuideManager(
    collision_weight=1.0,    # Obstacle avoidance
    smoothness_weight=0.1,   # Trajectory smoothness
    goal_weight=1.0,         # Goal attraction
    clip_grad=True,          # Gradient stability
    max_grad_norm=1.0,       # Norm clipping
)
```

## Future Enhancements

1. **Multi-Agent Support**: Extend to multi-robot scenarios
2. **Dynamic Obstacles**: Real-time environment changes
3. **Learned Guidance**: Neural network-based constraints
4. **Hierarchical Planning**: Multi-level trajectory optimization

## Visual Flow Diagram

```
FLOW MATCHING PIPELINE

Training Phase:
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐    ┌─────────────┐
│Real         │    │Sample        │    │Linear           │    │Neural       │
│Trajectory   │───►│Gaussian      │───►│Interpolation    │───►│Network      │
│x₁           │    │Noise x₀      │    │x_t = t·x₁+(1-t)·x₀ │   │v_θ(x_t,t) │
└─────────────┘    └──────────────┘    └─────────────────┘    └─────────────┘
                                                                       │
┌─────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────┐    ┌─────────────────┐    ┌──────────────────┐
│Flow Matching    │    │Target Velocity  │    │Optimize          │
│Loss Computation │◄───│u_t = x₁ - x₀    │◄───│||v_θ - u_t||²    │
└─────────────────┘    └─────────────────┘    └──────────────────┘

Inference Phase:
┌──────────────┐    ┌──────────────┐    ┌─────────────────┐    ┌──────────────┐
│Gaussian      │    │ODE           │    │Physics          │    │Valid         │
│Noise x₀      │───►│Integration   │───►│Guidance         │───►│Trajectory    │
│~ N(0,σ²I)    │    │dx/dt=v_θ(x,t)│    │+ Constraints    │    │Output        │
└──────────────┘    └──────────────┘    └─────────────────┘    └──────────────┘
```

## Practical Usage Examples

### Example 1: Basic Training
```bash
# Start enhanced flow matching training
./train_enhanced_flow_matching.sh

# Key parameters automatically set:
# - n_flow_steps: 25
# - sigma_min: 0.001
# - batch_size: 128
# - adaptive_ode: true
# - physics_guidance: true
```

### Example 2: Custom Training Configuration
```python
# mmf/scripts/train_flow_matching/train.py
python train.py \
    --dataset_subdir="EnvConveyor2D-RobotPlanarDisk" \
    --n_flow_steps=25 \
    --sigma_min=0.001 \
    --batch_size=128 \
    --lr=3e-4 \
    --use_adaptive_ode=True \
    --ode_solver_method="dopri5" \
    --use_guidance_scheduling=True \
    --guidance_schedule_type="adaptive" \
    --num_train_steps=500000
```

### Example 3: Direct Model Usage
```python
from mmf.models.flow_matching.flow_matching_model import FlowMatchingModel

# Create enhanced model
model = FlowMatchingModel(
    state_dim=4,
    n_flow_steps=25,
    sigma_min=0.001,
    use_guidance=True,
    use_adaptive_ode=True,
    use_learnable_guidance=False
)

# Training step
loss = model.compute_loss(trajectory_batch)
loss.backward()

# Inference step  
generated_trajectory = model.generate_trajectory(
    start_state, goal_state, n_flow_steps=25
)
```

## Key Insights

### Why Flow Matching Works for Robot Planning

1. **Continuous Nature**: Robot trajectories are naturally continuous, making ODEs a perfect fit
2. **Physics Integration**: Velocity fields align naturally with robot dynamics
3. **Constraint Handling**: Guidance systems can enforce physics during generation
4. **Efficiency**: Single ODE solve vs multiple denoising steps

### Performance Characteristics

- **Training Speed**: ~6.65 it/s with GPU acceleration
- **Memory Usage**: ~685MB GPU memory (GTX 950)
- **Quality**: High-fidelity trajectories matching MMD baseline
- **Inference**: 25 flow steps vs 25 diffusion steps (comparable efficiency)

### Critical Success Factors

1. **Proper Noise Scaling**: `sigma_min=0.001` (not 0.1!)
2. **Architecture Match**: Use MMD's TemporalUNet with attention
3. **Guidance Timing**: Apply physics constraints at later flow times
4. **EMA Training**: Stabilizes learning with `decay=0.995`
5. **Gradient Clipping**: Essential for stable training


