# Flow Matching for Multi-robot Motion Planning (MMF)

## Overview

This implementation uses **Flow Matching** for trajectory generation in multi-robot motion planning. Flow matching is a modern generative modeling technique that learns continuous normalizing flows to transform noise into structured data. This README provides a comprehensive explanation of how flow matching works and how it's implemented for trajectory generation.

## What is Flow Matching?

Flow Matching is a generative modeling approach that learns to transform simple distributions (like Gaussian noise) into complex target distributions (like robot trajectories) through **continuous flows**. 

### Core Intuition
Think of flow matching as learning a "velocity field" that tells every point in space which direction to move to transform from noise to data:

- **Start**: Random noise (Gaussian distribution)
- **Learn**: A velocity field that guides the transformation
- **End**: Structured trajectories (collision-free robot paths)



## Mathematical Foundation

### 1. Flow Matching Basics

Flow matching learns a **vector field** `v_θ(x_t, t)` that describes how to transform noise into data over time `t ∈ [0,1]`:

```
dx_t/dt = v_θ(x_t, t)
```

**Key Components:**
- `x_t`: State at time `t` (trajectory at interpolation time `t`)
- `v_θ(x_t, t)`: Learned velocity field (neural network output)
- `t=0`: Pure noise
- `t=1`: Real data

### 2. The Flow Matching Loss

The model is trained to predict the **conditional vector field**:

```
L_FM(θ) = E[||v_θ(x_t, t) - u_t(x_t|x_1)||²]
```

**Where:**
- `x_t = t·x_1 + (1-t)·x_0` (linear interpolation between noise and data)
- `u_t(x_t|x_1) = (x_1 - x_t) / (1 - t + ε)` (target velocity field)
- `x_0 ~ N(0, σ²I)` (Gaussian noise)
- `x_1` (real trajectory from dataset)

### 3. Rectified Flow Enhancement

Our implementation uses **Rectified Flow** improvements:

```python
# Standard Flow Matching
u_t = x_1 - x_0  # Simple difference

# Rectified Flow (Our Implementation)  
u_t = (x_1 - x_t) / (1 - t + ε)  # Time-dependent, more stable
```

**Benefits:**
- ✅ More stable training
- ✅ Better numerical properties
- ✅ Straighter flow paths
- ✅ Faster convergence

## The Complete Flow Matching Process

### Training Phase

```
1. Sample real trajectory: x_1 ~ p_data(x)
2. Sample noise: x_0 ~ N(0, σ²I)  
3. Sample time: t ~ Uniform[0,1]
4. Interpolate: x_t = t·x_1 + (1-t)·x_0
5. Compute target: u_t = (x_1 - x_t) / (1 - t + ε)
6. Predict: v_θ(x_t, t) = UNet(x_t, t)
7. Loss: ||v_θ(x_t, t) - u_t||²
8. Backpropagate and update θ
```

### Inference Phase

```
1. Start with noise: x_0 ~ N(0, σ²I)
2. For t = 0 to 1 (in steps):
   - Predict velocity: v_t = v_θ(x_t, t)
   - Update state: x_{t+dt} = x_t + v_t * dt
3. Final result: x_1 (generated trajectory)
```

## Architecture Details

### 1. UNet Backbone

Our flow matching model uses a **TemporalUNet** architecture:

```python
class FlowMatchingModel:
    def __init__(self, model: TemporalUnet):
        self.model = model  # UNet for vector field prediction
        self.n_flow_steps = 25  # Number of inference steps
        self.sigma_min = 1e-4   # Noise level
```

**UNet Configuration:**
- **Input**: `[batch, 64, 4]` (trajectories with position + velocity)
- **Time Embedding**: Sinusoidal encoding of flow time `t`
- **Architecture**: `[(4→32), (32→64), (64→128)]` with skip connections
- **Output**: `[batch, 64, 4]` (predicted velocity field)

### 2. Hard Conditioning

For trajectory generation, we enforce **start and goal constraints**:

```python
hard_conds = {
    0: start_state,     # Fix first timestep
    -1: goal_state      # Fix last timestep  
}
```

This ensures generated trajectories always connect the specified start and goal states.

### 3. Guidance System (Optional)

We implement multiple guidance components to improve trajectory quality:

```python
class FlowMatchingGuideManager:
    guides = [
        FlowMatchingGoalGuide,          # Reach goal state
        FlowMatchingSmoothnessGuide,    # Minimize acceleration  
        FlowMatchingPathLengthGuide,    # Minimize path length
        FlowMatchingCollisionGuide,     # Avoid obstacles
    ]
```

**Guidance Application:**
```python
# During inference, apply guidance gradients
if use_guidance:
    grad = guide_manager.compute_gradients(x_t, t)
    x_t = x_t - guide_scale * grad
```

## Why Flow Matching for Robot Trajectories?

### 1. Advantages over Diffusion Models

| Aspect | Flow Matching | Diffusion Models |
|--------|---------------|------------------|
| **Formulation** | Continuous ODEs | Discrete steps |
| **Sampling** | Single ODE solve (25 steps) | Multi-step denoising (25 steps) |
| **Training** | Direct velocity prediction | Score function estimation |
| **Efficiency** | Similar inference speed |  Similar inference speed |
| **Mathematical** |  Cleaner formulation |  Complex noise schedules |
| **Stability** | More stable | Can be unstable |



##  Implementation Details

### 1. Model Architecture

```python
# Core Flow Matching Model
class FlowMatchingModel(nn.Module):
    def __init__(self, model: TemporalUnet):
        self.model = model                    # UNet backbone
        self.n_flow_steps = 25               # Inference steps
        self.sigma_min = 1e-4                # Noise level
        self.use_guidance = True             # Enable guidance
        
    def forward(self, x_t, t, context=None):
        """Predict velocity field at time t"""
        return self.model(x_t, t, context)
```

### 2. Loss Function

```python
def compute_flow_matching_loss(self, x1, x0=None, hard_conds=None):
    """
    Compute rectified flow matching loss
    
    Args:
        x1: Real trajectory data [batch, horizon, state_dim]
        x0: Noise (optional, sampled if None)
        hard_conds: Start/goal constraints
    """
    # Sample random time
    t = torch.rand(batch_size, device=device)
    
    # Sample noise if not provided
    if x0 is None:
        x0 = torch.randn_like(x1) * self.sigma_min
    
    # Apply hard conditioning
    x1 = self.apply_hard_conditioning(x1, hard_conds)
    x0 = self.apply_hard_conditioning(x0, hard_conds)
    
    # Interpolate between noise and data
    t_expanded = t.view(-1, 1, 1)
    x_t = t_expanded * x1 + (1 - t_expanded) * x0
    
    # Compute target velocity (rectified flow)
    eps_time = 1e-3
    t_clamped = torch.clamp(t_expanded, 0.0, 0.99)
    denominator = 1 - t_clamped + eps_time
    v_target = (x1 - x_t) / denominator
    v_target = torch.clamp(v_target, -10.0, 10.0)  # Stability
    
    # Predict velocity
    v_pred = self.forward(x_t, t)
    
    # Compute loss
    loss = torch.mean((v_pred - v_target) ** 2)
    
    return loss
```

### 3. Inference Process

```python
def run_inference(self, context=None, hard_conds=None, n_samples=64):
    """
    Generate trajectories using learned flow
    
    Args:
        context: Environmental context (optional)
        hard_conds: Start/goal constraints
        n_samples: Number of trajectories to generate
    """
    # Start with noise
    x = torch.randn(n_samples, horizon, state_dim) * self.sigma_min
    
    # Apply hard conditioning
    x = self.apply_hard_conditioning(x, hard_conds)
    
    # Flow from noise to data
    dt = 1.0 / self.n_flow_steps
    for i in range(self.n_flow_steps):
        t = i * dt
        t_batch = torch.full((n_samples,), t, device=device)
        
        # Predict velocity
        with torch.no_grad():
            v = self.forward(x, t_batch, context)
        
        # Update state
        x = x + v * dt
        
        # Reapply hard conditioning
        x = self.apply_hard_conditioning(x, hard_conds)
        
        # Apply guidance (optional)
        if self.use_guidance and self.guide_manager:
            if i >= self.n_flow_steps * self.start_guide_fraction:
                grad = self.guide_manager.compute_gradients(x, t_batch)
                x = x - self.guide_scale * grad
                x = self.apply_hard_conditioning(x, hard_conds)
    
    return x
```

## Training Process

### 1. Dataset Format

Our model trains on trajectory datasets with the following structure:

```python
# Dataset Sample
{
    'traj_normalized': torch.Size([64, 4]),  # [horizon, state_dim]
    'task_normalized': torch.Size([4]),      # [start_pos, goal_pos] 
    'hard_conds': {                          # Start/goal constraints
        0: start_state,    # t=0 
        63: goal_state     # t=horizon-1
    }
}
```

**Data Properties:**
- **10,000 trajectories** from 500 planning scenarios
- **64 timesteps** per trajectory
- **4D state space**: `[x, y, vx, vy]` (position + velocity)
- **Normalized** to `[-1, 1]` range for stable training

### 2. Training Configuration

```python
# Optimized Training Settings
{
    'batch_size': 128,           # Large batches for stability
    'learning_rate': 1e-5,       # Conservative for stability  
    'n_flow_steps': 25,          # Efficient inference
    'max_steps': 500000,         # Sufficient training
    'ema_decay': 0.99,           # Fast EMA for stability
    'clip_grad_norm': 0.1,       # Aggressive gradient clipping
    'use_scheduler': False,      # Constant learning rate
}
```

### 3. Training Stability Features

**Numerical Stability:**
```python
# Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)

# Loss spike detection
if loss > 50.0:
    print("Loss spike detected, skipping batch")
    continue

# EMA for stable model weights
ema.update_model_average(ema_model, current_model)
```

**Rectified Flow Improvements:**
```python
# Stable time clamping
t_clamped = torch.clamp(t, 0.0, 0.99)

# Numerical epsilon for division
eps_time = 1e-3
denominator = 1 - t_clamped + eps_time

# Gradient clipping for target velocity
v_target = torch.clamp(v_target, -10.0, 10.0)
```





## Future Improvements

### 1. Architectural Enhancements
- **Attention Mechanisms**: Add self-attention for long-range dependencies
- **Multi-Scale Features**: Hierarchical trajectory generation
- **Context Integration**: Better environmental conditioning

### 2. Training Improvements  
- **Curriculum Learning**: Start with simple scenarios
- **Data Augmentation**: Synthetic trajectory variations
- **Multi-Task Learning**: Joint training on multiple environments

### 3. Guidance Enhancements
- **Learned Guidance**: Neural network-based guidance functions
- **Adaptive Guidance**: Dynamic guidance strength based on scenario
- **Multi-Objective**: Balance multiple planning objectives

## References

1. **Flow Matching**: [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
2. **Rectified Flow**: [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003)
3. **Motion Planning**: [Motion Planning Diffusion: Learning and Planning of Robot Motions with Diffusion Models](https://arxiv.org/abs/2308.01557)
4. **Temporal UNet**: [Temporal U-Net: A U-Net Architecture for Temporal Data](https://arxiv.org/abs/2006.04868)

---



