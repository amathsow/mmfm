# GLIDE: Generative Learned Inertial Decoupled Execution

## A Two-Stage Approach to Multi-Agent Motion Planning

**Author:** Auto-generated documentation  
**Date:** December 2024  
**Implementation:** `mmf/planners/multi_agent/glide.py`

---

## 1. Overview

GLIDE (**G**enerative **L**earned **I**nertial **D**ecoupled **E**xecution) is a solver-free approach to multi-agent path planning. It combines Flow Matching trajectory priors with reactive collision avoidance using dynamic mass-weighted repulsion.

### Two-Stage Architecture

| Stage | Description | Complexity |
|-------|-------------|------------|
| **Stage 1** | Single-robot rail generation via Flow Matching | O(N) sequential |
| **Stage 2** | Joint execution with inertial coordination | O(N²) per step |

### Key Innovation

| Traditional MAPF | GLIDE |
|------------------|---------------------------|
| Discrete collision checks | Continuous pairwise forces |
| Combinatorial search (A*, CBS) | Reactive coordination |
| Hard constraints | Soft repulsion + hard projection |
| O(N!) worst case | O(N²) pairwise |
| Sequential planning | Parallel rails, reactive execution |

---

## 1.5 Stage 1: Flow Matching Rail Generation

### Training: Conditional Flow Matching with OT Loss

The flow matching model is trained using **Optimal Transport-style Conditional Flow Matching (OT-CFM)**:

**Linear Interpolation Path:**
$$\tau_s = (1-s)\tau_0 + s\tau_1, \quad s \in [0,1]$$

Where:
- $\tau_0 \sim \mathcal{N}(0, I)$ — Noise sample
- $\tau_1$ — Dataset trajectory
- $s$ — Flow time (0 = noise, 1 = data)

**Target Velocity (constant along the path):**
$$u_s = \frac{d\tau_s}{ds} = \tau_1 - \tau_0$$

**Training Loss (MSE regression):**
$$\mathcal{L}_{\text{CFM-OT}}(\theta) = \mathbb{E}_{s, \tau_0, \tau_1} \left[ \| v_\theta(s, \tau_s; \mathbf{c}) - u_s \|^2 \right]$$

Where $\mathbf{c}$ contains:
- Environment context (obstacle SDF)
- Start/goal boundary conditions

### Inference: ODE Integration with Guidance

**ODE Solver Options:**
| Solver | Speed | Accuracy | Used When |
|--------|-------|----------|-----------|
| Euler | Fast | Low | Quick prototyping |
| RK4 | Medium | Medium | Default |
| RKF45 | Slow | High | High quality |

**Sampling ODE:**
$$\frac{d\tau(s)}{ds} = v_\theta(s, \tau(s); \mathbf{c}), \quad \tau(0) \sim \mathcal{N}(0, I)$$

**Hard Boundary Constraints:** Re-applied after each solver step:
- $\tau[0] = \mathbf{s}_{\text{start}}$ (start state)
- $\tau[H-1] = \mathbf{s}_{\text{goal}}$ (goal state)

### Gradient-Based Guidance

During the later portion of flow time, we apply **iterative guidance** to improve trajectory quality:

$$\tau \leftarrow \tau - \eta \nabla_\tau \mathcal{J}(\tau)$$

Repeated for $n_{\text{guide}}$ steps after each ODE update.

**Composite Cost $\mathcal{J}(\tau)$:**
- `weight_grad_cost_collision` — Obstacle clearance
- `weight_grad_cost_smoothness` — Acceleration penalty
- `weight_grad_cost_constraints` — Hard constraint violations

### Batch Sampling and Rail Selection

For each robot $i$:
1. **Sample** $K$ candidate trajectories by integrating the ODE
2. **Discard** candidates that collide with static obstacles
3. **Select** the best rail by minimizing:

$$\bar{\tau}_i = \arg\min_{\tau \in \mathcal{T}_{i,\text{free}}} \left( \mathcal{C}_{\text{len}}(\tau) + \mathcal{C}_{\text{smooth}}(\tau) \right)$$

**Key:** Rail generation is **fully decoupled** — no inter-robot constraints at this stage.

---

## 2. Stage 2: Inertial Coordination (as implemented)

### 2.1 The Governing Equation (Composite Vector Field)

GLIDE uses a **composite vector field** for each agent:

$$\dot{x}_i = \underbrace{v^{\text{adv}}_i(x_i;\bar{\tau}_i)}_{\text{Rail Advection}} \;+\; \underbrace{\lambda \, f^{\text{rep}}_i(x_{1:N}, g_{1:N})}_{\text{Pairwise Repulsion}}$$

Where:
- $x_i \in \mathbb{R}^2$ — Position of agent $i$
- $v^{\text{adv}}_i$ — Rail-following velocity (hybrid time-based + catch-up)
- $f^{\text{rep}}_i$ — Smooth, finite-support pairwise repulsion
- $\lambda$ — Balance between rail tracking and collision avoidance (annealed in recovery phase)

### 2.1.1 Hybrid Rail Tracking

The advection velocity uses a **hybrid time/nearest-point rule**:

```python
# Time-based tracking (when close to rail)
if distance_to_rail < threshold:
    target = rail[min(t + lookahead, H-1)]
    
# Nearest-point catch-up (when deflected)
else:
    target = find_nearest_point_on_rail(position, rail)
    
v_adv = clip(κ * (target - position), v_max)
```

This ensures robots can **catch up** after being pushed off course by repulsion.

### 2.1.2 Extended Horizon and Recovery Annealing

GLIDE uses an **extended horizon** (up to 2× base) to allow goal-reaching:

```python
max_horizon = int(self.horizon * 2.0)  # e.g., 64 → 128 steps

for t in range(max_horizon):
    # During recovery phase (t > base_horizon), reduce λ linearly
    if t > self.horizon:
        recovery_progress = (t - self.horizon) / self.horizon
        λ_t = λ * (1.0 - 0.5 * recovery_progress)  # Decay to 50%
    else:
        λ_t = λ
```

**Why:** In the recovery phase, agents that were pushed off-course need less repulsion to return to their rails and reach goals.

### 2.2 Pairwise Repulsion (Pressure Surrogate)

For computational efficiency and robustness, GLIDE uses **direct pairwise repulsion** (inspired by social force models):

$$f_i^{\text{rep}} = \sum_{j \neq i} \frac{1}{m_i}\; k \cdot \text{ReLU}\left(1 - \frac{r_{ij}}{r_{\text{act}}}\right)^\gamma \cdot \hat{r}_{ij}$$

Where:
- $r_{ij} = \|x_i - x_j\|$ — Distance between agents
- $r_{\text{act}}$ — Activation radius (≈ $3\times$ collision radius in code)
- $\hat{r}_{ij}$ — Unit vector from $j$ to $i$
- $m_i$ — Dynamic mass (Section 3), scaling acceleration via $a = F/m$

> Note: Earlier iterations included density $\rho$ and an equation-of-state pressure $P(\rho)$ (Tait EOS).  
> The **current** `glide.py` does **not** compute density $\rho$ or use $\rho_0$; those were removed for clarity.

---

## 3. Dynamic Mass System

### 3.1 The Problem with Static/Priority Approaches

Traditional approaches have issues:
- **Static priority**: Agent 0 always wins → lower agents starve
- **Dynamic priority**: Explicit yield logic → discrete jumps, complexity

### 3.2 Dynamic Mass Based on Goal Distance

GLIDE uses **dynamic mass** - a physics-native approach where mass changes based on distance to goal:

$$m_i(t) = m_{\max} - (m_{\max} - m_{\min}) \cdot \frac{\|x_i(t) - g_i\|}{\max_j \|x_j(t) - g_j\|}$$

**Rule:** The agent **closer to its goal** is **heavier** (harder to push aside).

**Parameters:**
- $m_{\min} = 1.0$ — Mass when far from goal (light, easily pushed)
- $m_{\max} = 3.0$ — Mass when at goal (heavy, immovable)

### 3.3 Mass-Based Force Response

Using Newton's second law, the acceleration from a force depends on mass:

$$F = m \cdot a \quad \Rightarrow \quad a = \frac{F}{m}$$

The force on agent $i$ from all neighbors is scaled by inverse mass:

$$a_i = \frac{1}{m_i} \sum_{j \neq i} F_{ij}^{\text{pressure}}$$

**Effect:**
- **Heavy agent** (close to goal): $m = 3.0 \Rightarrow a = F/3$ (small acceleration, stays on course)
- **Light agent** (far from goal): $m = 1.0 \Rightarrow a = F/1$ (large acceleration, gets pushed aside)

### 3.4 Why This Works

```
Time t=0:                    Time t=30:
Agent A: 1.6m from goal      Agent A: 0.1m from goal ← HEAVY (m≈3)
         m_A ≈ 1.5                    hard to push
Agent B: 1.6m from goal      Agent B: 0.8m from goal ← LIGHT (m≈1.5)
         m_B ≈ 1.5                    gets pushed aside

At bottleneck:               After A finishes:
A plows through (heavy)      B becomes heaviest
B deflects (lighter)         B reaches goal smoothly
```

Mass **changes continuously**, creating smooth emergent priority without explicit logic.

### 3.5 Advantages Over Priority System

| Priority System | Dynamic Mass |
|-----------------|--------------|
| Discrete yield factors | Continuous mass scaling |
| Explicit "yield more/less" logic | Natural physics: $a = F/m$ |
| Requires threshold parameters | Only $m_{\min}$, $m_{\max}$ |
| Can cause jitter at boundaries | Smooth transitions |

---

## 3.6 Hard Separation Projection (Safety Backstop)

After each position update, we apply **iterative hard projection** to enforce minimum separation:

```python
def _enforce_minimum_separation(positions, masses, collision_radius):
    target_dist = collision_radius * 1.05  # Strict margin
    
    for iteration in range(5):  # 5 iterations to resolve coupled violations
        for i in range(N):
            for j in range(i+1, N):
                d_ij = norm(positions[i] - positions[j])
                
                if d_ij < target_dist:
                    # Push apart along line of centers
                    overlap = target_dist - d_ij
                    direction = (positions[i] - positions[j]) / d_ij
                    
                    # Mass-weighted distribution (lighter agent moves more)
                    total_mass = masses[i] + masses[j]
                    push_i = overlap * (masses[j] / total_mass)
                    push_j = overlap * (masses[i] / total_mass)
                    
                    positions[i] += push_i * direction
                    positions[j] -= push_j * direction
    
    return positions
```

### 3.7 Collision Counting (MMD-Compatible)

GLIDE uses **two collision thresholds** for consistency with MMD:

| Threshold | Value | Used For |
|-----------|-------|----------|
| **Planning** | `2.4 × robot_radius` = 0.12m | Repulsion activation, hard projection |
| **Evaluation** | `2.1 × robot_radius` = 0.105m | Final collision counting (looser) |

This ensures fair comparison: GLIDE plans conservatively but is evaluated with the same metric as baselines.

---

## 4. Symmetry Breaking

### 4.1 The Deadlock Problem

When two agents approach head-on with equal priority, pure radial repulsion can create oscillation:

```
A → ← B    →    A ← → B    →    A → ← B    (potential deadlock)
```

### 4.2 How GLIDE Breaks Symmetry (Without Rotation Bias)

The current implementation uses **three deterministic mechanisms** to break symmetry:

1. **Rail Scheduling**: Time-indexed waypoint targets create heterogeneous advection velocities
2. **Hybrid Catch-up**: Nearest-point projection after deflection introduces asymmetry
3. **Dynamic Mass**: Goal-distance-based mass creates smooth, state-dependent priority

```python
# Rotation bias is DISABLED in current implementation
self.rotation_bias = 0.0  # Kept for ablation studies
```

**Why no rotation bias?** The dynamic mass system handles symmetry breaking more robustly:
- Agents at different goal distances naturally have different masses
- The heavier agent (closer to goal) pushes through
- The lighter agent deflects and catches up later

### 4.3 Historical Note

Earlier iterations experimented with tangential forces ($\beta = 0.1$) but this caused:
- Orbiting behavior in congested regions
- Agents circling instead of progressing to goals

The current dynamic mass approach is more robust.

---

## 5. Complete Algorithm

```python
def GLIDE(starts, goals, FM_planner, env):
    """
    GLIDE: Two-stage multi-robot motion planning.
    
    Stage 1: Generate obstacle-aware rails using Flow Matching
    Stage 2: Execute with inertial coordination
    """
    N = len(starts)
    
    # ========== STAGE 1: Rail Generation ==========
    # Sequential execution (parallel causes GPU contention)
    rails = []
    for i in range(N):
        # Sample K candidates via ODE integration + guidance
        candidates = FM_planner.sample_batch(
            start=starts[i],
            goal=goals[i],
            num_samples=K,
            solver='rkf45',           # Adaptive solver
            n_guide=5,                # Guidance steps
            eta=0.01                  # Guidance learning rate
        )
        
        # Discard obstacle collisions, select best by cost
        valid = [τ for τ in candidates if not collides_with_obstacles(τ, env)]
        rail = min(valid, key=lambda τ: path_length(τ) + smoothness(τ))
        rails.append(rail)
    
    # ========== STAGE 2: Inertial Coordination ==========
    positions = starts.clone()
    velocities = torch.zeros_like(positions)
    trajectories = []
    
    max_horizon = int(horizon * 2.0)  # Extended for recovery
    
    for t in range(max_horizon):
        # 2a. Compute dynamic mass (closer to goal = heavier)
        dist_to_goal = norm(positions - goals, dim=1)
        normalized_dist = dist_to_goal / (dist_to_goal.max() + ε)
        mass = m_max - (m_max - m_min) * normalized_dist
        
        # 2b. Get advection velocity (hybrid time/nearest-point)
        v_advection = get_hybrid_rail_velocity(positions, rails, t)
        
        # 2c. Compute pairwise repulsion (mass-weighted)
        f_rep = compute_pairwise_repulsion(positions, mass, k, R_act, γ)
        
        # 2d. Recovery annealing (reduce λ after base horizon)
        if t > horizon:
            λ_t = λ * (1.0 - 0.5 * (t - horizon) / horizon)
        else:
            λ_t = λ
        
        # 2e. Combine and clip velocity
        v_new = clip(v_advection + λ_t * f_rep, v_max)
        
        # 2f. Velocity smoothing
        velocities = 0.9 * velocities + 0.1 * v_new
        
        # 2g. Position update
        positions = positions + velocities * dt
        
        # 2h. Hard separation projection (5 iterations)
        positions = enforce_minimum_separation(positions, mass)
        
        # 2i. Store trajectory
        trajectories.append((positions.clone(), velocities.clone()))
        
        # Early termination if all at goal
        if (dist_to_goal < goal_tolerance).all():
            break
    
    return trajectories
```

---

## 6. Hyperparameters

### Stage 1: Flow Matching Parameters

| Parameter | Source | Value | Description |
|-----------|--------|-------|-------------|
| `horizon` | `params.horizon` | 64 | Trajectory waypoints |
| `trajectory_duration` | `params.trajectory_duration` | 5.0s | Total trajectory time |
| `dt` | `duration / horizon` | 0.078s | Time per step |
| `n_samples` | `params.n_samples` | 8 | Batch size for rail sampling |
| ODE solver | `rkf45` or `euler` | RKF45 | Adaptive is more accurate |
| `n_guide` | - | 5 | Gradient guidance steps |
| `eta` | - | 0.01 | Guidance learning rate |

### Stage 1: Guidance Cost Weights (from `mmf_params.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `weight_grad_cost_collision` | 1.0 | Obstacle avoidance |
| `weight_grad_cost_smoothness` | 0.1 | Acceleration penalty |
| `weight_grad_cost_constraints` | 1.0 | Boundary constraints |
| `weight_grad_cost_soft_constraints` | 0.5 | Soft constraint violations |

### Stage 2: Core Tunable Parameters (only 3!)

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Stiffness** | $k$ | 30.0 | Repulsion strength |
| **Pressure coefficient** | $\lambda$ | 0.10 | Task vs Safety balance |
| **Mass ratio** | $m_{\max}/m_{\min}$ | 3.0 | Priority strength |

### Stage 2: Derived Parameters

| Parameter | Source | Value |
|-----------|--------|-------|
| `robot_radius` | `params.robot_planar_disk_radius` | 0.05m |
| `collision_radius` | `params.vertex_constraint_radius` | 0.12m |
| `goal_tolerance` | `robot_radius` | 0.05m |
| Activation radius | `collision_radius × 2.5` | 0.30m |
| Max velocity | `2 × 1.6 / trajectory_duration` | 0.64 m/s |
| Lookahead | `horizon // 12` | 5 steps |
| Nonlinearity $\gamma$ | fixed | 2.5 |
| Velocity smoothing $\alpha$ | fixed | 0.1 |
| Extended horizon | `horizon × 2.0` | 128 steps |
| Hard projection iterations | fixed | 5 |

### Tuning Guide

| Problem | Solution |
|---------|----------|
| Collisions | ↑ $k$ (stiffness), ↑ projection iterations |
| Agents don't reach goals | ↓ $\lambda$, ↓ mass_ratio, ↑ extended horizon |
| Jittery motion | ↓ $k$, ↑ velocity smoothing |
| Deadlocks in symmetric scenes | Dynamic mass handles this automatically |
| Heavy agents too dominant | ↓ mass_ratio (e.g., 2.0 instead of 3.0) |

---

## 7. Complexity Analysis

| Aspect | Complexity | Notes |
|--------|------------|-------|
| FM rail generation | O(N) | Sequential (GPU contention prevents parallel speedup) |
| Pairwise distances | O(N²) | Vectorized on GPU |
| Mass computation | O(N) | Vector operation |
| Total per timestep | O(N²) | Dominated by pairwise forces |

### Timing Breakdown (10 agents)

| Phase | Time | % |
|-------|------|---|
| FM rails | ~30s | 99% |
| Inertial coordination | ~0.1s | <1% |
| **Total** | ~30s | - |

**Note:** Parallel execution causes GPU contention and is actually slower.
Multi-GPU parallelization would require explicit device assignment per agent.
| GPU parallelization | O(1) | Fully vectorized |

For 10 agents with 64 timesteps:
- FM rails: ~30s (99% of time)
- Inertial coordination: ~0.1s (< 1% of time)

---

## 8. Comparison with Other Methods

| Method | Joint Training | Solver | Collisions | Scalability |
|--------|---------------|--------|------------|-------------|
| CBS | ❌ | ✅ A* | Hard | O(2^N) worst |
| Prioritized Planning | ❌ | ✅ Sequential | Hard | O(N²) |
| ORCA | ❌ | ✅ LP | Hard | O(N²) |
| MPPI | ❌ | ❌ Sampling | Soft | O(N×K×T) |
| **GLIDE (Ours)** | ❌ | ❌ Reactive | Soft | O(N²) |

**GLIDE Advantages:**
1. No combinatorial explosion (unlike CBS)
2. No sequential bottleneck (unlike PP)
3. Smooth trajectories (unlike ORCA)
4. Deterministic (unlike MPPI)
5. Uses pre-trained single-agent FM directly

---

## 9. References

1. **Social Force Model**  
   Helbing, D. & Molnár, P. (1995). "Social force model for pedestrian dynamics." Physical Review E.

2. **Flow Matching for Generative Modeling**  
   Lipman, Y. et al. (2022). "Flow Matching for Generative Modeling." ICLR.

3. **Prioritized Planning**  
   Silver, D. (2005). "Cooperative Pathfinding." AIIDE.

4. **Multi-Robot Motion Planning with Diffusion Models**  
   Shaoul, Y. et al. (2025). "Multi-Robot Motion Planning with Diffusion Models." ICLR.

---

## 10. Implementation Notes

### File Structure
```
mmf/planners/multi_agent/glide.py
├── GLIDEPlanner (main class)
│   ├── __init__() - Initialize (same interface as PP/CBS)
│   │   ├── Validate start/goal states
│   │   ├── Set up low-level FM planners
│   │   └── Configure hyperparameters
│   ├── plan() - Main planning loop
│   │   ├── Stage 1: _compute_fm_rails()
│   │   └── Stage 2: Main execution loop
│   ├── _compute_fm_rails() - Sequential FM rail generation
│   │   ├── Call FM planner's __call__ method
│   │   ├── ODE integration (Euler/RK4/RKF45)
│   │   ├── Gradient guidance
│   │   └── Rail selection by cost
│   ├── _compute_dynamic_mass() - Mass based on distance to goal
│   ├── _get_advection_velocity() - Hybrid time/nearest-point tracking
│   ├── _compute_pressure_gradient() - Mass-weighted pairwise repulsion
│   ├── _enforce_minimum_separation() - Hard projection (5 iterations)
│   └── _count_collisions() - MMD-compatible collision counting (2.1×r)
```

### Key Design Decisions

1. **Sequential FM rails**: GPU contention makes parallel execution slower (tested with 2 GPUs)
2. **Derived parameters**: Most params derived from `mmf_params.py` (only 3 core tunable)
3. **Same interface as PP/CBS**: Drop-in replacement, uses same initialization signature
4. **Vectorized repulsion**: All pairwise computations use PyTorch for GPU acceleration
5. **Soft + Hard constraints**: Pairwise repulsion for smooth avoidance + hard projection as safety backstop
6. **Dynamic mass**: Continuous implicit priority, prevents starvation
7. **Extended horizon**: 2× base horizon with λ annealing for goal-reaching
8. **MMD-compatible collision counting**: Uses 2.1×radius for fair comparison

### Flow Matching Integration

The FM planner is accessed via `self.low_level_planner_l[i]`:

```python
# Inside _compute_fm_rails()
for i in range(self.num_agents):
    planner = self.low_level_planner_l[i]
    
    # This calls FlowMatchingPlanner.__call__()
    # Which internally:
    #   1. Samples noise τ_0 ~ N(0, I)
    #   2. Integrates ODE: dτ/ds = v_θ(s, τ; c)
    #   3. Applies gradient guidance
    #   4. Re-applies hard boundary constraints
    #   5. Returns best obstacle-free trajectory
    
    rail = planner(
        start_state=self.start_state_pos_l[i],
        goal_state=self.goal_state_pos_l[i]
    )
    self.fm_rails[i] = rail
```

### Differences from MMD

| Aspect | MMD | GLIDE |
|--------|-----|-------|
| Coordination | CBS/PP (discrete search) | Reactive (continuous) |
| FM calls | Multiple (per conflict) | Once per agent |
| Inter-agent handling | Spatio-temporal constraints | Pairwise repulsion |
| Priority | Explicit (search-based) | Implicit (dynamic mass) |
| Determinism | Depends on search | Fully deterministic |

---

*This document describes the implementation in `mmf/planners/multi_agent/glide.py`.*
*Last updated: December 2024*

