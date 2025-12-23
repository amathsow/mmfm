# GLIDE: Generative Learned Inertial Decoupled Execution

## A Physics-Based Approach to Multi-Agent Coordination

**Author:** Auto-generated documentation  
**Date:** December 2024  
**Implementation:** `mmf/planners/multi_agent/glide.py`

---

## 1. Overview

GLIDE (**G**enerative **L**earned **I**nertial **D**ecoupled **E**xecution) is a solver-free approach to multi-agent path planning. It combines Flow Matching trajectory priors with reactive collision avoidance using dynamic mass-weighted repulsion.

### Key Innovation

| Traditional MAPF | GLIDE |
|------------------|---------------------------|
| Discrete collision checks | Continuous pairwise forces |
| Combinatorial search (A*, CBS) | Reactive coordination |
| Hard constraints | Soft repulsion + hard projection |
| O(N!) worst case | O(N²) pairwise |
| Sequential planning | Parallel rails, reactive execution |

---

## 2. Mathematical Foundation (as implemented)

### 2.1 The Governing Equation (Composite Vector Field)

GLIDE uses a **composite vector field** for each agent:

$$\dot{x}_i = \underbrace{v^{\text{adv}}_i(x_i;\bar{\tau}_i)}_{\text{Rail Advection}} \;+\; \underbrace{\lambda \, f^{\text{rep}}_i(x_{1:N}, g_{1:N})}_{\text{Pairwise Repulsion}}$$

Where:
- $x_i \in \mathbb{R}^2$ — Position of agent $i$
- $v^{\text{adv}}_i$ — Rail-following velocity (hybrid time-based + catch-up)
- $f^{\text{rep}}_i$ — Smooth, finite-support pairwise repulsion
- $\lambda$ — Balance between rail tracking and collision avoidance (annealed in recovery phase)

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

## 4. Rotational Bias (Symmetry Breaking)

### 4.1 The Deadlock Problem

When two agents approach head-on with equal priority, pure radial repulsion creates oscillation:

```
A → ← B    →    A ← → B    →    A → ← B    (deadlock!)
```

### 4.2 The Solution: Tangential Force

We add a small **perpendicular component** to the pressure force:

$$F_i^{\text{total}} = (1 - \beta) \cdot F_i^{\text{radial}} + \beta \cdot F_i^{\text{tangent}}$$

Where:
- $\beta = 0.1$ — Rotation bias (10% tangential)
- $F_i^{\text{tangent}}$ — Force perpendicular to the separation vector (counterclockwise)

**Effect:** Agents naturally spiral around each other like water draining in a sink.

```
Before (deadlock):     After (spiral):
    A → ← B                A ↘
                              ↙ B
```

---

## 5. Algorithm

```python
def GLIDE(agents, goals, FM_model):
    # Step 1: Compute FM rails (no inter-agent constraints)
    # Sequential is faster than parallel due to GPU contention
    rails = [FM_model.plan(start, goal) for start, goal in zip(starts, goals)]
    
    # Step 2: GLIDE execution (vectorized, GPU-accelerated)
    for t in range(horizon):
        # 2a. Get advection velocity from FM rails
        v_advection = get_rail_velocity(positions, rails, t)
        
        # 2b. Compute dynamic mass (closer to goal = heavier)
        mass = compute_dynamic_mass(positions, goals, mass_ratio)
        
        # 2c. Compute pressure force scaled by inverse mass (a = F/m)
        F_pressure = compute_mass_weighted_pressure(positions, mass)
        
        # 2d. Combine: v = v_fm + λ * F_pressure
        v_new = v_advection + λ * F_pressure
        
        # 2e. Velocity smoothing (temporal coherence)
        v_new = α * v_old + (1-α) * v_new
        
        # 2f. Update positions
        positions = positions + v_new * dt
        
        # 2g. Smooth safety enforcement (mass-weighted)
        positions = enforce_smooth_separation(positions, mass)
    
    return trajectories
```

---

## 6. Hyperparameters

### Derived from `mmf_params.py` (no tuning needed)

| Parameter | Source | Value |
|-----------|--------|-------|
| `robot_radius` | `params.robot_planar_disk_radius` | 0.05m |
| `collision_radius` | `params.vertex_constraint_radius` | 0.12m |
| `horizon` | `params.horizon` | 64 steps |
| `dt` | `trajectory_duration / horizon` | 0.078s |
| `goal_tolerance` | `robot_radius` | 0.05m |

### 3 Core Tunable Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Stiffness** | $k$ | 30.0 | Repulsion strength |
| **Pressure coefficient** | $\lambda$ | 0.10 | Task vs Safety balance |
| **Mass ratio** | $m_{\max}/m_{\min}$ | 3.0 | Priority strength |

### Auto-Derived (from core params)

| Parameter | Formula | Value |
|-----------|---------|-------|
| Activation radius | `collision_radius × 3.0` | 0.36m |
| Max velocity | `2 × 1.6 / trajectory_duration` | 0.64 m/s |
| Lookahead | `horizon // 12` | 5 steps |
| Nonlinearity $\gamma$ | fixed | 2.5 |
| Rotation bias | disabled | 0.0 |
| Velocity smoothing | fixed | 0.1 |

### Tuning Guide

| Problem | Solution |
|---------|----------|
| Collisions | ↑ $k$ (stiffness) |
| Agents don't reach goals | ↓ $\lambda$ (prioritize task), ↓ mass_ratio |
| Jittery motion | ↓ $k$ |
| Deadlocks | Rotation bias handles this automatically |
| Heavy agents too dominant | ↓ mass_ratio (e.g., 1.5 instead of 2.0) |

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
│   ├── plan() - Main planning loop
│   ├── _compute_fm_rails() - Sequential FM rail generation
│   ├── _compute_dynamic_mass() - Mass based on distance to goal
│   ├── _get_advection_velocity() - Extract velocity from rails
│   ├── _compute_pressure_gradient() - Mass-weighted repulsion
│   ├── _enforce_minimum_separation() - Smooth safety enforcement
│   └── _count_collisions() - Validation
```

### Key Design Decisions

1. **Sequential FM rails**: GPU contention makes parallel execution slower
2. **Derived parameters**: Most params derived from `mmf_params.py` (only 3 tunable)
3. **Same interface as PP/CBS**: Drop-in replacement, uses same initialization
4. **Vectorized repulsion**: All pairwise computations use PyTorch for GPU acceleration
5. **Soft + Hard constraints**: Pairwise repulsion provides smooth avoidance, with a hard safety projection as backup
6. **Dynamic mass**: Prevents starvation, ensures all agents reach goals

---

*This document describes the implementation in `mmf/planners/multi_agent/glide.py`.*

