# GLIDE: Generative Learned Inertial Decoupled Execution

## Mathematical Formulation and Implementation

---

## 1. Overview

GLIDE (**G**enerative **L**earned **I**nertial **D**ecoupled **E**xecution) is a solver-free approach to multi-agent path planning. It combines Flow Matching trajectory priors with reactive collision avoidance using dynamic mass-weighted repulsion.

### Problem Statement

Given:
- $N$ agents with start positions $\{s_i\}_{i=1}^N$ and goal positions $\{g_i\}_{i=1}^N$
- Static obstacles represented by environment $\mathcal{E}$
- Robot radius $r$ and collision radius $r_c = 2.4r$

Find: Collision-free trajectories $\{\tau_i(t)\}_{i=1}^N$ such that:
1. $\tau_i(0) = s_i$ and $\tau_i(T) \approx g_i$ for all agents
2. $\|\tau_i(t) - \tau_j(t)\| \geq 2r$ for all $i \neq j$ (inter-agent safety)
3. $d_{SDF}(\tau_i(t)) \geq r$ for all $t$ (obstacle safety)

### Two-Stage Architecture

| Stage | Description | Complexity |
|-------|-------------|------------|
| **Stage 1** | Single-robot rail generation via Flow Matching | O(N) sequential |
| **Stage 2** | Joint execution with inertial coordination | O(N²) per step |

---

## 2. Stage 1: Flow Matching Rail Generation

### 2.1 Conditional Flow Matching (CFM)

The Flow Matching model learns a time-dependent vector field $v_\theta(t, x; c)$ conditioned on start-goal pairs $c = (s, g)$.

**Optimal Transport Formulation:**

Given a noise sample $\tau_0 \sim \mathcal{N}(0, I)$ and target trajectory $\tau_1$ from the dataset, the linear interpolation path is:

$$\tau_t = (1-t)\tau_0 + t\tau_1, \quad t \in [0,1]$$

The target velocity field (constant along the interpolation):

$$u_t = \frac{d\tau_t}{dt} = \tau_1 - \tau_0$$

**Training Loss (MSE Regression):**

$$\mathcal{L}_{CFM}(\theta) = \mathbb{E}_{t, \tau_0, \tau_1} \left[ \| v_\theta(t, \tau_t; c) - u_t \|^2 \right]$$

### 2.2 Inference: ODE Integration

At inference time, we generate trajectories by solving the ODE:

$$\frac{d\tau}{dt} = v_\theta(t, \tau; c), \quad \tau(0) \sim \mathcal{N}(0, I)$$

Using RK4 integration over $K$ steps:

$$\tau_{k+1} = \tau_k + \frac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$$

where $k_1, k_2, k_3, k_4$ are the standard RK4 intermediate evaluations of $v_\theta$.

### 2.3 Batch Sampling and Rail Selection

For each robot $i$:

1. **Sample** $B$ candidate trajectories: $\mathcal{T}_i = \{\tau_i^{(b)}\}_{b=1}^B$
2. **Filter** collision-free candidates: $\mathcal{T}_{i,\text{free}} = \{\tau \in \mathcal{T}_i : d_{SDF}(\tau) > r\}$
3. **Select** best rail by cost minimization:

$$\bar{\tau}_i = \arg\min_{\tau \in \mathcal{T}_{i,\text{free}}} \mathcal{C}(\tau)$$

where $\mathcal{C}(\tau) = \mathcal{C}_{len}(\tau) + \mathcal{C}_{smooth}(\tau)$ combines path length and smoothness costs.

**Key Property:** Rail generation is **fully decoupled** — no inter-robot constraints at this stage.

---

## 3. Stage 2: Inertial Coordination

### 3.1 Composite Vector Field

The core dynamics governing agent $i$'s motion:

$$\dot{x}_i = v_i^{adv}(x_i; \bar{\tau}_i) + \lambda \cdot f_i^{rep}(x_{1:N}, m_{1:N})$$

Where:
- $x_i \in \mathbb{R}^2$ — Position of agent $i$
- $v_i^{adv}$ — Position-based rail-following velocity (Section 3.2)
- $f_i^{rep}$ — Mass-weighted pairwise repulsion (Section 3.4)
- $\lambda$ — Balance coefficient (task vs. safety)
- $m_i$ — Dynamic mass (Section 4)

**Discrete Update:**

$$x_i^{t+1} = \Pi_S\left( x_i^t + \Delta t \cdot v_i^t \right)$$

where $\Pi_S$ is a hard safety projection (Section 5).

### 3.2 Position-Based Rail Tracking

The advection velocity uses **position-based tracking** to ensure robustness when agents are pushed off their rails.

**Algorithm:**

1. **Find closest point on rail:**
   $$k^* = \arg\min_k \|x_i - \bar{\tau}_i[k]\|$$

2. **Target point ahead (lookahead):**
   $$k_{target} = \min(k^* + L, H-1)$$
   where $L$ is the lookahead steps and $H$ is the horizon.

3. **Compute velocity toward target:**
   $$v_i^{adv} = \min\left(\frac{\|p_{target} - x_i\|}{\Delta t}, v_{max}\right) \cdot \frac{p_{target} - x_i}{\|p_{target} - x_i\|}$$

4. **Near rail end → target goal directly:**
   $$\text{if } k_{target} \geq H-3: \quad p_{target} = g_i$$

**Why Position-Based?**
- Time-based tracking fails when agent is pushed off rail (targets unreachable points)
- Position-based always finds the nearest reachable point on the obstacle-free rail
- Ensures agent follows around obstacles even after being pushed off course

### 3.3 Pairwise Repulsion Force

The repulsion force on agent $i$ from all neighbors:

$$f_i^{rep} = \sum_{j \neq i} \phi(r_{ij}) \cdot \hat{r}_{ij}$$

where:
- $r_{ij} = \|x_i - x_j\|$ — Distance between agents
- $\hat{r}_{ij} = (x_i - x_j) / r_{ij}$ — Unit direction from $j$ to $i$
- $\phi(r)$ — Distance-dependent force magnitude

**Force Magnitude (Soft Repulsion with Finite Support):**

$$\phi(r_{ij}) = \frac{k}{m_i} \cdot \left[\max\left(0, 1 - \frac{r_{ij}}{r_{act}}\right)\right]^\gamma$$

Where:
- $k$ — Stiffness coefficient (repulsion strength)
- $m_i$ — Dynamic mass of receiving agent (Section 4)
- $r_{act} = 3 \cdot r_c$ — Activation radius (personal bubble)
- $\gamma = 2.5$ — Nonlinearity exponent (smooth falloff)

**Key Insight:** The $1/m_i$ factor means lighter agents (far from goal) experience stronger acceleration, while heavier agents (near goal) maintain their course.

### 3.4 Velocity Update Law

The combined velocity update:

$$v_i^{new} = v_i^{adv} + \lambda \cdot f_i^{rep}$$

With velocity clamping:

$$v_i^{final} = \begin{cases}
v_i^{new} & \text{if } \|v_i^{new}\| \leq v_{max} \\
v_{max} \cdot \frac{v_i^{new}}{\|v_i^{new}\|} & \text{otherwise}
\end{cases}$$

---

## 4. Dynamic Mass System

### 4.1 Mass Formulation

The dynamic mass creates implicit priority through physics. Mass is computed as:

$$m_i = m_{base}(d_i^{goal}) \times m_{boost}(d_i^{obs})$$

**Base Mass from Goal Distance:**

$$m_{base} = m_{max} - (m_{max} - m_{min}) \cdot \frac{d_i^{goal}}{\max_j d_j^{goal}}$$

where $d_i^{goal} = \|x_i - g_i\|$.

**Obstacle Proximity Boost:**

$$m_{boost} = 1.0 + 4.0 \cdot \text{proximity}_i$$

where proximity $\in [0, 1]$ is computed from SDF:

$$\text{proximity}_i = \text{clamp}\left(\frac{d_{safe} - d_{SDF}(x_i)}{d_{safe} - r}, 0, 1\right)$$

with $d_{safe} = 3r$ (safe distance threshold).

### 4.2 Physical Interpretation

Using Newton's second law: $a = F/m$

| Agent State | Mass | Effect |
|-------------|------|--------|
| Close to goal | High ($m \approx m_{max}$) | Small acceleration → stays on course |
| Far from goal | Low ($m \approx m_{min}$) | Large acceleration → yields to others |
| Near obstacle | Up to 5× boost | Resists being pushed into corners |

**Mass Ratio:** With $m_{max}/m_{min} = 10$, an agent at goal is 10× harder to push than one far away.

### 4.3 Priority Emergence Example

```
Time t=0:                    Time t=50:
Agent A: 1.6m from goal      Agent A: 0.1m from goal ← HEAVY (m≈10)
         m_A ≈ 5                      hard to push
Agent B: 1.6m from goal      Agent B: 0.8m from goal ← LIGHT (m≈3)
         m_B ≈ 5                      gets pushed aside

At bottleneck:               After A finishes:
A plows through (heavy)      B becomes heaviest
B deflects (lighter)         B reaches goal smoothly
```

---

## 5. Hard Safety Constraints

### 5.1 Obstacle Collision Rejection

Hard constraint to prevent entering obstacles. Applied FIRST to prioritize obstacle safety.

**Algorithm:**

```python
for each agent i:
    if collision(new_pos[i], obstacles, margin=r):
        # Try sliding along obstacle surface
        grad = ∇SDF(old_pos[i])  # Points away from obstacle
        perp = perpendicular_to(grad)  # Slide direction
        slide_pos = old_pos[i] + aligned_perp * |move| * 0.8
        
        if not collision(slide_pos):
            new_pos[i] = slide_pos
        else:
            new_pos[i] = old_pos[i]  # Stay in place
```

### 5.2 Minimum Separation Projection

Hard inter-agent collision enforcement. Applied AFTER obstacle rejection.

**Iterative Projection:**

For each colliding pair $(i, j)$ where $r_{ij} < r_c$:

$$\delta = (r_c \cdot 1.05 - r_{ij}) \cdot \hat{r}_{ij}$$

Push apart weighted by inverse mass:

$$x_i \leftarrow x_i + \frac{1/m_i}{1/m_i + 1/m_j} \cdot \delta$$

$$x_j \leftarrow x_j - \frac{1/m_j}{1/m_i + 1/m_j} \cdot \delta$$

**Iterations:** 5 iterations to resolve coupled violations (chain reactions).

---

## 6. Complete Algorithm

```
Algorithm: GLIDE(starts, goals, FM_model, environment)
─────────────────────────────────────────────────────
Input:  {s_i}, {g_i} - Start and goal positions
        FM_model - Trained Flow Matching model
        env - Environment with obstacles

Output: {τ_i} - Collision-free trajectories

═══════════════════════════════════════════════════════
STAGE 1: RAIL GENERATION (Decoupled, Sequential)
═══════════════════════════════════════════════════════
for i = 1 to N:
    candidates ← FM_model.sample_batch(s_i, g_i, B)
    free_candidates ← {τ ∈ candidates : SDF(τ) > r}
    
    if free_candidates = ∅:
        FAIL("No collision-free path for agent i")
    
    rail_i ← argmin_{τ ∈ free_candidates} Cost(τ)

═══════════════════════════════════════════════════════
STAGE 2: INERTIAL COORDINATION (Joint, Reactive)
═══════════════════════════════════════════════════════
x ← starts
for t = 0 to T_max:
    
    ┌─────────────────────────────────────────────────┐
    │ Step 1: Compute Dynamic Mass                    │
    │   m_i = m_base(‖x_i - g_i‖) × m_boost(SDF(x_i)) │
    └─────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────┐
    │ Step 2: Rail Advection (Position-Based)         │
    │   k* = argmin_k ‖x_i - rail_i[k]‖               │
    │   p_target = rail_i[min(k* + L, H-1)]           │
    │   v_adv = speed × (p_target - x_i) / ‖·‖       │
    └─────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────┐
    │ Step 3: Pairwise Repulsion                      │
    │   f_rep = Σ_j (k/m_i)·φ(r_ij)·r̂_ij            │
    │   where φ(r) = max(0, 1 - r/r_act)^γ           │
    └─────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────┐
    │ Step 4: Velocity Combination                    │
    │   v_new = v_adv + λ · f_rep                     │
    │   v_new = clamp(v_new, v_max)                   │
    └─────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────┐
    │ Step 5: Position Update                         │
    │   x_new = x + Δt · v_new                        │
    └─────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────┐
    │ Step 6: Hard Safety (Order Matters!)            │
    │   x_new = RejectObstacleCollisions(x, x_new)    │
    │   x_new = EnforceMinSeparation(x, x_new, m)     │
    └─────────────────────────────────────────────────┘
    
    x ← x_new
    
    if all agents at goal:
        break

return trajectories
```

---



## 10. Implementation Structure

```
mmf/planners/multi_agent/glide.py
├── GLIDEPlanner
│   ├── __init__()                      # Initialize parameters
│   ├── plan()                          # Main two-stage algorithm
│   │
│   ├── _compute_fm_rails()             # Stage 1: FM trajectory generation
│   │
│   ├── _get_advection_velocity()       # Position-based rail tracking
│   ├── _compute_dynamic_mass()         # Goal distance + obstacle proximity
│   ├── _compute_pressure_gradient()    # Mass-weighted pairwise repulsion
│   │
│   ├── _reject_obstacle_collisions()   # Hard obstacle safety
│   ├── _enforce_minimum_separation()   # Hard inter-agent safety
│   │
│   ├── _compute_obstacle_proximity()   # SDF-based proximity measure
│   ├── _compute_sdf_gradient()         # Numerical SDF gradient
│   │
│   ├── _count_collisions()             # MMD-compatible collision counting
│   ├── render_paths()                  # Visualization
│   └── render_paper_figure()           # Publication figures
```


