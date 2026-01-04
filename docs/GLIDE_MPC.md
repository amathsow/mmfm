# GLIDE-MPC: Model Predictive Control for Multi-Agent Coordination

## Mathematical Formulation

---

## 1. Overview

**GLIDE-MPC** is a single-stage continuous replanning approach where neighbors are treated as **dynamic obstacles**. At each timestep, we solve a finite-horizon trajectory optimization problem using Conditional Flow Matching (CFM) as the generative backbone with gradient guidance to enforce dynamic constraints.

### Key Difference from GLIDE

| Aspect | GLIDE | GLIDE-MPC |
|--------|-------|-----------|
| **Stages** | 2 (rails + coordination) | 1 (continuous planning) |
| **Inter-agent handling** | Reactive repulsion forces | Dynamic obstacles in SDF |
| **Priority mechanism** | Mass on force response | Mass on obstacle radius |
| **Adaptability** | Fixed pre-computed rails | Full re-planning each step |

---

## 2. State Space and Dynamics

### 2.1 State Representation

Let the state of robot $i$ at time $t$ be:

$$s_i^t = [p_i^t, v_i^t]^\top \in \mathbb{R}^{2d}$$

where $p_i^t$ is position and $v_i^t$ is velocity.

### 2.2 Robot Dynamics

The robot obeys simplified single-integrator dynamics over planning horizon $H$:

$$p_i^{k+1} = p_i^k + v_i^k \Delta t$$

subject to velocity constraints:

$$\|v_i^k\| \leq v_{max}$$

---

## 3. The Generative Prior (Flow Matching)

### 3.1 Probability Path

Instead of starting optimization from scratch, we use the learned vector field $v_\theta$ to generate a probability path $\psi_t$ from a Gaussian noise distribution $p_0$ to the optimal trajectory distribution $p_{data}$.

**Flow ODE:**

$$\frac{d\tau}{dt} = v_\theta(t, \tau; c), \quad \tau(0) \sim \mathcal{N}(0, I)$$

where $c = (s, g)$ conditions on start and goal.

### 3.2 Test-Time Guidance

During inference, we modify the generation using gradient guidance to enforce collision avoidance:

$$\tau \leftarrow \tau - \eta \nabla_\tau J_{coll}(\tau)$$

where $J_{coll}$ is the collision cost against the dynamic SDF.

---

## 4. Dynamic Signed Distance Field

### 4.1 SDF Components

**Static SDF** (walls, obstacles):

$$\psi_{static}(x)$$

**Dynamic SDF** (other agents as circular obstacles):

$$\psi_{dynamic}(x; P_{-i}^{(t)}) = \min_{j \neq i} \left( \|x - p_j^t\| - r_{eff}(m_j) \right)$$

**Combined SDF:**

$$\Psi^{(t)}(x) = \min\left( \psi_{static}(x), \psi_{dynamic}(x; P_{-i}^{(t)}) \right)$$

### 4.2 Interpretation

- $\Psi^{(t)}(x) < 0$: Point $x$ is in collision (with wall or agent)
- $\Psi^{(t)}(x) \geq 0$: Point $x$ is safe

---

## 5. Mass-Dependent Effective Radius

### 5.1 The Key Innovation

Higher-priority agents appear as **larger obstacles**:

$$r_{eff}(m_j) = 2R + \epsilon + \alpha \cdot \frac{m_j}{m_{max}} \cdot R$$

Where:
- $R$ = robot radius
- $\epsilon$ = safety buffer
- $\alpha$ = priority scale factor
- $m_j$ = dynamic mass of agent $j$

### 5.2 Dynamic Mass (Same as GLIDE)

Mass based on goal distance:

$$m_i = m_{min} + (m_{max} - m_{min}) \cdot \exp(-k \cdot d_i^{goal} / d_{max})$$

### 5.3 Effect on Priority

| Agent State | Mass | Effective Radius | Effect |
|-------------|------|------------------|--------|
| Close to goal | High | Large | Others avoid more |
| Far from goal | Low | Small | Easier for others to pass |

---

## 6. Collision Cost for Guidance

### 6.1 Cost Function

For a trajectory $\tau = \{z_0, z_1, \ldots, z_H\}$:

$$J_{coll}(\tau) = \sum_{k=0}^{H} \text{ReLU}\left( d_{safe} - \Psi^{(t)}(z_k) \right)$$

Where $d_{safe}$ is a safety margin.

### 6.2 Gradient Guidance

The trajectory is refined by gradient descent on this cost:

$$\tau \leftarrow \tau - \eta \nabla_\tau J_{coll}(\tau)$$

This pushes trajectory waypoints $z_k$ away from both static obstacles AND other agents.

---

## 7. Receding Horizon Execution

### 7.1 The MPC Loop

At each timestep $t$:

1. **Observe**: Current positions $P^{(t)} = \{p_1^t, \ldots, p_N^t\}$
2. **Compute priority**: $m_i = f(d_i^{goal})$ for all agents
3. **For each agent $i$**:
   - Construct $\Psi^{(t)}$ with neighbors as dynamic obstacles
   - Generate trajectory $\tau_i$ via guided FM
   - Extract optimal velocity: $v_i^* = (z_1 - z_0) / \Delta t$
4. **Execute**: $p_i^{t+1} = p_i^t + v_i^* \Delta t$
5. **Safety projection**: Enforce minimum separation
6. **Repeat** with updated positions

### 7.2 Frozen World Assumption

For small $\Delta t$, neighbors can be treated as static during each planning step:

$$\frac{\partial p_j}{\partial t} \approx 0 \quad \text{for } \tau \in [t, t+\Delta t]$$

This approximation holds when the replan interval is short relative to agent velocities.

---

## 8. Complete Algorithm

```
Algorithm: GLIDE-MPC(starts, goals, FM_model, environment)
───────────────────────────────────────────────────────────

Input:  {s_i}, {g_i} - Start and goal positions
        FM_model - Trained Flow Matching model
        env - Environment with static obstacles

Output: {τ_i} - Collision-free trajectories

═══════════════════════════════════════════════════════════
MAIN MPC LOOP
═══════════════════════════════════════════════════════════
p ← starts

for t = 0 to T_max:

    ┌─────────────────────────────────────────────────────┐
    │ Step 1: Compute Dynamic Mass (Priority)             │
    │   m_i = f(‖p_i - g_i‖) for all agents              │
    └─────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────┐
    │ Step 2: Replan Each Agent (if replan interval)      │
    │   for each agent i:                                 │
    │       Build dynamic SDF:                            │
    │         Ψ(t) = min(ψ_static, ψ_dynamic(P_{-i}, m))  │
    │       Generate trajectory via guided FM:            │
    │         τ_i ← FM_generate(p_i, g_i, Ψ(t))          │
    └─────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────┐
    │ Step 3: Extract Velocity from Trajectory            │
    │   v_i = (τ_i[1] - τ_i[0]) / Δt                     │
    │   v_i = clamp(v_i, v_max)                          │
    └─────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────┐
    │ Step 4: Update Positions                            │
    │   p_new = p + Δt · v                               │
    └─────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────┐
    │ Step 5: Hard Safety Constraints                     │
    │   p_new = EnforceMinSeparation(p, p_new, m)        │
    │   p_new = RejectObstacleCollisions(p, p_new)       │
    └─────────────────────────────────────────────────────┘
    
    p ← p_new
    
    if all agents at goal:
        break

return trajectories
```

---

## 9. Comparison: GLIDE vs GLIDE-MPC

| Aspect | GLIDE | GLIDE-MPC |
|--------|-------|-----------|
| **FM calls** | $N$ (once per agent) | $N \times T / \text{interval}$ |
| **Inter-agent** | Reactive repulsion | Dynamic obstacles in SDF |
| **Priority** | $a = F/m$ (force response) | $r_{eff} \propto m$ (avoid radius) |
| **Speed** | Fast (rails cached) | Slower (continuous replanning) |
| **Adaptability** | Low (fixed rails) | High (full re-planning) |
| **Guarantees** | Soft + hard projection | FM guidance + hard projection |

---

## 10. When to Use

### Use GLIDE-MPC When:
- **Highly dynamic scenarios**: Agent positions change rapidly
- **Need strong collision avoidance**: FM constraints are enforced during generation
- **Quality over speed**: Willing to pay computational cost

### Use Standard GLIDE When:
- **Speed critical**: Real-time requirements
- **Many agents** (>10): MPC cost scales with replanning
- **Static environments**: Pre-computed rails work well

---

## 11. Implementation Structure

```
mmf/planners/multi_agent/glide_mpc.py
├── GLIDEMPCPlanner
│   ├── __init__()                      # Initialize MPC parameters
│   ├── plan()                          # Main MPC loop
│   │
│   ├── _compute_dynamic_mass()         # Priority from goal distance
│   ├── _build_neighbor_constraints()   # Create dynamic obstacles
│   ├── _plan_single_agent_mpc()        # FM generation with constraints
│   │
│   ├── _enforce_minimum_separation()   # Hard inter-agent safety
│   ├── _reject_obstacle_collisions()   # Hard obstacle safety
│   │
│   ├── _count_collisions()             # Collision counting
│   └── render_paths()                  # Visualization
```

---
