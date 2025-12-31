# GLIDE: Generative Learned Inertial Decoupled Execution

## A Two-Stage Approach to Multi-Agent Motion Planning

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

## 2. Stage 1: Flow Matching Rail Generation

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

### Batch Sampling and Rail Selection

For each robot $i$:
1. **Sample** $K$ candidate trajectories by integrating the ODE
2. **Discard** candidates that collide with static obstacles
3. **Select** the best rail by minimizing:

$$\bar{\tau}_i = \arg\min_{\tau \in \mathcal{T}_{i,\text{free}}} \left( \mathcal{C}_{\text{len}}(\tau) + \mathcal{C}_{\text{smooth}}(\tau) \right)$$

**Key:** Rail generation is **fully decoupled** — no inter-robot constraints at this stage.

---

## 3. Stage 2: Inertial Coordination

### 3.1 The Governing Equation (Composite Vector Field)

GLIDE uses a **composite vector field** for each agent:

$$\dot{x}_i = \underbrace{v^{\text{adv}}_i(x_i;\bar{\tau}_i)}_{\text{Rail Advection}} \;+\; \underbrace{\lambda \, f^{\text{rep}}_i(x_{1:N}, g_{1:N})}_{\text{Pairwise Repulsion}}$$

Where:
- $x_i \in \mathbb{R}^2$ — Position of agent $i$
- $v^{\text{adv}}_i$ — Position-based rail-following velocity
- $f^{\text{rep}}_i$ — Smooth, finite-support pairwise repulsion
- $\lambda$ — Balance between rail tracking and collision avoidance

### 3.2 Position-Based Rail Tracking

The advection velocity uses **position-based tracking** - find closest point on rail, then target ahead:

```python
def _get_advection_velocity(positions, rails, goals):
    # Find closest point on rail for each agent
    diff_to_rail = positions.unsqueeze(1) - rails  # [N, H, 2]
    dist_to_rail = torch.norm(diff_to_rail, dim=2)  # [N, H]
    closest_idx = torch.argmin(dist_to_rail, dim=1)  # [N]
    
    # Target: point AHEAD on rail (toward goal)
    target_idx = clamp(closest_idx + lookahead, max=horizon - 1)
    target_pos = rails[n_ids, target_idx]  # [N, 2]
    
    # If near end of rail, target goal directly
    near_end = target_idx >= horizon - 3
    target_pos = where(near_end, goals, target_pos)
    
    # Proportional control toward target
    to_target = target_pos - positions
    v_advection = normalize(to_target) * speed
    
    return v_advection
```

**Why position-based?** 
- Time-based tracking fails when agent is pushed off rail (targets unreachable points)
- Position-based always finds the nearest reachable point on the obstacle-free rail
- Ensures agent follows around obstacles even after being pushed off course

### 3.3 Pairwise Repulsion with Dynamic Mass

$$f_i^{\text{rep}} = \sum_{j \neq i} \frac{1}{m_i}\; k \cdot \text{ReLU}\left(1 - \frac{r_{ij}}{r_{\text{act}}}\right)^\gamma \cdot \hat{r}_{ij}$$

Where:
- $r_{ij} = \|x_i - x_j\|$ — Distance between agents
- $r_{\text{act}} = 3 \times r_{\text{collision}}$ — Activation radius
- $m_i$ — Dynamic mass (Section 4)

### 3.4 Obstacle-Safe Velocity Projection

Before applying velocity, project away from obstacles:

```python
def _project_velocity_away_from_obstacles(positions, velocities):
    for i in range(N):
        sdf_val = env.compute_sdf(positions[i])
        
        # Only intervene when VERY close (1.5x robot radius)
        if sdf_val < danger_dist:
            normal = compute_sdf_gradient(positions[i])
            
            # Only modify if heading toward obstacle
            if dot(velocity, normal) < 0:
                # Remove component toward obstacle
                v_tangent = velocity - dot(velocity, normal) * normal
                velocities[i] = blend(velocity, v_tangent)
    
    return velocities
```

---

## 4. Dynamic Mass System

### 4.1 Mass Based on Goal Distance + Obstacle Proximity

$$m_i(t) = m_{\text{base}}(d_{\text{goal}}) \times m_{\text{boost}}(d_{\text{obstacle}})$$

**Base mass from goal distance:**
$$m_{\text{base}} = m_{\max} - (m_{\max} - m_{\min}) \cdot \frac{\|x_i - g_i\|}{\max_j \|x_j - g_j\|}$$

**Obstacle proximity boost (prevents being pushed into obstacles):**
$$m_{\text{boost}} = 1.0 + 4.0 \times \text{proximity}$$

Where proximity ∈ [0, 1] based on SDF distance.

**Parameters:**
- $m_{\min} = 1.0$ — Mass when far from goal (light, easily pushed)
- $m_{\max} = 10.0$ — Mass when at goal (heavy, 10:1 ratio)
- Obstacle boost: up to 5× when very close to obstacles

### 4.2 Mass-Based Force Response

Using Newton's second law:
$$a = \frac{F}{m}$$

**Effect:**
- **Heavy agent** (close to goal): $m = 10 \Rightarrow a = F/10$ (stays on course)
- **Light agent** (far from goal): $m = 1 \Rightarrow a = F$ (gets pushed aside)
- **Near obstacle**: up to 5× mass boost → resists being pushed into corners

### 4.3 Why This Works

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

### 5.1 Hard Separation Projection

After each position update, enforce minimum separation:

```python
def _enforce_minimum_separation(positions, masses):
    for iteration in range(5):  # 5 iterations for coupled violations
        for i, j in pairs:
            if distance(i, j) < collision_radius:
                # Push apart, mass-weighted
                overlap = collision_radius - distance
                push_i = overlap * (1/mass[i]) / (1/mass[i] + 1/mass[j])
                push_j = overlap * (1/mass[j]) / (1/mass[i] + 1/mass[j])
                
                positions[i] += push_i * direction
                positions[j] -= push_j * direction
    
    return positions
```

### 5.2 Obstacle Collision Rejection

Hard constraint to prevent entering obstacles:

```python
def _reject_obstacle_collisions(old_positions, new_positions):
    for i in range(N):
        if task.compute_collision(new_positions[i], margin=robot_radius):
            # Try sliding along obstacle surface
            slide_pos = compute_slide_position(old_positions[i], new_positions[i])
            
            if not collides(slide_pos):
                new_positions[i] = slide_pos
            else:
                new_positions[i] = old_positions[i]  # Stay in place
    
    return new_positions
```

---

## 6. Complete Algorithm

```python
def GLIDE(starts, goals, FM_planner, env):
    """
    GLIDE: Two-stage multi-robot motion planning.
    """
    N = len(starts)
    
    # ========== STAGE 1: Rail Generation ==========
    rails = []
    for i in range(N):
        candidates = FM_planner.sample_batch(start=starts[i], goal=goals[i])
        valid = [τ for τ in candidates if not collides(τ, env)]
        rail = min(valid, key=lambda τ: cost(τ))
        rails.append(rail)
    
    # ========== STAGE 2: Inertial Coordination ==========
    positions = starts.clone()
    max_horizon = horizon * 2  # Extended for recovery
    
    for t in range(max_horizon):
        # Step 1: Compute dynamic mass
        mass = compute_dynamic_mass(positions, goals, obstacles)
        
        # Step 2: Get advection velocity (position-based rail tracking)
        v_adv = get_advection_velocity(positions, rails, goals)
        
        # Step 3: Compute pairwise repulsion (mass-weighted)
        f_rep = compute_pressure(positions, mass)
        
        # Step 4: Combine
        v_new = v_adv + λ * f_rep
        
        # Step 5: Project away from obstacles
        v_new = project_obstacle_safe(positions, v_new)
        
        # Step 6: Clamp to max velocity
        v_new = clamp(v_new, max_velocity)
        
        # Step 7: Update position
        positions = positions + v_new * dt
        
        # Step 8: Hard safety constraints
        positions = enforce_minimum_separation(positions, mass)
        positions = reject_obstacle_collisions(positions)
        
        # Early termination
        if all_at_goal(positions, goals):
            break
    
    return trajectories
```

---

## 7. Hyperparameters

### Core Tunable Parameters (only 3!)

| Parameter | Symbol | Value | Description |
|-----------|--------|-------|-------------|
| **Stiffness** | $k$ | 10.0 | Repulsion strength |
| **Pressure coefficient** | $\lambda$ | 0.05 | Task vs Safety balance |
| **Mass ratio** | $m_{\max}/m_{\min}$ | 10.0 | Priority strength |

### Derived Parameters

| Parameter | Source | Value |
|-----------|--------|-------|
| `robot_radius` | `params.robot_planar_disk_radius` | 0.05m |
| `collision_radius` | `params.vertex_constraint_radius` | 0.12m |
| `goal_tolerance` | `robot_radius` | 0.05m |
| Activation radius | `collision_radius × 3.0` | 0.36m |
| Max velocity | `2 × 1.6 / trajectory_duration` | 0.64 m/s |
| Lookahead | `horizon // 12` | 5 steps |
| Nonlinearity $\gamma$ | fixed | 2.5 |
| Extended horizon | `horizon × 2.0` | 128 steps |
| Obstacle mass boost | fixed | up to 5× |

### Tuning Guide

| Problem | Solution |
|---------|----------|
| Collisions | ↑ $k$ (stiffness), ↑ projection iterations |
| Agents don't reach goals | ↓ $\lambda$, check rail quality |
| Agents pushed into obstacles | ↑ obstacle mass boost |
| Deadlocks | Dynamic mass handles automatically |
| Oscillation near obstacles | Position-based tracking fixes this |

---

## 8. Key Design Decisions

1. **Position-based rail tracking**: Prevents oscillation when pushed off rail
2. **5× obstacle mass boost**: Prevents agents from being pushed into corners
3. **No velocity smoothing**: Faster response, FM rails are already smooth
4. **No rotation bias**: Dynamic mass handles symmetry breaking
5. **Obstacle-safe velocity projection**: Prevents velocity toward obstacles
6. **Hard collision rejection with sliding**: Allows progress along obstacle surfaces

---

## 9. Comparison with Other Methods

| Method | Joint Training | Solver | Collisions | Scalability |
|--------|---------------|--------|------------|-------------|
| CBS | ❌ | ✅ A* | Hard | O(2^N) worst |
| Prioritized Planning | ❌ | ✅ Sequential | Hard | O(N²) |
| ORCA | ❌ | ✅ LP | Hard | O(N²) |
| **GLIDE (Ours)** | ❌ | ❌ Reactive | Soft+Hard | O(N²) |

**GLIDE Advantages:**
1. No combinatorial explosion (unlike CBS)
2. No sequential bottleneck (unlike PP)
3. Smooth trajectories (unlike ORCA)
4. Uses pre-trained single-agent FM directly
5. Handles obstacles robustly

---

## 10. Implementation Notes

### File Structure
```
mmf/planners/multi_agent/glide.py
├── GLIDEPlanner (main class)
│   ├── __init__() - Initialize with same interface as PP/CBS
│   ├── plan() - Main planning loop
│   ├── _compute_fm_rails() - Sequential FM rail generation
│   ├── _get_advection_velocity() - Position-based rail tracking
│   ├── _compute_dynamic_mass() - Goal distance + obstacle proximity
│   ├── _compute_pressure_gradient() - Mass-weighted pairwise repulsion
│   ├── _project_velocity_away_from_obstacles() - Obstacle-safe velocity
│   ├── _enforce_minimum_separation() - Hard inter-agent collision
│   ├── _reject_obstacle_collisions() - Hard obstacle collision
│   └── _count_collisions() - MMD-compatible collision counting
```

### Differences from MMD

| Aspect | MMD | GLIDE |
|--------|-----|-------|
| Coordination | CBS/PP (discrete search) | Reactive (continuous) |
| FM calls | Multiple (per conflict) | Once per agent |
| Inter-agent handling | Spatio-temporal constraints | Pairwise repulsion |
| Priority | Explicit (search-based) | Implicit (dynamic mass) |
| Obstacle handling | In planning | Planning + runtime projection |

---
