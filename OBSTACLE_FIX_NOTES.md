# GLIDE/GLIDE-MPC Obstacle Collision Issue

## ✅ FIXED

**Implementation Date**: 2025-12-31

**Changes Made**:
1. ✅ Added strict collision-free validation in GLIDE rail generation ([glide.py:395-409](mmf/planners/multi_agent/glide.py#L395-L409))
2. ✅ Added strict collision-free validation in GLIDE-MPC adaptive replanning ([glide_mpc.py:365-374](mmf/planners/multi_agent/glide_mpc.py#L365-L374))
3. ✅ Implemented obstacle repulsion forces in reactive coordination ([glide.py:516-600](mmf/planners/multi_agent/glide.py#L516-L600))
4. ✅ **Added hard constraint to reject obstacle collisions** ([glide.py:602-641](mmf/planners/multi_agent/glide.py#L602-L641) + [glide.py:320](mmf/planners/multi_agent/glide.py#L320))

## Problem Identified (Original)

Agents pass through obstacles in environments with obstacles (e.g., EnvConveyor2D, EnvHighways2D).

## Root Causes

### 1. Initial Rail Generation (glide.py:395-397)
```python
if len(out.trajs_final_free_idxs) > 0:
    best_idx = out.trajs_final_free_idxs[0].item()  # Good: collision-free
else:
    best_idx = 0  # BAD: Uses trajectory that collides with obstacles!
    print(f"Agent {i}: No collision-free trajectories!")
```

**Problem**: When FM cannot find collision-free path, GLIDE still uses a colliding trajectory.

### 2. Reactive Coordination Doesn't Check Obstacles
Stage 2 only avoids other agents:
- `_compute_pressure_gradient()` - only inter-agent repulsion
- No obstacle repulsion forces
- Assumes rails are obstacle-free

### 3. Ghost Rail Extension is Geometric Only
```python
# glide_mpc.py:259-280
v = (goal - position) / ||goal - position|| * max_velocity
position_new = position + v * dt
```
**Problem**: Straight-line extrapolation ignores obstacles!

### 4. Adaptive Replanning Can Pick Colliding Trajectories
Same issue as #1 - might select trajectories that collide with obstacles.

## Solutions

### Option 1: Fail Fast (Conservative)
When no collision-free trajectories exist, fail the planning:

```python
# In glide.py:395-400 and glide_mpc.py:365-370
if len(out.trajs_final_free_idxs) == 0:
    raise ValueError(f"Agent {i}: No collision-free trajectories found! "
                     f"Cannot plan without obstacles. Check FM guidance weights.")
```

### Option 2: Add Obstacle Avoidance to Reactive Coordination
Add obstacle repulsion forces to Stage 2:

```python
def _compute_obstacle_repulsion(self, positions):
    """Compute repulsion forces from obstacles"""
    obstacle_force = torch.zeros_like(positions)

    # Get SDF (signed distance field) from environment
    sdf_vals = self.reference_task.collision_fields[0].field(positions)
    sdf_grads = self.reference_task.collision_fields[0].grad(positions)

    # Repel if too close to obstacle
    too_close = sdf_vals < self.collision_radius * 3.0
    obstacle_force[too_close] = -sdf_grads[too_close] * self.pressure_k

    return obstacle_force

# In plan() loop:
v_advection = ...
pressure_force = self._compute_pressure_gradient(positions, goals)
obstacle_force = self._compute_obstacle_repulsion(positions)  # NEW!

v_new = v_advection + lambda * (pressure_force + obstacle_force)
```

### Option 3: Obstacle-Aware Ghost Rails
Use FM vector field for ghost extrapolation instead of straight lines:

```python
# Instead of geometric extrapolation:
v = (goal - position) / ||goal - position||

# Use FM model prediction (respects obstacles via training):
with torch.no_grad():
    v = self.low_level_planner_l[i].model.predict_vector_field(
        position, t, context={'goal': goal}
    )
```

### Option 4: Validate and Project to Free Space
After each position update, project agents back to collision-free space:

```python
def _project_to_free_space(self, positions):
    """Project positions away from obstacles"""
    for i in range(self.num_agents):
        sdf = self.reference_task.collision_fields[0].field(positions[i])
        if sdf < 0:  # Inside obstacle!
            grad = self.reference_task.collision_fields[0].grad(positions[i])
            # Move out of obstacle along gradient
            positions[i] = positions[i] - grad * (abs(sdf) + self.robot_radius)
    return positions

# In plan() loop, after position update:
new_positions = self._project_to_free_space(new_positions)
```

## Recommended Fix (Combination)

1. **Fail fast** if no collision-free rails (Option 1) - prevents silent failures
2. **Add obstacle repulsion** to reactive coordination (Option 2) - safety net
3. **Validate positions** during execution (Option 4) - last resort

## Implementation Priority

1. **Immediate**: Add check in `_compute_fm_rails()` to ensure collision-free
2. **Short-term**: Add obstacle repulsion forces to Stage 2
3. **Medium-term**: Improve ghost rail extension to use FM predictions
4. **Long-term**: Better FM training/guidance to ensure obstacle-free trajectories

## Testing
After fixes, test on:
- EnvConveyor2D (horizontal obstacles)
- EnvHighways2D (lane-like obstacles)
- EnvDropRegion2D (region constraints)

Expected: 0 obstacle collisions, trajectories follow learned patterns around obstacles.

---

## Implementation Details

### Fix 1: Strict Collision-Free Validation (Fail Fast)

**Location**: [glide.py:395-409](mmf/planners/multi_agent/glide.py#L395-L409)

Instead of silently using colliding trajectories when FM fails to find collision-free paths:

```python
# OLD (BAD):
else:
    best_idx = 0  # Uses colliding trajectory!
    print("No collision-free trajectories!")

# NEW (GOOD):
else:
    raise ValueError(
        f"Agent {i}: No collision-free trajectories found!\n"
        f"Cannot generate safe rails. Possible causes:\n"
        f"  - Obstacles blocking path\n"
        f"  - FM guidance weights too weak\n"
        f"Suggestions:\n"
        f"  - Increase guidance weights in mmf_params.py"
    )
```

**Benefit**: Prevents silent failures. If FM cannot find obstacle-free path, planning fails explicitly with actionable error message.

### Fix 2: Adaptive Replanning Validation

**Location**: [glide_mpc.py:365-374](mmf/planners/multi_agent/glide_mpc.py#L365-L374)

During adaptive replanning in GLIDE-MPC, skip agents that cannot find collision-free paths:

```python
if len(out.trajs_final_free_idxs) > 0:
    best_idx = out.trajs_final_free_idxs[0].item()
else:
    print(f"Agent {agent_id}: Adaptive replan failed - no collision-free paths. Keeping old rail.")
    continue  # Skip this agent, keep existing rail
```

**Benefit**: Safer to keep existing rail than use colliding trajectory.

### Fix 3: Obstacle Repulsion Forces

**Location**: [glide.py:513-576](mmf/planners/multi_agent/glide.py#L513-L576)

Added `_compute_obstacle_repulsion()` method that:

1. **Computes obstacle proximity** using `task.compute_collision_cost(positions)`
2. **Estimates gradient** via finite differences (direction away from obstacle)
3. **Applies repulsion force** proportional to proximity

```python
def _compute_obstacle_repulsion(self, positions: torch.Tensor) -> torch.Tensor:
    """Compute repulsion forces from obstacles using SDF"""
    task = self.low_level_planner_l[0].task

    # Get collision costs (higher = closer to obstacle)
    sdf_costs = [task.compute_collision_cost(pos) for pos in positions]

    # For each agent near obstacle:
    for i in range(N):
        if sdf_costs[i] > 0:  # Close to obstacle
            # Compute gradient (direction into obstacle)
            gradient = compute_finite_diff_gradient(positions[i], task)

            # Repel in opposite direction
            obstacle_force[i] = -gradient * repulsion_strength

    return obstacle_force
```

**Integration** in main planning loop ([glide.py:284-296](mmf/planners/multi_agent/glide.py#L284-L296)):

```python
# Stage 2: Reactive coordination
pressure_force = self._compute_pressure_gradient(positions, goals)
obstacle_force = self._compute_obstacle_repulsion(positions)

# Combine all forces
v_new = v_advection + effective_lambda * (pressure_force + obstacle_force)
```

**Benefit**: Prevents inter-agent repulsion from pushing agents into obstacles during reactive coordination.

### Testing

After implementing these fixes, test with:

```bash
cd /home/amath/Documents/mmfm
python mmf/scripts/inference/inference_multi_agent.py
```

With configuration:
```python
# In inference_multi_agent.py or test script
test_config.global_model_ids = [['EnvConveyor2D-RobotPlanarDisk']]
test_config.multi_agent_planner_class = "GLIDE-MPC"  # or "GLIDE"
test_config.num_agents = 10
```

**Expected behavior**:
- ✅ Planning fails explicitly if FM cannot find obstacle-free paths (with helpful error message)
- ✅ Agents pushed away from obstacles during reactive coordination
- ✅ Zero obstacle collisions in final trajectories
- ✅ Trajectories respect obstacle geometry

**Potential issues**:
- If error "No collision-free trajectories found!" occurs:
  - Check FM model was trained with obstacles
  - Increase guidance weights in [mmf_params.py](mmf/config/mmf_params.py)
  - Verify start/goal positions are not inside obstacles
- If obstacle repulsion is too strong/weak:
  - Tune `repulsion_strength` in `_compute_obstacle_repulsion()` (currently `pressure_k * 0.5`)

### Known Limitations

**Ghost Rail Extension** ([glide_mpc.py:245-287](mmf/planners/multi_agent/glide_mpc.py#L245-L287)) still uses geometric extrapolation:
- Does not check obstacles
- Straight-line interpolation to goal
- **Future work**: Use FM vector field for ghost rails (Option 3 from solutions above)
