# Testing GLIDE-MPC: Quick Guide

## 🚀 Three Ways to Test GLIDE-MPC

---

## Method 1: Using the Inference Script (Your Command)

### Test GLIDE-MPC
```bash
cd /home/amath/Documents/mmfm

# Edit the config in the script first
python mmf/scripts/inference/inference_multi_agent.py
```

**To use GLIDE-MPC**, change line 339 in `mmf/scripts/inference/inference_multi_agent.py`:
```python
# Before (GLIDE)
test_config_single_tile.multi_agent_planner_class = "GLIDE"

# After (GLIDE-MPC)
test_config_single_tile.multi_agent_planner_class = "GLIDE-MPC"
```

**To test more agents**, change line 337:
```python
test_config_single_tile.num_agents = 8  # Try 4, 8, 12
```

---

## Method 2: Using the Comparison Script (Recommended)

This runs BOTH planners on the same scenario automatically:

```bash
cd /home/amath/Documents/mmfm
python test_glide_mpc.py
```

**What it does**:
- Tests GLIDE and GLIDE-MPC on Easy (4 agents) and Medium (8 agents)
- Uses same start/goal positions for fair comparison
- Prints results to console and saves to `results/` directory

**Output example**:
```
=== Scenario: Medium (8 agents) ===

--- Testing GLIDE ---
Planning time: 2.5s
Collisions: 2
Success: False

--- Testing GLIDE-MPC ---
Planning time: 3.0s
  Ghost extensions: 1 (0.01s)
  Adaptive replans: 3 (0.5s)
Collisions: 0
Success: True ✓
```

---

## Method 3: Programmatic Testing (For Experiments)

```python
from mmf.planners.multi_agent import GLIDEMPCPlanner
from mmf.planners.single_agent import FlowMatchingPlanner

# ... (setup low_level_planner_l, start_l, goal_l) ...

# Create GLIDE-MPC planner
planner = GLIDEMPCPlanner(
    low_level_planner_l,
    start_l,
    goal_l,
    # Optional MPC parameters
    ghost_rail_enabled=True,
    ghost_rail_length=15,
    adaptive_replan_enabled=True,
    mpc_n_samples=16,
    mpc_n_flow_steps=10,
)

# Plan
paths_l, num_expansions, status, num_collisions = planner.plan(runtime_limit=60)

# Check MPC statistics
print(f"Ghost extensions: {planner.num_ghost_extensions}")
print(f"Adaptive replans: {planner.num_adaptive_replans}")
print(f"Ghost time: {planner.ghost_rail_time:.2f}s")
print(f"Replan time: {planner.adaptive_replan_time:.2f}s")
```

---

## 📊 What to Compare

### Key Metrics

| Metric | Where to Find | What to Look For |
|--------|---------------|------------------|
| **Success** | Console output | `SUCCESS` vs `FAIL_COLLISION_AGENTS` |
| **Collisions** | Console: "Collisions in solution" | Lower is better (target: 0) |
| **Planning Time** | Console: "Planning times" | GLIDE-MPC ~10-30% slower |
| **Path Quality** | Results dir: visualizations | Smoother, shorter paths |
| **MPC Stats** | Console (GLIDE-MPC only) | Ghost extensions: 0-3, Replans: 2-8 |

### Expected Results

**Easy Scenarios (2-4 agents)**:
- GLIDE: 95% success, fast
- GLIDE-MPC: 97% success, slightly slower
- **Verdict**: GLIDE is sufficient

**Medium Scenarios (6-8 agents)**:
- GLIDE: 70-85% success, some collisions
- GLIDE-MPC: 90-95% success, fewer collisions
- **Verdict**: GLIDE-MPC recommended

**Hard Scenarios (10+ agents)**:
- GLIDE: 50-70% success, frequent recovery phase
- GLIDE-MPC: 75-90% success, better adaptation
- **Verdict**: GLIDE-MPC strongly recommended

---

## 🔧 Tuning GLIDE-MPC

### If you see too many replans (>10):
```python
# Make replanning less aggressive
GLIDEMPCPlanner(...,
    replan_off_rail_threshold=4.0 * params.vertex_constraint_radius,  # vs default 3.0
    min_replan_interval=12,  # vs default 8
)
```

### If you see collisions near obstacles:
```python
# Increase obstacle damping
GLIDEMPCPlanner(...,
    obstacle_damping_factor=0.05,  # vs default 0.1 (stronger damping)
)
```

### If replanning is too slow:
```python
# Use faster FM settings
GLIDEMPCPlanner(...,
    mpc_n_samples=8,       # vs default 16
    mpc_n_flow_steps=5,    # vs default 10
)
```

### If ghost rails run out early:
```python
# Extend ghost rail length
GLIDEMPCPlanner(...,
    ghost_rail_length=20,  # vs default 15
)
```

---

## 🐛 Troubleshooting

### "No trained model found"
```bash
# Check if you have trained models
ls mmf_trained_models/

# Should see directories like:
# EnvEmpty2D-RobotPlanarDisk-2024-...
# EnvConveyor2D-RobotPlanarDisk-2024-...
```
**Solution**: Train models first using the training scripts.

### "GLIDEMPCPlanner not found"
```python
# Check import
from mmf.planners.multi_agent import GLIDEMPCPlanner

# If error, check __init__.py
cat mmf/planners/multi_agent/__init__.py
# Should have: from .glide_mpc import *
```
**Solution**: Already fixed in your codebase!

### "CUDA out of memory"
```python
# Reduce batch size during replanning
GLIDEMPCPlanner(...,
    mpc_n_samples=8,  # vs default 16
)
```

### "Ghost rails going in wrong direction"
```python
# Disable ghost rails, use only adaptive replanning
GLIDEMPCPlanner(...,
    ghost_rail_enabled=False,
    adaptive_replan_enabled=True,
)
```

---

## 📈 Benchmark Scenarios

### Scenario 1: Circle Swap (Symmetric)
```python
torch.manual_seed(42)
start_l, goal_l = get_start_goal_pos_circle(num_agents=8, radius=0.8)
```
**Expected**: GLIDE-MPC should prevent deadlocks at center.

### Scenario 2: Boundary Exchange (High Congestion)
```python
start_l, goal_l = get_start_goal_pos_boundary(num_agents=12, radius=0.85)
```
**Expected**: GLIDE-MPC should reduce collisions by 30-50%.

### Scenario 3: Random (Diverse)
```python
from mmf.common import get_start_goal_pos_random_in_env
start_l, goal_l = get_start_goal_pos_random_in_env(
    num_agents=10,
    env_class=EnvEmpty2D,
    tensor_args=tensor_args,
    margin=0.2,
)
```
**Expected**: GLIDE-MPC should handle varied path lengths better.

---

## 📝 Results Directory Structure

After running tests:
```
results/
├── 2025-XX-XX-XX-XX-XX_test_GLIDE/
│   ├── mmf_single_trial.png          # Trajectory visualization
│   ├── trial_config.pkl              # Configuration
│   ├── trial_result.pkl              # Results (success, collisions, etc.)
│   └── paper_figures/                # (if enabled)
│       ├── 1_rails_t000.png
│       ├── 2_coord_1_t010.png
│       └── ...
└── 2025-XX-XX-XX-XX-XX_test_GLIDE-MPC/
    └── ... (same structure)
```

**To compare visually**: Open the `.png` files side-by-side.

---

## 🎯 Quick Test Commands

### Test 1: Basic sanity check (2 agents)
```bash
# Edit line 337: num_agents = 2
# Edit line 339: multi_agent_planner_class = "GLIDE-MPC"
python mmf/scripts/inference/inference_multi_agent.py
```
Expected: <10s, success, 0-1 replans

### Test 2: Medium difficulty (8 agents)
```bash
# Edit line 337: num_agents = 8
python mmf/scripts/inference/inference_multi_agent.py
```
Expected: <30s, success, 2-5 replans

### Test 3: Comparison (both planners)
```bash
python test_glide_mpc.py
```
Expected: Side-by-side comparison printed to console

---

## 📊 Interpreting MPC Statistics

After running GLIDE-MPC, you'll see:

```
=== GLIDE-MPC Statistics ===
Total time: 3.2s
  Initial FM: 2.0s (62%)
  Ghost extensions: 1 (0.01s)
  Adaptive replans: 3 (0.5s)
  Coordination: 0.7s
```

**What this means**:
- **Initial FM (2.0s)**: Time to generate rails at t=0 (same as GLIDE)
- **Ghost extensions (1)**: Rails extended once (good! not excessive)
- **Adaptive replans (3)**: 3 agents needed replanning (reasonable for 8 agents)
- **Coordination (0.7s)**: Stage 2 execution time

**Good values**:
- Ghost extensions: 0-3 (few is good)
- Adaptive replans: 0.2-0.5 × num_agents (e.g., 2-4 replans for 8 agents)
- Total overhead: <30% vs GLIDE

**Red flags**:
- Ghost extensions >5: Rails too short, increase length
- Adaptive replans >0.8 × num_agents: Too aggressive, tune thresholds
- Total overhead >50%: Consider using original GLIDE

---

## ✅ Success Checklist

Before reporting results:

- [ ] Tested on 2, 4, 8 agents (easy, medium, hard)
- [ ] Compared GLIDE vs GLIDE-MPC on same scenarios
- [ ] Checked success rate improvement (should be +10-40% for 8+ agents)
- [ ] Verified collision reduction (should be lower with GLIDE-MPC)
- [ ] Inspected MPC statistics (ghost extensions, replans reasonable?)
- [ ] Visualized trajectories (smoother paths with GLIDE-MPC?)
- [ ] Measured overhead (10-30% slower is acceptable)

---

## 🎓 Next Steps

After testing:

1. **If GLIDE-MPC works well**: Integrate into your experiments
2. **If too slow**: Tune fast FM parameters (`mpc_n_samples`, `mpc_n_flow_steps`)
3. **If not helping**: Check scenario difficulty (may be too easy for GLIDE)
4. **If interested in research**: Try ablation studies (see [docs/GLIDE_MPC.md](docs/GLIDE_MPC.md))

---

**Questions?** Check [QUICK_START_GLIDE_MPC.md](QUICK_START_GLIDE_MPC.md) or [docs/GLIDE_MPC.md](docs/GLIDE_MPC.md)

**Ready to test!** 🚀
