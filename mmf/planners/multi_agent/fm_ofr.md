# FM-LTO: Flow Matching with Latent-Temporal Optimization

## Overview

FM-LTO is a bi-level continuous optimization framework that replaces sequential prioritized planning. It solves **when** to move (temporal retiming) and **where** to move (latent geometry) jointly for all agents.

**Why:** Prioritized Planning freezes at scale (agent #N must avoid all previous). FM-LTO optimizes all agents in parallel, eliminating the freezing-robot failure mode and scaling to 100+ agents.

---

## Generative Manifold (Geometry via Latent Code)

A pre-trained Flow Matching model defines a generative map:
$$\tau_i(z_i) = \text{ODEIntegrate}(v_\theta, z_i, 0, T)$$

Perturbing the latent $z_i$ smoothly changes the path’s homotopy (e.g., pass left vs. right) while keeping kinodynamic feasibility.

---

## Bi-Level Optimization

We minimize a joint cost over temporal profiles $S=\{s_i(t)\}$ and latent codes $Z=\{z_i\}$.

### Level 1: Optimal Flow Retiming (Temporal / OFR)
For fixed geometry $\{\tau_i\}$, solve for speed profiles to avoid collisions:
$$\mathbf{S}^* = \arg\min_{\mathbf{S}} \sum_i \int_0^T (\dot{s}_i-1)^2 dt \;+\; \lambda_{\text{coll}} \sum_{i\neq j} \mathcal{C}_{\text{coll}}(\tau_i(s_i), \tau_j(s_j))$$

* Handles crossings/intersections efficiently (smart traffic lights).
* Joint, differentiable, GPU-friendly.

### Level 2: Latent Flow Optimization (Spatial / LFO)
If residual collisions remain (OFR cannot resolve overlaps/deadlocks), update geometry by nudging latents:
$$z_i \leftarrow z_i - \alpha \nabla_{z_i} \mathcal{L}_{\text{coll}}$$

This pushes the generator to a different homotopy class (e.g., shift lanes), then reruns OFR on the new geometry. If gradients are unavailable, fall back to latent resampling.

---

## Algorithm (as implemented in `fm_ofr.py`, class `FMOFR`)

1) **Initialize latents**: $z_i \sim \mathcal{N}(0, I)$ (requires_grad).
2) **Geometry**: Generate FM paths $\tau_i(z_i)$ (supports `latent_override` when available).
3) **OFR (joint temporal optimization)**:
   - Learnable time-warps per agent (`DifferentiableWarp`).
   - Loss = flow consistency + collision hinge (soft margin, GPU batch).
   - Early exit if soft collision loss < threshold.
4) **Check** collisions (dense interpolation).
5) **If conflicts remain and LFO budget not exhausted**:
   - Backprop collision loss to latents of conflicted agents; GD step (else resample).
   - Go back to step 2 (regenerate geometry) and repeat.
6) **Return** retimed, collision-free trajectories (or best-effort if collisions persist).

---

## Practical Settings (current defaults)

- Horizon: `params.horizon`
- Collision margin (soft): `2.2 * robot_radius`
- OFR: 150 steps, lr=0.05, weights: flow=1.0, coll=200.0
- LFO: up to 3 iterations, latent lr=0.1
- Densification: factor 3 for collision checking

---

## Why It Scales

- **Parallel, joint optimization:** All agents negotiate simultaneously; no cascading freezes.
- **Two levers:** Time (cheap, 1D per agent) fixes crossings; latent (spatial) fixes deadlocks.
- **Differentiable and GPU-friendly:** Collision costs and flow losses are vectorized.

---

## Limitations & Notes

- Requires FM model access; `latent_override` should keep gradients when possible.
- If gradients through FM are unavailable, LFO falls back to latent resampling (still helps change homotopy).
- Soft collision penalties encourage clearance but do not hard-enforce constraints; increase margin/weights for more conservatism.

---

## File Pointers

- Planner: `mmf/planners/multi_agent/fm_ofr.py` (class `FMOFR`, implementing FM-LTO)
- Time-warp module: `DifferentiableWarp`
- Config params: `mmf/config/mmf_params.py`
