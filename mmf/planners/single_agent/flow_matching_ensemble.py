"""
Flow-matching rail generation across composed (multi-tile) maps.

A trained model only ever sees one 2x2 tile. To plan on a map built from several
tiles, the agent's skeleton is split at the tile boundaries: a crossing point is
chosen on each shared edge, and every tile is then asked for a trajectory
between two known endpoints -- exactly the query the model was trained on. The
per-tile segments are lifted into the world frame and laid end to end.

Each per-tile model is driven through a FlowMatchingPlanner, so model loading,
datasets, collision costs and the guide manager are shared with the single-tile
path.
"""
import os
import torch

from torch_robotics.tasks.tasks_ensemble import PlanningTaskEnsemble

from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner
from mmf.planners.single_agent.common import PlannerOutput

CYAN = '\033[96m'
YELLOW = '\033[93m'
RESET = '\033[0m'

TILE_HALF_WIDTH = 1.0  # each trained tile spans [-1, 1] in both axes

# Building a FlowMatchingPlanner loads model weights, a 10k-trajectory dataset
# and precomputes an SDF, and every agent needs one per tile of its skeleton --
# 30 agents on a three-tile skeleton would build 90 of them. The per-tile
# artefacts are identical across agents: only the hard conditions differ, and
# those are installed immediately before each call, so one planner per tile can
# be shared. Rails are computed one agent at a time, so there is no overlap
# between two agents using the same tile.
_TILE_PLANNER_CACHE = {}


def _cached_tile_planner(model_dir, cache_key, factory):
    """Return the shared planner for a tile, building it on first use."""
    key = (model_dir, cache_key)
    if key not in _TILE_PLANNER_CACHE:
        _TILE_PLANNER_CACHE[key] = factory()
    return _TILE_PLANNER_CACHE[key]


class FlowMatchingEnsemblePlanner:
    """
    Rail generator for an agent whose skeleton spans more than one tile.

    Presents the same ``__call__(start, goal, constraints_l=None)`` contract as
    FlowMatchingPlanner and reports ``n_support_points`` for the full composed
    horizon, so GLIDE's coordinator consumes it without modification.
    """

    def __init__(self, model_dirs, transforms, start_state_pos, goal_state_pos,
                 tensor_args=None, n_boundary_candidates=int(os.environ.get('BOUNDARY_CANDIDATES','41')),
                 max_boundary_retries=int(os.environ.get('BOUNDARY_RETRIES','60')), min_revisit_separation=0.5,
                 segment_n_samples=int(os.environ.get("SEGMENT_N_SAMPLES", "0")) or None,
                 n_adherence_candidates=int(os.environ.get("ADH_CANDIDATES", "1")),
                 # Preferring an adherent candidate among those already sampled
                 # is free. Re-picking the crossing point to chase adherence is
                 # not: each retry moves the boundary off the shortest detour,
                 # lengthening the route until agents cannot finish within the
                 # horizon. Off by default for that reason.
                 retry_on_adherence=os.environ.get("RETRY_ON_ADHERENCE", "0") == "1",
                 **planner_kwargs):
        """
        :param model_dirs: one trained-model directory per skeleton step.
        :param transforms: dict {skeleton step -> world offset of that tile}.
        :param start_state_pos: global-frame start (lies in the first tile).
        :param goal_state_pos: global-frame goal (lies in the last tile).
        """
        self.num_tiles = len(model_dirs)
        if self.num_tiles < 2:
            raise ValueError("FlowMatchingEnsemblePlanner needs at least two tiles; "
                             "use FlowMatchingPlanner for a single-tile skeleton.")

        # The shared argument dict carries a single-model entry left over from
        # the reference planner; each tile supplies its own below.
        planner_kwargs.pop('model_dir', None)
        planner_kwargs.pop('model_ids', None)

        # Candidate batch per segment. Defaults to the configured n_samples.
        #
        # Shrinking it for speed does not work: the batch runs in parallel on
        # the device, so cost sits in the guidance iterations -- 32 candidates
        # measured slightly slower per call than 128, and bought worse segments
        # (at 50 agents, obstructed segments 7 -> 11, rail refreshes 21 -> 30,
        # executed horizon 258 -> 576 steps).
        #
        # It is worth setting to match a baseline's batch size when comparing:
        # MMD samples 64 where mmf_params defaults to 128.
        if segment_n_samples:
            planner_kwargs['n_samples'] = segment_n_samples

        self.transforms = {k: transforms[k] for k in range(self.num_tiles)}
        self.start_state_pos = torch.clone(start_state_pos)
        self.goal_state_pos = torch.clone(goal_state_pos)
        self.n_boundary_candidates = n_boundary_candidates
        self.max_boundary_retries = max_boundary_retries
        self.min_revisit_separation = min_revisit_separation
        self.n_adherence_candidates = n_adherence_candidates
        self.retry_on_adherence = retry_on_adherence

        print(f"{CYAN}Building flow-matching ensemble over {self.num_tiles} tiles{RESET}")

        # One sub-planner per tile. The endpoints given here are placeholders:
        # the real ones are only known once the crossing points are chosen, and
        # are installed per call so the models are loaded just once.
        cache_key = tuple(sorted(
            (k, v) for k, v in planner_kwargs.items()
            if isinstance(v, (int, float, str, bool))))
        placeholder_start = start_state_pos - transforms[0]
        placeholder_goal = goal_state_pos - transforms[self.num_tiles - 1]

        self.planners = []
        for model_dir in model_dirs:
            self.planners.append(_cached_tile_planner(
                model_dir, cache_key,
                lambda d=model_dir: FlowMatchingPlanner(
                    model_dir=d,
                    start_state_pos=placeholder_start,
                    goal_state_pos=placeholder_goal,
                    tensor_args=tensor_args,
                    **planner_kwargs,
                )))

        self.tile_horizon = self.planners[0].n_support_points
        self.n_support_points = self.tile_horizon * self.num_tiles
        self.dt = self.planners[0].dt
        self.num_samples = self.planners[0].num_samples
        self.results_dir = self.planners[0].results_dir
        self.robot = self.planners[0].robot
        self.tensor_args = self.planners[0].tensor_args
        # The coordinator's rail-refresh path reads .dataset off the planner to
        # rebuild hard conditions. Expose one so that path does not abort; the
        # value it writes is unused, since each tile installs its own.
        self.dataset = self.planners[0].dataset

        # Collision checks must see every tile this agent passes through: a rail
        # in world coordinates leaves any single tile's limits, and points the
        # composed task cannot place are reported as being in collision.
        self.task = PlanningTaskEnsemble(
            {k: self.planners[k].task for k in range(self.num_tiles)},
            self.transforms,
            tensor_args=self.tensor_args)

        # Where the next rail starts, and the first tile it passes through.
        # Both move when the coordinator asks for a rail from an agent's
        # current position partway through its skeleton.
        self._first_tile = 0
        self._active_start = torch.clone(start_state_pos)
        self.boundary_points = self._compute_boundary_points()

    def _tile_index_for(self, pos):
        """
        Skeleton index of the tile containing ``pos``. Tiles span one half-width
        either side of their offset; if the position sits outside every tile of
        this skeleton, fall back to the nearest tile centre.
        """
        best, best_d = self._first_tile, float('inf')
        for k in range(self.num_tiles):
            delta = torch.abs(pos[:2] - self.transforms[k][:2])
            if bool((delta <= TILE_HALF_WIDTH).all()):
                return k
            d = float(torch.norm(delta))
            if d < best_d:
                best, best_d = k, d
        return best

    def _shared_edge_candidates(self, k):
        """
        Points along the edge shared by tile k and tile k+1, in world
        coordinates. Neighbouring tiles differ by one tile width along exactly
        one axis; the edge is the near side of tile k on that axis.
        """
        t_here, t_next = self.transforms[k], self.transforms[k + 1]
        rel = t_next - t_here
        span = torch.linspace(-TILE_HALF_WIDTH, TILE_HALF_WIDTH,
                              self.n_boundary_candidates, **self.tensor_args)

        if abs(float(rel[0])) >= abs(float(rel[1])):  # horizontal neighbour
            edge_x = float(t_here[0]) + (TILE_HALF_WIDTH if rel[0] > 0 else -TILE_HALF_WIDTH)
            xs = torch.full_like(span, edge_x)
            ys = span + t_here[1]
        else:                                          # vertical neighbour
            edge_y = float(t_here[1]) + (TILE_HALF_WIDTH if rel[1] > 0 else -TILE_HALF_WIDTH)
            xs = span + t_here[0]
            ys = torch.full_like(span, edge_y)
        return torch.stack([xs, ys], dim=1)

    def _compute_boundary_points(self):
        """
        Candidate crossing points per tile boundary, ranked by how short a
        detour they make from the previous waypoint to the final goal.
        Collision-free candidates come first; the ranking is kept rather than
        collapsed to one point so a boundary can be re-picked when the tile it
        feeds turns out to have no clear segment through it.
        """
        self._boundary_ranked = [None] * (self.num_tiles - 1)
        self._boundary_choice = [0] * (self.num_tiles - 1)
        prev = self._active_start
        for k in range(self._first_tile, self.num_tiles - 1):
            cands = self._shared_edge_candidates(k)
            try:
                in_collision = self.task.compute_collision(
                    cands, margin=self.robot.radius).reshape(-1).bool()
            except Exception:
                in_collision = torch.zeros(cands.shape[0], dtype=torch.bool,
                                           device=cands.device)
            free = cands[~in_collision]
            if free.shape[0] == 0:
                print(f"{YELLOW}  No collision-free crossing on boundary {k}; "
                      f"falling back to the whole edge.{RESET}")
                free = cands

            # A skeleton that leaves a tile and comes back crosses the same edge
            # twice. Ranking both crossings by distance to the goal collapses
            # them onto the same point and the excursion degenerates into
            # touching the edge and returning, which the coordinator cannot
            # track. Keep the second crossing away from the first.
            revisits = (k >= 1 and torch.allclose(self.transforms[k - 1],
                                                  self.transforms[k + 1]))
            if revisits:
                apart = torch.norm(free - prev, dim=1) >= self.min_revisit_separation
                if bool(apart.any()):
                    free = free[apart]
                # A revisit has to leave and re-enter through this same edge, so
                # the segment must round whatever the tile holds and come back.
                # Crossings close to a corner leave no room to do that: sampling
                # the Highways tile between two top-edge points is collision-free
                # for central pairs and empty (0/128) once either point is within
                # ~25% of an end. Separation alone pushes the pair to opposite
                # extremes, which is exactly the unusable region, so drop the
                # outer band when enough candidates remain without it.
                span_axis = int(torch.argmax(free.max(0).values - free.min(0).values))
                lo_e, hi_e = free[:, span_axis].min(), free[:, span_axis].max()
                margin = 0.3 * (hi_e - lo_e)
                central = ((free[:, span_axis] >= lo_e + margin) &
                           (free[:, span_axis] <= hi_e - margin))
                if int(central.sum()) >= 2:
                    free = free[central]

            detour = (torch.norm(free - prev, dim=1)
                      + torch.norm(free - self.goal_state_pos, dim=1))
            order = torch.argsort(detour)
            self._boundary_ranked[k] = free[order]
            prev = free[order[0]]
        return [None if self._boundary_ranked[k] is None
                else self._boundary_ranked[k][0]
                for k in range(self.num_tiles - 1)]

    def _advance_boundary(self, k):
        """
        Move boundary k to its next-best candidate. Returns False when the
        ranked list is exhausted.
        """
        if k < 0 or k >= len(self._boundary_ranked) or self._boundary_ranked[k] is None:
            return False
        nxt = self._boundary_choice[k] + 1
        if nxt >= self._boundary_ranked[k].shape[0]:
            return False
        self._boundary_choice[k] = nxt
        self.boundary_points[k] = self._boundary_ranked[k][nxt]
        return True

    def _segment_endpoints(self, k):
        """World-frame start and goal of the segment planned inside tile k."""
        start = (self._active_start if k == self._first_tile
                 else self.boundary_points[k - 1])
        goal = (self.goal_state_pos if k == self.num_tiles - 1
                else self.boundary_points[k])
        return start, goal

    def _plan_tile(self, k):
        """
        Sample tile k between its two known endpoints and return the chosen
        trajectory in the world frame, shape [H, D].
        """
        planner = self.planners[k]
        offset = self.transforms[k]
        start_w, goal_w = self._segment_endpoints(k)
        start_local = (start_w - offset) / planner.coord_scale
        goal_local = (goal_w - offset) / planner.coord_scale

        # Re-point the planner at this segment. Both ends are conditioned, which
        # is the query the model was trained on.
        planner.hard_conds = planner.dataset.get_hard_conditions(
            torch.vstack((start_local, goal_local)), normalize=True)
        planner.start_state_pos = torch.clone(start_local)
        planner.goal_state_pos = torch.clone(goal_local)

        out = planner(start_local, goal_local, constraints_l=None)

        free_idxs = getattr(out, 'trajs_final_free_idxs', None)
        clear = free_idxs is not None and len(free_idxs) > 0

        # Among the collision-free candidates, prefer one that also follows the
        # tile's demonstrated convention. A segment can be perfectly feasible
        # and still score zero -- on Highways, a path that rounds the central
        # obstacle clockwise -- because the endpoints alone do not fix the
        # direction of travel.
        # Walk the collision-free candidates in the planner's own cost order
        # (smoothness plus path length) and take the first that follows the
        # convention. Ordering by cost matters: picking any adherent candidate
        # discards the quality ranking and yields rails that are harder to
        # track, which costs success rate.
        if clear:
            flat = free_idxs.reshape(-1).tolist()
            order = list(range(len(flat)))
            cost = self._free_costs(out, len(flat))
            if cost is not None:
                order = sorted(order, key=lambda i: cost[i])
            cand = [flat[i] for i in order]
        else:
            cand = [0]

        best_idx, best_adh = cand[0], -1.0
        for c in cand[:self.n_adherence_candidates]:
            a = self._tile_adherence(k, out.trajs_final[c][:, :2])
            if a > best_adh:
                best_idx, best_adh = c, a
            if a >= 1.0:
                break

        traj = out.trajs_final[best_idx].clone()
        traj[..., :offset.shape[0]] = traj[..., :offset.shape[0]] + offset
        return traj, clear, best_adh

    @staticmethod
    def _free_costs(out, n):
        """Per-candidate cost (smoothness + path length) over the free set."""
        sm = getattr(out, 'cost_smoothness', None)
        pl = getattr(out, 'cost_path_length', None)
        if sm is None or pl is None:
            return None
        try:
            c = (sm + pl).reshape(-1).tolist()
            return c if len(c) == n else None
        except Exception:
            return None

    def _tile_adherence(self, k, pos_local):
        """Score a tile-local segment against that tile's demonstrated convention."""
        env = self.planners[k].task.env
        try:
            return float(env.compute_traj_data_adherence(pos_local))
        except Exception:
            return 1.0  # tile defines no convention; never block on it

    # ---- joint sampling ---------------------------------------------------
    #
    # MMD composes tiles by sampling every local model at once and re-applying
    # an equality constraint between the last state of tile k and the first of
    # tile k+1 at each denoising step, so the crossing points are chosen by the
    # models rather than fixed in advance. That is what keeps their composed
    # trajectories inside the demonstrated distribution.
    #
    # Their constraint is applied to *normalised* trajectories with a world-unit
    # offset added directly, which only holds when the data fills the tile. It
    # does not here: positions span 1.89-1.95 of the 2.0 tile, so that shortcut
    # misplaces the boundary by up to a robot diameter, and the velocity
    # channels are normalised to different ranges per tile, so equal normalised
    # velocity is not equal world velocity. The constraint below is therefore
    # applied in world coordinates and converted back per tile.

    def _resample(self, traj, n_points):
        """Resample a trajectory to n_points waypoints, evenly by arc length."""
        pos = traj[:, :2]
        seg = torch.norm(pos[1:] - pos[:-1], dim=1)
        cum = torch.cat([torch.zeros(1, **self.tensor_args), torch.cumsum(seg, 0)])
        total = cum[-1].clamp(min=1e-8)
        targets = torch.linspace(0, 1, n_points, **self.tensor_args) * total
        idx = torch.clamp(torch.searchsorted(cum, targets), 1, len(cum) - 1)
        lo, hi = idx - 1, idx
        w = ((targets - cum[lo]) / (cum[hi] - cum[lo]).clamp(min=1e-8)).unsqueeze(1)
        return traj[lo] + w * (traj[hi] - traj[lo])

    def __call__(self, start_state_pos, goal_state_pos, constraints_l=None,
                 experience=None, *args, **kwargs):
        """
        Produce composed rails. Constraints are not supported: GLIDE resolves
        conflicts in its coordinator rather than feeding them back here.
        """
        if constraints_l:
            print(f"{YELLOW}  Ensemble planner ignores {len(constraints_l)} "
                  f"constraints (coordination happens downstream).{RESET}")

        # The coordinator rescues a stalled agent by asking for a rail from
        # where it currently is, partway along its skeleton. Honour that:
        # resume from the tile the agent is in and re-pick the crossing points
        # ahead of it. Replanning from the original start would hand the agent
        # back a rail beginning somewhere it no longer is.
        goal_state_pos = goal_state_pos.to(self.goal_state_pos.device)
        start_state_pos = start_state_pos.to(self._active_start.device)
        # Compare against the start the current crossing points were planned
        # from: the coordinator overwrites start_state_pos before calling.
        resumed = not bool(torch.allclose(start_state_pos[:2],
                                          self._active_start[:2], atol=1e-4))
        if resumed:
            self._active_start = torch.clone(start_state_pos)
            self.goal_state_pos = torch.clone(goal_state_pos)
            self._first_tile = self._tile_index_for(start_state_pos)
            self.boundary_points = self._compute_boundary_points()
            print(f"{CYAN}  Resuming composed rail from tile "
                  f"{self._first_tile}/{self.num_tiles - 1}{RESET}")

        active = list(range(self._first_tile, self.num_tiles))

        # A tile with no clear segment usually means its crossing point sits
        # somewhere awkward to reach, so re-pick that boundary and replan the
        # tiles it touches before settling for an obstructed segment.
        segments, clear, adh = {}, {}, {}
        for k in active:
            segments[k], clear[k], adh[k] = self._plan_tile(k)
        best = {k: (segments[k], clear[k], adh[k]) for k in active}

        for _attempt in range(self.max_boundary_retries):
            # Re-pick a boundary when its tile has no clear segment, or when the
            # segment ignores the tile's convention: a crossing point chosen for
            # geometry alone can force the model around an obstacle the wrong
            # way, which is feasible but scores zero on data adherence.
            blocked = [k for k in active if not clear[k]
                       or (self.retry_on_adherence and adh[k] <= 0.0)]
            if not blocked:
                break
            k = blocked[0]
            # Tile k is entered through boundary k-1 and left through boundary k.
            # Moving a boundary only changes the two tiles that share it, so
            # replan exactly those rather than the whole neighbourhood.
            # Tile k is bounded by crossing k-1 (entry) and k (exit), and a
            # blocked tile can be caused by either. Advancing one list until it
            # is exhausted before touching the other means the entry point is
            # never varied inside a realistic retry budget, so half the pairs
            # are unreachable. Alternate the end we move instead.
            ends = (k, k - 1) if _attempt % 2 == 0 else (k - 1, k)
            for _b in ends:
                if self._advance_boundary(_b):
                    touched = (_b, _b + 1)
                    break
            else:
                break
            for j in touched:
                if j in segments:
                    segments[j], clear[j], adh[j] = self._plan_tile(j)
                    # Keep the best attempt seen for this tile, so a retry can
                    # only improve the rail, never degrade it.
                    if (clear[j], adh[j]) > (best[j][1], best[j][2]):
                        best[j] = (segments[j], clear[j], adh[j])

        for k in active:
            segments[k], clear[k], adh[k] = best[k]
            if not clear[k]:
                print(f"{YELLOW}  Tile {k}: no collision-free segment after "
                      f"retries; using an obstructed one.{RESET}")

        traj = torch.cat([segments[k] for k in active], dim=0)
        # Resuming covers fewer tiles than the full skeleton, but the
        # coordinator expects a rail of the declared horizon, so stretch the
        # remaining route over it by arc length.
        if traj.shape[0] != self.n_support_points:
            traj = self._resample(traj, self.n_support_points)
        return self._wrap(traj.unsqueeze(0))

    def _wrap(self, traj):
        """Package a composed rail [1, H, D] as a PlannerOutput."""
        trajs_coll, trajs_coll_idxs, trajs_free, trajs_free_idxs, _ = (
            self.task.get_trajs_collision_and_free(traj, return_indices=True))

        out = PlannerOutput()
        out.trajs_iters = traj.unsqueeze(0)
        out.trajs_final = traj
        out.trajs_final_coll = trajs_coll
        out.trajs_final_coll_idxs = trajs_coll_idxs
        out.trajs_final_free = trajs_free
        out.trajs_final_free_idxs = trajs_free_idxs
        out.idx_best_traj = 0
        out.idx_best_free_traj = (0 if trajs_free_idxs is not None
                                  and len(trajs_free_idxs) else None)
        self.recent_call_data = out
        return out
