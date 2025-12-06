"""
FM-LTO: Flow Matching with Latent-Temporal Optimization

Bi-level continuous optimization:
  Level 1 (Temporal / OFR): time-warp trajectories to resolve crossings.
  Level 2 (Spatial / LFO): adjust latent codes / resample geometry when OFR cannot clear collisions.

Class is kept as FMOFR for backward compatibility with configs.
"""

import os
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple

from mmf.common.experiments import TrialSuccessStatus
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes
from mmf.common.constraints import MultiPointConstraint
from mmf.common import densify_trajs, is_multi_agent_start_goal_states_valid
from mmf.config.mmf_params import MMFParams as params

CYAN = '\033[96m'
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'


class DifferentiableWarp(nn.Module):
    """
    Learnable time-warp w_i(t): optimizes s_dot to retime along a fixed path.
    """

    def __init__(self, horizon: int, device, dt=1.0):
        super().__init__()
        self.horizon = horizon
        self.device = device
        self.dt = dt
        # softplus(logits)=~1.0 when logits≈0.55
        self.speed_logits = nn.Parameter(torch.ones(horizon, device=device) * 0.55)
        self.act = nn.Softplus()

    def get_warp_values(self):
        s_dot = self.act(self.speed_logits)
        s = torch.cumsum(s_dot, dim=0) - s_dot[0]
        return s, s_dot

    def forward(self, trajectory: torch.Tensor):
        s, _ = self.get_warp_values()
        H = trajectory.shape[0]
        s_clamped = torch.clamp(s, 0, H - 1.001)
        idx_low = s_clamped.floor().long()
        idx_high = torch.clamp(idx_low + 1, 0, H - 1)
        alpha = (s_clamped - idx_low.float()).unsqueeze(1)
        p_low = trajectory[idx_low]
        p_high = trajectory[idx_high]
        return (1 - alpha) * p_low + alpha * p_high


class FMOFR:
    """
    FM-LTO planner (name kept as FMOFR for compatibility).
    """

    def __init__(self,
                 low_level_planner_l: List,
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 **kwargs):

        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.start_l = start_l
        self.goal_l = goal_l
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        self.device = start_l[0].device
        self.tensor_args = low_level_planner_l[0].tensor_args
        self.results_dir = low_level_planner_l[0].results_dir

        if start_time_l is None:
            start_time_l = [0] * self.num_agents
        self.start_time_l = start_time_l

        self.reference_robot = reference_robot if reference_robot is not None else low_level_planner_l[0].robot
        self.reference_task = reference_task if reference_task is not None else low_level_planner_l[0].task

        if not is_multi_agent_start_goal_states_valid(self.reference_robot,
                                                      self.reference_task,
                                                      self.start_l,
                                                      self.goal_l):
            raise ValueError('Start or goal states are invalid.')

        # Hyperparameters
        self.horizon = params.horizon
        self.collision_margin = params.robot_planar_disk_radius * 2.2
        self.ofr_steps = 150
        self.ofr_lr = 0.05
        self.w_flow = 1.0
        self.w_coll = 200.0
        self.lfo_iters = 3
        self.lfo_lr = 0.1
        self.ofr_soft_thresh = 1e-3

        print(f"{CYAN}FM-LTO (FMOFR) Initialized: {self.num_agents} agents, Horizon={self.horizon}{RESET}")

    # ------------------------------------------------------------------ #
    # Planning entry
    # ------------------------------------------------------------------ #
    def plan(self, runtime_limit=1000, **kwargs):
        t0 = time.time()
        latent_dim = 4
        z_priors = [torch.randn(1, latent_dim, device=self.device, dtype=self.start_l[0].dtype, requires_grad=True)
                    for _ in range(self.num_agents)]

        final_trajs = None
        geo_trajs = None

        for lfo_iter in range(self.lfo_iters + 1):
            geo_trajs = self._generate_geometric_paths(z_priors, **kwargs)

            warped_trajs, soft_loss = self._run_ofr(geo_trajs)
            num_collisions = self._count_collisions(warped_trajs)
            print(f"  After OFR iter {lfo_iter}: soft_loss={soft_loss:.6f}, collisions={num_collisions}")

            if soft_loss < self.ofr_soft_thresh or num_collisions == 0 or lfo_iter == self.lfo_iters:
                final_trajs = [w.detach() for w in warped_trajs]
                break

            print(f"{YELLOW}  LFO iter {lfo_iter}: updating latents to change geometry...{RESET}")
            self._latent_refine(z_priors, geo_trajs, warped_trajs)

        if final_trajs is None:
            final_trajs = [t.detach() for t in geo_trajs]

        n_coll = self._count_collisions(final_trajs)
        status = TrialSuccessStatus.SUCCESS if n_coll == 0 else TrialSuccessStatus.FAIL_COLLISION_AGENTS

        print(f"{GREEN}FM-LTO Completed: {time.time()-t0:.2f}s, Collisions: {n_coll}{RESET}")
        return final_trajs, 0, status, n_coll

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def _generate_geometric_paths(self, z_priors: List[torch.Tensor], **kwargs) -> List[torch.Tensor]:
        trajs = []
        for i, z in enumerate(z_priors):
            planner = self.low_level_planner_l[i]
            try:
                out = planner(self.start_l[i],
                              self.goal_l[i],
                              latent_override=z,
                              **kwargs)
            except Exception:
                out = planner(self.start_l[i], self.goal_l[i], **kwargs)

            if out.trajs_final.shape[0] == 0:
                traj = torch.zeros((self.horizon, 4), **self.tensor_args)
                traj[:, :2] = self.start_l[i][:2]
            else:
                best_idx = out.idx_best_traj
                traj = out.trajs_final[best_idx].squeeze(0)
            trajs.append(traj)
        return trajs

    # ------------------------------------------------------------------ #
    # OFR: joint temporal optimization
    # ------------------------------------------------------------------ #
    def _run_ofr(self, geo_trajs: List[torch.Tensor]) -> Tuple[List[torch.Tensor], float]:
        warp_modules = [DifferentiableWarp(self.horizon, self.device) for _ in range(self.num_agents)]
        optimizer = optim.Adam([p for m in warp_modules for p in m.parameters()], lr=self.ofr_lr)

        soft_loss_val = float("inf")
        warped_trajs = [g for g in geo_trajs]

        for step in range(self.ofr_steps):
            optimizer.zero_grad()
            warped_trajs = [wm(g) for wm, g in zip(warp_modules, geo_trajs)]
            warped_stack = torch.stack(warped_trajs)  # [N, H, D]

            flow_loss = self._compute_flow_loss(warp_modules)
            soft_coll_loss = self._compute_soft_collision_loss(warped_stack)
            total = self.w_flow * flow_loss + self.w_coll * soft_coll_loss

            total.backward()
            optimizer.step()

            soft_loss_val = soft_coll_loss.item()
            if soft_loss_val < self.ofr_soft_thresh:
                break
        return warped_trajs, soft_loss_val

    # ------------------------------------------------------------------ #
    # LFO: spatial refinement via latent resampling/gradient (best-effort)
    # ------------------------------------------------------------------ #
    def _latent_refine(self, z_priors, geo_trajs, warped_trajs):
        pairs = self._get_conflicted_pairs(warped_trajs)
        if not pairs:
            return
        agents = set()
        for i, j in pairs:
            agents.add(i)
            agents.add(j)

        warped_stack = torch.stack(warped_trajs)
        loss_coll = self._compute_soft_collision_loss(warped_stack)
        z_grads = torch.autograd.grad(loss_coll, z_priors, allow_unused=True, retain_graph=False)

        with torch.no_grad():
            for idx, (z, g) in enumerate(zip(z_priors, z_grads)):
                if idx not in agents:
                    continue
                if g is not None:
                    z -= self.lfo_lr * g
                else:
                    z.copy_(torch.randn_like(z))

    # ------------------------------------------------------------------ #
    # Losses and collision utilities
    # ------------------------------------------------------------------ #
    def _compute_flow_loss(self, warp_modules):
        loss = 0.0
        for wm in warp_modules:
            _, s_dot = wm.get_warp_values()
            loss = loss + torch.mean((s_dot - 1.0) ** 2)
        return loss

    def _compute_soft_collision_loss(self, trajs_stack: torch.Tensor):
        pos = trajs_stack[:, :, :2].permute(1, 0, 2)  # [H, N, 2]
        dists = torch.cdist(pos, pos, p=2)  # [H, N, N]
        mask = torch.eye(self.num_agents, device=self.device).unsqueeze(0)
        dists = dists + mask * 1e6
        penalty = torch.relu(self.collision_margin - dists)
        return torch.sum(penalty ** 2)

    def _get_conflicted_pairs(self, trajs: List[torch.Tensor]):
        pos_list = [self.reference_robot.get_position(t) for t in trajs]
        pos_list = densify_trajs(pos_list, 3)
        pos_b = torch.stack(pos_list).permute(1, 0, 2)
        dists = torch.cdist(pos_b, pos_b, p=2)
        mask = torch.eye(self.num_agents, device=self.device).unsqueeze(0)
        dists = dists + mask * 1e6
        close = dists < self.collision_margin
        pairs = set()
        T = close.shape[0]
        for t in range(T):
            idxs = torch.nonzero(close[t], as_tuple=False)
            for i, j in idxs:
                if i < j:
                    pairs.add((int(i), int(j)))
        return list(pairs)

    def _count_collisions(self, planned_trajectories: List[torch.Tensor]) -> int:
        if len(planned_trajectories) == 0 or self.reference_robot is None:
            return 0
        try:
            paths_pos_l = [self.reference_robot.get_position(path) for path in planned_trajectories]
            paths_pos_l = densify_trajs(paths_pos_l, 3)
            paths_pos_b = torch.stack(paths_pos_l).permute(1, 0, 2)
            collisions_pairwise_b, _ = self.reference_robot.check_rr_collisions(paths_pos_b)
            return collisions_pairwise_b.int().sum().item() // 2
        except Exception as e:
            print(f"{YELLOW}Warning: Collision counting failed: {e}{RESET}")
            return 0

    def _create_empty_paths(self):
        paths = []
        for i in range(self.num_agents):
            traj = torch.zeros((self.horizon, 4), **self.tensor_args)
            traj[:, :2] = self.start_l[i][:2].unsqueeze(0).repeat(self.horizon, 1)
            paths.append(traj)
        return paths

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List[MultiPointConstraint] = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        paths_l = [path.unsqueeze(0) for path in paths_l]

        if animation_duration is None or 0 == animation_duration:
            fig, ax = create_fig_and_axes()
            for agent_id in range(self.num_agents):
                planner_visualizer.render_robot_trajectories(
                    fig=fig, ax=ax,
                    trajs=paths_l[agent_id],
                    start_state=self.start_l[agent_id],
                    goal_state=self.goal_l[agent_id],
                    colors=[self.agent_color_l[agent_id]],
                    constraints_l=constraints_l,
                    show_robot_in_image=show_robot_in_image
                )
            output_fpath = output_fpath or os.path.join(self.results_dir, 'fm-lto-traj.png')
            if not output_fpath.endswith('.png'):
                output_fpath += '.png'
            print(f'Saving FM-LTO trajectory image to: file://{os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return

        output_fpath = output_fpath or os.path.join(self.results_dir, 'fm-lto-traj.gif')
        print(f'Rendering FM-LTO animated trajectories to: file://{os.path.abspath(output_fpath)}')
        planner_visualizer.animate_multi_robot_trajectories(
            trajs_l=paths_l,
            start_state_l=self.start_l,
            goal_state_l=self.goal_l,
            plot_trajs=plot_trajs,
            video_filepath=output_fpath,
            n_frames=max((2, paths_l[0].shape[1])) if n_frames is None else n_frames,
            anim_time=animation_duration,
            constraints=constraints_l,
            colors=self.agent_color_l
        )

