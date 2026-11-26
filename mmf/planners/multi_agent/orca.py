"""
ORCA baseline (Optimal Reciprocal Collision Avoidance).

A purely reactive, decentralised coordinator: each robot steers toward its goal
with a preferred velocity and the ORCA solver returns a collision-free velocity
that each robot executes. There is no generative prior and no trajectory
optimisation, which is what makes it the reactive counterpart to GLIDE.

Collision counting, the success threshold and the returned trajectory format
follow GLIDEPlanner exactly so that the two are directly comparable.

Uses the reference implementation (Python-RVO2 / pyrvo2) rather than a
re-implementation, so the baseline is the algorithm as its authors wrote it.
Static obstacles are registered with the simulator as polygons taken from the
environment, so ORCA avoids them natively.
"""
import os
import time
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes

from mmf.common.experiments import TrialSuccessStatus

CYAN = '\033[96m'
YELLOW = '\033[93m'
RESET = '\033[0m'


class ORCAPlanner:
    """Reactive multi-robot coordinator using ORCA."""

    def __init__(self, low_level_planner_l: List, start_state_pos_l: List[torch.Tensor],
                 goal_state_pos_l: List[torch.Tensor], start_time_l=None,
                 reference_robot=None, reference_task=None, **kwargs):
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_state_pos_l)
        self.start_state_pos_l = start_state_pos_l
        self.goal_state_pos_l = goal_state_pos_l

        self.reference_robot = reference_robot if reference_robot is not None \
            else low_level_planner_l[0].robot
        self.reference_task = reference_task if reference_task is not None \
            else low_level_planner_l[0].task

        self.tensor_args = low_level_planner_l[0].tensor_args
        self.horizon = low_level_planner_l[0].n_support_points
        self.dt = low_level_planner_l[0].dt

        # Robot geometry, matched to GLIDE's definitions.
        self.robot_radius = float(getattr(self.reference_robot, 'radius', 0.05))
        self.collision_radius = 2.0 * self.robot_radius + 0.02

        # ORCA parameters. neighbor_dist and time_horizon are the standard
        # look-ahead settings; max_speed matches GLIDE's velocity bound so the
        # two coordinators are limited equally.
        self.neighbor_dist = float(kwargs.get('orca_neighbor_dist', 1.0))
        self.max_neighbors = int(kwargs.get('orca_max_neighbors', 10))
        self.time_horizon = float(kwargs.get('orca_time_horizon', 2.0))
        self.time_horizon_obst = float(kwargs.get('orca_time_horizon_obst', 1.0))
        self.max_speed = float(kwargs.get('orca_max_speed', 0.64))

        self.goal_tolerance = self.robot_radius
        self.planning_time = 0.0
        self.fm_query_time = 0.0  # no prior; kept for interface compatibility

        self.results_dir = low_level_planner_l[0].results_dir
        self.agent_color_l = plt.cm.get_cmap('tab20')(
            torch.linspace(0, 1, self.num_agents))

    def _count_collisions(self, paths_l):
        """Inter-robot collisions over the executed trajectories."""
        if len(paths_l) < 2:
            return 0
        pos = torch.stack([p[:, :2] for p in paths_l])  # [N, T, 2]
        n, t, _ = pos.shape
        count = 0
        for a in range(n):
            for b in range(a + 1, n):
                d = torch.norm(pos[a] - pos[b], dim=1)
                count += int((d < 2.0 * self.robot_radius).any().item())
        return count

    def plan(self, runtime_limit: float = 900, **kwargs):
        import rvo2

        start_time = time.time()
        t_planning_start = time.time()

        starts = torch.stack([s.clone() for s in self.start_state_pos_l]).to(**self.tensor_args)
        goals = torch.stack([g.clone() for g in self.goal_state_pos_l]).to(**self.tensor_args)

        print(f"{CYAN}=== ORCA (reactive baseline) ==={RESET}")
        print(f"Agents: {self.num_agents}, Horizon: {self.horizon}, dt={self.dt:.3f}s")

        sim = rvo2.PyRVOSimulator(
            self.dt, self.neighbor_dist, self.max_neighbors,
            self.time_horizon, self.time_horizon_obst,
            self.robot_radius, self.max_speed)

        # Register static obstacles so ORCA avoids them natively.
        n_obst = 0
        try:
            for poly in self._obstacle_polygons():
                sim.addObstacle(poly)
                n_obst += 1
            if n_obst:
                sim.processObstacles()
        except Exception as e:
            print(f"  {YELLOW}Could not register obstacles with ORCA ({e}){RESET}")
        print(f"  Static obstacles registered: {n_obst}")

        starts_np = starts.detach().cpu().numpy()
        goals_np = goals.detach().cpu().numpy()
        agent_ids = [sim.addAgent((float(starts_np[i, 0]), float(starts_np[i, 1])))
                     for i in range(self.num_agents)]

        max_steps = self.horizon
        trajectories = torch.zeros((self.num_agents, max_steps, 4), **self.tensor_args)

        actual_steps = 0
        for step in range(max_steps):
            if time.time() - start_time > runtime_limit:
                print(f"  {YELLOW}Runtime limit reached at step {step}{RESET}")
                break

            for i, aid in enumerate(agent_ids):
                p = np.array(sim.getAgentPosition(aid))
                v = np.array(sim.getAgentVelocity(aid))
                trajectories[i, step, :2] = torch.as_tensor(p, **self.tensor_args)
                trajectories[i, step, 2:] = torch.as_tensor(v, **self.tensor_args)

                # Preferred velocity: straight at the goal, capped at max speed.
                to_goal = goals_np[i] - p
                dist = float(np.linalg.norm(to_goal))
                if dist < self.goal_tolerance:
                    sim.setAgentPrefVelocity(aid, (0.0, 0.0))
                else:
                    speed = min(self.max_speed, dist / self.dt)
                    pref = to_goal / dist * speed
                    sim.setAgentPrefVelocity(aid, (float(pref[0]), float(pref[1])))

            actual_steps = step + 1
            sim.doStep()

            positions = np.array([sim.getAgentPosition(a) for a in agent_ids])
            if np.all(np.linalg.norm(positions - goals_np, axis=1) < self.goal_tolerance):
                for i, aid in enumerate(agent_ids):
                    trajectories[i, step, :2] = torch.as_tensor(
                        np.array(sim.getAgentPosition(aid)), **self.tensor_args)
                break

        self.planning_time = time.time() - t_planning_start
        trajectories = trajectories[:, :actual_steps, :]
        paths_l = [trajectories[i] for i in range(self.num_agents)]

        print(f"  Simulation completed in {actual_steps} steps (base: {self.horizon})")
        print(f"Total time: {time.time() - start_time:.2f}s")

        num_collisions = self._count_collisions(paths_l)
        print(f"Collisions in solution: {num_collisions}")

        final_positions = trajectories[:, -1, :2]
        final_dists = torch.norm(final_positions - goals, dim=1)
        success_threshold = self.collision_radius
        num_at_goal = int((final_dists < success_threshold).sum().item())
        all_at_goal = num_at_goal == self.num_agents
        print(f"Success threshold: {success_threshold:.3f}, "
              f"Agents at goal: {num_at_goal}/{self.num_agents}")

        if num_collisions > 0:
            status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
        elif all_at_goal:
            status = TrialSuccessStatus.SUCCESS
        else:
            print(f"  {YELLOW}Warning: {self.num_agents - num_at_goal} agents "
                  f"didn't reach goal within horizon{RESET}")
            status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT

        return paths_l, 0, status, num_collisions

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l=None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None,
                     plot_trajs=True, show_robot_in_image=True):
        """Render agent paths for visualization (same contract as GLIDEPlanner)."""
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        paths_l = [path.unsqueeze(0) for path in paths_l]

        if animation_duration is None or animation_duration == 0:
            fig, ax = create_fig_and_axes()
            for agent_id in range(self.num_agents):
                planner_visualizer.render_robot_trajectories(
                    fig=fig, ax=ax,
                    trajs=paths_l[agent_id],
                    start_state=self.start_state_pos_l[agent_id],
                    goal_state=self.goal_state_pos_l[agent_id],
                    colors=[self.agent_color_l[agent_id]],
                    constraints_l=constraints_l,
                    show_robot_in_image=show_robot_in_image
                )
            if output_fpath is None:
                output_fpath = os.path.abspath(
                    os.path.join(self.results_dir, 'robot-traj.png'))
            if output_fpath[-4:] != '.png':
                output_fpath += '.png'
            print(f'Saving image to: file://{output_fpath}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return

        base_file_name = Path(os.path.basename(__file__)).stem
        if output_fpath is None:
            output_fpath = os.path.abspath(
                os.path.join(self.results_dir, f'{base_file_name}-robot-traj.gif'))

        print(f'Rendering paths and saving to: file://{os.path.abspath(output_fpath)}')
        planner_visualizer.animate_multi_robot_trajectories(
            trajs_l=paths_l,
            start_state_l=self.start_state_pos_l,
            goal_state_l=self.goal_state_pos_l,
            plot_trajs=plot_trajs,
            video_filepath=output_fpath,
            n_frames=max((2, paths_l[0].shape[1])) if n_frames is None else n_frames,
            anim_time=animation_duration,
            constraints=constraints_l,
            colors=self.agent_color_l
        )

    def _obstacle_polygons(self):
        """
        Axis-aligned polygons for the environment's static obstacles, inflated
        by nothing (ORCA accounts for the robot radius itself).

        Returns a list of vertex lists in counter-clockwise order, which is what
        RVO2 expects for obstacles that agents must stay outside of.
        """
        polys = []
        env = self.reference_task.env
        for field in getattr(env, 'obj_fixed_list', []) or []:
            for prim in getattr(field, 'fields', []) or []:
                centers = getattr(prim, 'centers', None)
                sizes = getattr(prim, 'sizes', None)
                if centers is None or sizes is None:
                    continue
                c = centers.detach().cpu().numpy()
                s = sizes.detach().cpu().numpy()
                for k in range(c.shape[0]):
                    cx, cy = float(c[k, 0]), float(c[k, 1])
                    hx, hy = float(s[k, 0]) / 2.0, float(s[k, 1]) / 2.0
                    polys.append([(cx - hx, cy - hy), (cx + hx, cy - hy),
                                  (cx + hx, cy + hy), (cx - hx, cy + hy)])
        return polys
