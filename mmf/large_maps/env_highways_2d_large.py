"""
EnvHighways2DLarge — 2× scaled version of EnvHighways2D.

Map: [-2, -2] to [2, 2]  (vs. [-1,-1] to [1,1] in the original)
All obstacle centres, sizes, waypoints and region radii are scaled by 2.
"""
import numpy as np
import torch
from typing import List

from torch_robotics.environments.env_base import EnvBase
from torch_robotics.environments.primitives import ObjectField, MultiSphereField, MultiBoxField
from torch_robotics.torch_utils.torch_utils import DEFAULT_TENSOR_ARGS
from torch_robotics.visualizers.planning_visualizer import create_fig_and_axes
from mmd.common.trajectory_utils import densify_trajs


class EnvHighways2DLarge(EnvBase):

    def __init__(self,
                 name='EnvHighways2DLarge',
                 tensor_args=None,
                 precompute_sdf_obj_fixed=True,
                 sdf_cell_size=0.01,
                 **kwargs):

        # Original centres × 2, original sizes × 2
        obj_list = [
            MultiSphereField(
                np.array([]),
                np.array([]),
                tensor_args=tensor_args
            ),
            MultiBoxField(
                np.array([
                    [ 0.0,   0.0],
                    [ 0.0,   1.75],
                    [ 0.0,  -1.75],
                    [ 1.75,  0.0],
                    [-1.75,  0.0],
                    [ 1.75,  1.75],
                    [ 1.75, -1.75],
                    [-1.75,  1.75],
                    [-1.75, -1.75],
                ]),
                np.array([
                    [1.0, 1.0],
                    [1.0, 0.5],
                    [1.0, 0.5],
                    [0.5, 1.0],
                    [0.5, 1.0],
                    [0.5, 0.5],
                    [0.5, 0.5],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ]),
                tensor_args=tensor_args
            ),
        ]

        super().__init__(
            name=name,
            limits=torch.tensor([[-2, -2], [2, 2]], **tensor_args),
            obj_fixed_list=[ObjectField(obj_list, 'highways2d_large')],
            precompute_sdf_obj_fixed=precompute_sdf_obj_fixed,
            sdf_cell_size=sdf_cell_size,
            tensor_args=tensor_args,
            **kwargs
        )
        # Reuse a model trained on the 1x map: divide positions by this
        # factor before the model, multiply outputs back afterwards.
        self.model_coord_scale = 2.0

    def get_rrt_connect_params(self, robot=None):
        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            return dict(n_iters=500, step_size=0.02, n_radius=0.1,
                        n_pre_samples=50000, max_time=50)
        raise NotImplementedError

    def is_start_goal_valid_for_data_gen(self, robot, start_pos, goal_pos):
        if torch.linalg.norm(start_pos - goal_pos) > 1.2:   # 0.6 × 2
            return False
        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            start_region_centers = torch.tensor([
                [ 1.6,  1.0],
                [-1.0,  1.6],
                [-1.6, -1.0],
                [ 1.0, -1.6],
            ], **self.tensor_args)
            goal_region_centers = torch.tensor([
                [ 1.6, -1.0],
                [ 1.0,  1.6],
                [-1.6,  1.0],
                [-1.0, -1.6],
            ], **self.tensor_args)
            r = 0.30   # 0.15 × 2
            return (
                torch.any(torch.norm(start_region_centers - start_pos, dim=-1) < r).item() and
                torch.any(torch.norm(goal_region_centers  - goal_pos,  dim=-1) < r).item()
            )

    def get_skill_pos_seq_l(self, robot=None, start_pos=None, goal_pos=None) -> List[torch.Tensor]:
        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            # Quadrant midpoints scaled ×2
            ordered_waypoints = torch.tensor([
                [-1.0, -1.0],
                [ 1.0, -1.0],
                [ 1.0,  1.0],
                [-1.0,  1.0],
            ], **self.tensor_args)

            start_pos = start_pos.unsqueeze(0)
            wp = ordered_waypoints.unsqueeze(1)
            closest_start = torch.argmin(torch.norm(wp - start_pos, dim=-1), dim=0).item()

            goal_pos = goal_pos.unsqueeze(0)
            closest_goal = torch.argmin(torch.norm(wp - goal_pos, dim=-1), dim=0).item()

            seq = [ordered_waypoints[closest_start]]
            idx = closest_start
            if idx == closest_goal:
                idx = (idx + 1) % len(ordered_waypoints)
            while idx != closest_goal:
                idx = (idx + 1) % len(ordered_waypoints)
                seq.append(ordered_waypoints[idx])

            skill_l = [torch.stack(seq)]
            skill_l = densify_trajs(skill_l, n_points_interp=10)
            skill_l = [skill_l[0][4:-4]]
            skill_l += [skill_l[i] + torch.randn_like(skill_l[i]) * 0.02
                        for i in range(len(skill_l))]
            return skill_l
        raise NotImplementedError

    def compute_traj_data_adherence(self, path: torch.Tensor):
        vectors = path[:, :]
        norms = torch.norm(vectors, dim=1, keepdim=True)
        vectors_normalized = vectors / norms
        vec1 = vectors_normalized[:-1]
        vec2 = vectors_normalized[1:]
        cross = vec1[:, 0] * vec2[:, 1] - vec1[:, 1] * vec2[:, 0]
        return 1 if torch.sum(cross) > 0 else 0


if __name__ == '__main__':
    from matplotlib import pyplot as plt
    env = EnvHighways2DLarge(
        precompute_sdf_obj_fixed=True,
        sdf_cell_size=0.01,
        tensor_args=DEFAULT_TENSOR_ARGS
    )
    fig, ax = create_fig_and_axes(env.dim)
    env.render(ax)
    plt.show()
