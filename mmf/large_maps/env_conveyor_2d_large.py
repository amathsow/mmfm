"""
EnvConveyor2DLarge — 2× scaled version of EnvConveyor2D.

Map: [-2, -2] to [2, 2]  (vs. [-1,-1] to [1,1] in the original)
All obstacle centres, sizes, and waypoints are scaled by 2.
"""
import numpy as np
import torch
from typing import List

from torch_robotics.environments.env_base import EnvBase
from torch_robotics.environments.primitives import ObjectField, MultiSphereField, MultiBoxField
from torch_robotics.torch_utils.torch_utils import DEFAULT_TENSOR_ARGS
from torch_robotics.visualizers.planning_visualizer import create_fig_and_axes


class EnvConveyor2DLarge(EnvBase):

    def __init__(self,
                 name='EnvConveyor2DLarge',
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
                    [0,    0.0],
                    [0,    0.7],
                    [0,   -0.7],
                ]),
                np.array([
                    [1.6, 0.2],
                    [2.0, 0.2],
                    [2.0, 0.2],
                ]),
                tensor_args=tensor_args
            ),
        ]

        super().__init__(
            name=name,
            limits=torch.tensor([[-2, -2], [2, 2]], **tensor_args),
            obj_fixed_list=[ObjectField(obj_list, 'conveyor2d_large')],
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
            return dict(n_iters=10000, step_size=0.02, n_radius=0.1,
                        n_pre_samples=50000, max_time=50)
        raise NotImplementedError

    def get_skill_pos_seq_l(self, robot=None, start_pos=None, goal_pos=None) -> List[torch.Tensor]:
        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            # Scaled from original (×2)
            skill0 = torch.stack([
                torch.lerp(torch.tensor([-1.2, -0.4], **self.tensor_args),
                           torch.tensor([ 1.2, -0.4], **self.tensor_args), a)
                for a in torch.linspace(0, 1, 30, **self.tensor_args)
            ])
            skill1 = torch.stack([
                torch.lerp(torch.tensor([ 1.2,  0.4], **self.tensor_args),
                           torch.tensor([-1.2,  0.4], **self.tensor_args), a)
                for a in torch.linspace(0, 1, 30, **self.tensor_args)
            ])
            return [skill0, skill1]
        raise NotImplementedError

    def compute_traj_data_adherence(self, path: torch.Tensor):
        # Waypoints scaled ×2 from original
        t_top    = torch.tensor([-3, -2, -1], **self.tensor_args)
        t_bottom = torch.tensor([-3, -2, -1], **self.tensor_args)
        q_top    = torch.tensor([[ 1.2,  0.4], [0.0,  0.4], [-1.2,  0.4]], **self.tensor_args)
        q_bottom = torch.tensor([[-1.2, -0.4], [0.0, -0.4], [ 1.2, -0.4]], **self.tensor_args)
        for t in range(path.shape[0]):
            ix_top = torch.argmin(t_top)
            if torch.norm(path[t] - q_top[ix_top]) < 0.4:
                t_top[ix_top] = t
            ix_bot = torch.argmin(t_bottom)
            if torch.norm(path[t] - q_bottom[ix_bot]) < 0.4:
                t_bottom[ix_bot] = t
        return 1 if (torch.all(t_top != -1) or torch.all(t_bottom != -1)) else 0


if __name__ == '__main__':
    from matplotlib import pyplot as plt
    env = EnvConveyor2DLarge(
        precompute_sdf_obj_fixed=True,
        sdf_cell_size=0.01,
        tensor_args=DEFAULT_TENSOR_ARGS
    )
    fig, ax = create_fig_and_axes(env.dim)
    env.render(ax)
    plt.show()
