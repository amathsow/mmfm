import os
import torch
from mmf.models import FlowMatchingModel
from mmf.models.diffusion_models.guides import GuideManagerTrajectoriesWithVelocity
from mmf.planners.single_agent.common import PlannerOutput
from mmf.planners.single_agent.single_agent_planner_base import SingleAgentPlanner
from mmd.common.experiences import PathExperience, PathBatchExperience
from mmf.trainer.train_loaders import get_model
from torch_robotics.torch_utils.torch_utils import freeze_torch_model_params
from torch_robotics.trajectory.metrics import compute_smoothness, compute_path_length


class MPDEnsemble(SingleAgentPlanner):
    """
    A class that allows repeated calls to the same model with different inputs.
    This class keeps track of constraints and feeds them to the flow matching model only when needed.
    """

    def __init__(self,
                 model_id: str,
                 planner_alg: str,
                 model_dir: str,
                 tensor_args: dict,
                 n_local_inference_noising_steps: int,
                 n_local_inference_denoising_steps: int,
                 **kwargs
                 ):
        super().__init__(model_id, planner_alg, **kwargs)
        self.model_dir = model_dir
        self.tensor_args = tensor_args
        self.n_local_inference_noising_steps = n_local_inference_noising_steps
        self.n_local_inference_denoising_steps = n_local_inference_denoising_steps

        # Load flow matching model
        self.model = get_model(
            model_class='FlowMatchingModel',
            tensor_args=tensor_args,
            **kwargs
        )
        
        # Try to load checkpoint if available
        checkpoint_path = os.path.join(model_dir, 'checkpoints', 'model_current_state_dict.pth')
        if os.path.exists(checkpoint_path):
            self.model.load_state_dict(
                torch.load(checkpoint_path, map_location=tensor_args['device'])
            )
            print(f"Loaded model checkpoint from {checkpoint_path}")
        else:
            print(f"Warning: No checkpoint found at {checkpoint_path}, using random initialization")
            
        self.model.eval()
        freeze_torch_model_params(self.model)
        self.model = torch.compile(self.model)

        # Set additional attributes expected by the planner interface
        self.robot = kwargs.get('robot')
        self.task = kwargs.get('task')

    def __call__(self, start_state_pos, goal_state_pos, constraints_l=None, experience: PathBatchExperience = None,
                 *args,
                 **kwargs):
        """
        Plan a trajectory from start to goal using flow matching
        
        Args:
            start_state_pos: Start state 
            goal_state_pos: Goal state
            constraints_l: List of constraints (optional)
            experience: Previous trajectory experience (optional)
            
        Returns:
            PlannerOutput with generated trajectories
        """
        # Create hard conditioning for start and goal states
        hard_conds = {
            0: start_state_pos,  # Start state at t=0
            -1: goal_state_pos   # Goal state at t=-1 (last timestep)
        }

        # Use experience if provided, otherwise generate from scratch
        if experience is None:
            # Generate trajectories from scratch
            trajs_final = self.model.run_inference(
                hard_conds=hard_conds,
                n_samples=kwargs.get('n_samples', 64),
                horizon=kwargs.get('horizon', 64),
                return_chain=False
            )
        else:
            # Refine existing trajectory
            trajs_final = self.model.run_local_inference(
                seed_trajectory_b=experience.trajs,
                n_denoising_steps=self.n_local_inference_denoising_steps,
                hard_conds=hard_conds,
                n_samples=experience.trajs.shape[0],
                return_chain=False
            )

        # Check for collisions and compute metrics
        if self.task is not None:
            trajs_coll_free, trajs_coll_free_idxs, trajs_coll, trajs_coll_idxs = (
                self.task.get_trajs_collision_and_free(trajs_final)
            )
        else:
            # If no task provided, assume all trajectories are collision-free
            trajs_coll_free = trajs_final
            trajs_coll_free_idxs = torch.arange(trajs_final.shape[0])
            trajs_coll = None
            trajs_coll_idxs = torch.tensor([])

        # Compute costs
        if trajs_coll_free is not None and len(trajs_coll_free) > 0:
            path_len_coll_free = compute_path_length(trajs_coll_free, self.robot.q_dim if self.robot else 2)
            smoothness_coll_free = compute_smoothness(trajs_coll_free, self.robot) if self.robot else torch.zeros(len(trajs_coll_free))
        else:
            path_len_coll_free = torch.zeros(0, **self.tensor_args)
            smoothness_coll_free = torch.zeros(0, **self.tensor_args)

        if trajs_coll is not None and len(trajs_coll) > 0:
            path_len_coll = compute_path_length(trajs_coll, self.robot.q_dim if self.robot else 2)
            smoothness_coll = compute_smoothness(trajs_coll, self.robot) if self.robot else torch.zeros(len(trajs_coll))
        else:
            path_len_coll = torch.zeros(0, **self.tensor_args)
            smoothness_coll = torch.zeros(0, **self.tensor_args)

        # Get the best trajectory from the batch
        if len(path_len_coll_free) > 0:
            idx_best_traj = torch.argmin(path_len_coll_free)
            best_traj = trajs_coll_free[idx_best_traj]
            
            # Check if there are any collisions in the best trajectory
            if self.task and self.task.is_collision(best_traj):
                best_traj = None
        else:
            idx_best_traj = None
            best_traj = None

        planner_output = PlannerOutput(
            trajs_final=trajs_final,
            trajs_final_coll_free=trajs_coll_free,
            trajs_final_coll_free_idxs=trajs_coll_free_idxs,
            trajs_final_coll=trajs_coll,
            trajs_final_coll_idxs=trajs_coll_idxs,
            path_len_coll_free=path_len_coll_free,
            smoothness_coll_free=smoothness_coll_free,
            path_len_coll=path_len_coll,
            smoothness_coll=smoothness_coll,
            best_traj=best_traj,
            idx_best_traj=idx_best_traj,
            t_total=0.0
        )
        return planner_output 