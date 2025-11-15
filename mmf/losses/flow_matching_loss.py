"""
Flow Matching Loss for Trajectory Generation
Adapted from MMD's diffusion loss approach
"""
import torch
from mmf.models.flow_matching.flow_matching_model import build_context


class FlowMatchingLoss:
    """
    Flow matching loss function for training trajectory generation models.
    
    This implements the conditional flow matching objective which learns
    a vector field that transforms noise to data distribution.
    """

    def __init__(self, use_corrected_loss=True):
        """
        Args:
            use_corrected_loss: Whether to use the enhanced corrected loss implementation
        """
        self.use_corrected_loss = use_corrected_loss
        self.loss_fn = self.__call__

    def __call__(self, flow_matching_model, input_dict, dataset, hard_conds=None, current_step=None, total_steps=None):
        """
        Compute flow matching loss with curriculum learning support
        
        Args:
            flow_matching_model: The flow matching model
            input_dict: Dictionary containing trajectory data (train_batch_dict)
            dataset: Dataset object for normalization/metadata
            hard_conds: Hard conditioning constraints (optional)
            current_step: Current training step (for curriculum)
            total_steps: Total training steps (for curriculum)
            
        Returns:
            loss_dict: Dictionary with loss values
            info: Additional loss information
        """
        # Get trajectory data from input_dict
        if 'traj_normalized' in input_dict:
            traj_data = input_dict['traj_normalized']
        else:
            raise ValueError("No 'traj_normalized' found in input_dict")
        
        # Build context for conditioning (same as MMD)
        context = build_context(flow_matching_model, dataset, input_dict)
        
        # Create input dict for the model's loss function
        model_input_dict = {
            'traj_normalized': traj_data
        }
        if context is not None:
            model_input_dict.update(context)
        if hard_conds is not None:
            model_input_dict['hard_conds'] = hard_conds
        # Pass curriculum parameters
        if current_step is not None:
            model_input_dict['current_step'] = current_step
        if total_steps is not None:
            model_input_dict['total_steps'] = total_steps
            
        # Call model.loss with curriculum parameters
        loss, info = flow_matching_model.loss(model_input_dict, dataset)
        
        # Package loss for the training framework (trainer expects dict)
        loss_dict = {'flow_matching_loss': loss}
        
        return loss_dict, info
