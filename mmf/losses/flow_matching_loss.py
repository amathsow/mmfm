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

    @staticmethod
    def loss_fn(flow_matching_model, input_dict, dataset, step=None, use_corrected_loss=None):
        """
        Loss function for training flow matching-based generative models.
        
        Args:
            flow_matching_model: The flow matching model to train
            input_dict: Dictionary containing trajectory data and context
            dataset: Dataset object containing normalization and field information
            step: Current training step (optional)
            use_corrected_loss: Override for using corrected loss (None = use model default)
            
        Returns:
            loss_dict: Dictionary with loss values
            info: Additional information for logging
        """
        # Get trajectory data from input_dict
        # Our dataset returns: {'trajectory': ..., 'start_state': ..., 'goal_state': ...}
        if 'trajectory' in input_dict:
            traj_data = input_dict['trajectory']
        else:
            raise ValueError("No trajectory data found in input_dict")
        
        # Build context for conditioning (same as MMD)
        context = build_context(flow_matching_model, dataset, input_dict)
        
        # Get hard conditioning constraints if available
        hard_conds = {}
        if 'start_state' in input_dict and 'goal_state' in input_dict:
            hard_conds = {
                'start_state': input_dict['start_state'],
                'goal_state': input_dict['goal_state']
            }
        
        # Compute flow matching loss using the model's loss function
        # Determine which loss implementation to use
        if use_corrected_loss is not None:
            # Override from parameter
            use_corrected = use_corrected_loss
        elif hasattr(flow_matching_model, 'use_corrected_loss'):
            # Use model's setting
            use_corrected = flow_matching_model.use_corrected_loss
        else:
            # Default to corrected loss
            use_corrected = True
            
        loss, info = flow_matching_model.loss(traj_data, context, hard_conds, use_corrected_loss=use_corrected)
        
        # Package loss for the training framework
        loss_dict = {'flow_matching_loss': loss}
        
        return loss_dict, info 