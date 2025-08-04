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

    def __call__(self, flow_matching_model, input_dict, dataset, 
                 hard_conds=None, use_corrected_loss=None):
        """
        Compute flow matching loss with improved rectified flow support
        
        Args:
            flow_matching_model: The flow matching model
            input_dict: Dictionary containing trajectory data (train_batch_dict)
            dataset: Dataset instance
            hard_conds: Hard conditioning constraints (optional)
            use_corrected_loss: Whether to use rectified flow improvements (NEW)
            
        Returns:
            loss_dict: Dictionary with loss values (for compatibility with trainer)
            info: Dictionary with additional information
        """
        # Get trajectory data from input_dict
        # The trainer passes train_batch_dict which should contain 'traj_normalized' (FIXED)
        if 'traj_normalized' in input_dict:  # FIXED: use correct key name
            traj_data = input_dict['traj_normalized']
        else:
            # Debug: print available keys
            print(f"❌ Available keys in input_dict: {list(input_dict.keys())}")
            raise ValueError("No trajectory data found in input_dict")
        
        # Build context for conditioning (same as MMD)
        context = build_context(flow_matching_model, dataset, input_dict)
        
        # Get hard conditioning constraints if available
        if hard_conds is None and 'start_state' in input_dict and 'goal_state' in input_dict:
            # Create hard conditioning dict with time indices
            # 0 = start time, -1 or (horizon-1) = end time
            hard_conds = {
                0: input_dict['start_state'],  # Start state at t=0
                -1: input_dict['goal_state']   # Goal state at t=-1 (end)
            }
        
        # Compute flow matching loss using the model's loss function
        # IMPROVED: Support for rectified flow
        if use_corrected_loss is not None:
            # Override from parameter
            use_corrected = use_corrected_loss
        elif hasattr(self, 'use_corrected_loss'):
            # Use loss function's setting
            use_corrected = self.use_corrected_loss
        else:
            # Default to improved rectified flow
            use_corrected = True
            
        loss, info = flow_matching_model.loss(traj_data, context, hard_conds, use_corrected_loss=use_corrected)
        
        # Package loss for the training framework (trainer expects dict)
        loss_dict = {'flow_matching_loss': loss}
        
        return loss_dict, info 