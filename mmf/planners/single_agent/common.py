"""
Common classes and utilities for single agent planners
"""

import torch
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, List, Dict, Any


class SingleAgentPlanner(ABC):
    """
    Abstract base class for single agent planners
    """
    
    @abstractmethod
    def __call__(self, start_state_pos: torch.Tensor, goal_state_pos: torch.Tensor, 
                 constraints_l=None, experience=None, *args, **kwargs) -> 'PlannerOutput':
        """
        Plan a trajectory from start to goal
        
        Args:
            start_state_pos: Start state position
            goal_state_pos: Goal state position
            constraints_l: List of constraints (optional)
            experience: Previous trajectory experience (optional)
            
        Returns:
            PlannerOutput with generated trajectories
        """
        pass


@dataclass
class PlannerOutput:
    """
    Output structure for single agent planners
    
    Contains generated trajectories, collision information, and metrics
    """
    
    # Generated trajectories
    trajs_final: torch.Tensor = None  # [n_samples, horizon, state_dim]
    trajs_final_coll_free: torch.Tensor = None  # [n_coll_free, horizon, state_dim]
    trajs_final_coll_free_idxs: torch.Tensor = None  # [n_coll_free]
    trajs_final_free_idxs: torch.Tensor = None  # [n_coll_free] - alias for CBS compatibility
    trajs_final_coll: torch.Tensor = None  # [n_coll, horizon, state_dim]
    trajs_final_coll_idxs: torch.Tensor = None  # [n_coll]
    
    # Metrics for collision-free trajectories
    path_len_coll_free: torch.Tensor = None  # [n_coll_free]
    smoothness_coll_free: torch.Tensor = None  # [n_coll_free]
    
    # Metrics for collision trajectories
    path_len_coll: torch.Tensor = None  # [n_coll]
    smoothness_coll: torch.Tensor = None  # [n_coll]
    
    # Best trajectory
    best_traj: torch.Tensor = None  # [horizon, state_dim]
    idx_best_traj: Optional[int] = None
    
    # Timing
    t_total: float = 0.0
    
    # Additional metrics
    success_rate: float = 0.0
    collision_rate: float = 0.0
    
    # Debugging information
    debug_info: Dict[str, Any] = None
    
    def __post_init__(self):
        """Initialize default values"""
        if self.debug_info is None:
            self.debug_info = {}
    
    def get_best_trajectory(self) -> Optional[torch.Tensor]:
        """Get the best trajectory if available"""
        return self.best_traj
    
    def get_collision_free_trajectories(self) -> Optional[torch.Tensor]:
        """Get collision-free trajectories"""
        return self.trajs_final_coll_free
    
    def get_success_rate(self) -> float:
        """Calculate success rate based on collision-free trajectories"""
        if self.trajs_final is None:
            return 0.0
        
        total_trajs = self.trajs_final.shape[0]
        if total_trajs == 0:
            return 0.0
        
        coll_free_count = 0 if self.trajs_final_coll_free is None else self.trajs_final_coll_free.shape[0]
        return coll_free_count / total_trajs
    
    def get_collision_rate(self) -> float:
        """Calculate collision rate"""
        return 1.0 - self.get_success_rate()
    
    def __str__(self):
        """String representation"""
        if self.trajs_final is None:
            return "PlannerOutput(empty)"
        
        total_trajs = self.trajs_final.shape[0]
        coll_free_count = 0 if self.trajs_final_coll_free is None else self.trajs_final_coll_free.shape[0]
        coll_count = 0 if self.trajs_final_coll is None else self.trajs_final_coll.shape[0]
        
        return f"""PlannerOutput(
    Total trajectories: {total_trajs}
    Collision-free: {coll_free_count}
    Collisions: {coll_count}
    Success rate: {self.get_success_rate():.1%}
    Best trajectory: {'Available' if self.best_traj is not None else 'None'}
    Planning time: {self.t_total:.3f}s
)""" 