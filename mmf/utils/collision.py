"""
Collision detection utilities for motion planning.
"""
import torch
import numpy as np
from typing import Tuple, Optional

def calculate_ttc(pos1: torch.Tensor, pos2: torch.Tensor, 
                 vel1: torch.Tensor, vel2: torch.Tensor,
                 min_separation: float) -> torch.Tensor:
    """
    Calculate Time-to-Collision (TTC) between two agents using vectorized operations.
    
    Args:
        pos1: Position of first agent [batch_size, 2]
        pos2: Position of second agent [batch_size, 2]
        vel1: Velocity of first agent [batch_size, 2]
        vel2: Velocity of second agent [batch_size, 2]
        min_separation: Minimum required separation distance
        
    Returns:
        ttc: Time-to-collision for each pair [batch_size]. Returns -1 if no collision.
    """
    # Relative position and velocity
    rel_pos = pos1 - pos2  # [batch_size, 2]
    rel_vel = vel1 - vel2  # [batch_size, 2]
    
    # Current separation squared
    dist_sq = torch.sum(rel_pos * rel_pos, dim=1)  # [batch_size]
    
    # If already colliding, return 0
    immediate_collision = dist_sq <= min_separation**2
    
    # For TTC calculation: solve quadratic equation
    # ||p + vt|| = d, where p is relative position, v is relative velocity, d is min_separation
    # ||p + vt||^2 = d^2
    # (p + vt).(p + vt) = d^2
    # p.p + 2(p.v)t + (v.v)t^2 = d^2
    # (v.v)t^2 + 2(p.v)t + (p.p - d^2) = 0
    
    a = torch.sum(rel_vel * rel_vel, dim=1)  # [batch_size]
    b = 2 * torch.sum(rel_pos * rel_vel, dim=1)  # [batch_size]
    c = dist_sq - min_separation**2  # [batch_size]
    
    # Handle cases with zero relative velocity
    static_case = (a < 1e-10)
    moving_case = ~static_case
    
    ttc = torch.full_like(a, -1.0)  # Default: no collision
    
    # For static case: if already colliding, TTC = 0, else no collision
    ttc[static_case & immediate_collision] = 0.0
    
    # For moving case: solve quadratic equation
    discriminant = b*b - 4*a*c
    valid_quadratic = (discriminant >= 0) & moving_case
    
    if torch.any(valid_quadratic):
        # Get smaller root (earlier collision time)
        sqrt_discriminant = torch.sqrt(discriminant[valid_quadratic])
        t1 = (-b[valid_quadratic] - sqrt_discriminant) / (2*a[valid_quadratic])
        t2 = (-b[valid_quadratic] + sqrt_discriminant) / (2*a[valid_quadratic])
        
        # Valid TTC should be non-negative
        valid_t1 = t1 >= 0
        valid_t2 = t2 >= 0
        
        # Select earliest valid collision time
        ttc_temp = torch.full_like(t1, -1.0)
        both_valid = valid_t1 & valid_t2
        only_t1_valid = valid_t1 & ~valid_t2
        only_t2_valid = ~valid_t1 & valid_t2
        
        ttc_temp[both_valid] = t1[both_valid]  # Use earlier time if both valid
        ttc_temp[only_t1_valid] = t1[only_t1_valid]
        ttc_temp[only_t2_valid] = t2[only_t2_valid]
        
        # Update main ttc tensor
        ttc[valid_quadratic] = ttc_temp
    
    return ttc

def get_collision_point(pos1: torch.Tensor, pos2: torch.Tensor, 
                       vel1: torch.Tensor, vel2: torch.Tensor,
                       ttc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate collision points for pairs of agents given their TTC.
    
    Args:
        pos1, pos2: Start positions [batch_size, 2]
        vel1, vel2: Velocities [batch_size, 2]
        ttc: Time-to-collision [batch_size]
        
    Returns:
        collision_points1, collision_points2: Predicted positions at collision [batch_size, 2]
    """
    # Expand ttc for broadcasting
    ttc = ttc.unsqueeze(1)  # [batch_size, 1]
    
    # Calculate positions at collision time
    collision_points1 = pos1 + vel1 * ttc  # [batch_size, 2]
    collision_points2 = pos2 + vel2 * ttc  # [batch_size, 2]
    
    return collision_points1, collision_points2

def check_trajectory_collision(traj1: torch.Tensor, traj2: torch.Tensor, 
                             min_separation: float,
                             start_time1: int = 0,
                             start_time2: int = 0) -> Optional[dict]:
    """
    Check for collisions between two trajectories using TTC.
    
    Args:
        traj1, traj2: Position trajectories [T, 2]
        min_separation: Minimum required separation distance
        start_time1, start_time2: Start times for each trajectory
        
    Returns:
        dict with collision info if collision found, None otherwise
    """
    # Convert trajectories to velocity sequences
    vel1 = torch.zeros_like(traj1)
    vel2 = torch.zeros_like(traj2)
    
    vel1[:-1] = traj1[1:] - traj1[:-1]  # Forward difference
    vel2[:-1] = traj2[1:] - traj2[:-1]
    vel1[-1] = vel1[-2]  # Copy last velocity
    vel2[-1] = vel2[-2]
    
    # Adjust for different start times
    max_t = max(len(traj1) + start_time1, len(traj2) + start_time2)
    
    # Check each timestep where trajectories overlap
    for t in range(max_t):
        t1 = t - start_time1
        t2 = t - start_time2
        
        # Skip if timestep is outside either trajectory
        if t1 < 0 or t1 >= len(traj1) or t2 < 0 or t2 >= len(traj2):
            continue
        
        # Get current positions and velocities
        pos1 = traj1[t1].unsqueeze(0)  # Add batch dimension
        pos2 = traj2[t2].unsqueeze(0)
        v1 = vel1[t1].unsqueeze(0)
        v2 = vel2[t2].unsqueeze(0)
        
        # Calculate TTC
        ttc = calculate_ttc(pos1, pos2, v1, v2, min_separation)
        
        # If collision detected
        if ttc[0] >= 0 and ttc[0] < 1.0:  # Check within current timestep
            collision_t = t + ttc[0].item()
            collision_p1, collision_p2 = get_collision_point(pos1, pos2, v1, v2, ttc)
            
            return {
                'time': collision_t,
                'points': (collision_p1[0], collision_p2[0]),
                'ttc': ttc[0].item(),
                'separation': min_separation
            }
    
    return None  # No collision found
