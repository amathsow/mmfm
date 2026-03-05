"""
Parameters for MMF (Flow Matching) experiments.
"""

class MMFParams:
    # General parameters
    robot_planar_disk_radius = 0.05  
    use_guide_on_extra_objects_only = False
    n_samples = 64 
    horizon = 64  # Number of steps in the trajectory.
    n_flow_steps = 25  # Number of ODE integration steps
    
    
    n_guide_steps = 20 # Number of gradient ascent steps per ODE integration step
    start_guide_fraction = 0.5  # When to start applying guidance (0.0=start, 1.0=end)
      
    trajectory_duration = 5.0  
    device = 'cuda'
    debug = False
    seed = 18
    # ODE Integration Methods:
    # Novel: 'kar' (Kinematically-Anchored Residual) - FASTEST, exploits physics prior
    # Standard: 'euler' (fast), 'rk4' (accurate), 'rkf45' (high accuracy)
    # torchdiffeq (requires: pip install torchdiffeq): 'dopri5', 'dopri8', 'adaptive_heun', 'bosh3'
    sampling_method = 'kar'  # RECOMMENDED: 'kar' for fastest inference with physics prior
    clip_vector_field_magnitude = None  # Set to float (e.g., 10.0) for numerical stability if needed
    
    # KAR (Kinematically-Anchored Residual) parameters
    # With the OT-FM prior (x̂₁ = x + (1−s)·v_θ), residuals in free space are ≈0.
    # Only near obstacles does ‖v_r‖ spike as the OT prediction drifts.
    kar_dt_min_factor = 1.0       # Fine steps near obstacles (1× base dt)
    kar_dt_max_factor = 6.0       # Large free-space steps (6× base dt)
    kar_residual_threshold = 0.15 # Residual above this → use fine steps
    kar_skip_threshold = 0.02     # Skip NN entirely below this (OT prediction fresh)
    
    # torchdiffeq-specific parameters (only used with dopri5/dopri8/adaptive_heun/bosh3)
    torchdiffeq_rtol = 1e-5  # Relative tolerance for adaptive solvers
    torchdiffeq_atol = 1e-7  # Absolute tolerance for adaptive solvers
    results_dir = 'results/'
    trained_models_dir = 'mmf_trained_models/'
    
    use_guidance= True
    

    
    # Cost weights  used for guidance
    weight_grad_cost_collision = 2e-2
    weight_grad_cost_smoothness = 8e-2
    weight_grad_cost_constraints = 2e-1
    weight_grad_cost_soft_constraints = 2e-2

    

    # Multi-agent planning parameters
    vertex_constraint_radius = robot_planar_disk_radius * 2.4  
    factor_num_interpolated_points_for_collision = 1.5 
    
   
    


    # Evaluation parameters
    runtime_limit = 150  # 1 minute.
    data_adherence_linear_deviation_fraction = 0.1  # Points closer to start-goal line than fraction * length adhere.
    
    low_level_choose_path_from_batch_strategy = 'least_collisions' ## least_costs
    