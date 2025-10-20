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
    n_guide_steps = 0   # Disable iterative guidance for FM
    # Standardize name used across codebase
    start_guide_fraction = 0.8  # Same as MMD  
    trajectory_duration = 5.0  # Same as MMD
    device = 'cuda'
    debug = True
    seed = 18
    sampling_method = 'rkf45'
    results_dir = 'results/'
    trained_models_dir = 'mmf_trained_models/'
    
    use_guidance= False
    

    
    # Cost weights (for evaluation/filtering only, not guidance)
    weight_grad_cost_collision = 2e-2  # 0.02 (same as MMD)
    weight_grad_cost_smoothness = 8e-2  # 0.08 (same as MMD)  
    weight_grad_cost_constraints = 2e-1  # 0.2 (same as MMD)
    weight_grad_cost_soft_constraints = 2e-2  # 0.02 (same as MMD)

    # Multi-agent planning parameters
    vertex_constraint_radius = robot_planar_disk_radius * 2.4  # Slightly tighter than MMD
    factor_num_interpolated_points_for_collision = 1.5 # Important for collision checking in-between waypoints
    


    # Evaluation parameters
    runtime_limit = 120  # 1 minute.
    data_adherence_linear_deviation_fraction = 0.1  # Points closer to start-goal line than fraction * length adhere.
    
    low_level_choose_path_from_batch_strategy = 'least_collisions' ## least_costs
    