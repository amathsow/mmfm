"""
Parameters for MMF (Flow Matching) experiments.
"""

class MMFParams:
    # General parameters
    robot_planar_disk_radius = 0.05  
    use_guide_on_extra_objects_only = False
    n_samples = 128 
    horizon = 64  # Number of steps in the trajectory.
    n_flow_steps = 25  # Number of ODE integration steps
    
    
    n_guide_steps = 20 # Number of gradient ascent steps per ODE integration step
    start_guide_fraction = 0.5  # When to start applying guidance (0.0=start, 1.0=end)
      
    trajectory_duration = 5.0  
    device = 'cuda'
    debug = False
    seed = 18
    # ODE integration methods evaluated in the paper: euler, rk4 and rkf45.
    sampling_method = 'euler'
    clip_vector_field_magnitude = None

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
    