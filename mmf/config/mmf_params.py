"""
Parameters for MMF (Flow Matching) experiments.
"""

class MMFParams:
    # General parameters
    robot_planar_disk_radius = 0.05
    n_samples = 64
    horizon = 64  # Number of steps in the trajectory.
    n_flow_steps = 25
    n_guide_steps = 20
    start_guide_steps_fraction = 0.5
    trajectory_duration = 1.0
    device = 'cuda'
    debug = False
    seed = 42
    results_dir = 'results/'
    trained_models_dir = 'mmf_trained_models/'
    robot_planar_disk_radius = 0.09
    horizon = 64
    low_level_choose_path_from_batch_strategy = 'least_collisions'
    
    # Guidance and cost weights
    weight_grad_cost_collision = 1.0
    weight_grad_cost_smoothness = 0.1
    weight_grad_cost_constraints = 0.5
    weight_grad_cost_soft_constraints = 0.1
    collision_guide_scale = 0.5
    smoothness_guide_scale = 0.1
    goal_guide_scale = 0.5

    # OT-specific parameters
    ot_n_samples = 64
    ot_n_flow_steps = 25
    ot_use_guidance = True
    ot_n_guide_steps = 1
    ot_guide_scale = 0.15
    ot_start_guide_fraction = 0.8
    ot_collision_guide_scale = 0.0
    ot_smoothness_guide_scale = 0.0
    ot_goal_guide_scale = 0.0
    ot_post_guide_steps = 0
    ot_sampling_method = 'rkf45'

    # Standard FM parameters
    fm_sampling_method = 'rkf45'

    # Multi-agent planning parameters
    vertex_constraint_radius = robot_planar_disk_radius * 2.4  # For PP and CBS constraint generation
    factor_num_interpolated_points_for_collision = 4  # Important for collision checking in-between waypoints

    # Add more as needed for MMF
    # Evaluation.
    runtime_limit = 60  # 1 minute.
    data_adherence_linear_deviation_fraction = 0.1  # Points closer to start-goal line than fraction * length adhere.
