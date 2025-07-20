"""
Flow Matching Training Launcher
Enhanced to match MMD's capabilities with complete UNet configuration options
"""
import os
from itertools import product

from experiment_launcher import Launcher
from experiment_launcher.utils import is_local

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

########################################################################################################################
# LAUNCHER

LOCAL = is_local()
TEST = False
USE_CUDA = True

N_SEEDS = 1

N_EXPS_IN_PARALLEL = 4

N_CORES = N_EXPS_IN_PARALLEL * 4
MEMORY_SINGLE_JOB = 12000
MEMORY_PER_CORE = N_EXPS_IN_PARALLEL * MEMORY_SINGLE_JOB // N_CORES
PARTITION = 'gpu' if USE_CUDA else 'amd3,amd2,amd'
GRES = 'gpu:1' if USE_CUDA else None  # gpu:rtx2080:1, gpu:rtx3080:1, gpu:rtx3090:1, gpu:a5000:1
CONDA_ENV = 'mmf'  # Change to your conda environment name


exp_name = f'train_flow_matching'

launcher = Launcher(
    exp_name=exp_name,
    exp_file='train',
    # project_name='project01234',
    n_seeds=N_SEEDS,
    n_exps_in_parallel=N_EXPS_IN_PARALLEL,
    n_cores=N_CORES,
    memory_per_core=MEMORY_PER_CORE,
    days=2,
    hours=23,
    minutes=59,
    seconds=0,
    partition=PARTITION,
    conda_env=CONDA_ENV,
    gres=GRES,
    use_timestamp=True
)

########################################################################################################################
# EXPERIMENT PARAMETERS SETUP (Enhanced with complete UNet configuration)

# Dataset parameters
dataset_subdir_l = [
    'EnvConveyor2D-RobotPlanarDisk',  # Default dataset
    # Add more datasets as needed:
    # 'EnvEmpty2D-RobotPlanarDisk',
    # 'EnvDropRegion2D-RobotPlanarDisk', 
    # 'EnvHighways2D-RobotPlanarDisk',
    # 'EnvEmptyNoWait2D-RobotPlanarDisk',
]

include_velocity_l = [
    True
]

# Flow Matching specific parameters
n_flow_steps_l = [
    25,  # Matching MMD's 25 denoising steps
]

# UNet architecture options (simplified to match MMD)
unet_input_dim_l = [
    32,  # Standard input dimension
]

unet_dim_mults_option_l = [
    1,  # Complex architecture (1, 2, 4, 8) - default for better performance
    # 0,  # Simple architecture (1, 2, 4) - uncomment to test simpler model
]

# EMA parameters (matching MMD)
use_ema_l = [
    False  # Start with False for initial testing, can add True later
]

ema_decay_l = [
    0.995  # Matching MMD's EMA decay
]

# Training parameters (matching MMD)
batch_size = 128
lr = 3e-4
num_train_steps = 500000

# EMA parameters
step_start_ema = 1000
update_ema_every = 10

# Loss parameters
loss_type_l = [
    'flow_matching',  # Standard flow matching loss
]

# WandB options
wandb_options = dict(
    wandb_mode='online',  # Change to "online" to enable WandB logging
    wandb_entity='amath',  # Replace with your WandB username
    wandb_project=exp_name
)

########################################################################################################################
# RUN

print(f"🚀 Enhanced Flow Matching Training Launcher")
print(f"📊 Configuration:")
print(f"  Datasets: {dataset_subdir_l}")
print(f"  UNet Architecture:")
print(f"    Input dim: {unet_input_dim_l}")
print(f"    Dim mults options: {unet_dim_mults_option_l}")
print(f"  EMA enabled: {use_ema_l}")
print(f"  Flow steps: {n_flow_steps_l}")
print(f"  Training steps: {num_train_steps}")
print(f"  Batch size: {batch_size}")
print(f"  Learning rate: {lr}")

# For full parameter sweep (uncomment if you want to test all combinations)
# for (dataset_subdir, include_velocity, unet_input_dim, dim_mults_option, conditioning_embed_dim, 
#      conditioning_type, self_attention, time_emb_dim, attention_num_heads, attention_dim_head,
#      use_context, use_guidance, guide_scale, n_guide_steps, use_ema, ema_decay, 
#      n_flow_steps, loss_type) in \
#         product(dataset_subdir_l, include_velocity_l, unet_input_dim_l, unet_dim_mults_option_l,
#                 conditioning_embed_dim_l, conditioning_type_l, self_attention_l, time_emb_dim_l,
#                 attention_num_heads_l, attention_dim_head_l, use_context_l, use_guidance_l,
#                 guide_scale_l, n_guide_steps_l, use_ema_l, ema_decay_l, n_flow_steps_l, loss_type_l):

# Simplified parameter sweep (matching MMD's approach)
for (dataset_subdir, include_velocity, use_ema, ema_decay, n_flow_steps, 
     unet_dim_mults_option) in \
        product(dataset_subdir_l, include_velocity_l, use_ema_l, ema_decay_l, 
                n_flow_steps_l, unet_dim_mults_option_l):

    launcher.add_experiment(
        # Dataset parameters
        dataset_subdir__=dataset_subdir,
        include_velocity__=include_velocity,
        
        # Flow matching parameters
        n_flow_steps__=n_flow_steps,
        loss_type=loss_type_l[0],  # Use first loss type
        
        # UNet architecture parameters (simplified like MMD)
        unet_input_dim=unet_input_dim_l[0],
        unet_dim_mults_option__=unet_dim_mults_option,
        
        # EMA parameters (matching MMD)
        use_ema__=use_ema,
        ema_decay__=ema_decay,
        step_start_ema=step_start_ema,
        update_ema_every=update_ema_every,

        # Training parameters
        lr=lr,
        batch_size=batch_size,
        num_train_steps=num_train_steps,

        # Checkpoint and summary frequency
        steps_til_ckpt=20000,
        steps_til_summary=20000,

        # WandB configuration
        **wandb_options,
        wandb_group=f'{dataset_subdir}-{include_velocity}-{use_ema}-{ema_decay}-{n_flow_steps}-{unet_dim_mults_option}',

        debug=False,
    )

print(f"\n🎯 Total experiments to run: {len(launcher.experiments)}")

# Optional: Print first experiment configuration for verification
if launcher.experiments:
    print(f"\n📋 First experiment configuration:")
    first_exp = launcher.experiments[0]
    for key, value in sorted(first_exp.items()):
        if not key.startswith('_'):
            print(f"  {key}: {value}")

launcher.run(LOCAL, TEST) 