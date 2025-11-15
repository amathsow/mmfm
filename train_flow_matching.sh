#!/bin/bash

# Flow Matching Training Script, in this script, we change the the problem name
# We use several problem names: EnvEmpty2D-RobotPlanarDisk, EnvConveyor2D-RobotPlanarDisk, EnvHighways2D-RobotPlanarDisk, etc.


set -e  

echo "==================================================="
echo " Starting Flow Matching Training"
echo "==================================================="



# Verify GPU availability
echo "Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
    echo "GPU available"
else
    echo " No GPU detected, using CPU"
fi

# Set training parameters 
BATCH_SIZE=128         
NUM_TRAIN_STEPS=500000   
LR=3e-4                 # Start with standard LR for new dataset
USE_EMA=true            
SIGMA_MIN=0.0001
LAMBDA_SMOOTH=0.0       # Smoothness regularization (0.0 = disabled)
USE_SCHEDULER=true      # Cosine annealing LR scheduler
SCHEDULER_T_MAX=500000  # Anneal over full training
SCHEDULER_ETA_MIN=3e-6  # Final LR (1% of initial)
WANDB_PROJECT="mmf" 

# UNet architecture parameters 
UNET_INPUT_DIM=32      
UNET_DIM_MULTS_OPTION=1  # MMD uses option 1: (1,2,4,8) 
# gradient clipping 
CLIP_GRAD_NORM=1.0          

echo "  Starting Training with Flow Matching Model..."
echo "  Dataset: $DATASET_SUBDIR"
echo "  Loss Type: Optimal Transport Flow Matching "
echo "  UNet Input Dim: $UNET_INPUT_DIM"
echo "  UNet Architecture: Deep (1,2,4,8) - MATCHING MMD"
echo "  Flow Steps: 25 (standard)"
echo "  Batch Size: $BATCH_SIZE (MATCHING MMD)"
echo "  Learning Rate: $LR"
echo "  Training Steps: $NUM_TRAIN_STEPS"
echo "  EMA: $USE_EMA"
echo "  Sigma Min: $SIGMA_MIN (inference)"
echo "  Smoothness Regularization: $LAMBDA_SMOOTH"
echo "  Validation: Every 100 steps"
echo "  Summary: Every 5000 steps"
echo "  LR Scheduler: $USE_SCHEDULER (T_max=$SCHEDULER_T_MAX, eta_min=$SCHEDULER_ETA_MIN)"
echo "  Gradient Clipping: $CLIP_GRAD_NORM (hardcoded in train.py)"

# Activate conda environment
echo "🔧 Activating conda environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mmd

# Set environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export HDF5_USE_FILE_LOCKING=FALSE

# Set dataset
DATASET_SUBDIR="EnvDropRegion2D-RobotPlanarDisk"

echo "Training Optimal Transport Flow Matching model on $DATASET_SUBDIR dataset..."

# Run training with Optimal Transport Flow Matching
python mmf/scripts/train_flow_matching/train.py \
    --dataset_subdir "$DATASET_SUBDIR" \
    --include_velocity=true \
    --model_class="FlowMatchingModel" \
    --n_flow_steps=25 \
    --sigma_min=$SIGMA_MIN \
    --lambda_smooth_train=$LAMBDA_SMOOTH \
    --unet_input_dim=$UNET_INPUT_DIM \
    --unet_dim_mults_option=$UNET_DIM_MULTS_OPTION \
    --loss_class="FlowMatchingLoss" \
    --loss_type="optimal_transport" \
    --batch_size=$BATCH_SIZE \
    --lr=$LR \
    --num_train_steps=$NUM_TRAIN_STEPS \
    --use_ema=$USE_EMA \
    --ema_decay=0.995 \
    --step_start_ema=1000 \
    --update_ema_every=10 \
    --use_amp=false \
    --steps_til_summary=1000 \
    --summary_class="SummaryTrajectoryGeneration" \
    --steps_til_ckpt=5000 \
    --use_scheduler=$USE_SCHEDULER \
    --scheduler_T_max=$SCHEDULER_T_MAX \
    --scheduler_eta_min=$SCHEDULER_ETA_MIN \
    --device="cuda" \
    --debug=false \
    --seed=42 \
    --results_dir="logs" \
    --wandb_mode="online" \
    --wandb_project=$WANDB_PROJECT

echo "   Training completed!"
echo "   Check logs in the 'logs' directory"
echo "   View training progress on Weights & Biases" 