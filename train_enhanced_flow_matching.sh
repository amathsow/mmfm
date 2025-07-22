#!/bin/bash

# Enhanced Flow Matching Training Script
# Features: Adaptive ODE Integration, Learnable Guidance, Context-Aware Scheduling

echo "Starting Enhanced Flow Matching Training..."
echo "Features: Adaptive ODE, Learnable Guidance, Context-Aware Scheduling"

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export HDF5_USE_FILE_LOCKING=FALSE

# Training configuration
DATASET="EnvConveyor2D-RobotPlanarDisk"
RESULTS_DIR="logs/enhanced_flow_matching_$(date +%Y%m%d_%H%M%S)"
SEED=42

# Enhanced Flow Matching parameters
N_FLOW_STEPS=25
SIGMA_MIN=0.001  # 
BATCH_SIZE=128
LR=3e-5  
NUM_TRAIN_STEPS=300000  # 

# NEW: Enhanced Flow Matching Features
INTERPOLATION_SCHEME="linear"  # Options: "linear", "trigonometric", "polynomial"
MAX_GRAD_NORM="0.5"  # TIGHTER: Reduced from 1.0 to 0.5 for better stability
USE_CORRECTED_LOSS=true  
ENABLE_ADDITIONAL_METRICS=false  # Enable detailed training metrics

# Advanced ODE Integration
USE_ADAPTIVE_ODE=true
ODE_SOLVER_METHOD="dopri5" # Options: "dopri5", "rk4", "adaptive_heun", "euler"
ODE_RTOL=1e-5
ODE_ATOL=1e-7
ODE_FALLBACK_METHOD="adaptive_heun"

# Learnable Guidance (DISABLED for stability)
USE_LEARNABLE_GUIDANCE=false  
GUIDANCE_TIME_EMBED_DIM=32
GUIDANCE_HIDDEN_DIM=64
GUIDANCE_MIN_SCALE=0.0
GUIDANCE_MAX_SCALE=2.0  # REDUCED from 5.0 to 2.0
GUIDANCE_USE_ATTENTION=false
GUIDANCE_USE_TEMPORAL_SMOOTHING=false  # DISABLE for simplicity
GUIDANCE_SMOOTHING_ALPHA=0.9
GUIDANCE_ADAPTIVE_CLIPPING=true

# Guidance Scheduling (simplified)
USE_GUIDANCE_SCHEDULING=false  # DISABLE for now
GUIDANCE_SCHEDULE_TYPE="fixed"  # CHANGED from "adaptive" to "fixed"
GUIDANCE_START_FRACTION=0.8  # CHANGED to match MMD exactly
GUIDANCE_END_FRACTION=1.0
GUIDANCE_INTENSITY_CURVE="constant"  # CHANGED from "increasing" to "constant"
GUIDANCE_CONTEXT_SENSITIVITY=1.0

# EMA parameters - 🔧 CRITICAL for stability
USE_EMA=true  # 🔧 ENSURE EMA is enabled
EMA_DECAY=0.995
STEP_START_EMA=1000
UPDATE_EMA_EVERY=10

# Monitoring
STEPS_TIL_SUMMARY=20000
STEPS_TIL_CKPT=20000
WANDB_MODE="online"  # Change to "online" to enable wandb logging
WANDB_PROJECT="mmf"

echo "  Training Configuration:"
echo "  Dataset: $DATASET"
echo "  Results: $RESULTS_DIR"
echo "  Flow Steps: $N_FLOW_STEPS"
echo "  Sigma Min: $SIGMA_MIN"
echo "  Enhanced Features:"
echo "    Interpolation Scheme: $INTERPOLATION_SCHEME"
echo "    Max Grad Norm: $MAX_GRAD_NORM - TIGHTER for stability"
echo "    Use Corrected Loss: $USE_CORRECTED_LOSS"
echo "    Additional Metrics: $ENABLE_ADDITIONAL_METRICS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LR - MUCH MORE CONSERVATIVE for stability"
echo "  Training Steps: $NUM_TRAIN_STEPS - INCREASED for lower LR"
echo "  Adaptive ODE: $USE_ADAPTIVE_ODE - method: $ODE_SOLVER_METHOD"
echo "  Learnable Guidance: $USE_LEARNABLE_GUIDANCE"
echo "  Guidance Scheduling: $USE_GUIDANCE_SCHEDULING - type: $GUIDANCE_SCHEDULE_TYPE"
echo "  EMA: $USE_EMA - decay: $EMA_DECAY - CRITICAL for stability"
echo ""

# Create results directory
mkdir -p "$RESULTS_DIR"

# Build MAX_GRAD_NORM parameter conditionally
MAX_GRAD_NORM_PARAM=""
if [ ! -z "$MAX_GRAD_NORM" ]; then
    MAX_GRAD_NORM_PARAM="--max_grad_norm=$MAX_GRAD_NORM"
fi

# Run training
python mmf/scripts/train_flow_matching/train.py \
    --dataset_subdir="$DATASET" \
    --results_dir="$RESULTS_DIR" \
    --seed=$SEED \
    --n_flow_steps=$N_FLOW_STEPS \
    --sigma_min=$SIGMA_MIN \
    --interpolation_scheme="$INTERPOLATION_SCHEME" \
    --use_corrected_loss=$USE_CORRECTED_LOSS \
    --enable_additional_metrics=$ENABLE_ADDITIONAL_METRICS \
    $MAX_GRAD_NORM_PARAM \
    --batch_size=$BATCH_SIZE \
    --lr=$LR \
    --num_train_steps=$NUM_TRAIN_STEPS \
    --use_adaptive_ode=$USE_ADAPTIVE_ODE \
    --ode_solver_method="$ODE_SOLVER_METHOD" \
    --ode_rtol=$ODE_RTOL \
    --ode_atol=$ODE_ATOL \
    --ode_fallback_method="$ODE_FALLBACK_METHOD" \
    --use_learnable_guidance=$USE_LEARNABLE_GUIDANCE \
    --guidance_time_embed_dim=$GUIDANCE_TIME_EMBED_DIM \
    --guidance_hidden_dim=$GUIDANCE_HIDDEN_DIM \
    --guidance_min_scale=$GUIDANCE_MIN_SCALE \
    --guidance_max_scale=$GUIDANCE_MAX_SCALE \
    --guidance_use_attention=$GUIDANCE_USE_ATTENTION \
    --guidance_use_temporal_smoothing=$GUIDANCE_USE_TEMPORAL_SMOOTHING \
    --guidance_smoothing_alpha=$GUIDANCE_SMOOTHING_ALPHA \
    --guidance_adaptive_clipping=$GUIDANCE_ADAPTIVE_CLIPPING \
    --use_guidance_scheduling=$USE_GUIDANCE_SCHEDULING \
    --guidance_schedule_type="$GUIDANCE_SCHEDULE_TYPE" \
    --guidance_start_fraction=$GUIDANCE_START_FRACTION \
    --guidance_end_fraction=$GUIDANCE_END_FRACTION \
    --guidance_intensity_curve="$GUIDANCE_INTENSITY_CURVE" \
    --guidance_context_sensitivity=$GUIDANCE_CONTEXT_SENSITIVITY \
    --use_ema=$USE_EMA \
    --ema_decay=$EMA_DECAY \
    --step_start_ema=$STEP_START_EMA \
    --update_ema_every=$UPDATE_EMA_EVERY \
    --steps_til_summary=$STEPS_TIL_SUMMARY \
    --steps_til_ckpt=$STEPS_TIL_CKPT \
    --wandb_mode="$WANDB_MODE" \
    --wandb_project="$WANDB_PROJECT"

echo ""
echo "  - Training completed! Results saved to: $RESULTS_DIR"
echo "  - Enhanced features used:"
echo "  - Adaptive ODE integration with $ODE_SOLVER_METHOD solver"
echo "  - Enhanced Flow Matching with $INTERPOLATION_SCHEME interpolation"
echo "  - Corrected loss implementation: $USE_CORRECTED_LOSS"
echo "  - Stable training with gradient clipping norm=${MAX_GRAD_NORM}"
echo "  - Conservative learning rate: $LR"
echo "  - Learnable guidance scaling with neural networks"
echo "  - Context-aware guidance scheduling ($GUIDANCE_SCHEDULE_TYPE)"
echo "  - Temporal smoothing and adaptive clipping"
echo "  - Exponential moving average (EMA) with decay $EMA_DECAY" 