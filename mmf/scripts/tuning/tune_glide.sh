#!/bin/bash
# GLIDE Hyperparameter Tuning Script
# Usage: ./tune_glide.sh [ENV_NAME] [NUM_AGENTS] [NUM_TRIALS]

set -e

# Configuration
ENV_NAME="${1:-EnvConveyor2D}"
NUM_AGENTS="${2:-20}"
NUM_TRIALS="${3:-3}"
RESULTS_DIR="tuning_results/glide_$(date +%Y%m%d_%H%M%S)"

# Create results directory
mkdir -p "$RESULTS_DIR"

# Log file
LOG_FILE="$RESULTS_DIR/tuning_log.csv"
echo "pressure_k,pressure_lambda,mass_ratio,collision_factor,pressure_gamma,lookahead,env,agents,trial,collisions,goals,success,time" > "$LOG_FILE"

# Parameter grids
PRESSURE_K_VALUES="5 10 15 20"
PRESSURE_LAMBDA_VALUES="0.1 0.15 0.2 0.25 0.3"
MASS_RATIO_VALUES="5 10 20"
COLLISION_FACTOR_VALUES="2.0 2.2 2.4"
# Fixed for now (secondary parameters)
PRESSURE_GAMMA="2.5"
LOOKAHEAD="5"

echo "=============================================="
echo "GLIDE Hyperparameter Tuning"
echo "=============================================="
echo "Environment: $ENV_NAME"
echo "Agents: $NUM_AGENTS"
echo "Trials per config: $NUM_TRIALS"
echo "Results dir: $RESULTS_DIR"
echo "=============================================="

# Quick scan: fewer combinations for initial exploration
QUICK_SCAN="${QUICK_SCAN:-false}"
if [ "$QUICK_SCAN" = "true" ]; then
    echo "Running QUICK SCAN mode"
    PRESSURE_K_VALUES="10 15"
    PRESSURE_LAMBDA_VALUES="0.15 0.25"
    MASS_RATIO_VALUES="10"
    COLLISION_FACTOR_VALUES="2.4"
fi

# Count total configurations
total_configs=0
for pk in $PRESSURE_K_VALUES; do
    for pl in $PRESSURE_LAMBDA_VALUES; do
        for mr in $MASS_RATIO_VALUES; do
            for cf in $COLLISION_FACTOR_VALUES; do
                total_configs=$((total_configs + 1))
            done
        done
    done
done
total_runs=$((total_configs * NUM_TRIALS))
echo "Total configurations: $total_configs"
echo "Total runs: $total_runs"
echo "=============================================="

# Run tuning
config_num=0
for PRESSURE_K in $PRESSURE_K_VALUES; do
    for PRESSURE_LAMBDA in $PRESSURE_LAMBDA_VALUES; do
        for MASS_RATIO in $MASS_RATIO_VALUES; do
            for COLLISION_FACTOR in $COLLISION_FACTOR_VALUES; do
                config_num=$((config_num + 1))
                echo ""
                echo "[$config_num/$total_configs] k=$PRESSURE_K λ=$PRESSURE_LAMBDA mass=$MASS_RATIO cf=$COLLISION_FACTOR"
                
                for trial in $(seq 1 $NUM_TRIALS); do
                    echo "  Trial $trial/$NUM_TRIALS..."
                    
                    # Export environment variables
                    export GLIDE_PRESSURE_K=$PRESSURE_K
                    export GLIDE_PRESSURE_LAMBDA=$PRESSURE_LAMBDA
                    export GLIDE_MASS_RATIO=$MASS_RATIO
                    export GLIDE_COLLISION_FACTOR=$COLLISION_FACTOR
                    export GLIDE_PRESSURE_GAMMA=$PRESSURE_GAMMA
                    export GLIDE_LOOKAHEAD=$LOOKAHEAD
                    
                    # Run the experiment and capture output
                    START_TIME=$(date +%s.%N)
                    OUTPUT=$(python mmf/scripts/tuning/run_glide_single.py \
                        --env "$ENV_NAME" \
                        --agents "$NUM_AGENTS" \
                        --seed "$trial" 2>&1) || true
                    END_TIME=$(date +%s.%N)
                    RUNTIME=$(echo "$END_TIME - $START_TIME" | bc)
                    
                    # Parse results from output
                    COLLISIONS=$(echo "$OUTPUT" | grep -oP "Collisions: \K\d+" | tail -1 || echo "-1")
                    GOALS=$(echo "$OUTPUT" | grep -oP "Goals: \K\d+/\d+" | tail -1 || echo "0/0")
                    SUCCESS=$(echo "$OUTPUT" | grep -oP "Success: \K\w+" | tail -1 || echo "false")
                    
                    # Log results
                    echo "$PRESSURE_K,$PRESSURE_LAMBDA,$MASS_RATIO,$COLLISION_FACTOR,$PRESSURE_GAMMA,$LOOKAHEAD,$ENV_NAME,$NUM_AGENTS,$trial,$COLLISIONS,$GOALS,$SUCCESS,$RUNTIME" >> "$LOG_FILE"
                    
                    # Show progress
                    echo "    Collisions: $COLLISIONS, Goals: $GOALS, Success: $SUCCESS"
                done
            done
        done
    done
done

echo ""
echo "=============================================="
echo "Tuning complete!"
echo "Results saved to: $LOG_FILE"
echo "=============================================="

# Analyze results
echo ""
echo "Top 10 configurations by success rate and collision count:"
echo ""
python3 << EOF
import pandas as pd
import sys

try:
    df = pd.read_csv("$LOG_FILE")
    
    # Parse goals column
    df['goals_reached'] = df['goals'].apply(lambda x: int(x.split('/')[0]) if '/' in str(x) else 0)
    df['goals_total'] = df['goals'].apply(lambda x: int(x.split('/')[1]) if '/' in str(x) else 0)
    df['success_bool'] = df['success'].apply(lambda x: 1 if str(x).lower() == 'true' else 0)
    
    # Group by configuration
    grouped = df.groupby(['pressure_k', 'pressure_lambda', 'mass_ratio', 'collision_factor']).agg({
        'collisions': 'mean',
        'goals_reached': 'mean',
        'success_bool': 'mean',
        'time': 'mean'
    }).reset_index()
    
    # Sort by: 1) lowest collisions, 2) highest goal rate, 3) highest success
    grouped = grouped.sort_values(
        by=['collisions', 'goals_reached', 'success_bool'],
        ascending=[True, False, False]
    )
    
    print("Rank | k    | λ    | mass | cf   | Collisions | Goals | Success | Time")
    print("-" * 75)
    for i, row in grouped.head(10).iterrows():
        print(f"{grouped.index.get_loc(i)+1:4} | {row['pressure_k']:4.0f} | {row['pressure_lambda']:4.2f} | {row['mass_ratio']:4.0f} | {row['collision_factor']:4.1f} | {row['collisions']:10.1f} | {row['goals_reached']:5.1f} | {row['success_bool']:7.1%} | {row['time']:5.1f}s")
    
    # Best configuration
    best = grouped.iloc[0]
    print("\n" + "=" * 75)
    print("BEST CONFIGURATION:")
    print(f"  pressure_k = {best['pressure_k']:.0f}")
    print(f"  pressure_lambda = {best['pressure_lambda']:.2f}")
    print(f"  mass_ratio = {best['mass_ratio']:.0f}")
    print(f"  collision_factor = {best['collision_factor']:.1f}")
    print("=" * 75)
    
except Exception as e:
    print(f"Error analyzing results: {e}")
EOF

echo ""
echo "To apply best config, update glide.py or set environment variables."

