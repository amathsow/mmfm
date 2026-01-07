#!/bin/bash
# Quick GLIDE hyperparameter scan
# Tests a reduced set of parameters for faster initial results
# Usage: ./tune_glide_quick.sh [ENV_NAME] [NUM_AGENTS]

ENV_NAME="${1:-EnvConveyor2D}"
NUM_AGENTS="${2:-20}"

echo "=============================================="
echo "Quick GLIDE Tuning (reduced parameter set)"
echo "=============================================="

export QUICK_SCAN=true
./mmf/scripts/tuning/tune_glide.sh "$ENV_NAME" "$NUM_AGENTS" 2

