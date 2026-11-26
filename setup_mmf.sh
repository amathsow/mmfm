#!/bin/bash

echo "🚀 Setting up MMF environment..."

# Navigate to project root
cd "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

# Activate conda environment
echo "📦 Activating conda environment..."
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate mmd || exit 1

# Set PYTHONPATH
echo "🔧 Setting PYTHONPATH..."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Verify setup
echo "✅ Verifying setup..."
echo "Current directory: $(pwd)"
echo "Conda environment: $(conda info --envs | grep '*')"
echo "Python: $(which python)"
echo "PYTHONPATH: $PYTHONPATH"

# Test imports
echo "🧪 Testing imports..."
python -c "import mmf; print('✅ mmf imported successfully')" || echo "❌ mmf import failed"
python -c "import mmd; print('✅ mmd imported successfully')" || echo "❌ mmd import failed"
python -c "from experiment_launcher import single_experiment_yaml; print('✅ experiment_launcher imported successfully')" || echo "❌ experiment_launcher import failed"

echo "🎉 Setup complete! You can now run:"
echo "   python mmf/scripts/inference/launch_mapf_comparison_experiment.py --help"
