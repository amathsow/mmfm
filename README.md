# MMF (Motion Matching Flow)

**Flow Matching Meets Motion Planning: A Continuous Alternative to Diffusion Models for Trajectory Generation**

MMF is a novel approach to trajectory generation that uses Flow Matching instead of diffusion models, providing a continuous and potentially more efficient alternative to Motion Matching Diffusion (MMD).

## 🚀 Overview

This repository implements:
- **Flow Matching Models** for trajectory generation
- **Planning Interface** compatible with MMD framework
- **Comprehensive Comparison Tools** (MMF vs MMD)
- **Training and Inference Pipelines**
- **Multi-agent planning capabilities**

## 📋 Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Git

## 🔧 Installation & Setup

### 1. Clone the MMF Repository

```bash
git clone https://github.com/amathsow/mmfm.git
cd mmfm
```

### 2. Clone the MMD Repository

**Important**: The MMF framework requires the MMD repository for comparison tools and shared components.

```bash
# Clone MMD repository as a sibling directory
git clone https://github.com/yoraish/mmd.git
```

Your directory structure should look like:
```
mmfm/                 # This repository
├── mmf/             # MMF framework code
├── mmd/             # MMD repository (cloned separately)
├── README.md
└── .gitignore
```

### 3. Environment Setup

Create and activate the conda environment:

```bash
# Create environment from MMD (includes all dependencies)
cd mmd
conda env create -f environment.yml
conda activate mmd

# Or create from MMF environment file
cd ../mmfm
conda env create -f environment.yml
conda activate mmd
```

### 4. Install Dependencies

```bash
# Set up MMD dependencies
cd mmd
pip install -e .

# Set up Python path
export PYTHONPATH=/path/to/mmfm:$PYTHONPATH
```

### 5. Create Symbolic Links

Create necessary symbolic links for data access:

```bash
cd mmfm
ln -sf mmd/data_trajectories data_trajectories
cd mmd/data_trajectories/EnvConveyor2D-RobotPlanarDisk
ln -sf 214 0  # Create symlink for MMD compatibility
```

## 🎯 Quick Start

### Training a Flow Matching Model

```bash
cd mmfm
PYTHONPATH=/path/to/mmfm:$PYTHONPATH python mmf/scripts/train_flow_matching/train.py
```

### Running Inference

```bash
PYTHONPATH=/path/to/mmfm:$PYTHONPATH python mmf/scripts/inference_flow_matching.py
```

### Testing the Setup

```bash
# Test MMF and MMD integration
PYTHONPATH=/path/to/mmfm:$PYTHONPATH python mmf/scripts/comparison/test_mmd_mmf_integration.py
```

### Running Comparisons

```bash
# Compare MMF vs MMD performance
PYTHONPATH=/path/to/mmfm:$PYTHONPATH python mmf/scripts/comparison/compare_mmf_vs_mmd.py
```

## 📁 Project Structure

```
mmfm/
├── mmf/                          # Main MMF framework
│   ├── models/                   # Flow matching models
│   │   └── flow_matching/        # Core flow matching implementation
│   ├── losses/                   # Loss functions
│   ├── trainer/                  # Training utilities
│   ├── planners/                 # Planning interfaces
│   │   ├── single_agent/         # Single-agent planners
│   │   └── multi_agent/          # Multi-agent planners
│   ├── scripts/                  # Executable scripts
│   │   ├── train_flow_matching/  # Training scripts
│   │   ├── comparison/           # Comparison framework
│   │   └── inference/            # Inference scripts
│   └── utils/                    # Utility functions
├── mmd/                          # MMD repository (clone separately)
├── environment.yml               # Conda environment
└── README.md                     # This file
```

## 💡 Usage Examples

### Basic Flow Matching Training

```python
from mmf.trainer.trainer import train_flow_matching

# Train a flow matching model
train_flow_matching(
    dataset_subdir='EnvConveyor2D-RobotPlanarDisk',
    n_flow_steps=100,
    batch_size=32,
    num_train_steps=100000
)
```

### Planning with Flow Matching

```python
from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner
import torch

# Create planner
planner = FlowMatchingPlanner(
    model_id='EnvConveyor2D-RobotPlanarDisk',
    start_state_pos=torch.tensor([-0.5, -0.5]),
    goal_state_pos=torch.tensor([0.5, 0.5]),
    device='cuda'
)

# Generate trajectory
trajectory = planner.plan()
print(f"Generated trajectory shape: {trajectory.shape}")
```

### Running Comparisons

```python
from mmf.scripts.comparison.compare_mmf_vs_mmd import run_comparison_experiment

# Compare MMF vs MMD on multiple problems
run_comparison_experiment(
    num_problems=10,
    environments=["EnvConveyor2D", "EnvHighways2D"],
    results_dir="my_comparison_results"
)
```

## 🔬 Features

### Flow Matching Models
- **Continuous Normalizing Flows** for trajectory generation
- **Start/Goal Conditioning** for directed planning
- **Velocity-aware** trajectory modeling
- **Multi-environment** support

### Planning Interface
- **Compatible with MMD** planning framework
- **Single and Multi-agent** planning
- **Ensemble methods** for robust planning
- **Collision-aware** trajectory generation

### Comparison Framework
- **Head-to-head evaluation** (MMF vs MMD)
- **Multiple metrics**: Planning time, path length, smoothness, data adherence
- **Visualization tools** for result analysis
- **Statistical summaries** and plots

## 📊 Comparison Metrics

The framework evaluates planners on:

- **Planning Time**: Speed of trajectory generation
- **Path Length**: Total distance of generated paths  
- **Smoothness**: Average acceleration (trajectory smoothness)
- **Data Adherence**: Conformity to training data distribution
- **Success Rate**: Percentage of successful planning attempts

## 🛠️ Troubleshooting

### Common Issues

**Import Errors**:
```bash
# Ensure PYTHONPATH is set correctly
export PYTHONPATH=/path/to/mmfm:$PYTHONPATH
```

**CUDA Memory Issues**:
```python
# Reduce batch sizes in training/comparison
batch_size = 16  # Instead of 32
n_samples = 32   # Instead of 64
```

**MMD Model Loading Errors**:
```bash
# Ensure MMD repository is cloned and set up
cd mmd
pip install -e .
```

**Data Path Issues**:
```bash
# Check symbolic links are created correctly
ls -la data_trajectories
ls -la mmd/data_trajectories/EnvConveyor2D-RobotPlanarDisk/0
```

### Environment Issues

If you encounter environment conflicts:

```bash
# Clean installation
conda env remove -n mmd
cd mmd && conda env create -f environment.yml
conda activate mmd
cd ../mmfm && pip install -e .
```

## 📚 Documentation

- **Flow Matching Theory**: See `mmf/FLOW_MATCHING_README.md`
- **Comparison Framework**: See `mmf/scripts/comparison/README.md`
- **MMD Documentation**: See `mmd/README.md`

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🔗 Related Work

- **MMD (Motion Matching Diffusion)**: [GitHub Repository](https://github.com/yoraish/mmd)
- **Flow Matching**: [Original Paper](https://arxiv.org/abs/2210.02747)
- **PIBT**: [Multi-agent Path Finding](https://github.com/Kei18/pibt2)

## 📧 Contact

For questions and support, please open an issue on GitHub or contact the maintainers.

---

**Happy Planning with Flow Matching! 🚀**
