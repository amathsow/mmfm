# MMF vs MMD Comparison Framework

This framework provides comprehensive tools to compare Flow Matching (MMF) and Motion Matching Diffusion (MMD) planners on trajectory generation tasks.

## 🎯 Overview

The comparison framework evaluates both planners on the same planning problems and collects detailed metrics for performance analysis:

- **Planning Time**: How fast each planner generates trajectories
- **Path Length**: Total distance of generated paths
- **Smoothness**: Average acceleration (measure of trajectory smoothness)
- **Data Adherence**: How well trajectories follow the training data distribution
- **Success Rate**: Percentage of successful planning attempts

## 📁 Files Structure

```
mmf/scripts/comparison/
├── compare_mmf_vs_mmd.py       # Main comparison script
├── test_comparison.py          # Test script to validate framework
├── README.md                   # This documentation
└── __init__.py                 # Module init file

mmf/planners/single_agent/
├── flow_matching_planner.py    # Flow Matching planner wrapper
└── __init__.py                 # Module init file
```

## 🚀 Quick Start

### 1. Test the Framework

First, validate that everything works:

```bash
conda activate mmd
cd /path/to/mmfm
PYTHONPATH=/path/to/mmfm:$PYTHONPATH python mmf/scripts/comparison/test_comparison.py
```

### 2. Run Simple Comparison

Run a basic comparison with 5 problems:

```bash
PYTHONPATH=/path/to/mmfm:$PYTHONPATH python mmf/scripts/comparison/compare_mmf_vs_mmd.py
```

### 3. View Results

Results are saved in `comparison_results/[timestamp]/`:
- `summary_stats.txt` - Overall comparison summary
- `comparison_plots.png` - Visualization plots
- Individual problem results in subdirectories

## 🔧 Configuration Options

### Environment Variables

```bash
# Required: Set Python path
export PYTHONPATH=/path/to/mmfm:$PYTHONPATH

# Optional: Set number of threads
export OMP_NUM_THREADS=4
```

### Comparison Parameters

Edit `compare_mmf_vs_mmd.py` to customize:

```python
# Number of test problems per environment
num_problems = 10

# Environments to test
environments = ["EnvConveyor2D", "EnvHighways2D", "EnvDropRegion2D"]

# MMD planner classes to test
mmd_planner_classes = ["MPD", "MPDEnsemble"]

# MMF planner classes to test
mmf_planner_classes = ["FlowMatchingPlanner", "FlowMatchingEnsemble"]
```

## 📊 Metrics Explained

### Planning Time
- **What**: Time (seconds) to generate a trajectory
- **Lower is better**: Faster planning is preferred
- **Typical range**: 0.1 - 10.0 seconds

### Path Length
- **What**: Total Euclidean distance of the trajectory
- **Lower is better**: Shorter paths are more efficient
- **Units**: Distance units (typically meters)

### Smoothness (Average Acceleration)
- **What**: Mean acceleration magnitude along trajectory
- **Lower is better**: Smoother trajectories have less acceleration
- **Units**: Distance/time² (e.g., m/s²)

### Data Adherence
- **What**: How well trajectory follows training data distribution
- **Higher is better**: Better adherence means more realistic paths
- **Range**: 0.0 - 1.0 (normalized score)

## 📈 Results Analysis

### Summary Statistics

The framework generates:
- **Win/Loss counts**: How often each planner performs better
- **Average ratios**: Mean performance ratios (MMF/MMD)
- **Success rates**: Percentage of successful planning attempts

### Visualization Plots

1. **Planning Time Scatter**: MMD vs MMF planning times
2. **Path Length Scatter**: Comparison of path lengths
3. **Smoothness Scatter**: Trajectory smoothness comparison
4. **Winner Pie Chart**: Distribution of winners across problems

### Interpretation Guidelines

- **Planning Time Ratio < 1.0**: MMF is faster than MMD
- **Path Length Ratio < 1.0**: MMF generates shorter paths
- **Smoothness Ratio < 1.0**: MMF generates smoother trajectories
- **Data Adherence Ratio > 1.0**: MMF has better data adherence

## 🛠️ Troubleshooting

### Common Issues

**1. Import Errors**
```bash
# Ensure PYTHONPATH is set correctly
export PYTHONPATH=/path/to/mmfm:$PYTHONPATH

# Check that both MMD and MMF modules are available
python -c "import mmd.planners.single_agent.mpd_ensemble"
python -c "import mmf.planners.single_agent.flow_matching_planner"
```

**2. CUDA Memory Issues**
```python
# Reduce batch sizes in comparison script
'mmd_params': {'n_samples': 32, 'debug': False},
'mmf_params': {'n_samples': 32, 'debug': False}
```

**3. Model Loading Errors**
```bash
# Ensure trained models exist
ls logs/0/checkpoints/
ls mmd/data_trained_models/
```

### Debug Mode

Enable debug output:
```python
# In comparison script
'mmd_params': {'n_samples': 32, 'debug': True},
'mmf_params': {'n_samples': 32, 'debug': True}
```

## 🧪 Advanced Usage

### Custom Environments

Add new environments:
```python
# In compare_mmf_vs_mmd.py
environments = ["EnvConveyor2D", "EnvHighways2D", "YourCustomEnv2D"]
```

### Custom Metrics

Add new comparison metrics:
```python
def compute_custom_metric(trajectory, environment_name):
    # Your custom metric computation
    return metric_value

# Use in create_single_agent_planner_result()
result.custom_metric = compute_custom_metric(trajectory, environment_name)
```

### Parallel Execution

Run comparisons in parallel:
```python
# Modify run_comparison_experiment() to use multiprocessing
with concurrent.futures.ProcessPoolExecutor() as executor:
    futures = [executor.submit(compare_planners, config) 
               for config in comparison_configs]
    results = [future.result() for future in futures]
```

## 📋 Expected Results

Based on theoretical differences between flow matching and diffusion:

### Flow Matching Advantages
- **Faster Planning**: Continuous flows often need fewer steps
- **Smoother Trajectories**: Direct velocity field learning
- **Better Convergence**: Optimal transport guarantees

### MMD Advantages
- **Robustness**: Iterative refinement handles noise well
- **Flexibility**: Extensive guidance and conditioning options
- **Maturity**: More extensively tested and optimized

### Typical Performance Ratios
- **Planning Time**: MMF/MMD ≈ 0.5 - 1.5
- **Path Length**: MMF/MMD ≈ 0.9 - 1.1
- **Smoothness**: MMF/MMD ≈ 0.7 - 1.0
- **Data Adherence**: MMF/MMD ≈ 0.9 - 1.2

## 🔬 Research Applications

This framework is useful for:

1. **Algorithm Development**: Compare new variants
2. **Hyperparameter Tuning**: Find optimal settings
3. **Environment Analysis**: Understand which approach works where
4. **Publication Results**: Generate comparison figures and statistics

## 📞 Support

If you encounter issues:

1. **Check Prerequisites**: Ensure MMD and MMF are properly installed
2. **Run Tests**: Use `test_comparison.py` to isolate problems
3. **Check Logs**: Review error messages and debug output
4. **Validate Models**: Ensure trained models are available

## 🎉 Example Usage

Complete example workflow:

```bash
# 1. Setup environment
conda activate mmd
cd /path/to/mmfm
export PYTHONPATH=/path/to/mmfm:$PYTHONPATH

# 2. Test framework
python mmf/scripts/comparison/test_comparison.py

# 3. Run comparison
python mmf/scripts/comparison/compare_mmf_vs_mmd.py

# 4. View results
ls comparison_results/
cat comparison_results/*/summary_stats.txt
```

This will generate a comprehensive comparison of MMF vs MMD performance across multiple planning problems! 