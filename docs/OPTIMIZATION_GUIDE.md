# Hyperparameter Optimization Guide

This guide explains the unified hyperparameter optimization system for conformal factuality.

## Overview

The optimization system has been refactored into a clean, modular framework:
- **`optimization_config.py`** - Configuration dataclasses (242 lines)
- **`optimization_framework.py`** - Core search logic (472 lines)
- **`optimization_cli.py`** - Command-line interface (242 lines)

This replaces 2 files (440 lines) with cleaner, more maintainable code that **reuses existing training infrastructure**.

## Quick Start

### Run with Default Configuration

```bash
# Run hyperparameter search with defaults
python3.10 src/optimization/optimization_cli.py

# Quick test mode (fewer alphas and trials)
python3.10 src/optimization/optimization_cli.py --quick

# Show configuration without running
python3.10 src/optimization/optimization_cli.py --show-config
```

### Use Custom Configuration

```bash
# Use custom config file
python3.10 src/optimization/optimization_cli.py --config config/optimization/hyperparam_search.json

# Override specific settings
python3.10 src/optimization/optimization_cli.py --workers 8 --output-dir ./my_results
```

## Configuration

### JSON Configuration File

Create a configuration file (e.g., `config/optimization/hyperparam_search.json`):

```json
{
  "alphas": [0.02, 0.03, 0.05, 0.10, 0.20],

  "dataset_path": "data/dataset.json",

  "base_hyperparams": {
    "C": 6.0,
    "beta_mix": 1.0
  },

  "search_space": {
    "temp": [0.1, 0.2],
    "beta": [20, 40, 60],
    "gamma": [1.0],
    "lambda_": [1.0],
    "lr": [0.015, 0.02],
    "cal_ratio": [0.3, 0.5, 0.7],
    "train_ratio": [0.55, 0.6, 0.7, 0.75],
    "val_ratio": [0.10, 0.15, 0.20]
  },

  "training_config": {
    "n_epochs": 100,
    "seed": 42
  },

  "evaluate_baseline": true,
  "baseline_n_trials": 100,
  "n_workers": 6,
  "save_models": false,
  "output_dir": "./results"
}
```

### Configuration Parameters

**Alpha Levels**
- `alphas`: List of miscoverage levels to test (e.g., [0.03, 0.05, 0.1])

**Dataset**
- `dataset_path`: Path to dataset JSON file
- `feature_cols`: Feature columns to use (optional, defaults to standard set)

**Hyperparameters**
- `base_hyperparams`: Fixed hyperparameters not being searched
  - `C`: Risk transformation constant
  - `beta_mix`: Descendant median mixing parameter

- `search_space`: Hyperparameters to search
  - Model hyperparameters: `temp`, `beta`, `gamma`, `lambda_`
  - Training hyperparameters: `lr`, `cal_ratio`, `train_ratio`, `val_ratio`

**Training Configuration**
- `n_epochs`: Maximum training epochs
- `seed`: Random seed for reproducibility

**Evaluation**
- `evaluate_baseline`: Whether to evaluate hard baseline for comparison
- `baseline_n_trials`: Number of trials for baseline evaluation

**Execution**
- `n_workers`: Number of parallel workers (1 = sequential, >1 = parallel)
- `save_models`: Whether to save trained models to disk
- `output_dir`: Directory to save results

## Command-Line Options

```bash
--config PATH          # Path to configuration JSON file
--workers N            # Number of parallel workers (overrides config)
--quick                # Quick mode: fewer alphas and trials
--no-baseline          # Skip baseline evaluation
--save-models          # Save trained models to disk
--output-dir PATH      # Output directory (overrides config)
--show-config          # Show configuration and exit
```

## Output Files

After running, results are saved to `{output_dir}/{dataset_name}/`:

```
results/finqa/
├── alpha_sweep_summary.csv           # Summary of best models per alpha
├── alpha_sweep_all_results.csv       # All trial results
├── hard_baseline_results.json        # Baseline results (if evaluated)
├── search_config.json                # Configuration used
└── models/                           # Trained models (if save_models=True)
    ├── best_model_alpha_0.020.pt
    ├── best_model_alpha_0.030.pt
    └── ...
```

### Summary CSV Columns

- `alpha`: Miscoverage level
- `target_coverage`: Target coverage (1 - alpha)
- `hard_coverage`: Realized coverage (hard evaluation)
- `hard_claims`: Average claims retained (hard evaluation)
- `baseline_coverage`: Baseline coverage (if evaluated)
- `baseline_claims`: Baseline claims retained (if evaluated)
- `improvement`: Learned - baseline claims retained

## Usage Examples

### 1. Quick Sanity Check

Test with reduced search space:

```bash
python src/optimization/optimization_cli.py --quick --workers 2
```

### 2. Full Search with Custom Config

```bash
python src/optimization/optimization_cli.py \
  --config config/optimization/my_search.json \
  --workers 8 \
  --save-models
```

### 3. Sequential (Debugging)

Run sequentially for easier debugging:

```bash
python src/optimization/optimization_cli.py \
  --quick \
  --workers 1 \
  --no-baseline
```

### 4. Specific Dataset

```bash
# Create custom config
cat > config/optimization/math_search.json << EOF
{
  "alphas": [0.05, 0.1],
  "dataset_path": "data/MATH_dataset.json",
  "search_space": {
    "temp": [0.2],
    "beta": [40],
    "lr": [0.01, 0.02],
    "cal_ratio": [0.5, 0.7]
  },
  "n_workers": 4
}
EOF

# Run search
python src/optimization/optimization_cli.py --config config/optimization/math_search.json
```

## Python API

You can also use the framework programmatically:

```python
from src.optimization_config import SearchConfig
from src.optimization_framework import HyperparamSearch

# Load configuration
config = SearchConfig.from_json('config/optimization/hyperparam_search.json')

# Or create programmatically
config = SearchConfig(
    alphas=[0.03, 0.05],
    dataset_path='data/dataset.json',
    base_hyperparams={'C': 6.0, 'beta_mix': 1.0},
    search_space={
        'temp': [0.1, 0.2],
        'beta': [20, 40],
        'lr': [0.01, 0.02]
    },
    training_config={'n_epochs': 50, 'seed': 42},
    n_workers=4
)

# Run search
search = HyperparamSearch(config)
results = search.run_alpha_sweep()

# Save results
search.save_results(results)

# Access results
print(results['summary'])
print(f"Best models: {results['best_models']}")
```

## Key Improvements Over Old System

1. **Reuses Training Infrastructure** - No duplicate training logic
2. **JSON-Based Configuration** - Easy to modify without touching code
3. **Clean Separation** - Config, framework, and CLI are separate
4. **Better Error Handling** - Detailed error logging for failed trials
5. **Consistent Design** - Follows same patterns as evaluation system
6. **~100 Line Reduction** - Cleaner, more maintainable code

## Architecture

### Core Components

**SearchConfig** (`optimization_config.py`)
- Dataclass for all search parameters
- Load from JSON or create programmatically
- Validation and defaults
- Helper methods (quick_mode, summary, etc.)

**HyperparamSearch** (`optimization_framework.py`)
- Main search orchestration
- Generates hyperparameter combinations
- Runs trials (sequential or parallel)
- Finds best models per alpha
- Evaluates baselines
- Saves results

**CLI** (`optimization_cli.py`)
- Argument parsing
- Config loading and overrides
- User interaction
- Result printing

### Workflow

1. **Load Configuration** - From JSON or create default
2. **Generate Combinations** - All hyperparameter combinations from search space
3. **Run Trials** - For each alpha, test all combinations
4. **Find Best** - Select best model per alpha (prioritize coverage, then claims)
5. **Evaluate Baseline** - Compare against hard baseline
6. **Save Results** - Write summary, all results, models to disk

## Migration from Old System

### Old Usage
```bash
# Old: Modify run_hyperparam_optimization.py, then run
python src/run_hyperparam_optimization.py
```

### New Usage
```bash
# New: Use config file or CLI flags
python src/optimization/optimization_cli.py --config config/optimization/hyperparam_search.json
```

### Converting Old Config to New

If you had custom settings in `run_hyperparam_optimization.py`:

```python
# OLD (in Python file)
ALPHAS = [0.02, 0.03, 0.05]
BASE_HPARAMS = {'C': 6.0, 'beta_mix': 1.0}
SEARCH_SPACE = {'temp': [0.1, 0.2], 'beta': [20, 40]}
```

Convert to JSON:

```json
{
  "alphas": [0.02, 0.03, 0.05],
  "base_hyperparams": {"C": 6.0, "beta_mix": 1.0},
  "search_space": {"temp": [0.1, 0.2], "beta": [20, 40]}
}
```

## Tips

1. **Start with quick mode** - Test your search space before full run
2. **Use parallel workers** - Set `n_workers` to CPU count for speed
3. **Monitor progress** - Watch for failed trials in stderr output
4. **Save configurations** - Keep JSON configs for reproducibility
5. **Check summaries** - Review alpha_sweep_summary.csv for best models

## Troubleshooting

**Q: Search is taking too long**
- Use `--quick` flag for testing
- Reduce search space in config
- Reduce `n_epochs` in training_config

**Q: All trials are failing**
- Run with `--workers 1` for better error messages
- Check stderr output for exception details
- Verify dataset path is correct

**Q: How do I resume a failed search?**
- Currently not supported
- Re-run from scratch (results are deterministic with same seed)

**Q: Can I search over different model architectures?**
- Not currently supported in search_space
- Would need to modify framework to support model_class parameter

## Performance Notes

- **Parallel speedup**: ~Linear with n_workers up to CPU count
- **Memory usage**: Each worker needs full dataset in memory
- **Disk space**: Models are ~1KB each (if save_models=True)
- **Time estimates**:
  - Quick mode (2 alphas, 50 trials): ~5-10 minutes
  - Full search (5 alphas, 400+ trials): ~2-4 hours (6 workers)
