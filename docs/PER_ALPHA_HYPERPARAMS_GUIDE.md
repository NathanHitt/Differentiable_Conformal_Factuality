# Per-Alpha Hyperparameters Guide

This guide explains how to use alpha-specific optimal hyperparameters from optimization results in your evaluations.

## Overview

The evaluation framework now supports using different hyperparameters for each alpha level. This allows you to:
- Import optimal hyperparameters discovered through hyperparameter optimization
- Automatically use the best hyperparameters for each coverage target
- Fall back to global hyperparameters when alpha-specific values aren't available

## Workflow

### 1. Run Hyperparameter Optimization

First, run hyperparameter optimization to find the best hyperparameters for each alpha level:

```bash
# Run optimization (full search)
python src/optimization/optimization_cli.py --config config/optimization/hyperparam_search.json

# Or quick mode for testing
python src/optimization/optimization_cli.py --quick --workers 2
```

This will create results in `./results/finqa/`:
- `alpha_sweep_summary.csv` - Summary of best results per alpha
- `alpha_sweep_all_results.csv` - All trial results

### 2. Import Optimal Hyperparameters

Import the optimal hyperparameters into your evaluation configuration:

```bash
python experiments/run_all_evaluations.py \
    --import-optimal-hyperparams ./results \
    --optimization-dataset-name finqa
```

This will:
- Read the optimization results
- Extract the best hyperparameters for each alpha level
- Update `tests/evaluation_config.json` with per-alpha configurations
- Enable per-alpha mode

### 3. Run Evaluations with Optimal Hyperparameters

Now run your evaluations - they will automatically use the optimal hyperparameters:

```bash
# Run all evaluations
python experiments/run_all_evaluations.py

# Or run specific evaluation
python experiments/evaluation_cli.py --eval-type calibration --aggregate
```

The evaluation framework will automatically:
- Use per-alpha hyperparameters when available
- Fall back to global hyperparameters when alpha not configured
- Merge per-alpha values with global defaults (per-alpha overrides global)

## Configuration Structure

After import, your `evaluation_config.json` will look like this:

```json
{
  "alphas": [0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2],
  
  "hyperparams": {
    "mode": "per_alpha",
    
    "global": {
      "C": 6.0,
      "beta_mix": 1.0,
      "temp": 0.2,
      "beta": 60,
      "gamma": 1.0,
      "lambda_": 1.0
    },
    
    "per_alpha": {
      "0.02": {
        "temp": 0.1,
        "beta": 20.0,
        "lr": 0.015,
        "cal_ratio": 0.3,
        "train_ratio": 0.55,
        "val_ratio": 0.1
      },
      "0.05": {
        "temp": 0.2,
        "beta": 40.0,
        "lr": 0.015,
        "cal_ratio": 0.5,
        "train_ratio": 0.6,
        "val_ratio": 0.2
      }
      // ... other alphas
    }
  }
}
```

## How It Works

### Hyperparameter Selection Logic

1. **Per-Alpha Mode Enabled**: If `mode: "per_alpha"` in config:
   - For each alpha, check if per-alpha configuration exists
   - If yes: merge global + per-alpha (per-alpha values override global)
   - If no: use global hyperparameters as fallback

2. **Global Mode**: If `mode: "global"`:
   - Always use global hyperparameters for all alphas

### Import Selection Criteria

The import process selects the best hyperparameters for each alpha level by:

1. **Filter by Coverage**: Only consider trials with coverage ≥ target (1 - alpha)
2. **Maximize Claims Retained**: Select the trial with highest avg_claims_retained
3. **Extract Hyperparameters**: Save temp, beta, gamma, lambda_, lr, cal_ratio, train_ratio, val_ratio

### Example Usage

```python
from evaluation_config import get_config

config = get_config()

# Get hyperparams for specific alpha
hyperparams_002 = config.get_hyperparams(alpha=0.02)
# Returns: {'C': 6.0, 'temp': 0.1, 'beta': 20.0, 'lr': 0.015, ...}

hyperparams_005 = config.get_hyperparams(alpha=0.05)
# Returns: {'C': 6.0, 'temp': 0.2, 'beta': 40.0, 'lr': 0.015, ...}

hyperparams_001 = config.get_hyperparams(alpha=0.01)  # Not configured
# Returns: {'C': 6.0, 'temp': 0.2, 'beta': 60, ...}  (global fallback)
```

## Switching Between Modes

### Switch to Per-Alpha Mode

```bash
# Import from optimization results
python experiments/run_all_evaluations.py --import-optimal-hyperparams ./results
```

### Switch Back to Global Mode

Edit `tests/evaluation_config.json` and change:
```json
"hyperparams": {
  "mode": "global",
  ...
}
```

## Benefits

1. **Optimal Performance**: Each alpha uses hyperparameters optimized for its coverage target
2. **Automatic**: No need to manually specify hyperparameters for each evaluation
3. **Reproducible**: Optimal hyperparameters saved in version-controlled config
4. **Flexible**: Easy to fall back to global hyperparameters or override specific alphas
5. **Backward Compatible**: Global mode still works for existing workflows

## Files Modified

- **evaluation_config.json**: Now supports "mode" and "per_alpha" fields
- **evaluation_config.py**: Added `get_hyperparams(alpha=...)` support
- **evaluation_framework.py**: Uses per-alpha hyperparams in run_aggregate()
- **run_all_evaluations.py**: Added `--import-optimal-hyperparams` flag

## Troubleshooting

### Import Fails

```bash
# Check that results exist
ls results/finqa/alpha_sweep_*.csv

# Verify correct dataset name
python experiments/run_all_evaluations.py \
    --import-optimal-hyperparams ./results \
    --optimization-dataset-name finqa  # Match your dataset
```

### Not Using Per-Alpha Hyperparams

```bash
# Check config mode
python3.10 -c "
import sys; sys.path.append('tests')
from evaluation_config import get_config
print(get_config().config['hyperparams']['mode'])
"
# Should print: per_alpha
```

### Alpha Not Found

If an alpha level wasn't included in optimization, it will automatically fall back to global hyperparameters. You can:

1. Run optimization with that alpha included
2. Manually add per-alpha config for that alpha
3. Accept the global fallback (recommended)

## See Also

- [OPTIMIZATION_GUIDE.md](OPTIMIZATION_GUIDE.md) - Full hyperparameter optimization guide
- [EVALUATION_GUIDE.md](tests/EVALUATION_GUIDE.md) - Complete evaluation system guide
- [REFACTORING_SUMMARY.md](REFACTORING_SUMMARY.md) - Overview of all refactoring work
