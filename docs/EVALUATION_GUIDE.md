# Unified Evaluation System Guide

This guide explains how to use the new unified evaluation system for conformal factuality.

## Overview

The evaluation system has been completely refactored into a unified framework with 2 core files:
- **`evaluation_framework.py`** - Core evaluation logic (677 lines)
- **`evaluation_cli.py`** - Unified command-line interface (422 lines)

This replaces 6 separate files (1,900+ lines) with a cleaner, more maintainable architecture.

## Quick Start

### Run All Evaluations at Once

The easiest way to run all evaluations with default settings:

```bash
# Run all three evaluations (calibration, prediction, training)
python experiments/run_all_evaluations.py

# Quick mode (fewer trials for faster testing)
python experiments/run_all_evaluations.py --quick

# With debug output
python experiments/run_all_evaluations.py --debug
```

This will:
1. Run calibration comparison across all alphas
2. Run prediction comparison across all alphas
3. Run training evaluation with multiple trials
4. Generate plots for each evaluation type
5. Export metrics to JSON files
6. Print a comprehensive summary

Results are saved to `experiments/plots/`:
- `experiments/plots/calibration/` - Calibration plots and metrics
- `experiments/plots/prediction/` - Prediction plots and metrics
- `experiments/plots/training/` - Training plots and metrics

## Individual Evaluations

### Three Evaluation Types

1. **Calibration** - Compare hard vs soft tau thresholds
2. **Prediction** - Compare hard vs soft prediction sets
3. **Training** - Compare learned vs baseline models

### Two Modes

1. **Single mode** - Test on one example/trial (for debugging)
2. **Aggregate mode** - Evaluate across full dataset (for results)

## Command-Line Interface

### Single Mode (Debugging)

Test individual examples to debug and understand the implementations:

```bash
# Calibration - compare tau thresholds for one example
python experiments/evaluation_cli.py calibration --index 0 --debug

# Prediction - compare prediction sets for one example
python experiments/evaluation_cli.py prediction --index 5 --alpha 0.1

# Training - run one training trial
python experiments/evaluation_cli.py training --alpha 0.05 --epochs 200
```

### Aggregate Mode (Full Evaluation)

Run across the entire dataset for comprehensive results:

```bash
# Calibration - compare across all examples and alphas
python experiments/evaluation_cli.py calibration --aggregate --debug

# Prediction - compare across all examples and alphas
python experiments/evaluation_cli.py prediction --aggregate --prob-thresh 0.5

# Training - multiple trials across all alphas
python experiments/evaluation_cli.py training --aggregate --trials 20
```

## Configuration

All default settings are in `evaluation_config.json`:

```json
{
  "dataset": "data/NEW_finqa_open_subclaims_with_scores_&_graphs_computed_risk_scre.json",

  "alphas": [0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2],

  "hyperparams": {
    "evaluation": {
      "C": 6.0,
      "beta_mix": 0.5,
      "temp": 0.2,
      "beta": 8.0,
      "gamma": 1.0,
      "lambda_": 1.0
    },
    "training": {
      "C": 6.0,
      "beta_mix": 1.0,
      "temp": 0.2,
      "beta": 60,
      "gamma": 1,
      "lambda_": 1
    }
  },

  "training": {
    "n_trials": 20,
    "n_epochs": 50,
    "learning_rate": 0.01,
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "cal_ratio": 0.5
  },

  "prediction": {
    "prob_thresh": 0.5
  }
}
```

To change settings, either:
1. Edit `evaluation_config.json` (recommended)
2. Override via command-line flags

## Common Use Cases

### 1. Quick Sanity Check

Run all evaluations in quick mode:
```bash
python experiments/run_all_evaluations.py --quick
```

### 2. Debug a Specific Example

Check why calibration differs for example 10:
```bash
python experiments/evaluation_cli.py calibration --index 10 --debug
```

### 3. Full Evaluation with Custom Dataset

Run all evaluations on a different dataset:
```bash
python experiments/run_all_evaluations.py --dataset data/my_dataset.json
```

### 4. Single Alpha Aggregate

Evaluate only alpha=0.05 across the dataset:
```bash
python experiments/evaluation_cli.py prediction --aggregate --alpha 0.05
```

### 5. Extended Training

Run training with more epochs and trials:
```bash
python experiments/evaluation_cli.py training --aggregate --epochs 200 --trials 50
```

## Command-Line Options

### Common Options (all evaluations)
- `--dataset PATH` - Override dataset path
- `--debug` - Enable debug output
- `--alpha FLOAT` - Set alpha level (single mode default: 0.1)
- `--aggregate` - Run in aggregate mode instead of single mode

### Calibration/Prediction Only
- `--index INT` - Example index for single mode (default: 0)

### Prediction Only
- `--prob-thresh FLOAT` - Probability threshold for binarization (default: 0.5)

### Training Only
- `--epochs INT` - Max training epochs (default: from config)
- `--trials INT` - Number of trials for aggregate mode (default: from config)
- `--seed INT` - Random seed (default: 42)
- `--no-debug` - Disable training debug output

## Output Files

After running aggregate evaluations, you'll find:

### Calibration
- `experiments/plots/calibration/calibration_error_vs_alpha.png` - Error trend plot
- `experiments/plots/calibration/calibration_metrics.json` - Detailed metrics

### Prediction
- `experiments/plots/prediction/prediction_agreement_vs_alpha.png` - Agreement metrics plot
- `experiments/plots/prediction/prediction_exact_match_vs_alpha.png` - Exact match rate plot
- `experiments/plots/prediction/prediction_metrics.json` - Detailed metrics

### Training
- `experiments/plots/training/training_claims_retained_vs_alpha.png` - Learned vs baseline plot
- `experiments/plots/training/training_coverage_validation.png` - Coverage validation plot
- `experiments/plots/training/training_metrics.json` - Detailed metrics

## Architecture

### Core Components

**EvaluationRunner** - Main class that orchestrates all evaluations
- Handles both single and aggregate modes
- Manages dataset loading and iteration
- Generates plots and exports metrics

**ComparisonType Enum**
- `CALIBRATION` - Hard vs soft tau comparison
- `PREDICTION` - Hard vs soft prediction sets
- `TRAINING` - Learned vs baseline models

**EvaluationMode Enum**
- `SINGLE` - One example/trial
- `AGGREGATE` - Full dataset

### Comparison Functions

Three core comparison functions (in `evaluation_framework.py`):
1. `compare_calibration_single()` - Compare tau thresholds
2. `compare_prediction_single()` - Compare prediction sets
3. `train_and_evaluate_single()` - Train and compare models

These can be imported and used directly in custom scripts.

## Python API

You can also use the evaluation framework directly in Python:

```python
from evaluation_framework import EvaluationRunner, ComparisonType, EvaluationMode
from evaluation_config import get_config

# Load config
config = get_config()

# Create runner
runner = EvaluationRunner(ComparisonType.CALIBRATION, config)

# Run single example
metrics = runner.run(
    EvaluationMode.SINGLE,
    dataset_path=config.get_dataset(),
    dataset_idx=0,
    alpha=0.1,
    hyperparams=config.get_hyperparams()
)

# Run aggregate evaluation
results = runner.run(
    EvaluationMode.AGGREGATE,
    dataset_path=config.get_dataset(),
    alphas=config.get_alphas(),
    hyperparams=config.get_hyperparams()
)

# Generate plots and export
runner.generate_plots(results)
runner.export_metrics(results)
```

## Migration from Old System

If you were using the old test files, here are the equivalents:

### Old Test Files → New CLI

```bash
# Old: python test_calibration_hard_vs_soft.py --index 5 --debug
# New:
python evaluation_cli.py calibration --index 5 --debug

# Old: python test_prediction_hard_vs_soft.py --alpha 0.1
# New:
python evaluation_cli.py prediction --alpha 0.1

# Old: python test_training_pipeline.py --epochs 200
# New:
python evaluation_cli.py training --epochs 200
```

### Old Aggregate Files → New CLI

```bash
# Old: python aggregate_calibration_comparison.py --debug
# New:
python evaluation_cli.py calibration --aggregate --debug

# Old: python aggregate_prediction_comparison.py
# New:
python evaluation_cli.py prediction --aggregate

# Old: python aggregate_training_evaluation.py --trials 20
# New:
python evaluation_cli.py training --aggregate --trials 20
```

## Tips

1. **Start with quick mode**: Use `--quick` flag to test with fewer trials
2. **Use debug mode**: `--debug` flag shows detailed progress
3. **Test single examples first**: Debug with single mode before running aggregate
4. **Check the config**: Verify `evaluation_config.json` has the right settings
5. **Monitor plots**: Results are continuously saved to `experiments/plots/`

## Troubleshooting

**Q: Evaluations are taking too long**
- Use `--quick` flag for faster testing
- Reduce `n_trials` in config for training
- Run single alpha: `--alpha 0.05`

**Q: How do I change hyperparameters?**
- Edit `evaluation_config.json` for persistent changes
- Or override via code using the Python API

**Q: Where are the results saved?**
- Plots: `experiments/plots/{calibration,prediction,training}/`
- Metrics: `experiments/plots/{type}/{type}_metrics.json`

**Q: Can I run evaluations in parallel?**
- Not currently supported
- Use `run_all_evaluations.py` for sequential batch runs

## Examples

See the output of these commands for example results:

```bash
# Quick overview of all evaluations
python experiments/run_all_evaluations.py --quick

# Detailed calibration analysis
python experiments/evaluation_cli.py calibration --aggregate --debug

# Debug specific training trial
python experiments/evaluation_cli.py training --alpha 0.05 --seed 42 --debug
```
