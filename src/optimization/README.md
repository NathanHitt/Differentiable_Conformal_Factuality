# Full Hyperparameter Optimization Pipeline

This pipeline runs all hyperparameter configurations, selects the best one based on claim retention boost, and generates final comparison plots.

## Quick Start

```bash
# Run the full pipeline
python src/optimization/full_optimization_pipeline.py

# Dry run (list configs without running)
python src/optimization/full_optimization_pipeline.py --dry-run

# Run specific configs only
python src/optimization/full_optimization_pipeline.py --configs hyperparam_search_math_frequency_only hyperparam_search_math_all
```

## Pipeline Overview

The pipeline consists of three stages:

### 1. Hyperparameter Optimization
- Runs all configs in `config/optimization/` with `--quick` flag (bypasses confirmation prompts)
- Each config tests different feature sets and hyperparameter combinations
- Uses grid search with cross-validation
- Outputs results to `results/optimization/`

### 2. Best Configuration Selection
- Compares all optimization results
- Selects the configuration with highest **claim retention boost** vs. hard baseline
- Logs all hyperparameters and metrics

### 3. Final Comparison
- Uses best hyperparameters to run comprehensive comparison
- Generates plots comparing soft vs. hard methods
- Runs with 100 trials for robust statistics
- Outputs to `results/ablation/final_optimized/`

## Hyperparameter Reference

### Core Differentiable Parameters

**Temperature (T_p)** - `temp`
- Controls sigmoid sharpness in soft keep operation
- Lower → sharper (closer to step function)
- Typical range: [0.1, 1.0]

**Beta (β)** - `beta`
- Controls softmax sharpness in soft argmax over thresholds
- Higher → sharper (closer to hard argmax)
- Typical range: [1, 100]

**Gamma (γ)** - `gamma`
- Ancestor coherence decay factor
- 1.0 = full weight to ancestors, 0.0 = no weight
- Typical range: [0.5, 2.0]

**Lambda (λ)** - `lambda_`
- Violation penalty weight in calibration
- Higher → more conservative (penalizes violations more)
- Typical range: [0.5, 2.0]

**Squash Temperature (T_v)** - `squash_temp`
- Controls violation squashing sharpness
- Lower → sharper binary violations
- Typical range: [0.5, 1.5]

**Epsilon Quantile (ε_q)** - `eps_q` ✨ NEW
- Soft quantile regularization strength (temperature for differentiable sorting)
- Controls smoothness of the soft quantile approximation
- Lower → closer to hard quantile (less smooth)
- Higher → smoother approximation (more differentiable)
- Default: 1e-4
- Typical range: [1e-5, 1e-3]

### Training Parameters

**Learning Rate** - `lr`
- Gradient descent step size
- Typical range: [0.001, 0.05]

**Epochs** - `n_epochs`
- Number of training iterations
- Typical: 50-200

### Non-Differentiable Parameters

**C** - Risk transformation constant
- `risk = C - score + noise`
- Fixed: 6.0

**Beta Mix** - `beta_mix`
- Mixing parameter for descendant information in risk computation
- Fixed: 0.5 for graph methods, 0.0 for frequency-only

## Adding ε_q to Configs

To add the soft quantile hyperparameter to optimization configs:

```json
{
  "search_space": {
    "temp": [0.1, 0.2, 0.5, 1.0],
    "beta": [1, 5, 40, 100],
    "gamma": [1],
    "lambda_": [0.8, 1, 1.2],
    "squash_temp": [0.8, 1.0],
    "eps_q": [0.0001],  // ← Add this
    "lr": [0.015]
  }
}
```

For grid search, you can test multiple values:
```json
"eps_q": [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]
```

## Logs and Results

### During Optimization

Progress is displayed with tqdm progress bars:
```
Optimization configs: 100%|████████| 7/7 [2:34:12<00:00, 1321.23s/config]
```

### Log File

All output is saved to `results/optimization/full_pipeline_<timestamp>.log`:
- Hyperparameter configurations
- Training progress
- Metrics for each config
- Best configuration selection
- Final comparison results

### Output Structure

```
results/
├── optimization/
│   └── full_pipeline_<timestamp>.log    # Complete log
├── [config_name]/                       # Per-config results
│   └── optimization_results_*.json
└── ablation/
    └── final_optimized/                 # Final comparison plots
        ├── retention_vs_alpha.pdf
        ├── coverage_vs_alpha.pdf
        └── ...
```

## Understanding Results

The pipeline selects the best config based on **claim retention boost**:

```
Retention Boost = (Soft Method Retention) - (Hard Baseline Retention)
```

This measures how much the soft differentiable method improves retention of true claims compared to the hard conformal factuality baseline.

### Example Output

```
================================================================================
BEST CONFIGURATION SELECTION
================================================================================

hyperparam_search_math_frequency_only: retention boost = +0.1234
hyperparam_search_math_all: retention boost = +0.0987
hyperparam_search_math_frequency_graph: retention boost = +0.1456  ← BEST

✓ Best config: hyperparam_search_math_frequency_graph
  Retention boost: +0.1456

Best hyperparameters:
  temp: 0.2
  beta: 40
  gamma: 1.0
  lambda_: 1.0
  squash_temp: 1.0
  eps_q: 0.0001
  lr: 0.015
```

## Tips

1. **Start with frequency-only** - Fastest to run, good baseline
2. **Add graph features** - Usually improves performance
3. **Tune ε_q last** - After finding good values for other hyperparameters
4. **Use `--dry-run`** - Check configs before long run
5. **Monitor logs** - Watch for NaN losses or poor convergence

## Troubleshooting

**Issue**: Pipeline fails on a config
- **Solution**: Check individual config results in `results/[config_name]/`
- Pipeline continues with other configs

**Issue**: No improvement over baseline
- **Solution**: Try wider search ranges or different feature sets

**Issue**: NaN losses during training
- **Solution**: Reduce learning rate or increase ε_q for stability
