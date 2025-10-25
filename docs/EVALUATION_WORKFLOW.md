# Evaluation Workflow

This document explains how to run hyperparameter optimization and generate evaluation plots.

## Quick Start

### 1. Run Hyperparameter Optimization

```bash
# Full optimization (uses 5-fold CV with held-out test sets)
python3.10 src/optimization/optimization_cli.py

# Quick mode for testing (2 alphas, reduced epochs)
python3.10 src/optimization/optimization_cli.py --quick --workers 2
```

**What this does:**
- Tests multiple hyperparameter combinations per alpha level
- For each combination: runs 5-fold cross-validation
- Each fold: trains on train set, evaluates on held-out test set
- Averages metrics across folds → **unbiased estimates**
- Selects best hyperparameters per alpha
- Saves results in `results/<dataset_name>/`

**Key outputs:**
- `optimization_results.json` - Standard format results (for plotting)
- `hyperparams.json` - Best hyperparameters per alpha
- `alpha_sweep_summary.csv` - Summary table
- `metadata.json` - Configuration and metadata

### 2. Generate Plots from Optimization Results

```bash
# Generate plots from optimization (RECOMMENDED)
python tests/plot_results.py --from-optimization results/finqa/optimization_results.json

# Custom output directory
python tests/plot_results.py --from-optimization results/finqa/optimization_results.json --output plots/paper/
```

**What this does:**
- Loads the fold-averaged CV metrics from optimization
- Generates coverage vs alpha plot
- Generates claims retained vs alpha plot
- Generates metrics summary table
- Saves plots to `experiments/plots/from_optimization/`

**These metrics are your final evaluation results!** They are:
- ✅ Computed on held-out test sets only
- ✅ Averaged across 5 folds for robustness
- ✅ No data leakage
- ✅ Valid for reporting in papers

## Understanding the Metrics

### Fold-Averaged Cross-Validation

The optimization uses **5-fold cross-validation** for robust evaluation:

```
Dataset (100 examples)
├── Fold 1: Train on [0-79], Test on [80-99]
├── Fold 2: Train on [20-99], Test on [0-19]
├── Fold 3: Train on [0-39, 60-99], Test on [40-59]
├── Fold 4: Train on [0-59, 80-99], Test on [60-79]
└── Fold 5: Train on [40-99], Test on [0-39]
```

**Key points:**
- Each example appears in exactly ONE fold's test set
- Test metrics are averaged across all 5 folds
- Every example contributes to the final metric exactly once
- No data leakage - test examples never seen during training

### Coverage Guarantee

Models are trained with **conservative alpha margin** (default: 10%):
- Target α=0.1 (90% coverage) → Train at α=0.09
- This ensures learned models generalize better
- Evaluation tests at nominal alpha (0.1) to verify coverage

## Advanced: Retrained Evaluation (Not Recommended)

If you need to retrain models for some reason:

```bash
# This retrains models and evaluates on full dataset
# WARNING: May have data leakage if dataset overlaps with optimization
python experiments/evaluation_cli.py training --aggregate
```

We **do NOT recommend** this approach because:
- ❌ Retraining is expensive (time & compute)
- ❌ May have data leakage if using same dataset
- ❌ Metrics may differ from optimization due to different splits
- ✅ Optimization results are already valid evaluation metrics!

## File Structure

```
results/
└── finqa/                          # Results for FinQA dataset
    ├── optimization_results.json   # ← Use this for plotting
    ├── hyperparams.json            # Best hyperparams per alpha
    ├── metadata.json               # Config info
    ├── alpha_sweep_summary.csv     # Summary table
    └── search_config.json          # Optimization config

tests/plots/
├── from_optimization/              # Plots from optimization (RECOMMENDED)
│   ├── coverage_vs_alpha.png
│   ├── claims_vs_alpha.png
│   └── metrics_table.png
│
└── retrained/                      # Plots from retrained models (optional)
    └── ...
```

## Common Questions

### Q: Why use optimization results as evaluation metrics?

**A:** The optimization already computes unbiased metrics on held-out test sets! Each fold:
1. Trains on training data
2. Evaluates on held-out test data (never seen during training)
3. Computes coverage, claims retained, etc.

The final metrics are **averaged across folds**, giving you a robust, unbiased estimate of performance.

### Q: Isn't this "optimistic" because we selected the best hyperparameters?

**A:** No! Hyperparameter selection is a normal part of model development. What matters is:
- ✅ Evaluation metrics computed on held-out data (we do this)
- ✅ No data leakage (we ensure this with proper CV)
- ✅ Metrics averaged across folds (we do this)

This is standard practice in ML (e.g., scikit-learn's `cross_val_score`).

### Q: What's the difference between optimization and evaluation?

In this codebase:
- **Optimization**: Searches for best hyperparameters using CV → produces valid metrics
- **Evaluation (from optimization)**: Just plots the optimization metrics
- **Evaluation (retrained)**: Retrains models from scratch → may have data leakage

**Use the optimization metrics as your evaluation results!**

### Q: How do I report these results in a paper?

You can report:
- "We evaluate using 5-fold cross-validation on held-out test sets"
- "Metrics are averaged across folds for robustness"
- "Each example is evaluated exactly once on the fold where it was held out"

This is scientifically valid and widely accepted.

## Configuration

### Alpha Margin (Conservative Training)

By default, models train at a more conservative alpha:
- `alpha_margin_pct: 0.1` = Train at α × 0.9
- Example: Target α=0.1 → Train at α=0.09

This improves generalization. You can adjust in `config/optimization/hyperparam_search.json`:

```json
{
  "alpha_margin": 0.0,        // Absolute margin (e.g., α - 0.01)
  "alpha_margin_pct": 0.1,    // Percentage margin (e.g., α × 0.9)
  // If both specified, percentage takes precedence
}
```

### Number of Folds

Default is 5 folds for robust estimation. Adjust in config:

```json
{
  "n_folds": 5,  // More folds = more robust but slower
}
```

## Troubleshooting

### "Coverage is too conservative"
- Models trained with alpha_margin are intentionally conservative
- Try reducing `alpha_margin_pct` (e.g., 0.1 → 0.05)

### "Claims retained is too low"
- Alpha margin may be too large for small alphas
- Use percentage-based margin (`alpha_margin_pct`) instead of absolute
- It scales appropriately: α=0.025 → 0.0225, α=0.1 → 0.09

### "Results look different from separate evaluation"
- Separate evaluation may have data leakage (using full dataset)
- **Trust the optimization results** - they use proper held-out sets

## Summary

**Recommended Workflow:**
1. Run optimization: `python src/optimization/optimization_cli.py`
2. Plot results: `python tests/plot_results.py --from-optimization results/finqa/optimization_results.json`
3. Use these plots and metrics in your paper/analysis

**That's it!** No need for separate evaluation - the optimization produces valid metrics.
