# Ablation Study Framework

This framework provides an extensible way to run ablation studies for the differentiable conformal factuality project.

## Overview

The ablation study framework tests two key hypotheses:

1. **Feature Ablations**: New features from the breakdown prompt (like `overall-risk`, `arithmetic_validity`, etc.) improve claim retention over the baseline `frequency-score`
2. **Method Ablations**: The differentiable conformal procedure is necessary for achieving high claim retention - standard ML models (XGBoost, Linear) trained on accuracy/precision cannot achieve the same results

## Architecture

The framework supports three execution modes:

1. **load_results**: Load pre-computed hyperparameter optimization results (for learned differentiable conformal models)
2. **hard_baseline**: Re-run hard conformal baseline evaluation with different features/scores (no training)
3. **standard_ml**: Train standard ML models (XGBoost, Logistic Regression) and apply post-hoc conformal calibration

This hybrid approach avoids re-training expensive learned models while still allowing fair comparison with baselines and standard ML methods.

## Files

- [`src/optimization/ablation_runner.py`](src/optimization/ablation_runner.py) - Main runner that executes ablation variants
- [`tests/plot_ablations.py`](tests/plot_ablations.py) - Generates comparison plots and tables
- [`config/ablation_study.json`](config/ablation_study.json) - Configuration for ablation experiments

## Configuration

The ablation config has the following structure:

```json
{
  "dataset_path": "data/...",
  "alphas": [0.025, 0.05, 0.075, 0.1],
  "n_folds": 5,
  "base_seed": 42,

  "ablations": {
    "feature_ablations": {
      "enabled": true,
      "variants": [
        {
          "name": "baseline_frequency_only",
          "description": "Baseline: frequency-score only",
          "mode": "hard_baseline",
          "score_type": "frequency-score",
          "beta_mix": 0.5
        },
        {
          "name": "overall_risk_only",
          "description": "Single new feature: overall-risk only",
          "mode": "hard_baseline",
          "score_type": "overall-risk",
          "beta_mix": 0.5
        }
      ]
    },
    "method_ablations": {
      "enabled": true,
      "variants": [
        {
          "name": "hard_baseline",
          "description": "No learning",
          "mode": "hard_baseline",
          "score_type": "frequency-score",
          "beta_mix": 0.5
        },
        {
          "name": "differentiable_conformal",
          "description": "Our method (load pre-computed results)",
          "mode": "load_results",
          "results_path": "results/finqa/optimization_results.json"
        },
        {
          "name": "xgboost_accuracy",
          "description": "XGBoost with post-hoc conformal",
          "mode": "standard_ml",
          "model_type": "xgboost",
          "feature_cols": ["frequency-score", "gpt-score"],
          "n_trials": 3
        }
      ]
    }
  },

  "output": {
    "results_dir": "results/ablations",
    "plots_dir": "tests/plots/ablations"
  }
}
```

### Mode: load_results

Loads pre-computed optimization results from a file:

```json
{
  "name": "differentiable_conformal",
  "mode": "load_results",
  "results_path": "results/finqa/optimization_results.json"
}
```

### Mode: hard_baseline

Runs hard conformal baseline with configurable `beta_mix` and `score_type`:

```json
{
  "name": "frequency_only",
  "mode": "hard_baseline",
  "score_type": "frequency-score",
  "beta_mix": 0.5
}
```

For combined features, use `"score_type": "frequency+risk"` with `feature_weights`:

```json
{
  "name": "frequency_plus_risk",
  "mode": "hard_baseline",
  "score_type": "frequency+risk",
  "beta_mix": 0.5,
  "feature_weights": {
    "frequency-score": 0.5,
    "overall-risk": 0.5
  }
}
```

### Mode: standard_ml

Trains standard ML models (XGBoost or Logistic Regression) and applies post-hoc conformal calibration:

```json
{
  "name": "xgboost_accuracy",
  "mode": "standard_ml",
  "model_type": "xgboost",
  "objective": "binary:logistic",
  "feature_cols": ["frequency-score", "gpt-score"],
  "n_trials": 3
}
```

## Feature Ablations

Tests different feature combinations:

1. **baseline_frequency_only**: Original method using only `frequency-score`
2. **overall_risk_only**: Uses only the new `overall-risk` feature
3. **frequency_plus_risk**: Combines `frequency-score` + `overall-risk`
4. **full_features**: All features from the breakdown prompt

**Expected outcome**: Show that new features improve retention, but only when combined with frequency-score (not alone).

## Method Ablations

Tests different learning approaches:

1. **hard_baseline**: No learning, purely frequency-based conformal prediction
2. **xgboost_accuracy**: XGBoost trained on accuracy (no conformal, no retention objective)
3. **linear_precision**: Linear model trained on precision
4. **differentiable_conformal**: Our method with retention loss under coverage constraints

**Expected outcome**: Show that only differentiable conformal achieves high retention with coverage guarantees.

## Usage

### Running Ablation Study

```bash
# Run all ablations defined in config (from project root)
python3.10 src/optimization/ablation_runner.py --config config/ablation_study.json

# Results saved to: results/ablations/ablation_results.json

# Note: This will run hyperparameter optimization for each variant,
# so it may take a while. Each variant runs the full optimization sweep.
```

### Generating Plots

```bash
# Generate comparison plots
python3.10 tests/plot_ablations.py results/ablations/ablation_results.json

# Plots saved to: results/ablations/plots/
#   - feature_ablations.png (3 subplots: coverage, claims, precision)
#   - method_ablations.png (3 subplots: coverage, claims, precision)
#   - claims_retained_comparison_alpha_0.05.png (bar chart)
#   - ablation_table.md (markdown summary)
```

### Custom Alpha for Bar Chart

```bash
python3.10 tests/plot_ablations.py results/ablations/ablation_results.json --alpha 0.1
```

## Output

The ablation study produces:

1. **ablation_results.json**: Complete results for all variants and alphas
2. **feature_ablations.png**: Comparison plot showing how features affect metrics
3. **method_ablations.png**: Comparison plot showing how methods affect metrics
4. **claims_retained_comparison.png**: Bar chart comparing all variants at specific alpha
5. **ablation_table.md**: Markdown table with all results and key findings

## Expected Results

### Feature Ablations

- **overall-risk alone** should NOT improve over baseline (shows single feature insufficient)
- **frequency + risk** should show improvement (shows features are complementary)
- **full features** should maximize retention (shows all features contribute)

### Method Ablations

- **hard baseline** should have low retention (no learning)
- **XGBoost/Linear** should fail to achieve high retention because:
  - They optimize accuracy/precision, not retention
  - They don't respect conformal coverage constraints
  - They don't use ancestor coherence (graph structure)
- **differentiable conformal** should achieve highest retention while maintaining coverage

## Adding New Ablations

To add a new variant:

1. Edit [`config/ablation_study.json`](config/ablation_study.json)
2. Add new entry to `feature_ablations.variants` or `method_ablations.variants`
3. Specify:
   - `name`: Unique identifier
   - `description`: What this variant tests
   - `feature_cols`: List of feature columns to use
   - `method`: One of: `"hard_baseline"`, `"standard_ml"`, `"differentiable_conformal"`

Example:

```json
{
  "name": "gpt_score_only",
  "description": "GPT-5 scores alone",
  "feature_cols": ["gpt-score"],
  "method": "differentiable_conformal"
}
```

## Implementation Notes

### Reusing Optimization Framework

The ablation runner creates a modified `SearchConfig` for each variant:

```python
# Load base optimization config
base_config = SearchConfig.from_json(config.optimization_config_path)

# Modify for this variant
base_config.feature_cols = variant["feature_cols"]
base_config.alphas = [0.05, 0.1]  # Filter to ablation alphas

# Run hyperparameter search
search = HyperparamSearch(base_config)
results = search.run_alpha_sweep()
```

This ensures:
- Same hyperparameter search space
- Same cross-validation protocol
- Same evaluation metrics
- No code duplication

### Standard ML Methods (TODO)

The `standard_ml` method variants (XGBoost, Linear) are currently **not fully implemented**. To complete:

1. Add support in [`src/training.py`](src/training.py) for non-conformal objectives
2. Train models to optimize accuracy/precision/recall
3. Apply conformal calibration post-hoc (on top of learned scores)
4. Compare retention with differentiable conformal

The key difference:
- **Standard ML**: Learn scores to maximize accuracy → Apply conformal calibration
- **Differentiable conformal**: Learn scores to maximize retention under conformal constraints

## Scientific Value

This ablation study provides evidence for two critical claims in the paper:

1. **Feature engineering matters**: New features from the breakdown prompt (risk, validity, etc.) improve retention
2. **Differentiable conformal is necessary**: Standard ML cannot achieve the same retention because:
   - Conformal calibration is not differentiable without our method
   - Retention loss requires differentiating through coverage constraints
   - Ancestor coherence requires graph-aware training

These ablations strengthen the paper's contribution by showing that both the features AND the method are necessary for the results.
