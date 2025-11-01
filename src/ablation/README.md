# Ablation Study Framework

Compares 4 factuality methods on the MATH dataset:

1. **Differentiable Coherent** - Your method (graph structure + learned weights + soft argmax)
2. **Hard Baseline** - Original coherent factuality (graph structure + hard thresholds)
3. **Hashimoto Independent** - Independent factuality (no graph, single feature)
4. **Boosted Independent** - Learned independent (no graph, learned feature weights)

## Quick Start

```bash
# Run full comparison (50 trials × 3 alphas × 4 methods = 600 evaluations)
python src/ablation/comparison_runner.py config/ablation/method_comparison.json

# Results saved to: results/ablation/
```

## Configuration

Edit `config/ablation/method_comparison.json`:

### Key Parameters

```json
{
  "alphas": [0.05, 0.1, 0.15],  // Miscoverage levels to test

  "evaluation_protocol": {
    "n_trials": 50,              // Number of random splits
    "train_ratio": 0.7,
    "cal_ratio": 0.5,            // Fraction of train used for calibration
    "test_ratio": 0.15
  },

  "methods": {
    "differentiable_coherent": {
      "enabled": true,
      "feature_cols": "all",     // Use all graph features
      "hyperparams": {
        "temp": 0.2,
        "beta": 40,              // Soft argmax sharpness
        "gamma": 1.0,            // Ancestor decay
        ...
      }
    },

    "hard_baseline": {
      "enabled": true,
      "feature_cols": ["frequency-score"]  // Single feature
    },

    "hashimoto_independent": {
      "enabled": true,
      "feature_cols": ["frequency-score"]
    },

    "boosted_independent": {
      "enabled": true,
      "feature_cols": "all",     // Learns optimal combination
      "learning_config": {
        "lr": 0.01,
        "n_iters": 100
      }
    }
  }
}
```

## Output

### Terminal Output

```
METHOD: differentiable_coherent
  Alpha: 0.1
    Coverage:        0.9123 ± 0.0234
    Avg Retention:   0.7845 ± 0.0156
    True Retention:  0.8234 ± 0.0189
```

### Files Generated

- `results/ablation/comparison_results.json` - Raw results
- `results/ablation/coverage_comparison.pdf` - Coverage plots
- `results/ablation/retention_comparison.pdf` - Retention plots

## Metrics

- **Coverage**: Fraction of examples where all false claims are rejected (validity)
- **Marginal Coverage**: Average coverage across all claims
- **Avg Retention**: Average % of claims retained
- **True Retention**: Average % of TRUE claims retained (efficiency)

## Architecture

```
src/ablation/
├── base_method.py          # Abstract base class
├── methods.py              # 4 method implementations
├── comparison_runner.py    # Main evaluation runner
└── README.md               # This file

config/ablation/
└── method_comparison.json  # Configuration file
```

## Implementation Details

### DifferentiableCoherent

- Uses: `src/differentiable_conformal_factuality.py`
- Scorer: `ForwardScorer` or `MLPClaimScorer`
- Calibration: `calibrate()` function
- Prediction: `predict()` function with soft argmax

### HardBaseline

- Uses: Hard threshold on risk scores
- Features: Frequency-score only (original paper)
- Calibration: Quantile of risk scores
- Prediction: Binary keep/reject based on threshold

### HashimotoIndependent

- Uses: Standard split conformal per claim
- Features: Frequency-score only
- Calibration: Quantile of per-claim nonconformity scores
- Prediction: Independent per-claim decisions (no coherence)

### BoostedIndependent

- Uses: Learned linear combination of features
- Features: All graph features
- Calibration: Gradient descent to learn weights, then split conformal
- Prediction: Independent decisions with learned weights

## Expected Runtime

On Mac (8 cores):
- Full comparison (50 trials, 3 alphas, 4 methods): ~30-60 minutes
- Per trial: ~30-60 seconds

On GCP c2-standard-8:
- Full comparison: ~15-30 minutes

## Customization

### Add New Method

1. Create class in `methods.py` extending `BaseMethod`
2. Implement `calibrate()` and `predict()`
3. Add to `comparison_runner.py` `create_method()`
4. Add config section to `method_comparison.json`

### Modify Metrics

Edit `BaseMethod.evaluate()` in `base_method.py`

## Troubleshooting

### "No module named 'src.ablation'"

```bash
# Run from repo root
cd /path/to/diff_conf_factuality
python src/ablation/comparison_runner.py config/ablation/method_comparison.json
```

### Out of Memory

Reduce `n_trials` in config or run with fewer methods enabled.

### Boosted learning diverges

Adjust `learning_config.lr` (try 0.001) or `learning_config.n_iters` (try 50).

## Citation

If you use this ablation framework, please cite:

```bibtex
@article{yourpaper2025,
  title={Differentiable Coherent Factuality},
  author={Your Name},
  journal={ICML},
  year={2025}
}
```
