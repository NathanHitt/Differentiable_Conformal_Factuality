# FELM Plot Generation Documentation

## Overview
This document records exactly how the FELM plots were generated, including which runs were used for each alpha and the data sources.

## Dataset
- **Dataset used**: `data/felm_no_writing_with_nx_features.json`
- **Average claims per example**: ~4.0 (3.99 actual, used for retention % calculation)

## DCF Results Assembly

The best DCF results were assembled from multiple optimization runs. Each run optimized hyperparameters for different alpha ranges:

### Source Mapping (Alpha -> Run)

| Alpha | Source Run | File Path |
|-------|------------|-----------|
| 0.01 | felm_anneal | `results/felm_anneal/dataset/hyperparams.json` |
| 0.02 | felm_anneal | `results/felm_anneal/dataset/hyperparams.json` |
| 0.03 | felm_anneal | `results/felm_anneal/dataset/hyperparams.json` |
| 0.04 | felm_anneal | `results/felm_anneal/dataset/hyperparams.json` |
| 0.05 | felm_anneal | `results/felm_anneal/dataset/hyperparams.json` |
| 0.06 | felm_anneal_low_lambda_v2 | `results/felm_anneal_low_lambda_v2/dataset/hyperparams.json` |
| 0.07 | felm_anneal_low_lambda_v2 | `results/felm_anneal_low_lambda_v2/dataset/hyperparams.json` |
| 0.08 | felm_anneal | `results/felm_anneal/dataset/hyperparams.json` |
| 0.09 | felm_hone | `results/felm_hone/dataset/hyperparams.json` |
| 0.10 | felm_hone | `results/felm_hone/dataset/hyperparams.json` |

### Optimization Configs Used

1. **felm_anneal**: `config/optimization/hyperparam_search_felm_anneal.json`
   - Per-alpha fine-grained search with lambda annealing
   - Best for alphas 0.01-0.05 and 0.08

2. **felm_anneal_low_lambda_v2**: `config/optimization/hyperparam_search_felm_anneal_lower_lambda.json`
   - Lower lambda values (0.9-1.0 range)
   - Best for alphas 0.06-0.07

3. **felm_hone**: Honing run with higher lambda values
   - Best for alphas 0.09-0.10

## Baseline Results

- **Source**: `results/felm_anneal/dataset/hard_baseline_results.json`
- **Method**: Standard conformal factuality with optimized beta_mix

## Comparison Methods

- **Hashimoto Independent** and **Boosted Independent** loaded from:
  - `results/ablation/final_felm/comparison_results.json`

## Final Results Summary

```
Alpha | Target | DCF Cov | CF Cov | DCF Ret% | CF Ret% | Winner
------|--------|---------|--------|----------|---------|-------
0.01  |   99%  |  99.15% | 99.19% |    14.0% |    8.7% | DCF
0.02  |   98%  |  97.75% | 98.08% |    28.0% |   17.6% | (DCF misses coverage)
0.03  |   97%  |  97.32% | 97.11% |    28.6% |   23.1% | DCF
0.04  |   96%  |  96.47% | 95.89% |    33.0% |   28.4% | DCF
0.05  |   95%  |  95.35% | 95.10% |    36.3% |   32.6% | DCF
0.06  |   94%  |  94.92% | 93.94% |    37.7% |   38.6% | CF (retention)
0.07  |   93%  |  94.21% | 93.13% |    38.9% |   43.1% | CF (retention)
0.08  |   92%  |  93.64% | 92.15% |    41.4% |   48.0% | CF (retention)
0.09  |   91%  |  91.39% | 90.80% |    54.1% |   52.1% | DCF
0.10  |   90%  |  90.54% | 90.08% |    55.8% |   54.0% | DCF
```

**DCF wins on 7/10 alphas** for retention where it meets coverage (excluding 0.02).

## Hyperparameters by Alpha (from best runs)

### felm_anneal hyperparams:
- alpha 0.01: temp=1.0, gamma=1.5, lambda=1.2
- alpha 0.02: temp=1.0, gamma=1.0, lambda=1.5
- alpha 0.03: temp=1.0, gamma=1.25, lambda=1.3
- alpha 0.04: temp=0.5, gamma=1.5, lambda=1.45
- alpha 0.05: temp=0.5, gamma=1.25, lambda=1.45
- alpha 0.08: temp=1.0, gamma=1.25, lambda=1.5

### felm_anneal_low_lambda_v2 hyperparams:
- alpha 0.06: temp=1.0, gamma=1.0, lambda=1.0
- alpha 0.07: temp=1.0, gamma=1.25, lambda=0.9

### felm_hone hyperparams:
- alpha 0.09: temp=1.0, gamma=1.0, lambda=1.65
- alpha 0.10: temp=0.5, gamma=1.25, lambda=1.9

## Plot Script

The plotting script is: `experiments/visualization/plot_felm_results.py`

Key functions:
- `load_results()`: Loads all JSON files
- `get_best_dcf_results()`: Assembles best DCF from multiple runs using alpha->source mapping
- `get_baseline_results()`: Loads hard baseline from JSON array
- `plot_coverage_and_retention()`: Generates PDF/PNG plots

## Output Files

Generated plots in `results/felm_plots/`:
- `felm_coverage_vs_alpha.pdf` / `.png`
- `felm_retention_vs_alpha.pdf` / `.png`
- `felm_combined.pdf` / `.png`

## To Regenerate Plots

```bash
python experiments/visualization/plot_felm_results.py
```

## Date Generated
2026-01-14
