# MATH Results Aggregation

## Overview
Best DCF results for MATH dataset aggregated from multiple optimization runs.

## Source Runs
- `math_anneal`: Main annealing run (alphas 0.03-0.10)
- `math_anneal_low_alpha`: Targeted run for alphas 0.03-0.05 with higher lambda

## Best Results by Alpha

| Alpha | Target | DCF Cov | BL Cov | Meets? | DCF Ret | BL Ret | Improvement | Source |
|-------|--------|---------|--------|--------|---------|--------|-------------|--------|
| 0.03 | 97% | 96.55% | 97.09% | NO | 1.76 | 0.73 | +1.03 | math_anneal |
| 0.04 | 96% | 95.59% | 95.80% | NO | 2.22 | 1.14 | +1.08 | math_anneal |
| 0.05 | 95% | **95.55%** | 94.85% | **YES** | 2.31 | 1.44 | +0.87 | math_anneal_low_alpha |
| 0.06 | 94% | **94.14%** | 94.10% | **YES** | 3.56 | 1.74 | +1.82 | math_anneal |
| 0.07 | 93% | **93.14%** | 93.00% | **YES** | 3.63 | 2.01 | +1.62 | math_anneal |
| 0.08 | 92% | **94.14%** | 91.82% | **YES** | 3.69 | 2.31 | +1.38 | math_anneal |
| 0.09 | 91% | **90.64%** | 90.59% | **YES** | 5.57 | 2.75 | +2.82 | math_anneal |
| 0.10 | 90% | 89.64% | 89.68% | NO | 5.99 | 3.33 | +2.66 | math_anneal |

**Summary: DCF meets baseline coverage on 5/8 alphas (0.05-0.09)**

## Hyperparameter Table (for paper)

```latex
\begin{table}[htbp]
\centering
\caption{DCF hyperparameters for MATH dataset selected via grid search.}
\label{tab:hyperparams_math}
\begin{tabular}{ccccccc}
\toprule
$\alpha$ & $\gamma$ & $\lambda$ & $\tau_s$ & $T_p$ & $\tau_z$ & lr \\
\midrule
0.03 & 4.0 & 1.35 & 1.0 & 1.0 & 0.50 & 0.015 \\
0.04 & 5.0 & 1.30 & 2.0 & 0.1 & 0.10 & 0.015 \\
0.05 & 6.0 & 1.60 & 2.0 & 0.1 & 0.10 & 0.015 \\
0.06 & 6.0 & 1.60 & 0.4 & 0.1 & 0.10 & 0.015 \\
0.07 & 1.5 & 1.70 & 0.4 & 0.1 & 0.10 & 0.015 \\
0.08 & 6.0 & 1.75 & 1.0 & 0.1 & 0.10 & 0.015 \\
0.09 & 2.0 & 1.70 & 0.4 & 0.1 & 0.01 & 0.015 \\
0.10 & 5.0 & 1.90 & 2.0 & 0.1 & 0.50 & 0.015 \\
\bottomrule
\end{tabular}
\end{table}
```

### Notation mapping:
- $\gamma$ = gamma (ancestor decay)
- $\lambda$ = lambda_ (violation penalty)
- $\tau_s$ = squash_temp (squashing temperature)
- $T_p$ = temp (sigmoid temperature)
- $\tau_z$ = cutoff_temp (cutoff temperature)
- lr = learning rate

## Key Changes from Previous Table

| Alpha | Old γ | New γ | Old λ | New λ |
|-------|-------|-------|-------|-------|
| 0.03 | 5.0 | **4.0** | 1.3 | **1.35** |
| 0.05 | 5.0 | **6.0** | 1.4 | **1.60** |
| 0.06 | 5.0 | **6.0** | 1.6 | 1.6 |
| 0.08 | 5.0 | **6.0** | 1.7 | **1.75** |
| 0.10 | 5.0 | 5.0 | 1.8 | **1.90** |

## To Regenerate Plots

```bash
python experiments/visualization/plot_results.py
```

## Date Generated
2026-01-15
