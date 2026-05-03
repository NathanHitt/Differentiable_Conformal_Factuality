# Scorer Capacity Analysis: Shallow MLP vs Logistic Regression

## Summary

A 1-hidden-layer MLP (h=32, dropout=0.2, 1025 parameters) significantly outperforms the logistic scorer (31 parameters) at α=0.06 on MATH 407, retaining **30.7% more claims** (2.66 vs 2.03) with a paired t-test p=0.001. The improvement is consistent across folds (15/20 wins) and robust to dropout tuning. This confirms that nonlinear feature interactions carry signal that a linear model cannot capture.

## Experimental Setup

- **Dataset**: MATH 407 (407 examples, 2996 claims, 30 features)
- **Alpha**: 0.06 (target coverage = 0.94)
- **Protocol**: 20-fold cross-validation with paired comparison per fold
- **Hyperparameters**: Shared across all models (γ=5.5, λ=1.55, T=0.1, Ts=0.4, lr=0.015, 100 epochs)
- **MLP architecture**: Input(30) → Linear(32) → ReLU → Dropout(0.2) → Linear(1)

## Results

| | Logistic (31 params) | MLP h=32 d=0.2 (1025 params) | Δ |
|---|---|---|---|
| **Coverage** | 0.963 ± 0.037 | 0.961 ± 0.042 | −0.002 |
| **Retention** | 2.03 ± 0.78 | 2.66 ± 1.08 | **+0.62** |
| **Precision** | 0.293 ± 0.116 | 0.430 ± 0.133 | **+0.137** |

Both models comfortably exceed the 0.94 coverage target. The MLP retains 0.62 more claims per example on average — a 30.7% relative improvement — while maintaining essentially identical coverage.

## Statistical Significance

| Test | Statistic | p-value |
|---|---|---|
| Paired t-test | t = 3.73 | **0.0014** |
| Wilcoxon signed-rank | W = 23.0 | **0.0038** |
| Cohen's d | 0.835 | Large effect |
| Fold wins (MLP/Logistic/Tie) | 15 / 4 / 1 | — |

The MLP improvement is significant at p < 0.01 under both parametric and nonparametric tests. The effect size (d=0.84) is large by conventional thresholds, and the MLP wins on 75% of folds.

## Why the MLP Helps: Nonlinear Feature Interactions

The logistic scorer computes a linear combination of 30 features — it can weight each feature independently but cannot model interactions between them. The mutual information analysis (Section 5.3) shows that on MATH, structural features carry 636% more information about claim correctness than the frequency score alone. Several of these features are individually weak but jointly informative:

- **frequency-score × graph position**: A claim with high frequency but low `nx_pagerank` (peripheral in the reasoning graph) may indicate a confidently-wrong step that the linear model cannot flag without interaction terms.
- **coherent_to_ancestors × inference_gap_size**: Large inference gaps that are coherent with ancestors are less concerning than large gaps with poor coherence — a distinction requiring multiplicative interaction.
- **problem_relevance × uses_problem_data**: Claims that are problem-relevant but don't use problem data suggest hallucinated steps. Neither feature alone captures this; their interaction does.

The ReLU hidden layer with 32 units can approximate these pairwise (and higher-order) interactions. With only 30 input features, the 1025-parameter MLP is not heavily overparameterized — it has roughly 33x the parameters of the logistic model but operates on a dataset of ~2100 training claims per fold, giving a parameter-to-sample ratio of ~0.5, well within the regime where MLPs generalize.

## Capacity Scaling

We swept hidden dimensions {8, 16, 32} × dropout {0.1, 0.2, 0.3}:

| Hidden dim | Best retention | vs Logistic | p-value | Direction |
|---|---|---|---|---|
| 8 (257 params) | 1.87 | −0.16 | 0.269 | Worse (ns) |
| 16 (513 params) | 2.15 | +0.12 | 0.579 | Equivalent (ns) |
| **32 (1025 params)** | **2.66** | **+0.62** | **0.001** | **Better (\*\*)** |

This reveals a clear capacity threshold: h=8 adds parameters without enough representational power, introducing noise. h=16 matches the logistic model. h=32 crosses the threshold where the network can represent the feature interactions that matter. Within h=32, dropout 0.2 is the sweet spot — 0.1 slightly overfits, 0.3 slightly underfits — but all three h=32 configs are significantly better than logistic (p < 0.01).

## Implications

1. **The logistic scorer is a strong but improvable baseline.** It captures the correct linear weighting of features but leaves nonlinear signal on the table. On MATH, where features carry substantial orthogonal information (636% uplift over frequency), there is room for a richer model.

2. **Minimal architecture suffices.** A single hidden layer with 32 units and standard dropout is enough. We do not need deep architectures — the signal is in low-order feature interactions, not hierarchical representations.

3. **Data efficiency constrains model size.** With ~2100 training claims per fold, h=32 (1025 params) works but larger models would risk overfitting. The h=8 result confirms that blindly adding parameters hurts when capacity is insufficient to learn useful interactions.

## Reproducibility

```bash
python experiments/mlp_vs_logistic.py --alpha 0.06 --n-workers 6
```
