# Feature Orthogonality Analysis: Why DCF's Extra Features Help on MATH but Not FELM

## Summary

A mutual information analysis reveals that on FELM, every graph-structural feature's label information is **fully redundant** with the frequency score — adding 0% orthogonal uplift. On MATH, the same features carry **636% more information** than frequency alone. This explains why DCF's learned scorer provides large gains on MATH but struggles to beat the frequency baseline on FELM, and points toward feature engineering as the key lever for improving DCF on domains where graph structure carries less signal.

## Feature Informativeness: MI(feature, label)

We compute the mutual information between each feature and the binary TRUE/FALSE claim label using k-nearest-neighbor estimation (k=5).

| Feature | MATH MI | FELM MI | FELM / MATH |
|---------|---------|---------|-------------|
| **frequency-score** | **0.014** | **0.170** | **12.1x** |
| coherent_to_ancestors | 0.033 | 0.095 | 2.9x |
| inference_gap_size | 0.037 | 0.072 | 1.9x |
| nx_pagerank | 0.055 | 0.039 | 0.7x |
| uses_problem_data | 0.037 | 0.000 | 0.0x |
| has_missing_dependencies | 0.018 | 0.019 | 1.1x |
| nx_reachability | 0.023 | 0.012 | 0.5x |
| has_unnecessary_dependencies | 0.000 | 0.008 | — |
| nx_closeness | 0.015 | 0.006 | 0.4x |
| nx_is_sink | 0.000 | 0.000 | — |

On MATH, frequency score is one of the *least* informative features (0.014 nats) — outranked by `problem_relevance`, `nx_pagerank`, `inference_gap_size`, `uses_problem_data`, and `coherent_to_ancestors`. On FELM, frequency score is the **most informative feature by far** (0.170 nats), carrying 1.8x more information than the next-best feature.

## Feature Redundancy: MI(feature, frequency-score)

The critical question is not just how informative each feature is, but **how much of that information is already captured by frequency score**.

| Feature | MATH MI w/ freq | FELM MI w/ freq | FELM / MATH |
|---------|----------------|-----------------|-------------|
| coherent_to_ancestors | 0.009 | 0.184 | **20.0x** |
| inference_gap_size | 0.022 | 0.170 | **7.8x** |
| has_missing_dependencies | 0.005 | 0.055 | **10.7x** |
| nx_pagerank | 0.127 | 0.133 | 1.0x |
| has_unnecessary_dependencies | 0.003 | 0.016 | 5.9x |
| uses_problem_data | 0.000 | 0.057 | — |
| nx_closeness | 0.091 | 0.046 | 0.5x |
| nx_reachability | 0.030 | 0.014 | 0.5x |
| nx_is_sink | 0.000 | 0.030 | — |

On FELM, `coherent_to_ancestors` shares **20x more information** with frequency score than on MATH. `inference_gap_size` shares 8x more. `has_missing_dependencies` shares 11x more. On MATH, these structural features are largely independent of frequency; on FELM, they are heavily correlated with it.

## Orthogonal Information: What Features Add Beyond Frequency

We approximate the orthogonal contribution of each feature as MI(feature, label) − MI(feature, frequency-score), capped at zero.

| Feature | MATH Orthogonal | FELM Orthogonal |
|---------|----------------|-----------------|
| uses_problem_data | 0.037 | 0.000 |
| coherent_to_ancestors | 0.024 | 0.000 |
| inference_gap_size | 0.015 | 0.000 |
| has_missing_dependencies | 0.013 | 0.000 |
| nx_reachability | 0.000 | 0.000 |
| nx_pagerank | 0.000 | 0.000 |
| nx_closeness | 0.000 | 0.000 |
| nx_is_sink | 0.000 | 0.000 |
| has_unnecessary_dependencies | 0.000 | 0.000 |
| **Total orthogonal** | **0.089** | **0.000** |

| | MATH | FELM |
|---|------|------|
| Frequency MI(label) | 0.014 nats | 0.170 nats |
| Orthogonal feature MI | 0.089 nats | 0.000 nats |
| **Uplift from extra features** | **636%** | **0%** |
| Mean MI(feature, freq-score) | 0.026 | 0.078 |

On MATH, DCF's extra features provide over 6x more information about the label than frequency score alone. On FELM, they provide zero additional information — everything they know about the label is already encoded in the frequency score.

## Interpretation

The frequency score on FELM is computed by sampling multiple LLM outputs and counting agreement. For factual claims (FELM's domain), this sampling process effectively captures the same signal that structural features measure:

- A claim with poor `coherent_to_ancestors` (weak logical grounding) will also tend to appear inconsistently across samples → low frequency score
- A claim with high `inference_gap_size` (large reasoning leap) will also vary across samples → low frequency score
- A claim with `has_missing_dependencies` (incomplete reasoning chain) will also be unstable across samples → low frequency score

On MATH, this coupling breaks down. Mathematical claims can be consistently wrong (e.g., a systematic algebraic error produces the same wrong intermediate step every time), so frequency score stays high while structural features correctly flag the issue.

## Implication for Future Work

The path to improving DCF on FELM is not tuning hyperparameters or adding more graph features from the same family — it is finding features that are **orthogonal to the frequency signal**. Candidates include:

- **External verification features**: cross-referencing claims against knowledge bases, which captures information the LLM's self-consistency cannot
- **Cross-example features**: how a claim's content relates to similar claims across the dataset, rather than within-graph structure
- **Calibrated confidence features**: using model logits or token-level entropy rather than sample-level frequency, which may capture different aspects of uncertainty

## Reproducibility

```bash
python experiments/feature_mutual_information.py
```

Generates the three-panel comparison figure at `results/analysis/feature_mi_comparison.pdf` and the MI summary at `results/analysis/feature_mi_summary.json`.
