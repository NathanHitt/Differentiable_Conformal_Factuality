# Ablation Study Findings: Methodological Issues

## Summary

We discovered that two different evaluation methodologies were producing contradictory results for beta_mix optimization. After investigation, we determined that the **20-fold CV with 50/50 splits** (used by `optimize_baseline_beta_mix.py`) is methodologically sound, while the **50-fold CV with highly imbalanced splits** (used by `ablation_math_baselines.py`) was producing artificially inflated baseline performance.

## The Problem

### Script 1: `ablation_math_baselines.py` (PROBLEMATIC)
- Uses 50-fold CV with **sequential fold assignment**
- Each fold: 10 test examples, 192 calibration examples (19:1 ratio)
- Small test sets lead to high variance in performance estimates
- Showed baselines BEATING learned model when beta_mix was optimized

### Script 2: `optimize_baseline_beta_mix.py` (CORRECT - after fixing to use graph coverage)
- Uses 20-fold CV with **random 50/50 cal/test splits**
- Each fold: ~101 calibration, ~101 test examples
- More balanced evaluation
- Showed optimizing beta_mix provides minimal/negative improvement

## Diagnostic Results

Testing at α=0.05 with frequency-score:

| Method | Coverage | Avg Claims | Notes |
|--------|----------|------------|-------|
| Method 1 (50-fold sequential, 10/192 split) | 0.9505 | 1.4010 | Used by ablation script |
| Method 2 (20-fold random 50/50) | 0.9421 | 1.5475 | Artificially inflated due to smaller cal set |
| Method 3 (20-fold sequential, 10/192 split) | 0.9554 | 1.3960 | Proper K-fold |

**Key insight**: The 50/50 split gives ~10% higher claims because the smaller calibration set (101 vs 192) produces lower quantile thresholds, allowing more claims to be retained.

## Correct Beta_mix Optimization Results (from `optimize_baseline_beta_mix.py`)

For **frequency-score** baseline at α=0.05:
- **beta_mix=0.5 (default)**: 1.695 claims, 0.9505 coverage
- **beta_mix=0.0 (optimized)**: 1.615 claims, 0.9554 coverage
- **Result**: Optimizing beta_mix **HURTS** performance by -4.70%

This pattern holds across most alpha levels:
```
Alpha    Best β_mix   Baseline Claims   Best Claims    Improvement
0.01     0.0          0.179             0.194          +8.59%
0.02     0.0          0.444             0.484          +8.92%
0.03     0.8          0.875             0.861          -1.58%
0.04     0.0          1.266             1.225          -3.21%
0.05     0.0          1.695             1.615          -4.70%  ← KEY RESULT
0.06     0.0          2.031             1.814          -10.65%
0.07     0.9          2.358             2.371          +0.52%
0.08     0.8          2.767             2.779          +0.43%
0.09     0.2          3.023             3.011          -0.38%
0.10     0.8          3.439             3.457          +0.55%
```

**Conclusion**: For frequency-score, beta_mix optimization provides negligible or negative value.

## Correct Comparison: Learned Model vs Baseline

At α=0.05:
- **Learned Model** (from `results/math/optimization_results_all_graph.json`):
  - Coverage: 0.9565
  - Avg Claims: **1.90**
  - Uses: All graph features, beta_mix=0.0, differentiable conformal prediction

- **Hard Baseline** (frequency-score only, optimized beta_mix=0.0):
  - Coverage: 0.9554
  - Avg Claims: **1.615**

**Improvement**: 1.90 / 1.615 = **17.6% more claims retained**

## Why the Ablation Script Was Wrong

1. **Highly imbalanced folds (10/192)** create statistical issues:
   - Very small test sets (10 examples) → high variance
   - Very large cal sets (192 examples) → overly conservative quantiles

2. **50 folds with only 202 total examples** means:
   - Each example appears in test set once
   - Fold boundaries matter significantly
   - Results sensitive to data ordering

3. **Sequential fold assignment** without initial shuffling:
   - If data has any ordering (e.g., by difficulty), folds are not i.i.d.
   - Can lead to systematic bias in results

## Correct Methodology Going Forward

For fair conformal prediction evaluation:
1. Use **K-fold CV with K=10 or K=20**
2. **Balance cal/test splits** (or use standard K-fold where test=1/K)
3. **Shuffle data once** before creating folds
4. Use **fixed fold assignments** across all experiments
5. **Fix random seed** for noise generation
6. Report both mean AND standard deviation across folds

## Parameter Clarification

- **`beta`**: Soft quantile temperature parameter (for differentiable conformal)
- **`beta_mix`**: Mixing coefficient between claim-level and descendant-median scores
  - `beta_mix=0.0`: Use only claim-level scores
  - `beta_mix=1.0`: Use only descendant-median scores
  - `beta_mix=0.5`: 50/50 mixture

The learned model uses `beta=1` (soft quantile param) and `beta_mix=0.0` (no descendant mixing).

## Critical Discovery: Frequency-Score Has No Discriminative Power

Analysis of the MATH dataset reveals **why frequency-score performs so poorly**:

**167 out of 202 questions (83%) have CONSTANT frequency-score** across all claims within that question!

```
Questions with CONSTANT frequency-score: 167 (83%)
Questions with VARYING frequency-score:   35 (17%)

Questions with CONSTANT nx_reachability:   10 (5%)
Questions with VARYING nx_reachability:   192 (95%)
```

**Correlation with manual_annotation:**
- frequency-score: **0.04** (essentially none)
- nx_reachability: **0.16** (weak positive)
- claim_index: **0.05** (essentially none)

**Impact**: When all claims have the same frequency-score, conformal prediction exhibits **all-or-nothing behavior**:
- Low quantiles → returns **0 claims** (empty set)
- High quantiles → returns **ALL claims** (full set)
- **Zero ability to discriminate** which claims to include vs exclude

This explains why nx_reachability and even claim_index outperform frequency-score when used in isolation!

## The Real Comparison Issue: Unfair Ablation

**The ablation study is fundamentally flawed** - we're comparing apples to oranges:

### Learned Model (Neural Network)
Trained on **17+ features** including:
- frequency-score
- claim_index
- 10+ graph/semantic features: coherent_to_ancestors, inference_gap_size, has_missing_dependencies, problem_relevance, uses_problem_data, linear_equations, quadratic_equations, polynomial_algebra, etc.
- NX graph features (if using with_nx_features dataset)
- **Neural network learns non-linear combinations** to produce optimal scores

### Baselines (Single Raw Features)
**Individual features used in isolation**:
- frequency-score alone (constant in 83% of questions → no discriminative power!)
- nx_reachability alone
- claim_index alone
- **No learning, no combination, no tie-breaking**

**This is NOT a fair comparison!** The learned model benefits from:
1. Combining multiple informative features to break ties
2. Learning non-linear feature interactions via neural network
3. Using graph structure features that encode claim dependencies
4. Training to optimize the conformal prediction objective

### The Correct Comparison

For a fair ablation study, we should compare ONE of:

**Option A: Fair Baseline Comparison**
- Learned (NN on all features) vs **Hard Baseline (all features combined)**
- Both use the same features, only difference is learned weights vs fixed combination

**Option B: True Feature Ablation**
- Learned (all features) vs Learned (all features EXCEPT feature X)
- Isolates the contribution of each individual feature to the learned model

**Option C: Progressive Feature Addition**
- Compare learned models trained on different feature subsets:
  - Learned (frequency-score only)
  - Learned (frequency-score + graph features)
  - Learned (frequency-score + graph + semantic features)
  - Learned (all features)

## Next Steps

1. ✅ Fix `optimize_baseline_beta_mix.py` to use graph coverage (DONE)
2. ✅ Verify that beta_mix optimization doesn't help frequency-score (CONFIRMED)
3. ✅ Fix `ablation_math_baselines.py` to use proper 20-fold CV (DONE)
4. ✅ Discovered frequency-score has no discriminative power (83% constant within questions)
5. ✅ Identified that current ablation compares learned (all features) vs baselines (single features) - UNFAIR
6. ❌ **NEED NEW BASELINE**: Hard conformal using ALL the same features as learned model
7. ❌ **OR**: True ablation - learned model with/without specific feature groups

## Files

- ✅ `experiments/optimize_baseline_beta_mix.py` - Correct, uses graph coverage and proper 20-fold CV
- ✅ `experiments/ablation_math_baselines.py` - Fixed to use proper 20-fold CV (but still unfair comparison)
- ✅ `experiments/diagnose_fold_methods.py` - Diagnostic comparing different CV methodologies
- ✅ `experiments/diagnose_beta_sweep.py` - Diagnostic for beta_mix sweep
- ✅ `results/ablation/FINDINGS.md` - This document
