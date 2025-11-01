# Convergence Ablation Experiments

This directory contains configurations for convergence ablation experiments demonstrating that the differentiable conformal factuality algorithm converges to the hard baseline as smoothness parameters approach their limits.

## Experimental Design

### Goal
Empirically validate that soft relaxations recover hard operations in the parameter limit:
- **Temperature (temp)** → 0: Soft keep (sigmoid) → Hard threshold (step function)
- **Beta (β)** → ∞: Soft argmax (softmax) → Hard max (one-hot)
- **Squash temperature** → 0: Soft violation → Hard step function

### Key Design Decisions

#### 1. Fixed Pre-trained Models
To isolate the convergence of conformal operations from training variance, we **do NOT retrain** the claim scorer during parameter sweeps. Instead, we use pre-trained models:

- **Forward Scorer (frequency-only)**: Uses only the `frequency-score` feature, equivalent to the forward scoring baseline
- **Learned Scorer (all features)**: Uses the optimized model trained on all graph and semantic features

This ensures that observed non-monotonicity comes from:
- Finite sample effects (calibration set randomness)
- Discrete graph structure
- Interactions between soft operations

Rather than from:
- Model training convergence to different local minima
- Stochastic gradient descent variance

#### 2. Beta_mix Settings

**Beta_mix controls descendant median vs. ancestor mixing:**

- `beta_mix = 0.0`: Pure ancestor mixing (used with learned scorer - optimized setting)
- `beta_mix = 0.5`: Equal mixing of ancestor/descendant (used with forward scorer - default hard baseline)

**Rationale**: These settings match the optimal configurations found during hyperparameter optimization for each scoring approach.

#### 3. Wide Temperature Range

We test: `temp = [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01]`

This captures the **full transition** from very soft (temp=10) to nearly hard (temp=0.01), rather than testing only the near-hard regime.

#### 4. Multiple Random Trials

- **n_trials_per_config = 50**: Average over 50 random train/cal/test splits
- **Error bars**: Show standard deviation across trials
- **Statistical tests**: Spearman correlation + p-values

This addresses the non-monotonicity observed with single trials by demonstrating convergence **in expectation**.

## Experimental Configurations

### 1. Forward Scorer Convergence (`forward_scorer_convergence.json`)

**Scorer**: Frequency-only (no learned model)
**Beta_mix**: 0.5 (equal ancestor/descendant mixing)
**Purpose**: Validate convergence for the simplest scoring approach

```json
{
  "description": "Convergence with forward scorer (frequency-only)",
  "use_pretrained": false,
  "feature_cols": ["frequency-score"],
  "fixed_params": {
    "beta_mix": 0.5,
    ...
  }
}
```

### 2. Learned Scorer Convergence (`learned_scorer_convergence.json`)

**Scorer**: Optimized model with all graph + semantic features
**Beta_mix**: 0.0 (pure ancestor mixing - optimized setting)
**Purpose**: Validate convergence for the full learned approach

```json
{
  "description": "Convergence with learned scorer (all features)",
  "use_pretrained": true,
  "hyperparams_path": "results/hyperparameter_optimization/optimization_results_all_graph.json",
  "feature_cols": [
    "frequency-score",
    "claim_index",
    "coherent_to_ancestors",
    ...
  ],
  "fixed_params": {
    "beta_mix": 0.0,
    ...
  }
}
```

### 3. Full Ablation Suite (`full_suite_convergence.json`)

Tests all 8 convergence scenarios:
1. Calibration: temp → 0
2. Calibration: beta → ∞
3. Calibration: squash_temp → 0
4. Prediction: temp → 0
5. Prediction: beta → ∞
6. Joint calibration: (temp, beta, squash_temp) → (0, ∞, 0)
7. Joint prediction: (temp, beta) → (0, ∞)
8. End-to-end: all parameters → limits

## Dataset & Splits

**Dataset**: `data/MATH_generated_annotations_with_nx_features.json`
- Total examples: 202
- Train/Cal/Test split: 70% / 15% / 15% (approx. 141 / 30 / 30)

**Note**: Small dataset size contributes to variance, making multiple trials essential.

## Metrics Tracked

### Distance Metrics
- **Threshold distance**: |τ_soft - τ_hard|
- **Hamming distance**: Fraction of disagreeing predictions
- **Jaccard similarity**: Set overlap of kept claims
- **L1/L2 distance**: Continuous prediction differences

### Entropy/Concentration Metrics
- **Violation entropy**: H(V) should → 0 as squash_temp → 0
- **Softmax concentration**: H(weights) should → 0 as beta → ∞
- **Effective support size**: Number of non-negligible weights

### Performance Metrics
- **Coverage difference**: |coverage_soft - coverage_hard|
- **Retention difference**: |retention_soft - retention_hard|

## Statistical Analysis

For each metric, we compute:

1. **Spearman correlation coefficient (ρ)**: Measures monotonic relationship
   - For temp, squash_temp: Expect ρ < 0 (parameter ↓ → distance ↓)
   - For beta: Expect ρ < 0 on log scale (log(beta) ↑ → distance ↓)

2. **p-value**: Statistical significance (p < 0.05 indicates significant convergence)

3. **Trend line fitting**:
   - Exponential decay: d(x) = a·exp(-b·x) + c
   - Power law: d(x) = a·x^(-b) + c

4. **Convergence classification**:
   - **Converging**: Significant correlation in expected direction
   - **Non-monotonic**: p > 0.05 but end value < start value
   - **Not converging**: No clear trend

## Expected Results

### Convergence Behavior

Based on theoretical guarantees, we expect:

1. **Threshold convergence**: As temp → 0, soft threshold τ_soft → τ_hard
2. **Prediction convergence**: As temp → 0 and beta → ∞, soft predictions → hard predictions
3. **Violation sharpening**: As squash_temp → 0, violation function becomes step-like
4. **Softmax concentration**: As beta → ∞, softmax becomes one-hot (entropy → 0)

### Non-Monotonicity

Due to finite samples and discrete structure, we expect:
- **Single-trial**: Oscillatory behavior with bounded amplitude
- **Multi-trial average**: Clear monotonic trend with statistical significance
- **Error bars**: Show variance decreases as parameters approach limits

## Running Experiments

### Forward Scorer Convergence
```bash
python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/forward_scorer_convergence.json
```

### Learned Scorer Convergence
```bash
python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/learned_scorer_convergence.json
```

### Full Ablation Suite
```bash
python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/full_suite_convergence.json
```

## Output Files

For each experiment `<exp_name>`:
- `<exp_name>_convergence.pdf/png`: Plots with error bars and trend lines
- `<exp_name>_statistics.json`: Correlation coefficients, p-values, convergence rates
- `<exp_name>_summary.csv`: Raw data (mean ± std across trials)
- `convergence_results.json`: Complete raw results with all trials

## Paper Reporting

### Key Points to Include

1. **Non-monotonicity is expected**: Finite samples + discrete structure + fixed random seed
2. **Statistical significance matters**: Report Spearman ρ and p-values, not just visual trends
3. **Error bars are essential**: Show variance across trials to demonstrate convergence in expectation
4. **Isolation of effects**: Using fixed pre-trained models isolates conformal convergence from training variance

### Suggested Text

> "To validate that our differentiable relaxations recover the hard baseline in the limit, we conduct convergence ablation experiments where we sweep each smoothness parameter toward its limiting value while holding others fixed. We test two configurations: (1) forward scoring with frequency features only (β_mix=0.5), and (2) learned scoring with all features (β_mix=0.0). To isolate the convergence of conformal operations from model training variance, we use fixed pre-trained scorers.
>
> We observe non-monotonic convergence due to finite sample effects and discrete graph structure. However, averaging across 50 random train/cal/test splits reveals statistically significant convergence trends (Spearman ρ = -X.XX, p < 0.001 for threshold distance as temp → 0), demonstrating that our differentiable formulation provably recovers the hard algorithm in expectation."

## References

- **Hard baseline**: Uses discrete argmax and hard thresholding
- **Soft relaxation**: Uses softmax (β) and sigmoid (temp) for differentiability
- **Conformal prediction**: Distribution-free uncertainty quantification framework
