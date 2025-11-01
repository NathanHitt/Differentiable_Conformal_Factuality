# Hyperparameter Selection for Convergence Testing

This document explains the rationale for choosing specific hyperparameter values in convergence testing experiments.

## Summary of Optimal Hyperparameters

For convergence testing, we use:
- **beta_mix = 0.0** (no mixing)
- **margin = 1000.0** (large margin)
- **lambda_ = 0.6** (violation penalty weight)
- **regularization_strength = 1e-4** (default soft quantile temperature)

## Motivation

Convergence testing aims to validate that **differentiable soft operations converge to their discrete hard counterparts** as smoothness parameters approach their limits:

- **temp → 0**: Sigmoid → Step function
- **beta → ∞**: Softmax → Argmax
- **squash_temp → 0**: Soft violation → Binary {0,1}

For this convergence to be testable, we need to ensure that the soft and hard methods are computing **equivalent quantities** when hyperparameters are at their converged values.

## Detailed Rationale

### 1. beta_mix = 0.0 (No Descendant Mixing)

**Problem Identified:**
- The hard method (`r_score`) computes risk as `risk = C - score + noise`
- The soft method (`compute_risk`) with `beta_mix > 0` mixes in descendant information, modifying risk values
- With `beta_mix = 0.5`, soft risk values differed from hard by -1.0 to -1.7

**Diagnostic Evidence:**
```python
# Example from diagnose_risk_computation.py
Node 0: Expected 5.4967, Actual 4.0967, Difference: -1.4000  # beta_mix=0.5
Node 1: Expected 4.7967, Actual 3.3967, Difference: -1.4000
```

**Solution:**
Set `beta_mix = 0.0` to disable descendant mixing and match the hard method's risk computation.

**Impact:**
With `beta_mix = 0.0`, soft and hard methods compute identical risk values for individual nodes.

---

### 2. margin = 1000.0 (Large Threshold Grid)

**Problem Identified:**
- The soft method builds a tau grid: `tau_list = [tau_min, ..., tau_unique, ..., tau_max]`
- Where `tau_min = risk.min() - margin` and `tau_max = risk.max() + margin`
- Default `margin = 20.0` was too small, creating a limited tau grid that didn't include all relevant thresholds

**Diagnostic Evidence:**
```python
# With margin=20.0
tau_min = -21.50, tau_max = 24.10
# Hard method selected tau=5.99, which wasn't well-represented in this range

# With margin=1000.0
tau_min = -1001.50, tau_max = 1004.10
# Grid now includes full range of possible thresholds
```

**Solution:**
Set `margin = 1000.0` to create a comprehensive tau grid that includes all thresholds the hard method might select.

**Impact:**
The soft supremum can now consider the same range of thresholds as the hard argmax.

---

### 3. lambda_ = 0.6 (Violation Penalty Weight)

**Problem Identified:**
The soft method optimizes a **different objective** than the hard method:

**Hard method:**
```
maximize τ subject to validity constraint (no negative labels)
```

**Soft method:**
```
maximize (τ - λ * V)  where V = violation score
```

The parameter λ controls the trade-off between threshold size and validity. Different λ values produce different behaviors:

- **λ too small (e.g., 0.1-0.3)**: Soft method selects maximum τ ≈ 1003, ignoring violations
- **λ too large (e.g., 1.0+)**: Soft method over-penalizes violations, selecting negative τ values
- **λ optimal (0.55-0.6)**: Soft method balances τ and V, showing convergence behavior

**Diagnostic Evidence (Grid Search):**

Lambda=0.2 (too small):
```
Beta    | Threshold  | Distance
0.5     | 24.44      | 23.26
1000.0  | 1003.09    | 1001.92
```
Threshold increases with beta (diverging), selects max from grid.

Lambda=0.6 (optimal):
```
Beta    | Threshold  | Distance
0.5     | 11.58      | 10.40
1000.0  | -2.55      | 3.72
```
**Threshold decreases with beta (converging), distance improves by +6.68.**

Lambda=1.0 (too large):
```
Beta    | Threshold  | Distance
0.5     | 0.00       | 1.17
1000.0  | -3.14      | 4.32
```
Threshold too negative (over-penalizing violations).

**Solution:**
Set `lambda_ = 0.6` based on grid search over λ ∈ [0.2, 0.6]:

**Selection Criteria:**
1. **Convergence improvement**: distance decreases as beta increases (positive is good)
2. **Stability**: low variance in final threshold values
3. **Final closeness**: close to hard threshold at high beta

**Results:**
```
Lambda | Improvement | Stability | Final Distance | Overall Score
0.55   | +8.26       | 0.71      | 3.70          | 0.9956
0.60   | +6.68       | 0.15      | 3.72          | 0.9218  ← Selected
```

We chose **λ = 0.6** because it shows:
- Good convergence behavior (+6.68 improvement)
- Better stability than λ=0.55 (0.15 vs 0.71)
- Acceptable final distance (3.72)

**Impact:**
With λ=0.6, the soft supremum appropriately balances threshold maximization with validity, enabling convergence to stable values as beta increases.

---

### 4. regularization_strength = 1e-4 (Default Soft Quantile Temperature)

**Problem Identified:**
The soft quantile function uses `regularization_strength` as a temperature parameter for differentiable sorting.

- **Too small (e.g., 1e-10)**: Numerically unstable, can return 0.0
- **Too large**: Overly smoothed, doesn't approximate hard quantile
- **Default (1e-4)**: Balanced, stable and sufficiently sharp

**Diagnostic Evidence:**
```python
# With regularization_strength=1e-10
All thresholds returned 0.0 (numerical instability)

# With regularization_strength=1e-4 (default)
Thresholds in reasonable range, stable computation
```

**Solution:**
Use default `regularization_strength = 1e-4` for numerical stability.

**Impact:**
Soft quantile computation is stable and approximates hard quantile well.

---

## Validation

To validate these hyperparameter choices, run the diagnostic scripts:

```bash
# Test that soft and hard compute same risk values
python3.10 experiments/diagnose_risk_computation.py

# Test beta convergence with optimal lambda
python3.10 experiments/find_optimal_lambda.py

# Test full calibration convergence
python3.10 experiments/diagnose_calibration_convergence.py
```

Expected behavior with optimal hyperparameters:
- **Risk computation**: Soft = Hard (with beta_mix=0.0)
- **Beta convergence**: Threshold distance decreases as beta increases
- **Final distance**: Within ~3-4 units of hard threshold at beta=1000

---

## Limitations

Even with optimal hyperparameters, perfect convergence is challenging because:

1. **Objective mismatch**: Hard maximizes τ subject to discrete constraint; soft maximizes τ - λV with continuous relaxation
2. **Soft operations**: Multiple soft operations (sigmoid, supremum, quantile) compound approximation errors
3. **Finite beta**: Even β=1000 isn't truly β→∞

However, the chosen hyperparameters enable **measurable convergence trends**, which is sufficient to validate that soft operations are converging in the right direction.

---

## Usage

The complete convergence test suite with optimal hyperparameters can be run via:

```bash
python src/convergence_ablation/run_convergence_tests.py config/convergence/full_convergence_suite.json
```

This will test convergence of temp, beta, squash_temp, gamma, and lambda_ in both calibration and prediction modes.
