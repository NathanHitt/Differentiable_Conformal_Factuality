# Why α = 0.01 Collapses: The Conformal Finite-Sample Bound

## The formula

Conformal prediction computes a calibration threshold by taking the ⌈(n+1)(1−α)⌉-th smallest nonconformity score from n calibration examples. In code:

```python
index = ceil((n + 1) * (1 - alpha)) - 1    # 0-indexed
if index > (n - 1):
    return -1000   # "sample size too small — reject all claims"
```

Collapse occurs when the required rank exceeds the number of available scores. This simplifies to:

> **n_cal < ⌈1/α⌉ ⟹ collapse**

| α    | Min n_cal needed |
|------|-----------------|
| 0.01 | 99              |
| 0.02 | 49              |
| 0.03 | 33              |
| 0.05 | 19              |
| 0.10 | 9               |

## What n_cal do we actually have?

The hard evaluator (`HardEvaluator.evaluate`) uses `val_idx` as its calibration set. With 20-fold CV and the default train/val ratio of 0.7/0.15:

```
per fold:  n_test ≈ n_total / 20
           remaining = n_total - n_test
           n_train = int(remaining × 0.7 / 0.85)
           n_cal = remaining - n_train        ← this is val_idx
```

| Dataset  | n_total | remaining | n_cal | α=0.01 (need 99) | α=0.02 (need 49) | α=0.03 (need 33) |
|----------|---------|-----------|-------|-------------------|-------------------|-------------------|
| MATH-202 | 202     | 192       | 34    | **COLLAPSE**      | **COLLAPSE**      | OK (barely)       |
| MATH-407 | 407     | 387       | 69    | **COLLAPSE**      | OK (barely)       | OK                |
| FELM     | 717     | 681       | 121   | OK                | OK                | OK                |

Both MATH datasets collapse at α = 0.01 because n_cal is only ~17.6% of remaining data — far short of the 99 needed.

## How scaling to MATH-407 resolved the α = 0.02 collapse

MATH-202 collapses at **both** α = 0.01 and α = 0.02 (n_cal = 34, need 49). This was the original motivation for expanding the dataset: at the 202-example scale, we could not even run α = 0.02.

Scaling to MATH-407 doubles the calibration set from 34 → 69, which crosses the threshold for α = 0.02 (need 49) and α = 0.03 (need 33), unlocking those error levels:

| α    | MATH-202 (n_cal=34) | MATH-407 (n_cal=69) | What changed           |
|------|---------------------|---------------------|------------------------|
| 0.01 | COLLAPSE            | COLLAPSE            | Still too few (need 99)|
| 0.02 | **COLLAPSE**        | **OK** (idx=68/68)  | 69 ≥ 49 ✓             |
| 0.03 | OK (idx=33/33)      | OK (idx=67/68)      | Was already marginal   |
| 0.05 | OK                  | OK                  | Comfortable            |

This is exactly the expected scaling behavior: more data → more calibration examples → tighter achievable coverage levels. The jump from 202 → 407 bought us α = 0.02, but α = 0.01 requires roughly another doubling (to ~591) or a rebalanced train/val split.

## Why this is an impossibility, not a limitation

With n calibration points, the tightest achievable coverage is:

> 1 − 1/(n+1)

- n = 34 (MATH-202): max coverage = 0.971 — cannot reach 0.99
- n = 69 (MATH-407): max coverage = 0.986 — cannot reach 0.99
- n = 121 (FELM):    max coverage = 0.992 — can reach 0.99 ✓

This is not a property of our algorithm. It is a **fundamental statistical fact**: you cannot estimate the 99th percentile of a distribution from fewer than ~100 samples without making distributional assumptions. Any method that claims to do so either (a) lacks distribution-free guarantees or (b) is silently under-covering.

## Why the conservative response is correct

When collapse occurs, the code returns τ = −1000, which rejects all claims. This is the **principled** response:

1. **Coverage is preserved trivially** — the empty prediction set always "covers" the true answer (vacuously).
2. **Honesty over optimism** — rather than returning a threshold that might violate the coverage guarantee, the algorithm transparently communicates "I don't have enough data for this confidence level."
3. **Matches conformal theory** — the finite-sample correction ⌈(n+1)(1−α)⌉/n is designed to overflow beyond 1.0 exactly when the guarantee cannot be met, by construction.

## What this means in practice

| Scale          | Achievable α range | Bottleneck          |
|----------------|-------------------|---------------------|
| MATH-202       | α ≥ 0.03          | n_cal = 34          |
| MATH-407       | α ≥ 0.02          | n_cal = 69          |
| FELM (717)     | α ≥ 0.01          | n_cal = 121         |
| Need ~591      | α ≥ 0.01          | n_cal ≥ 99          |

- **α = 0.02–0.10**: Our operating range on MATH-407. The 202 → 407 expansion was specifically what unlocked α = 0.02.
- **α = 0.01**: Requires n_total ≥ ~591 with current train/val ratios (0.7/0.15). Neither MATH dataset qualifies, but FELM does.
- **Fix options** (if α = 0.01 is desired on MATH):
  - More data (n ≥ 591)
  - Larger val_ratio (e.g., train=0.55/val=0.20 on MATH-407 gives n_cal = 104 → OK)
  - Fewer folds (more data per fold, though less test coverage)

The collapse at α = 0.01 is evidence that the conformal machinery is working correctly — it refuses to make guarantees it cannot back up with the available data.
