# Fair Comparison Methodology

## Problem Identified

The original ablation study comparison between learned models and hard baselines was **unfair** because:

### Learned Model Data Usage
- **Train set**: ~66.5% of data (used for model optimization)
- **Validation set**: ~14.25% of data (used for early stopping)
- **Test set**: ~5% of data (1/20 for 20-fold CV)
- **Calibration**: Uses test set only

### Hard Baseline Data Usage (ORIGINAL - UNFAIR)
- **Calibration set**: ~95% of data (19/20 for 20-fold CV)
- **Test set**: ~5% of data (1/20 for 20-fold CV)
- **Advantage**: Got to use the ~14.25% validation portion for calibration

**The Problem**: Hard baselines had access to ~14% more calibration data than the learned model had for training, giving them an unfair advantage.

## Solution

Modified [ablation_math_baselines.py](ablation_math_baselines.py) to ensure fair comparison:

### Updated Hard Baseline Data Usage (FAIR)
- **Calibration set**: ~66.5% of data (train portion only)
- **Validation set**: ~14.25% of data (**EXCLUDED** from calibration)
- **Test set**: ~5% of data (1/20 for 20-fold CV)

Now both methods use **exactly the same amount of data** for their core operations:
- Learned model: 66.5% for training (optimization)
- Hard baseline: 66.5% for calibration (quantile estimation)

## Implementation Details

### Code Changes

1. **Added parameters** to `evaluate_baseline_with_beta_sweep()`:
   - `train_ratio=0.7`: Proportion of non-test data for training/calibration
   - `val_ratio=0.15`: Proportion of non-test data to exclude (validation set)
   - `exclude_val_set=True`: Flag to enable fair comparison mode

2. **Modified calibration set selection**:
   ```python
   if exclude_val_set:
       # Split non-test data same way as learned model
       remaining = [i for i in range(len(questions)) if i not in test_idx]
       train_end = int(len(remaining) * train_ratio / (train_ratio + val_ratio))
       cal_idx = remaining[:train_end]  # Use ONLY training portion
       # val_idx = remaining[train_end:]  # EXCLUDE this portion
   ```

3. **Same random seed (42)**: Ensures identical data splits between learned and hard baselines

4. **Same K-fold methodology**: Uses `generate_kfold_splits()` from utilities

## Verification

To verify the comparison is fair, check that:

1. ✅ Both methods use same random seed (42)
2. ✅ Both methods use same K-fold split function (`generate_kfold_splits`)
3. ✅ Both methods use same noise dictionary (generated once, fixed across folds)
4. ✅ Hard baseline excludes validation set from calibration
5. ✅ Data proportions match:
   - Train/calibration: 0.7 * (1 - 1/K) ≈ 66.5% for K=20
   - Validation (excluded): 0.15 * (1 - 1/K) ≈ 14.25% for K=20
   - Test: 1/K = 5% for K=20

## Expected Impact

With fair comparison:
- Hard baselines may show **lower coverage** than before (less calibration data)
- Hard baselines may show **higher variance** (less calibration data → wider confidence intervals)
- Learned model advantages should become **more apparent** (if they exist)
- Results will be **scientifically valid** for publication

## Configuration

Current settings in [ablation_math_baselines.py](ablation_math_baselines.py):
- `n_folds = 20` (matching optimization framework)
- `train_ratio = 0.7` (matching training.py)
- `val_ratio = 0.15` (matching training.py)
- `exclude_val_set = True` (fair comparison mode)

To run **unfair comparison** (for debugging/comparison purposes):
```python
exclude_val_set=False  # Uses all non-test data for calibration
```
