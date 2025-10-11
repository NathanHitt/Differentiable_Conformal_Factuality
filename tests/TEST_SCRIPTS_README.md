# Test Scripts for Differentiable Coherent Factuality

This directory contains test scripts to validate and compare the differentiable conformal factuality implementation.

## 📁 Test Scripts

### 1. `test_debugger.py` - Full Pipeline with Debug Output

Tests the complete soft (differentiable) pipeline with full debug output from the `FactualityDebugger`.

**Usage:**
```bash
# Use default example (index 0, feature 0)
python test_debugger.py

# Specify example index
python test_debugger.py --index 5

# Specify feature index (0=frequency-score, 1=nli_score, etc.)
python test_debugger.py --index 10 --feature 0
```

**What it tests:**
- ✓ Nonconformity score computation
- ✓ Calibration procedure
- ✓ Prediction with calibrated threshold
- ✓ Retention loss computation

**Output:** Full debug trace showing:
- Risk computation
- Tau grid building
- Soft keep probabilities
- Ancestor coherence
- Validity on negatives
- Violation measures
- Soft supremum selection

---

### 2. `test_no_debug.py` - Clean Execution (No Debug)

Runs the same pipeline as `test_debugger.py` but without any debug output, showing clean execution.

**Usage:**
```bash
python test_no_debug.py
```

**What it tests:**
- ✓ Same as `test_debugger.py` but with minimal output
- ✓ Demonstrates clean API without debug clutter

**Output:** Minimal output showing only final results

---

### 3. `test_calibration_hard_vs_soft.py` - Calibration Comparison ⭐

Compares the **CALIBRATION step** between hard (original) and soft (differentiable) implementations.

**Note:** This tests ONLY the nonconformity score computation (tau cutoff), not the full prediction pipeline.

**Usage:**
```bash
# Basic comparison
python test_calibration_hard_vs_soft.py

# Specify example
python test_calibration_hard_vs_soft.py --index 5

# Enable debug output for both implementations
python test_calibration_hard_vs_soft.py --index 10 --debug

# Set miscoverage level
python test_calibration_hard_vs_soft.py --index 3 --alpha 0.05
```

**What it tests:**
- ✓ Soft nonconformity score computation
- ✓ Hard nonconformity score (r_score) computation
- ✓ Direct comparison of calibration results
- ✓ Claim-level analysis showing which claims would be retained

**Key Parameters (Matching Hard Implementation):**
- `beta_mix = 0.5` - Descendant median mixing (**STANDARD** value)
- `margin = 1000.0` - Matches hard's sentinel tau values at ±1000
- `C = 6.0` - Risk transformation constant

**Output:**
```
SOFT Result: tau = 6.1386
HARD Result: r_score = 6.1500
Absolute difference: 0.0114
Relative difference: 0.19%

✓ EXCELLENT: Soft and hard implementations are very close

Key matching parameters:
  - beta_mix=0.5 (descendant median mixing - STANDARD)
  - margin=1000.0 (matches hard's ±1000 sentinels)
  - C=6.0 (risk transformation constant)
```

---

### 4. `test_training_pipeline.py` - End-to-End Training Test ⭐

Tests the complete training pipeline to verify that learned models improve over baseline while maintaining validity.

**Usage:**
```bash
# Run with default settings (α=0.05, 50 epochs)
python test_training_pipeline.py

# Disable debug output
python test_training_pipeline.py --no-debug

# Test different miscoverage level
python test_training_pipeline.py --alpha 0.03

# Quick test with fewer epochs
python test_training_pipeline.py --epochs 10
```

**What it tests:**
- ✓ Full training pipeline completes successfully
- ✓ Learned model maintains valid coverage (≥ 1-α)
- ✓ Baseline maintains valid coverage (≥ 1-α)
- ✓ Learned model improves claim retention over baseline

**Validation Checks:**
1. **Coverage validity**: Both learned and baseline must achieve coverage ≥ 1-α
2. **Improvement**: Learned model must retain MORE claims than baseline
3. **Success criteria**: All 3 tests pass

**Example Output:**
```
Metric                         Learned      Baseline     Improvement
------------------------------------------------------------------
Coverage                       0.967        0.950        +0.017
Avg Claims Retained            1.433        0.922        +0.512
Precision                      0.533        0.413        +0.120

VALIDATION CHECKS
[Test 1] Coverage validity (>= 0.95)
  ✓ PASS: Learned coverage 0.967 >= 0.95
[Test 2] Baseline coverage validity (>= 0.95)
  ✓ PASS: Baseline coverage 0.950 >= 0.95
[Test 3] Claim retention improvement
  ✓ PASS: Learned retains +0.512 more claims (+55.5%)

🎉 SUCCESS: All tests passed!
```

**Optimal Hyperparameters (α=0.05):**
- `C = 6.0` - Risk transformation constant
- `beta_mix = 1.0` - Training with full descendant median (β=1.0)
- `temp = 0.1` - Sigmoid smoothing temperature
- `beta = 0.5` - Standard beta for evaluation (β=0.5)
- `gamma = 0.1` - Ancestor coherence parameter
- `lambda_ = 0.5` - Loss weighting

---

### 5. `test_prediction_hard_vs_soft.py` - Prediction Agreement Test ⭐

Tests the PREDICTION step to verify soft and hard implementations produce similar prediction sets when using the same tau threshold.

**Methodology:**
1. Use **HARD calibration** to get the true tau threshold
2. Apply that tau to **BOTH** hard and soft prediction
3. Compare resulting prediction sets using detailed agreement metrics

**Usage:**
```bash
# Run with default settings (example 0, α=0.1, prob_thresh=0.5)
python test_prediction_hard_vs_soft.py

# Test specific example
python test_prediction_hard_vs_soft.py --index 2

# Enable debug output
python test_prediction_hard_vs_soft.py --index 5 --debug

# Adjust probability threshold for binarizing soft predictions
python test_prediction_hard_vs_soft.py --prob-thresh 0.7

# Test different miscoverage level
python test_prediction_hard_vs_soft.py --alpha 0.05
```

**What it tests:**
- ✓ Hard calibration produces tau threshold
- ✓ Hard prediction applies tau to get prediction set (indices of included claims)
- ✓ Soft prediction applies same tau to get soft probabilities
- ✓ Agreement metrics compare binary prediction sets

**Agreement Metrics:**
- **TP (True Positives)**: Both hard and soft include the claim
- **FP (False Positives)**: Soft includes, hard excludes (soft more conservative)
- **FN (False Negatives)**: Hard includes, soft excludes (soft more aggressive)
- **TN (True Negatives)**: Both hard and soft exclude the claim

**Derived Metrics:**
- **Positive Agreement**: TP / (TP + FN) - how well soft matches hard's inclusions
- **Negative Agreement**: TN / (TN + FP) - how well soft matches hard's exclusions
- **Positive Precision**: TP / (TP + FP) - of soft's inclusions, how many match hard
- **Total Accuracy**: (TP + TN) / total - overall agreement rate
- **Mismatch Rate**: (FP + FN) / total - overall disagreement rate
- **Exact Match**: Whether prediction sets match exactly (FP=0, FN=0)

**Example Output:**
```
================================================================================
STEP 2: HARD PREDICTION (Apply Tau)
================================================================================
[HARD Prediction] Claims included: 12/12
[HARD Prediction] Included indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

================================================================================
STEP 3: SOFT PREDICTION (Using Same Tau)
================================================================================
[SOFT Prediction] Tau used: 8.000000 (from hard calibration)
[SOFT Prediction] Probability threshold: 0.5
[SOFT Prediction] Claims included: 12/12
[SOFT Prediction] Probabilities: [1.000, 1.000, ..., 0.749]

================================================================================
STEP 4: AGREEMENT METRICS
================================================================================
Confusion Matrix:
  TP (both include):     12
  FP (soft only):        0
  FN (hard only):        0
  TN (both exclude):     0

Agreement Metrics:
  Positive Agreement:    1.000
  Total Accuracy:        1.000
  Exact Match:           YES ✓
```

**Key Hyperparameters (as suggested):**
- `gamma = 1.0` - Full ancestor coherence weighting
- `lambda_ = 1.0` - Full validity weighting
- `beta_mix = 0.5` - Standard descendant mixing
- `prob_thresh = 0.5` - Threshold for binarizing soft probabilities (adjustable)

---

## 🔧 Key Components Used

### Models (`src/models.py`)

- **`ForwardScorer`**: Simple scorer that forwards a specific feature column as the score
  ```python
  scorer = ForwardScorer(feature_index=0)  # Use frequency-score
  ```

### Debugger (`src/debugger.py`)

- **`FactualityDebugger`**: Centralized debug output handler
  ```python
  debugger = FactualityDebugger(enabled=True)
  # Pass to any function for detailed logging
  ```

### Dataset (`src/reasonining_graph_dataset.py`)

- **`Reasoning_Graph_Dataset`**: Loads and processes reasoning graphs
  ```python
  dataset = Reasoning_Graph_Dataset(path, use_cols=["frequency-score"])
  x, y = dataset[0]  # Get first example
  ```

---

## 📊 Expected Results

### Soft vs Hard Comparison

The soft implementation should be **close but not identical** to the hard implementation because:

1. **Soft keep**: Uses sigmoid smoothing instead of hard thresholding
2. **Soft supremum**: Uses softmax weighting instead of hard max
3. **Ancestor coherence**: Uses differentiable geometric mean
4. **Violation measure**: Normalized and smoothed

**Convergence:** As `temp → 0` and `beta → ∞`, the soft implementation converges to the hard implementation.

**Typical differences:** 0.1% - 5% relative error

---

## 🎯 Quick Start

1. **First time:** Run with debug to understand the pipeline
   ```bash
   python test_debugger.py --index 0
   ```

2. **Validate:** Compare hard vs soft on the same example
   ```bash
   python test_calibration_hard_vs_soft.py --index 0
   ```

3. **Prediction test:** Compare hard vs soft prediction agreement
   ```bash
   python test_prediction_hard_vs_soft.py --index 2
   ```

4. **Training test:** Verify end-to-end training pipeline
   ```bash
   python test_training_pipeline.py --no-debug
   ```

5. **Production:** Use without debug for clean execution
   ```bash
   python test_no_debug.py
   ```

---

## 🐛 Troubleshooting

### Dataset not found
```
✗ Cannot find the dataset at data/...
```
**Solution:** Update the `dataset_path` in the test script to point to your dataset JSON file.

### Index out of range
```
✗ Index 10 out of range (dataset has 5 examples)
```
**Solution:** Use a valid index: `--index 0` to `--index 4`

### Large difference between hard and soft
```
! SIGNIFICANT: Large difference detected (>20%)
```
**Possible causes:**
- Temperature too high (increase for harder approximation)
- Beta too low (increase for sharper softmax)
- Data characteristics (some examples may be more sensitive)

---

## 📝 Notes

- All test scripts use `ForwardScorer` which directly forwards feature columns as scores (no training)
- The `frequency-score` feature is used by default (column 0)
- Debug output can be very verbose - redirect to file if needed: `python test_debugger.py > debug.log 2>&1`
- The hard implementation uses `r_score` from `src/hard_conformal_factuality/non_conformity.py`
- The soft implementation uses `compute_nonconformity_score` from `src/differentiable_conformal_factuality.py`
