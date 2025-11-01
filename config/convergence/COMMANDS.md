# Convergence Ablation - Commands to Run

## Forward Scorer Convergence (Frequency-only, beta_mix=0.5)

Tests convergence using only frequency score (no learned model), with equal ancestor/descendant mixing.

```bash
python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/forward_scorer_convergence.json
```

**Expected runtime**: ~40-60 minutes (6 experiments × 2 alphas × 50 trials × 9 parameter values)

**Output**:
- `results/convergence/forward_scorer/`
  - Plots with error bars and trend lines (.pdf, .png)
  - Statistical analysis (.json)
  - Raw data summaries (.csv)

---

## Learned Scorer Convergence (All features, beta_mix=0.0)

Tests convergence using the optimized learned model with all graph + semantic features and pure ancestor mixing.

```bash
python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/learned_scorer_convergence.json
```

**Expected runtime**: ~40-60 minutes (6 experiments × 2 alphas × 50 trials × 9 parameter values)

**Output**:
- `results/convergence/learned_scorer/`
  - Plots with error bars and trend lines (.pdf, .png)
  - Statistical analysis (.json)
  - Raw data summaries (.csv)

---

## Quick Test (for debugging)

Run with fewer trials to test quickly:

```bash
# Edit config temporarily
# Change: "n_trials_per_config": 50 → "n_trials_per_config": 5
# Change: "alphas": [0.05, 0.1] → "alphas": [0.1]

python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/forward_scorer_convergence.json
```

---

## Running in Background

To run experiments in the background and log output:

```bash
# Forward scorer
nohup python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/forward_scorer_convergence.json \
  > results/convergence/forward_scorer/run.log 2>&1 &

# Learned scorer
nohup python3.10 src/convergence_ablation/convergence_runner.py \
  config/convergence/learned_scorer_convergence.json \
  > results/convergence/learned_scorer/run.log 2>&1 &

# Monitor progress
tail -f results/convergence/forward_scorer/run.log
tail -f results/convergence/learned_scorer/run.log
```

---

## Interpreting Results

### Statistical Significance

Check the `*_statistics.json` files for convergence evidence:

```bash
# Example: Check learned scorer temp convergence
cat results/convergence/learned_scorer/1_calibration_temp_convergence_statistics.json | \
  jq '.["0.1"].threshold_distance'
```

Look for:
- **correlation < 0**: Negative correlation (parameter decreases → distance decreases)
- **p_value < 0.05**: Statistically significant
- **is_converging: true**: Meets both criteria above

### Plots

Each plot shows:
- **Data points with error bars**: Mean ± std across 50 trials
- **Dashed trend lines**: Fitted exponential decay or power law
- **Multiple alphas**: Different colors for α=0.05 and α=0.1

Expected pattern:
- **Oscillation within error bars**: Normal due to finite samples
- **Decreasing trend overall**: Demonstrates convergence
- **Tighter error bars at extremes**: Parameters closer to limits are more stable

---

## Key Parameters

### Temperature Range
```json
"values": [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01]
```
- **10.0**: Very soft (smooth sigmoid)
- **1.0**: Moderate
- **0.01**: Nearly hard (sharp step)

### Beta Range
```json
"values": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
```
- **1.0**: Uniform softmax
- **10.0**: Moderate concentration
- **500.0**: Nearly one-hot (argmax)

### Fixed Parameters
- **C = 6.0**: Penalty weight
- **gamma = 1.0, lambda_ = 1.0**: Violation function weights
- **violation_mode = "exponential"**: Exponential penalty mode
- **beta_mix**: 0.5 (forward) or 0.0 (learned)

---

## Troubleshooting

### "KeyError: 'hyperparams'"
- Make sure `use_pretrained` is set correctly in config
- For forward scorer: `"use_pretrained": false`
- For learned scorer: `"use_pretrained": true` and provide `hyperparams_path`

### "FileNotFoundError: optimization_results_all_graph.json"
- Run hyperparameter optimization first:
  ```bash
  python3.10 src/hyperparameter_optimization/optimizer.py
  ```

### Plots not generated
- Check that `plot_formats` is set in config
- Verify matplotlib is installed: `pip install matplotlib scipy`

### Convergence not significant
- Increase `n_trials_per_config` (50 → 100)
- Check if using correct parameter range (should span soft → hard)
- Verify dataset has enough examples

---

## Expected Convergence Patterns

### Calibration Temp → 0
- **threshold_distance**: Should decrease (ρ < 0, p < 0.05)
- **Interpretation**: Soft threshold converges to hard threshold

### Calibration Beta → ∞
- **softmax_concentration**: Should decrease (entropy → 0)
- **Interpretation**: Softmax becomes more peaked (approaches argmax)

### Prediction Temp → 0
- **prediction_hamming_distance**: Should decrease
- **prediction_jaccard_similarity**: Should increase (approach 1.0)
- **Interpretation**: Soft predictions converge to hard predictions

### End-to-end
- **All metrics**: Should show convergence as all parameters approach limits simultaneously
- **Interpretation**: Full differentiable algorithm recovers hard baseline

---

## Comparison: Forward vs. Learned

After running both configs, compare:

1. **Convergence rates**: Which scorer converges faster?
2. **Final distances**: Which scorer gets closer to hard baseline?
3. **Variance**: Which scorer has tighter error bars?
4. **Statistical significance**: Which shows stronger correlation?

Expected finding: Both should converge, but learned scorer may have:
- **Lower final distance**: Better approximation of hard baseline
- **Smoother convergence**: Fewer oscillations
- **Higher significance**: Stronger statistical evidence
