# Plotting Guide

Quick reference for regenerating all comparison plots.

## 1. MATH 4-Way Comparison (DCF vs CF vs Hashimoto vs Boosted)

```bash
python3.10 src/ablation/comparison_runner.py config/ablation/final_comparison.json --replot results/ablation/final/comparison_results.json
```

**Output:** `results/ablation/final/`
- `math_combined.pdf` - Side-by-side (retention left, coverage right)
- `coverage_vs_alpha.pdf`
- `retention_vs_alpha.pdf`

---

## 2. FELM 4-Way Comparison (DCF vs CF vs Hashimoto vs Boosted)

```bash
python3.10 experiments/visualization/plot_felm_results.py
```

**Output:** `results/felm_plots/`
- `felm_combined.pdf` - Side-by-side (retention left, coverage right)
- `felm_coverage_vs_alpha.pdf`
- `felm_retention_vs_alpha.pdf`

---

## 3. MATH Ablation Study (Learned vs Individual Features)

```bash
python3.10 experiments/ablation_math_baselines.py --replot
```

**Output:** `results/ablation/math_baselines/`
- `ablation_combined.pdf` - Side-by-side (retention left, coverage right)
- `ablation_coverage_vs_alpha.pdf`
- `ablation_retention_vs_alpha.pdf`

---

## Run All Three

```bash
python3.10 src/ablation/comparison_runner.py config/ablation/final_comparison.json --replot results/ablation/final/comparison_results.json && \
python3.10 experiments/visualization/plot_felm_results.py && \
python3.10 experiments/ablation_math_baselines.py --replot
```

## Plot Format

All plots use consistent ICML 2-column formatting:
- X-axis: 0.02 increments
- Coverage y-axis: [0.7, 1.0]
- Legend: fontsize=10, bottom-left of coverage subplot
- Combined plots: Retention (left), Coverage (right)
