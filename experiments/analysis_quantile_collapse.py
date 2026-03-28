"""
Analysis: Why α=0.01 collapses — conformal quantile finite-sample bound.

The conformal quantile formula:
    index = ceil((n_cal + 1) * (1 - α)) - 1

Collapse occurs when index > n_cal - 1, i.e., the required quantile rank exceeds
the number of calibration examples. This returns tau = -1000, rejecting ALL claims.

This is NOT a bug — it's a FEATURE. The conformal guarantee requires that the
(1-α) quantile be estimable from the calibration set. When n_cal < 1/α, the
finite-sample correction ceil((n+1)(1-α))/n makes the quantile request the
(n+1)-th largest out of n scores — impossible by definition.

This is the principled conformal response: "I cannot guarantee (1-α) coverage
with this few calibration samples, so I conservatively reject everything."

Usage:
    python experiments/analysis_quantile_collapse.py
"""

import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = 'results/analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def conformal_index(n_cal, alpha):
    """Standard conformal quantile index (0-based)."""
    return math.ceil((n_cal + 1) * (1 - alpha)) - 1


def collapses(n_cal, alpha):
    """True if the quantile index exceeds available data."""
    return conformal_index(n_cal, alpha) > (n_cal - 1)


def min_n_for_alpha(alpha):
    """Minimum n_cal needed to avoid collapse for a given alpha."""
    # Solve: ceil((n+1)(1-α)) - 1 ≤ n - 1
    # → ceil((n+1)(1-α)) ≤ n
    # Approximately: n ≥ 1/α
    # But we need exact, so brute-force from the approximate bound
    n = max(1, int(1 / alpha) - 5)
    while collapses(n, alpha):
        n += 1
    return n


def effective_quantile_level(n_cal, alpha):
    """The actual quantile level q = ceil((n+1)(1-α))/n used in soft calibration."""
    return np.ceil((n_cal + 1) * (1 - alpha)) / n_cal


def main():
    print("=" * 75)
    print("CONFORMAL QUANTILE COLLAPSE ANALYSIS")
    print("=" * 75)

    # ---------------------------------------------------------------
    # 1. Show the collapse condition for key alpha values
    # ---------------------------------------------------------------
    print("\n--- Minimum calibration set size to avoid collapse ---")
    print(f"{'α':<8} {'Min n_cal':<12} {'1/α':<8} {'Formula'}")
    print("-" * 60)
    for alpha in [0.01, 0.02, 0.03, 0.04, 0.05, 0.10]:
        n_min = min_n_for_alpha(alpha)
        print(f"{alpha:<8.2f} {n_min:<12d} {1/alpha:<8.0f} "
              f"ceil(({n_min}+1)×{1-alpha:.2f})-1 = {conformal_index(n_min, alpha)} ≤ {n_min-1}")

    # ---------------------------------------------------------------
    # 2. Show what happens for our specific dataset sizes & CV configs
    # ---------------------------------------------------------------
    print("\n--- Collapse check for our experimental configurations ---")
    print(f"{'Dataset':<14} {'n_total':<8} {'folds':<6} {'tr/val':<8} {'n_cal':<7} {'α=0.01':<12} {'α=0.02':<12} {'α=0.03':<12}")
    print("-" * 85)

    configs = [
        ("MATH-202", 202, 20, 0.7, 0.15),
        ("MATH-407", 407, 20, 0.7, 0.15),
        ("MATH-407", 407, 20, 0.55, 0.20),
        ("FELM",     717, 20, 0.7, 0.15),
        ("Hypo-1000", 1000, 20, 0.7, 0.15),
    ]

    for name, n_total, n_folds, train_ratio, val_ratio in configs:
        # In K-fold CV: test = n_total/n_folds, remaining = n_total - test
        # Hard evaluator uses val_idx as calibration set
        # From split_dataset: train_end = int(remaining * train_ratio / (train_ratio + val_ratio))
        #                     val = remaining - train_end
        n_test = n_total // n_folds
        remaining = n_total - n_test
        train_end = int(remaining * train_ratio / (train_ratio + val_ratio))
        n_cal = remaining - train_end  # val_idx = calibration set

        results = []
        for alpha in [0.01, 0.02, 0.03]:
            if collapses(n_cal, alpha):
                results.append("COLLAPSE")
            else:
                idx = conformal_index(n_cal, alpha)
                results.append(f"OK ({idx}/{n_cal-1})")

        ratio_str = f"{train_ratio}/{val_ratio}"
        print(f"{name:<14} {n_total:<8} {n_folds:<6} {ratio_str:<8} {n_cal:<7} {results[0]:<12} {results[1]:<12} {results[2]:<12}")

    # ---------------------------------------------------------------
    # 3. Detailed breakdown for α=0.01
    # ---------------------------------------------------------------
    print("\n--- Detailed α=0.01 breakdown ---")
    print("  NOTE: Hard evaluator uses val_idx as calibration set.")
    print("  n_cal = len(val_idx), NOT n_train * cal_ratio.\n")
    alpha = 0.01

    for n_total, label in [(202, "MATH-202"), (407, "MATH-407")]:
        n_folds = 20
        n_test = n_total // n_folds
        remaining = n_total - n_test
        train_ratio, val_ratio = 0.7, 0.15
        train_end = int(remaining * train_ratio / (train_ratio + val_ratio))
        n_train = train_end
        n_cal = remaining - train_end  # val_idx = calibration

        idx = conformal_index(n_cal, alpha)
        print(f"  {label} (n={n_total}, {n_folds}-fold CV, train={train_ratio}/val={val_ratio}):")
        print(f"    n_test = {n_test}, remaining = {remaining}")
        print(f"    n_train = {n_train}, n_val (= n_cal) = {n_cal}")
        print(f"    Required quantile index = ceil(({n_cal}+1) × 0.99) - 1 = {idx}")
        print(f"    Max valid index = {n_cal - 1}")
        if idx > n_cal - 1:
            print(f"    → COLLAPSE: need index {idx} but only have {n_cal} scores (0..{n_cal-1})")
            print(f"    → Returns τ = -1000, which rejects ALL claims")
            needed = min_n_for_alpha(alpha)
            print(f"    → Need n_cal ≥ {needed}, but val split only gives {n_cal}")
            # How big does n_total need to be?
            # n_cal = (n_total - n_total/n_folds) * val_ratio/(train_ratio+val_ratio)
            # We need n_cal >= 99
            frac = val_ratio / (train_ratio + val_ratio)
            needed_remaining = math.ceil(needed / frac)
            needed_total = math.ceil(needed_remaining / (1 - 1/n_folds))
            print(f"    → To get n_cal≥{needed}: need n_total ≥ {needed_total} (with current ratios)")
        else:
            print(f"    → OK: index {idx} ≤ {n_cal-1}")
            slack = (n_cal - 1) - idx
            print(f"    → Slack = {slack} positions")
        print()

    # ---------------------------------------------------------------
    # 4. Effective quantile level (for soft calibration path)
    # ---------------------------------------------------------------
    print("\n--- Effective quantile level q (soft path) ---")
    print("  In soft calibration: q = ceil((n_cal+1)(1-α)) / n_cal")
    print("  When q > 1.0, the soft quantile requests beyond the max score → conservative collapse\n")

    for n_total, label in [(202, "MATH-202"), (407, "MATH-407")]:
        remaining = n_total - n_total // 20
        n_cal = remaining - int(remaining * 0.7 / 0.85)  # val_idx size
        for alpha in [0.01, 0.02, 0.03, 0.05, 0.10]:
            q = effective_quantile_level(n_cal, alpha)
            status = "COLLAPSE (q>1)" if q > 1.0 else "OK"
            print(f"  {label} (n_cal={n_cal}) α={alpha:.2f}: q = {q:.4f}  {status}")
        print()

    # ---------------------------------------------------------------
    # 5. Why this is correct and desirable
    # ---------------------------------------------------------------
    print("=" * 75)
    print("INTERPRETATION")
    print("=" * 75)
    print("""
This collapse is the CORRECT behavior of conformal prediction:

1. FINITE-SAMPLE GUARANTEE: Conformal prediction provides a coverage guarantee
   of P(Y ∈ C(X)) ≥ 1-α. The finite-sample correction ceil((n+1)(1-α))/n
   ensures this guarantee holds for ANY n, not just asymptotically.

2. IMPOSSIBILITY RESULT: With n calibration points, the tightest achievable
   coverage level is 1 - 1/(n+1). For n=34 (MATH-202), that's 0.9714.
   For n=69 (MATH-407), that's 0.9857. Both fall short of 0.99.
   You CANNOT construct a 99% prediction set from <99 calibration scores.

3. WHY n_cal IS SO SMALL: The hard evaluator uses val_idx as its calibration
   set. With 20-fold CV and train/val = 0.7/0.15:
     n_cal = remaining × (0.15/0.85) ≈ 17.6% of non-test data
   This is much smaller than using half the data for calibration.
   MATH-202: n_cal = 34.  MATH-407: n_cal = 69.  Both < 99.

4. CONSERVATIVE DEFAULT: When the guarantee can't be met, the algorithm
   conservatively returns the empty set (τ = -1000 → reject all claims).
   This preserves the coverage guarantee trivially (empty set always covers).

5. NOT AN ALGORITHM LIMITATION: This is a fundamental statistical constraint:
   - You can't estimate the 99th percentile from <100 samples
   - Any method claiming to do so either (a) lacks formal guarantees or
     (b) makes distributional assumptions conformal prediction avoids

6. PRACTICAL IMPLICATION: For α=0.01, BOTH MATH-202 and MATH-407 collapse
   because the val split gives too few calibration points. You would need
   n_total ≥ ~595 (with current ratios) to support α=0.01.
   This is transparent and honest — better than silently degrading coverage.
""")

    # ---------------------------------------------------------------
    # 6. Figure: collapse boundary
    # ---------------------------------------------------------------
    make_collapse_figure()

    print("Done!")


def make_collapse_figure():
    """Create a figure showing the collapse boundary in (n_cal, α) space."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: Collapse boundary
    alphas = np.arange(0.005, 0.15, 0.001)
    min_ns = [min_n_for_alpha(a) for a in alphas]

    ax1.fill_between(alphas, min_ns, max(min_ns) + 20, alpha=0.15, color='red', label='Collapse region')
    ax1.fill_between(alphas, 0, min_ns, alpha=0.15, color='green', label='Valid region')
    ax1.plot(alphas, min_ns, 'k-', linewidth=2, label='$n_{\\min} = \\lceil 1/\\alpha \\rceil$')

    # Mark our configurations (n_cal = val_idx size, not n_train*0.5)
    for n_total, marker, label in [(202, 's', 'MATH-202'), (407, 'D', 'MATH-407')]:
        remaining = n_total - n_total // 20
        n_cal = remaining - int(remaining * 0.7 / 0.85)
        ax1.axhline(y=n_cal, color='gray', linestyle=':', alpha=0.5)
        collapse_alpha = 1.0 / (n_cal + 1)
        ax1.plot([collapse_alpha], [n_cal], marker, markersize=10, zorder=5, label=f'{label} ($n_{{cal}}$={n_cal})')

    ax1.set_xlabel('$\\alpha$ (error rate)')
    ax1.set_ylabel('$n_{cal}$ (calibration set size)')
    ax1.set_title('Conformal Collapse Boundary')
    ax1.legend(fontsize=8)
    ax1.set_xlim(0, 0.15)
    ax1.set_ylim(0, 210)

    # Panel 2: Effective quantile level vs alpha for different n_cal
    ax2_alphas = np.arange(0.01, 0.12, 0.005)
    for n_cal, ls, label in [(34, '--', '$n_{cal}=34$ (MATH-202)'),
                              (69, '-', '$n_{cal}=69$ (MATH-407)'),
                              (128, '-.', '$n_{cal}=128$ (FELM)')]:
        qs = [effective_quantile_level(n_cal, a) for a in ax2_alphas]
        ax2.plot(ax2_alphas, qs, ls, linewidth=2, label=label)

    ax2.axhline(y=1.0, color='red', linestyle='-', linewidth=1, alpha=0.7, label='$q=1$ (collapse)')
    ax2.set_xlabel('$\\alpha$ (error rate)')
    ax2.set_ylabel('Effective quantile level $q$')
    ax2.set_title('Quantile Level vs $\\alpha$')
    ax2.legend(fontsize=8)
    ax2.set_ylim(0.85, 1.15)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(OUTPUT_DIR, f'quantile_collapse.{ext}'), dpi=200, bbox_inches='tight')
    print(f"\nFigure saved to {OUTPUT_DIR}/quantile_collapse.pdf and .png")
    plt.close()


if __name__ == '__main__':
    main()
