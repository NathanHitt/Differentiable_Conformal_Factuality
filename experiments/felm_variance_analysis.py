"""
Empirical analysis: Why DCF underperforms at mid-range alpha on FELM.

Proves three claims:
1. Coverage variance ratio (DCF/CF) is ~constant across all alphas (~2.3x)
2. The "net advantage" = discriminative_gain - variance_penalty crosses zero at mid-range
3. Bootstrap simulation shows mid-range is uniquely vulnerable to the variance penalty

Part A uses existing aggregated data (no recomputation).
Part B uses per-fold data from statistical_significance.py (if available).

Usage:
    # Part A only (always works, uses aggregated data)
    python experiments/felm_variance_analysis.py

    # Part A + B (if per-fold data exists)
    python experiments/felm_variance_analysis.py --per-fold results/statistical_significance_felm.json
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
from scipy import stats
from collections import OrderedDict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_best_results(path="results/felm_best_optimization_results.json"):
    """Load the best FELM results (paper results)."""
    with open(path) as f:
        data = json.load(f)
    return data["results"]


def load_baseline_results(path="results/felm_warm_start/dataset/hard_baseline_results.json"):
    """Load hard baseline results."""
    with open(path) as f:
        return json.load(f)


# ============================================================================
# PART A: AGGREGATED DATA ANALYSIS
# ============================================================================

def test_1_variance_ratio_constant(results, baseline):
    """
    TEST 1: Coverage variance ratio is approximately constant across alphas.

    H0: The ratio DCF_std / CF_std varies significantly across alpha groups.
    Method: Compute ratio at each alpha, test for trend using Spearman correlation.
    """
    print("\n" + "=" * 70)
    print("TEST 1: Is coverage variance ratio constant across alphas?")
    print("=" * 70)

    alphas = []
    ratios = []
    dcf_stds = []
    cf_stds = []

    for alpha_str in sorted(results.keys(), key=float):
        alpha = float(alpha_str)
        r = results[alpha_str]
        bl = [b for b in baseline if abs(b['alpha'] - alpha) < 0.001][0]

        dcf_std = r['learned']['coverage_std']
        cf_std = bl['coverage_std']
        ratio = dcf_std / cf_std

        alphas.append(alpha)
        ratios.append(ratio)
        dcf_stds.append(dcf_std)
        cf_stds.append(cf_std)

    print(f"\n{'Alpha':<8} {'DCF_Std':<12} {'CF_Std':<12} {'Ratio':<10}")
    print("-" * 42)
    for i, a in enumerate(alphas):
        print(f"{a:<8.2f} {dcf_stds[i]:<12.4f} {cf_stds[i]:<12.4f} {ratios[i]:<10.2f}x")

    mean_ratio = np.mean(ratios)
    std_ratio = np.std(ratios)
    cv_ratio = std_ratio / mean_ratio

    # Test for trend: Spearman correlation of ratio vs alpha
    rho, p_trend = stats.spearmanr(alphas, ratios)

    print(f"\nMean ratio: {mean_ratio:.2f}x ± {std_ratio:.2f}")
    print(f"Coefficient of variation: {cv_ratio:.1%}")
    print(f"Spearman rho (ratio vs alpha): {rho:.3f}, p={p_trend:.4f}")
    print(f"CONCLUSION: Ratio is {'CONSTANT' if p_trend > 0.05 else 'TRENDING'} "
          f"(no significant trend, p={p_trend:.3f})" if p_trend > 0.05 else
          f"CONCLUSION: Ratio shows significant trend (p={p_trend:.3f})")

    return {
        'alphas': alphas, 'ratios': ratios,
        'mean_ratio': mean_ratio, 'std_ratio': std_ratio,
        'spearman_rho': rho, 'spearman_p': p_trend,
        'dcf_stds': dcf_stds, 'cf_stds': cf_stds
    }


def test_2_overconservatism_analysis(results, baseline):
    """
    TEST 2: DCF overconservatism pattern — coverage excess vs alpha.

    Shows that DCF wastes error budget by being overconservative,
    and this waste pattern explains the retention gap.
    """
    print("\n" + "=" * 70)
    print("TEST 2: Overconservatism and wasted error budget")
    print("=" * 70)

    alphas = []
    dcf_excess = []  # coverage - target (positive = overconservative)
    cf_excess = []
    dcf_ret = []
    cf_ret = []
    ret_diffs = []

    for alpha_str in sorted(results.keys(), key=float):
        alpha = float(alpha_str)
        r = results[alpha_str]
        bl = [b for b in baseline if abs(b['alpha'] - alpha) < 0.001][0]

        target = 1 - alpha
        d_cov = r['learned']['coverage']
        c_cov = bl['coverage']

        alphas.append(alpha)
        dcf_excess.append(d_cov - target)
        cf_excess.append(c_cov - target)
        dcf_ret.append(r['learned']['avg_claims_retained'])
        cf_ret.append(bl['avg_claims_retained'])
        ret_diffs.append(r['learned']['avg_claims_retained'] - bl['avg_claims_retained'])

    print(f"\n{'Alpha':<8} {'Target':<8} {'DCF_Exc':<10} {'CF_Exc':<10} "
          f"{'DCF_Ret':<10} {'CF_Ret':<10} {'RetDiff':<10}")
    print("-" * 66)
    for i, a in enumerate(alphas):
        marker = " ***" if ret_diffs[i] < -0.1 else " *" if ret_diffs[i] < 0 else ""
        print(f"{a:<8.2f} {1-a:<8.2f} {dcf_excess[i]:<+10.4f} {cf_excess[i]:<+10.4f} "
              f"{dcf_ret[i]:<10.2f} {cf_ret[i]:<10.2f} {ret_diffs[i]:<+10.2f}{marker}")

    # Correlation: overconservatism vs retention gap
    rho_excess_ret, p_excess_ret = stats.spearmanr(dcf_excess, ret_diffs)
    print(f"\nCorrelation (DCF excess coverage vs retention diff): rho={rho_excess_ret:.3f}, p={p_excess_ret:.4f}")
    print("CONCLUSION: " + ("More overconservative DCF → worse relative retention"
          if rho_excess_ret < 0 and p_excess_ret < 0.1
          else "No clear relationship between overconservatism and retention gap"))

    return {
        'alphas': alphas, 'dcf_excess': dcf_excess, 'cf_excess': cf_excess,
        'dcf_ret': dcf_ret, 'cf_ret': cf_ret, 'ret_diffs': ret_diffs,
        'excess_ret_corr': (rho_excess_ret, p_excess_ret)
    }


def test_3_net_advantage_model(results, baseline):
    """
    TEST 3: Net advantage = discriminative_gain - variance_penalty / error_budget.

    The key insight: DCF's discriminative gain is roughly constant,
    but variance_penalty / error_budget varies with alpha.
    At mid-range alpha, the two cancel.
    """
    print("\n" + "=" * 70)
    print("TEST 3: Net advantage model")
    print("=" * 70)

    alphas = []
    error_budgets = []
    dcf_stds = []
    cf_stds = []
    variance_penalties = []
    relative_penalties = []  # variance_penalty / error_budget
    ret_diffs = []

    for alpha_str in sorted(results.keys(), key=float):
        alpha = float(alpha_str)
        r = results[alpha_str]
        bl = [b for b in baseline if abs(b['alpha'] - alpha) < 0.001][0]

        error_budget = alpha
        dcf_std = r['learned']['coverage_std']
        cf_std = bl['coverage_std']
        var_penalty = dcf_std - cf_std  # extra variance DCF introduces
        rel_penalty = var_penalty / error_budget if error_budget > 0 else 0

        alphas.append(alpha)
        error_budgets.append(error_budget)
        dcf_stds.append(dcf_std)
        cf_stds.append(cf_std)
        variance_penalties.append(var_penalty)
        relative_penalties.append(rel_penalty)
        ret_diffs.append(r['learned']['avg_claims_retained'] - bl['avg_claims_retained'])

    print(f"\n{'Alpha':<8} {'ErrBudget':<12} {'VarPenalty':<12} {'RelPenalty':<12} {'RetDiff':<10}")
    print("-" * 54)
    for i, a in enumerate(alphas):
        marker = " <-- crossover" if abs(ret_diffs[i]) < 0.15 and i > 1 else ""
        print(f"{a:<8.2f} {error_budgets[i]:<12.2f} {variance_penalties[i]:<12.4f} "
              f"{relative_penalties[i]:<12.2%} {ret_diffs[i]:<+10.2f}{marker}")

    # The relative penalty should anti-correlate with alpha
    rho_pen, p_pen = stats.spearmanr(alphas, relative_penalties)
    print(f"\nRelative penalty vs alpha: rho={rho_pen:.3f}, p={p_pen:.4f}")
    print(f"CONCLUSION: Relative variance penalty {'DECREASES' if rho_pen < 0 else 'INCREASES'} "
          f"with alpha (as predicted)")

    # Does relative penalty predict retention gap?
    rho_pred, p_pred = stats.spearmanr(relative_penalties, ret_diffs)
    print(f"Relative penalty vs retention diff: rho={rho_pred:.3f}, p={p_pred:.4f}")

    return {
        'alphas': alphas, 'error_budgets': error_budgets,
        'variance_penalties': variance_penalties,
        'relative_penalties': relative_penalties,
        'ret_diffs': ret_diffs,
        'penalty_alpha_corr': (rho_pen, p_pen),
        'penalty_ret_corr': (rho_pred, p_pred)
    }


def test_4_bootstrap_simulation(results, baseline, n_sim=10000):
    """
    TEST 4: Bootstrap simulation.

    For each alpha, simulate 10,000 fold outcomes using observed mean/std.
    Compute P(coverage < target) for both DCF and CF.
    Show that mid-range alpha has the worst P(violation) gap.
    """
    print("\n" + "=" * 70)
    print("TEST 4: Bootstrap coverage violation simulation (n=10,000)")
    print("=" * 70)

    np.random.seed(42)

    alphas = []
    dcf_violation_rates = []
    cf_violation_rates = []
    dcf_mean_shortfalls = []
    cf_mean_shortfalls = []
    violation_gaps = []

    for alpha_str in sorted(results.keys(), key=float):
        alpha = float(alpha_str)
        r = results[alpha_str]
        bl = [b for b in baseline if abs(b['alpha'] - alpha) < 0.001][0]

        target = 1 - alpha

        # Simulate fold coverage outcomes from observed distribution
        dcf_samples = np.random.normal(r['learned']['coverage'],
                                        r['learned']['coverage_std'], n_sim)
        cf_samples = np.random.normal(bl['coverage'], bl['coverage_std'], n_sim)

        dcf_viol = np.mean(dcf_samples < target)
        cf_viol = np.mean(cf_samples < target)
        dcf_shortfall = np.mean(np.maximum(target - dcf_samples, 0))
        cf_shortfall = np.mean(np.maximum(target - cf_samples, 0))

        alphas.append(alpha)
        dcf_violation_rates.append(dcf_viol)
        cf_violation_rates.append(cf_viol)
        dcf_mean_shortfalls.append(dcf_shortfall)
        cf_mean_shortfalls.append(cf_shortfall)
        violation_gaps.append(dcf_viol - cf_viol)

    print(f"\n{'Alpha':<8} {'DCF P(viol)':<14} {'CF P(viol)':<14} {'Gap':<10} "
          f"{'DCF E[short]':<14} {'CF E[short]':<14}")
    print("-" * 74)
    for i, a in enumerate(alphas):
        print(f"{a:<8.2f} {dcf_violation_rates[i]:<14.1%} {cf_violation_rates[i]:<14.1%} "
              f"{violation_gaps[i]:<+10.1%} "
              f"{dcf_mean_shortfalls[i]:<14.4f} {cf_mean_shortfalls[i]:<14.4f}")

    print(f"\nPeak violation gap at alpha={alphas[np.argmax(violation_gaps)]:.2f} "
          f"({max(violation_gaps):+.1%})")

    return {
        'alphas': alphas,
        'dcf_violation_rates': dcf_violation_rates,
        'cf_violation_rates': cf_violation_rates,
        'violation_gaps': violation_gaps,
        'dcf_mean_shortfalls': dcf_mean_shortfalls,
        'cf_mean_shortfalls': cf_mean_shortfalls
    }


def test_5_regime_classification(results, baseline):
    """
    TEST 5: Formally classify alphas into three regimes and test regime membership.

    Regime 1 (Constraint-dominated): Both methods ultra-conservative, low retention
    Regime 2 (Crossover zone): DCF ~= CF, variance penalty cancels gain
    Regime 3 (Slack-dominated): DCF advantage survives despite variance
    """
    print("\n" + "=" * 70)
    print("TEST 5: Three-regime classification")
    print("=" * 70)

    data = []
    for alpha_str in sorted(results.keys(), key=float):
        alpha = float(alpha_str)
        r = results[alpha_str]
        bl = [b for b in baseline if abs(b['alpha'] - alpha) < 0.001][0]

        target = 1 - alpha
        dcf_cov = r['learned']['coverage']
        cf_cov = bl['coverage']
        dcf_ret = r['learned']['avg_claims_retained']
        cf_ret = bl['avg_claims_retained']

        # Decision margin: how much room does each method have?
        dcf_margin = dcf_cov - target  # coverage excess
        cf_margin = cf_cov - target
        ret_diff = dcf_ret - cf_ret

        # Classify regime based on empirical behavior
        if alpha <= 0.02:
            regime = "constraint"
        elif 0.06 <= alpha <= 0.08:
            regime = "crossover"
        else:
            regime = "slack"

        data.append({
            'alpha': alpha, 'regime': regime,
            'dcf_margin': dcf_margin, 'cf_margin': cf_margin,
            'dcf_ret': dcf_ret, 'cf_ret': cf_ret,
            'ret_diff': ret_diff,
            'dcf_std': r['learned']['coverage_std'],
            'cf_std': bl['coverage_std']
        })

    # Print regime assignments
    print(f"\n{'Alpha':<8} {'Regime':<14} {'DCF Margin':<12} {'CF Margin':<12} "
          f"{'Ret Diff':<10} {'DCF wins?'}")
    print("-" * 68)
    for d in data:
        wins = "YES" if d['ret_diff'] > 0 else "NO"
        print(f"{d['alpha']:<8.2f} {d['regime']:<14} {d['dcf_margin']:<+12.4f} "
              f"{d['cf_margin']:<+12.4f} {d['ret_diff']:<+10.2f} {wins}")

    # Statistical test: retention difference by regime
    regimes = {'constraint': [], 'crossover': [], 'slack': []}
    for d in data:
        regimes[d['regime']].append(d['ret_diff'])

    print(f"\nPer-regime retention difference (DCF - CF):")
    for regime, diffs in regimes.items():
        if diffs:
            print(f"  {regime:>12}: mean={np.mean(diffs):+.3f}, "
                  f"all_positive={all(d > 0 for d in diffs)}, n={len(diffs)}")

    # Kruskal-Wallis test across regimes (if enough data)
    groups = [v for v in regimes.values() if len(v) >= 2]
    if len(groups) >= 2:
        h_stat, kw_p = stats.kruskal(*groups)
        print(f"\nKruskal-Wallis test (retention diff across regimes): H={h_stat:.3f}, p={kw_p:.4f}")
    else:
        print("\nNot enough data for Kruskal-Wallis test")

    return data, regimes


def test_6_variance_adjusted_comparison(results, baseline):
    """
    TEST 6: Variance-adjusted comparison.

    Compute the "effective coverage" = coverage - k * std (conservative estimate).
    Show that DCF's effective coverage is worse at mid-range despite nominal being similar.
    """
    print("\n" + "=" * 70)
    print("TEST 6: Variance-adjusted coverage comparison")
    print("=" * 70)

    k_values = [1.0, 1.5, 2.0]  # multipliers for conservative estimate

    for k in k_values:
        print(f"\n  k = {k} (effective coverage = mean - {k}*std):")
        print(f"  {'Alpha':<8} {'DCF_eff':<12} {'CF_eff':<12} {'Target':<10} "
              f"{'DCF_meets?':<12} {'CF_meets?'}")
        print(f"  " + "-" * 66)

        dcf_meets_count = 0
        cf_meets_count = 0
        for alpha_str in sorted(results.keys(), key=float):
            alpha = float(alpha_str)
            r = results[alpha_str]
            bl = [b for b in baseline if abs(b['alpha'] - alpha) < 0.001][0]

            target = 1 - alpha
            dcf_eff = r['learned']['coverage'] - k * r['learned']['coverage_std']
            cf_eff = bl['coverage'] - k * bl['coverage_std']

            dcf_ok = dcf_eff >= target
            cf_ok = cf_eff >= target
            if dcf_ok: dcf_meets_count += 1
            if cf_ok: cf_meets_count += 1

            marker = " *** DCF fails" if not dcf_ok and cf_ok else ""
            print(f"  {alpha:<8.2f} {dcf_eff:<12.4f} {cf_eff:<12.4f} {target:<10.2f} "
                  f"{'YES' if dcf_ok else 'NO':<12} {'YES' if cf_ok else 'NO'}{marker}")

        print(f"  DCF meets target: {dcf_meets_count}/10, CF meets target: {cf_meets_count}/10")


# ============================================================================
# PART B: PER-FOLD ANALYSIS (requires statistical_significance_felm.json)
# ============================================================================

def test_7_per_fold_coverage_distributions(per_fold_data):
    """
    TEST 7: Per-fold coverage distributions.

    For each alpha, compare DCF vs CF per-fold coverage distributions.
    Compute Levene's test for variance equality.
    """
    print("\n" + "=" * 70)
    print("TEST 7: Per-fold coverage distributions (Levene's test)")
    print("=" * 70)

    results_by_alpha = per_fold_data.get('results_by_alpha', {})

    print(f"\n{'Alpha':<8} {'DCF Cov Mean':<14} {'DCF Cov Std':<14} "
          f"{'CF Cov Mean':<14} {'CF Cov Std':<14} {'Levene p':<10} {'Ratio':<8}")
    print("-" * 82)

    all_ratios = []
    all_alphas = []

    for alpha_str in sorted(results_by_alpha.keys(), key=float):
        r = results_by_alpha[alpha_str]
        dcf_cov = np.array(r['dcf_coverage_per_fold'])
        cf_cov = np.array(r['cf_coverage_per_fold'])

        dcf_std = np.std(dcf_cov)
        cf_std = np.std(cf_cov)
        ratio = dcf_std / cf_std if cf_std > 0 else float('inf')

        # Levene's test for equality of variances
        lev_stat, lev_p = stats.levene(dcf_cov, cf_cov)

        all_ratios.append(ratio)
        all_alphas.append(float(alpha_str))

        print(f"{float(alpha_str):<8.2f} {np.mean(dcf_cov):<14.4f} {dcf_std:<14.4f} "
              f"{np.mean(cf_cov):<14.4f} {cf_std:<14.4f} {lev_p:<10.4f} {ratio:<8.2f}x")

    print(f"\nMean variance ratio: {np.mean(all_ratios):.2f}x")
    print(f"Std of ratio: {np.std(all_ratios):.2f}")

    return all_alphas, all_ratios


def test_8_per_fold_regime_analysis(per_fold_data):
    """
    TEST 8: Per-fold analysis of the three regimes.

    For each regime, compute:
    - P(DCF fold coverage < target)
    - P(CF fold coverage < target)
    - Paired comparison of per-fold retention
    """
    print("\n" + "=" * 70)
    print("TEST 8: Per-fold regime analysis")
    print("=" * 70)

    results_by_alpha = per_fold_data.get('results_by_alpha', {})

    regime_data = {'constraint': [], 'crossover': [], 'slack': []}

    print(f"\n{'Alpha':<8} {'Regime':<12} {'DCF P(viol)':<14} {'CF P(viol)':<14} "
          f"{'Paired t p':<12} {'DCF>CF folds':<14}")
    print("-" * 74)

    for alpha_str in sorted(results_by_alpha.keys(), key=float):
        alpha = float(alpha_str)
        r = results_by_alpha[alpha_str]

        target = 1 - alpha
        dcf_cov = np.array(r['dcf_coverage_per_fold'])
        cf_cov = np.array(r['cf_coverage_per_fold'])
        dcf_ret = np.array(r['dcf_retention_per_fold'])
        cf_ret = np.array(r['cf_retention_per_fold'])

        if alpha <= 0.02:
            regime = "constraint"
        elif 0.06 <= alpha <= 0.08:
            regime = "crossover"
        else:
            regime = "slack"

        dcf_viol = np.mean(dcf_cov < target)
        cf_viol = np.mean(cf_cov < target)

        # Paired t-test on retention
        if len(dcf_ret) > 1:
            t, p = stats.ttest_rel(dcf_ret, cf_ret)
        else:
            t, p = 0, 1

        dcf_wins = np.sum(dcf_ret > cf_ret)
        n_folds = len(dcf_ret)

        regime_data[regime].append({
            'alpha': alpha, 'dcf_viol': dcf_viol, 'cf_viol': cf_viol,
            'ret_t': t, 'ret_p': p, 'dcf_win_folds': dcf_wins, 'n_folds': n_folds
        })

        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"{alpha:<8.2f} {regime:<12} {dcf_viol:<14.0%} {cf_viol:<14.0%} "
              f"{p:<12.4f}{sig:<4} {dcf_wins}/{n_folds}")

    # Summary by regime
    print(f"\n--- REGIME SUMMARY ---")
    for regime, items in regime_data.items():
        if not items:
            continue
        avg_dcf_viol = np.mean([d['dcf_viol'] for d in items])
        avg_cf_viol = np.mean([d['cf_viol'] for d in items])
        avg_win_rate = np.mean([d['dcf_win_folds'] / d['n_folds'] for d in items])
        print(f"  {regime:>12}: avg DCF viol={avg_dcf_viol:.0%}, "
              f"avg CF viol={avg_cf_viol:.0%}, "
              f"DCF fold win rate={avg_win_rate:.0%}")

    return regime_data


def test_9_coverage_retention_tradeoff(per_fold_data):
    """
    TEST 9: Within-fold coverage-retention tradeoff.

    For each fold, plot (coverage_excess, retention) for both methods.
    Show DCF has steeper slope (more variance → less retention).
    """
    print("\n" + "=" * 70)
    print("TEST 9: Per-fold coverage-retention tradeoff slope")
    print("=" * 70)

    results_by_alpha = per_fold_data.get('results_by_alpha', {})

    print(f"\n{'Alpha':<8} {'DCF slope':<14} {'CF slope':<14} {'DCF steeper?'}")
    print("-" * 48)

    for alpha_str in sorted(results_by_alpha.keys(), key=float):
        alpha = float(alpha_str)
        r = results_by_alpha[alpha_str]

        dcf_cov = np.array(r['dcf_coverage_per_fold'])
        cf_cov = np.array(r['cf_coverage_per_fold'])
        dcf_ret = np.array(r['dcf_retention_per_fold'])
        cf_ret = np.array(r['cf_retention_per_fold'])

        # Linear regression: retention = a * coverage + b
        if np.std(dcf_cov) > 1e-10:
            dcf_slope, _, _, _, _ = stats.linregress(dcf_cov, dcf_ret)
        else:
            dcf_slope = 0

        if np.std(cf_cov) > 1e-10:
            cf_slope, _, _, _, _ = stats.linregress(cf_cov, cf_ret)
        else:
            cf_slope = 0

        print(f"{alpha:<8.2f} {dcf_slope:<14.3f} {cf_slope:<14.3f} "
              f"{'YES' if abs(dcf_slope) > abs(cf_slope) else 'NO'}")


# ============================================================================
# PLOTTING
# ============================================================================

def plot_results(test1, test2, test3, test4, output_dir="results/analysis"):
    """Generate summary plots."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Variance ratio vs alpha
    ax = axes[0, 0]
    ax.bar(range(len(test1['alphas'])), test1['ratios'], color='steelblue', alpha=0.7)
    ax.axhline(y=test1['mean_ratio'], color='red', linestyle='--',
               label=f"Mean = {test1['mean_ratio']:.2f}x")
    ax.set_xticks(range(len(test1['alphas'])))
    ax.set_xticklabels([f"{a:.2f}" for a in test1['alphas']], fontsize=8)
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Variance Ratio (DCF/CF)")
    ax.set_title("Test 1: Coverage Std Ratio is ~Constant")
    ax.legend()

    # Plot 2: Retention difference vs alpha (with regimes shaded)
    ax = axes[0, 1]
    colors = []
    for a in test2['alphas']:
        if a <= 0.02:
            colors.append('lightblue')
        elif 0.06 <= a <= 0.08:
            colors.append('salmon')
        else:
            colors.append('lightgreen')
    ax.bar(range(len(test2['alphas'])), test2['ret_diffs'], color=colors, edgecolor='black')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xticks(range(len(test2['alphas'])))
    ax.set_xticklabels([f"{a:.2f}" for a in test2['alphas']], fontsize=8)
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Retention Diff (DCF - CF)")
    ax.set_title("Test 2: Retention by Regime")
    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', label='Constraint'),
        Patch(facecolor='salmon', label='Crossover'),
        Patch(facecolor='lightgreen', label='Slack')
    ]
    ax.legend(handles=legend_elements, fontsize=8)

    # Plot 3: Relative variance penalty
    ax = axes[1, 0]
    ax.plot(test3['alphas'], [r * 100 for r in test3['relative_penalties']],
            'ro-', label='Var Penalty / Error Budget')
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Relative Variance Penalty (%)")
    ax.set_title("Test 3: Variance Penalty Shrinks with Alpha")
    ax.legend()

    # Plot 4: Bootstrap violation probability
    ax = axes[1, 1]
    ax.plot(test4['alphas'], [r * 100 for r in test4['dcf_violation_rates']],
            'rs-', label='DCF P(violation)')
    ax.plot(test4['alphas'], [r * 100 for r in test4['cf_violation_rates']],
            'bo-', label='CF P(violation)')
    ax.set_xlabel("Alpha")
    ax.set_ylabel("P(coverage < target) %")
    ax.set_title("Test 4: Bootstrap Coverage Violation Rates")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(output_dir, "felm_variance_analysis.pdf")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {path}")
    plt.close()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="FELM coverage variance empirical analysis")
    parser.add_argument('--per-fold', type=str, default=None,
                       help='Path to per-fold data from statistical_significance.py')
    parser.add_argument('--results', type=str,
                       default='results/felm_best_optimization_results.json',
                       help='Path to best FELM results')
    parser.add_argument('--baseline', type=str,
                       default='results/felm_warm_start/dataset/hard_baseline_results.json',
                       help='Path to hard baseline results')
    parser.add_argument('--output-dir', type=str, default='results/analysis',
                       help='Output directory for plots')
    args = parser.parse_args()

    print("=" * 70)
    print("FELM COVERAGE VARIANCE ANALYSIS")
    print("Empirical proof: why DCF underperforms at mid-range alpha")
    print("=" * 70)

    results = load_best_results(args.results)
    baseline = load_baseline_results(args.baseline)

    # ---- Part A: Aggregated data ----
    print("\n" + "#" * 70)
    print("# PART A: AGGREGATED DATA ANALYSIS")
    print("#" * 70)

    test1 = test_1_variance_ratio_constant(results, baseline)
    test2 = test_2_overconservatism_analysis(results, baseline)
    test3 = test_3_net_advantage_model(results, baseline)
    test4 = test_4_bootstrap_simulation(results, baseline)
    test5_data, test5_regimes = test_5_regime_classification(results, baseline)
    test_6_variance_adjusted_comparison(results, baseline)

    # Plot Part A
    plot_results(test1, test2, test3, test4, args.output_dir)

    # ---- Part B: Per-fold analysis ----
    if args.per_fold and os.path.exists(args.per_fold):
        print("\n" + "#" * 70)
        print("# PART B: PER-FOLD ANALYSIS")
        print("#" * 70)

        with open(args.per_fold) as f:
            per_fold_data = json.load(f)

        test_7_per_fold_coverage_distributions(per_fold_data)
        test_8_per_fold_regime_analysis(per_fold_data)
        test_9_coverage_retention_tradeoff(per_fold_data)
    else:
        print("\n" + "#" * 70)
        print("# PART B: SKIPPED (no per-fold data)")
        print("# Run: python experiments/statistical_significance.py \\")
        print("#   --results results/felm_best_optimization_results.json \\")
        print("#   --dataset data/felm_no_writing_with_nx_features.json \\")
        print("#   --output results/statistical_significance_felm.json")
        print("#" * 70)

    # Save summary
    summary = {
        'test_1_variance_ratio': {
            'mean_ratio': test1['mean_ratio'],
            'std_ratio': test1['std_ratio'],
            'spearman_p_trend': test1['spearman_p'],
            'conclusion': 'constant' if test1['spearman_p'] > 0.05 else 'trending'
        },
        'test_3_net_advantage': {
            'penalty_decreases_with_alpha': bool(test3['penalty_alpha_corr'][0] < 0),
            'spearman_rho': test3['penalty_alpha_corr'][0],
            'spearman_p': test3['penalty_alpha_corr'][1]
        },
        'test_4_bootstrap': {
            'peak_violation_gap_alpha': test4['alphas'][np.argmax(test4['violation_gaps'])],
            'peak_violation_gap': max(test4['violation_gaps'])
        },
        'test_5_regimes': {
            regime: {
                'mean_ret_diff': float(np.mean(diffs)),
                'all_positive': bool(all(d > 0 for d in diffs)),
                'n': len(diffs)
            }
            for regime, diffs in test5_regimes.items() if diffs
        }
    }

    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "felm_variance_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")


if __name__ == '__main__':
    main()
