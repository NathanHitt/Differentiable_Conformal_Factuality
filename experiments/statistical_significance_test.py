#!/usr/bin/env python3
"""
Statistical significance testing for Learned (Freq+NX) vs Hard (Freq+β·Desc) comparison.

Uses summary statistics (mean, std, n=50 folds) to perform:
1. Two-sample t-tests
2. Cohen's d effect sizes
3. Confidence intervals
"""

import json
import csv
import numpy as np
from scipy import stats
from pathlib import Path
from typing import Dict, Tuple


def two_sample_ttest_from_summary(mean1: float, std1: float, n1: int,
                                   mean2: float, std2: float, n2: int,
                                   alternative: str = 'greater') -> Tuple[float, float]:
    """
    Perform two-sample t-test using summary statistics.

    Args:
        mean1, std1, n1: Mean, std, and sample size for group 1 (learned)
        mean2, std2, n2: Mean, std, and sample size for group 2 (hard)
        alternative: 'two-sided', 'less', or 'greater'

    Returns:
        t_statistic, p_value
    """
    # Standard error of the difference
    se_diff = np.sqrt((std1**2 / n1) + (std2**2 / n2))

    # t-statistic
    t_stat = (mean1 - mean2) / se_diff

    # Degrees of freedom (Welch-Satterthwaite approximation)
    df = ((std1**2/n1 + std2**2/n2)**2) / \
         ((std1**2/n1)**2/(n1-1) + (std2**2/n2)**2/(n2-1))

    # p-value
    if alternative == 'greater':
        p_value = 1 - stats.t.cdf(t_stat, df)
    elif alternative == 'less':
        p_value = stats.t.cdf(t_stat, df)
    else:  # two-sided
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df))

    return t_stat, p_value


def cohens_d(mean1: float, std1: float, n1: int,
             mean2: float, std2: float, n2: int) -> float:
    """
    Calculate Cohen's d effect size.

    Returns:
        Cohen's d (standardized mean difference)
    """
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1-1)*std1**2 + (n2-1)*std2**2) / (n1 + n2 - 2))

    # Cohen's d
    d = (mean1 - mean2) / pooled_std

    return d


def confidence_interval(mean: float, std: float, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Calculate confidence interval for a mean.

    Returns:
        (lower_bound, upper_bound)
    """
    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha/2, n - 1)
    margin = t_crit * (std / np.sqrt(n))

    return (mean - margin, mean + margin)


def main():
    # Load data
    ablation_path = "results/ablation/math_baselines/ablation_results.json"
    freq_nx_path = "results/math/math/alpha_sweep_summary.csv"

    print("="*80)
    print("STATISTICAL SIGNIFICANCE TESTING")
    print("Learned (Freq+NX) vs Hard (Freq+β·Desc)")
    print("="*80)

    # Load ablation results (hard baselines)
    with open(ablation_path, 'r') as f:
        ablation_data = json.load(f)

    # Load freq+nx results (learned)
    freq_nx_data = {}
    with open(freq_nx_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            alpha = float(row['alpha'])
            freq_nx_data[str(alpha)] = {
                'coverage': float(row['hard_coverage']),
                'claims': float(row['hard_claims'])
            }

    # Note: We don't have std for freq_nx from summary CSV
    # We need to get it from the detailed results
    freq_nx_detailed_path = "results/math/math/alpha_sweep_all_results.csv"
    freq_nx_std_data = {}

    with open(freq_nx_detailed_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            alpha = float(row['alpha'])
            alpha_str = str(alpha)
            if alpha_str not in freq_nx_std_data:
                freq_nx_std_data[alpha_str] = {
                    'coverage_std': float(row['hard_coverage_std']),
                    'claims_std': float(row['hard_avg_claims_retained_std'])
                }

    # Merge std data
    for alpha_str in freq_nx_data:
        if alpha_str in freq_nx_std_data:
            freq_nx_data[alpha_str]['coverage_std'] = freq_nx_std_data[alpha_str]['coverage_std']
            freq_nx_data[alpha_str]['claims_std'] = freq_nx_std_data[alpha_str]['claims_std']

    n_folds = 50
    alphas = sorted([float(a) for a in ablation_data.keys()])

    results = []

    for alpha in alphas:
        alpha_str = str(alpha)

        if alpha_str not in freq_nx_data:
            continue

        if alpha_str not in ablation_data:
            continue

        methods = ablation_data[alpha_str].get('methods', {})
        if 'Frequency Score' not in methods:
            continue

        # Get data for both methods
        learned = freq_nx_data[alpha_str]
        hard = methods['Frequency Score']

        # Check if we have std data
        if 'coverage_std' not in learned or 'claims_std' not in learned:
            print(f"⚠ Warning: Missing std data for α={alpha}, skipping...")
            continue

        print(f"\n{'='*80}")
        print(f"α = {alpha} (Target coverage: {1-alpha:.2f})")
        print(f"{'='*80}")

        # Coverage comparison
        print(f"\n📊 Coverage:")
        print(f"  Learned (Freq+NX): {learned['coverage']:.4f} ± {learned['coverage_std']:.4f}")
        print(f"  Hard (Freq+β·Desc): {hard['coverage']:.4f} ± {hard['coverage_std']:.4f}")
        print(f"  Difference: {learned['coverage'] - hard['coverage']:+.4f}")

        if learned['coverage_std'] > 0 or hard['coverage_std'] > 0:
            t_cov, p_cov = two_sample_ttest_from_summary(
                learned['coverage'], learned['coverage_std'], n_folds,
                hard['coverage'], hard['coverage_std'], n_folds,
                alternative='greater'
            )
            d_cov = cohens_d(
                learned['coverage'], learned['coverage_std'], n_folds,
                hard['coverage'], hard['coverage_std'], n_folds
            )

            print(f"  t-statistic: {t_cov:.3f}, p-value: {p_cov:.4f}", end="")
            if p_cov < 0.001:
                print(" ***")
            elif p_cov < 0.01:
                print(" **")
            elif p_cov < 0.05:
                print(" *")
            else:
                print()
            print(f"  Cohen's d: {d_cov:.3f}")
        else:
            print("  (No variance in one or both groups)")

        # Claims retained comparison
        print(f"\n📊 Claims Retained:")
        print(f"  Learned (Freq+NX): {learned['claims']:.4f} ± {learned['claims_std']:.4f}")
        print(f"  Hard (Freq+β·Desc): {hard['avg_claims_retained']:.4f} ± {hard['set_size_std']:.4f}")
        print(f"  Difference: {learned['claims'] - hard['avg_claims_retained']:+.4f}")

        if learned['claims_std'] > 0 or hard['set_size_std'] > 0:
            t_claims, p_claims = two_sample_ttest_from_summary(
                learned['claims'], learned['claims_std'], n_folds,
                hard['avg_claims_retained'], hard['set_size_std'], n_folds,
                alternative='greater'
            )
            d_claims = cohens_d(
                learned['claims'], learned['claims_std'], n_folds,
                hard['avg_claims_retained'], hard['set_size_std'], n_folds
            )

            print(f"  t-statistic: {t_claims:.3f}, p-value: {p_claims:.4f}", end="")
            if p_claims < 0.001:
                print(" ***")
            elif p_claims < 0.01:
                print(" **")
            elif p_claims < 0.05:
                print(" *")
            else:
                print()
            print(f"  Cohen's d: {d_claims:.3f}")
        else:
            print("  (No variance in one or both groups)")

        # Store results
        result = {
            'alpha': alpha,
            'cov_diff': learned['coverage'] - hard['coverage'],
            'cov_p': p_cov if (learned['coverage_std'] > 0 or hard['coverage_std'] > 0) else None,
            'cov_d': d_cov if (learned['coverage_std'] > 0 or hard['coverage_std'] > 0) else None,
            'claims_diff': learned['claims'] - hard['avg_claims_retained'],
            'claims_p': p_claims if (learned['claims_std'] > 0 or hard['set_size_std'] > 0) else None,
            'claims_d': d_claims if (learned['claims_std'] > 0 or hard['set_size_std'] > 0) else None,
        }
        results.append(result)

    # Summary table
    print(f"\n\n{'='*80}")
    print("SUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Alpha':<8} {'Cov Δ':<10} {'p-value':<10} {'Cohen d':<10} {'Claims Δ':<10} {'p-value':<10} {'Cohen d':<10} {'Sig':<6}")
    print("-"*80)

    for r in results:
        sig = ""
        if r['cov_p'] is not None and r['cov_p'] < 0.05:
            sig += "C"
        if r['claims_p'] is not None and r['claims_p'] < 0.05:
            sig += "R"

        print(f"{r['alpha']:<8.2f} "
              f"{r['cov_diff']:>+9.4f} "
              f"{r['cov_p'] if r['cov_p'] is not None else 'N/A':<10.4} "
              f"{r['cov_d'] if r['cov_d'] is not None else 'N/A':<10.3} "
              f"{r['claims_diff']:>+9.3f} "
              f"{r['claims_p'] if r['claims_p'] is not None else 'N/A':<10.4} "
              f"{r['claims_d'] if r['claims_d'] is not None else 'N/A':<10.3} "
              f"{sig:<6}")

    print("\nLegend:")
    print("  Cov Δ: Coverage difference (learned - hard)")
    print("  Claims Δ: Claims retained difference (learned - hard)")
    print("  Sig: C=Coverage significant (p<0.05), R=Retention significant (p<0.05)")
    print("  *: p < 0.05, **: p < 0.01, ***: p < 0.001")
    print(f"\n{'='*80}")


if __name__ == '__main__':
    main()
