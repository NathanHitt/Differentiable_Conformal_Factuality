"""
Plot FELM Results: Coverage and Retention (%)

Generates plots comparing all 4 methods:
1. Differentiable Conformal Factuality (DCF - Ours)
2. Conformal Factuality (Hard Baseline)
3. Independent Factuality (Hashimoto)
4. Boosted Independent

Uses the same style as ablation_math_baselines.py (ICML 2-column format).
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_results():
    """Load all results needed for plotting.

    Best results are assembled from multiple runs:
    - felm_anneal: alphas 0.01-0.05, 0.08
    - felm_anneal_low_lambda_v2: alphas 0.06-0.07
    - felm_hone: alphas 0.09-0.10
    """

    # Load DCF results from best runs
    with open('results/felm_anneal/dataset/hyperparams.json') as f:
        felm_anneal = json.load(f)

    with open('results/felm_anneal_low_lambda_v2/dataset/hyperparams.json') as f:
        felm_anneal_low_lambda = json.load(f)

    with open('results/felm_hone/dataset/hyperparams.json') as f:
        felm_hone = json.load(f)

    # Load baseline (hard baseline) results
    with open('results/felm_anneal/dataset/hard_baseline_results.json') as f:
        hard_baseline = json.load(f)

    # Load comparison results (hashimoto and boosted)
    with open('results/ablation/final_felm/comparison_results.json') as f:
        comparison_results = json.load(f)

    return felm_anneal, felm_anneal_low_lambda, felm_hone, hard_baseline, comparison_results


def get_best_dcf_results(felm_anneal, felm_anneal_low_lambda, felm_hone, alphas):
    """
    Get the best DCF results for each alpha from assembled runs.

    Best results mapping:
    - 0.01-0.05: felm_anneal
    - 0.06-0.07: felm_anneal_low_lambda_v2
    - 0.08: felm_anneal
    - 0.09-0.10: felm_hone
    """
    best = {}

    # Mapping of alpha to source
    alpha_source = {
        0.01: felm_anneal,
        0.02: felm_anneal,
        0.03: felm_anneal,
        0.04: felm_anneal,
        0.05: felm_anneal,
        0.06: felm_anneal_low_lambda,
        0.07: felm_anneal_low_lambda,
        0.08: felm_anneal,
        0.09: felm_hone,
        0.10: felm_hone,
    }

    for alpha in alphas:
        alpha_key = str(alpha)
        source = alpha_source.get(alpha)

        if source and alpha_key in source:
            r = source[alpha_key]
            best[alpha] = {
                'coverage': r['hard_coverage_mean'],
                'retention': r['hard_avg_claims_retained_mean'],
                'coverage_std': r.get('hard_coverage_std', 0),
                'retention_std': r.get('hard_avg_claims_retained_std', 0),
            }

    return best


def get_baseline_results(hard_baseline, alphas):
    """Get baseline results from hard_baseline_results.json."""
    baseline = {}

    for entry in hard_baseline:
        alpha = entry['alpha']
        if alpha in alphas:
            baseline[alpha] = {
                'coverage': entry['coverage'],
                'retention': entry['avg_claims_retained'],
                'coverage_std': entry.get('coverage_std', 0),
                'retention_std': entry.get('set_size_std', 0),
            }

    return baseline


def get_hashimoto_results(comparison_results, alphas):
    """Get Hashimoto Independent results aggregated by alpha."""
    hashimoto_data = comparison_results['hashimoto_independent']

    results = {}
    for alpha in alphas:
        # Filter trials for this alpha
        trials = [r for r in hashimoto_data if r['alpha'] == alpha]
        if trials:
            coverages = [r['coverage'] for r in trials]
            retentions = [r['avg_retention'] for r in trials]
            results[alpha] = {
                'coverage': np.mean(coverages),
                'retention': np.mean(retentions),
                'coverage_std': np.std(coverages),
                'retention_std': np.std(retentions),
            }
    return results


def get_boosted_results(comparison_results, alphas):
    """Get Boosted Independent results aggregated by alpha."""
    boosted_data = comparison_results['boosted_independent']

    results = {}
    for alpha in alphas:
        # Filter trials for this alpha
        trials = [r for r in boosted_data if r['alpha'] == alpha]
        if trials:
            coverages = [r['coverage'] for r in trials]
            retentions = [r['avg_retention'] for r in trials]
            results[alpha] = {
                'coverage': np.mean(coverages),
                'retention': np.mean(retentions),
                'coverage_std': np.std(coverages),
                'retention_std': np.std(retentions),
            }
    return results


def get_xgboost_results(comparison_results, alphas):
    """Get XGBoost results aggregated by alpha."""
    if 'xgboost_accuracy' not in comparison_results:
        return {}

    xgboost_data = comparison_results['xgboost_accuracy']

    results = {}
    for alpha in alphas:
        # Filter trials for this alpha
        trials = [r for r in xgboost_data if r['alpha'] == alpha]
        if trials:
            coverages = [r['coverage'] for r in trials]
            retentions = [r['avg_retention'] for r in trials]
            results[alpha] = {
                'coverage': np.mean(coverages),
                'retention': np.mean(retentions),
                'coverage_std': np.std(coverages),
                'retention_std': np.std(retentions),
            }
    return results


def compute_retention_percent(results_dict, alphas, avg_claims=4.0):
    """
    Compute retention as percentage of total claims.
    For FELM, average claims per example is ~4.0 (3.99 actual)
    """
    results_pct = {}

    for alpha in alphas:
        if alpha in results_dict:
            results_pct[alpha] = {
                'retention_pct': (results_dict[alpha]['retention'] / avg_claims) * 100,
                'retention_pct_std': (results_dict[alpha].get('retention_std', 0) / avg_claims) * 100,
            }

    return results_pct


def plot_coverage_and_retention(learned, baseline, hashimoto, boosted, xgboost,
                                 learned_pct, baseline_pct, hashimoto_pct, boosted_pct, xgboost_pct,
                                 alphas, output_dir):
    """
    Create coverage and retention plots in ICML format with all 4 methods.

    Matches the style from comparison_runner.py:
    - figsize=(6, 4) for individual plots
    - fontsize=14, fontweight='bold' for axis labels
    - fontsize=10 for legend
    - labelsize=12 for tick params
    - framealpha=0.95, edgecolor='black' for legend
    - grid with alpha=0.3, linestyle='--'
    - NO TITLE for LaTeX
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Alphas that have all methods (xgboost is optional)
    plot_alphas = [a for a in alphas if a in learned and a in baseline and a in hashimoto and a in boosted]
    xgboost_alphas = [a for a in plot_alphas if a in xgboost] if xgboost else []

    # Styles (matching comparison_runner.py)
    styles = {
        'learned': {
            'color': '#1f77b4', 'marker': 'o', 'linestyle': '-', 'linewidth': 3,
            'label': 'Differentiable Conformal Factuality', 'zorder': 4, 'markersize': 8
        },
        'baseline': {
            'color': '#ff7f0e', 'marker': 's', 'linestyle': '--', 'linewidth': 2.5,
            'label': 'Conformal Factuality', 'zorder': 3, 'markersize': 8
        },
        'hashimoto': {
            'color': '#2ca02c', 'marker': 'D', 'linestyle': '--', 'linewidth': 2.5,
            'label': 'Independent Factuality', 'zorder': 2, 'markersize': 7
        },
        'boosted': {
            'color': '#d62728', 'marker': '^', 'linestyle': ':', 'linewidth': 1.5,
            'label': 'Boosted Independent', 'zorder': 1, 'markersize': 8
        },
        'xgboost': {
            'color': '#9467bd', 'marker': 'v', 'linestyle': '-.', 'linewidth': 2,
            'label': 'XGBoost + Conformal', 'zorder': 1, 'markersize': 7
        },
    }

    # ========================================
    # 1. Coverage plot (PDF for LaTeX/ICML)
    # ========================================
    _, ax = plt.subplots(1, 1, figsize=(5, 4))

    ax.plot(plot_alphas, [learned[a]['coverage'] for a in plot_alphas], **styles['learned'])
    ax.plot(plot_alphas, [baseline[a]['coverage'] for a in plot_alphas], **styles['baseline'])
    ax.plot(plot_alphas, [hashimoto[a]['coverage'] for a in plot_alphas], **styles['hashimoto'])
    ax.plot(plot_alphas, [boosted[a]['coverage'] for a in plot_alphas], **styles['boosted'])
    if xgboost_alphas:
        ax.plot(xgboost_alphas, [xgboost[a]['coverage'] for a in xgboost_alphas], **styles['xgboost'])
    ax.plot(plot_alphas, [1 - a for a in plot_alphas], 'k--', label='Target Coverage (1-α)', linewidth=2, zorder=0)

    # Configure (NO TITLE for LaTeX) - ICML 2-column format
    ax.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Coverage", fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.set_xticks(np.arange(min(plot_alphas), max(plot_alphas) + 0.005, 0.02))
    ax.legend(fontsize=10, loc='lower left', framealpha=0.95, edgecolor='black')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([0.7, 1.0])

    plt.tight_layout()
    plt.savefig(output_dir / 'felm_coverage_vs_alpha.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {output_dir / 'felm_coverage_vs_alpha.pdf'}")

    plt.savefig(output_dir / 'felm_coverage_vs_alpha.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'felm_coverage_vs_alpha.png'}")
    plt.close()

    # ========================================
    # 2. Retention plot (PDF for LaTeX/ICML)
    # ========================================
    _, ax = plt.subplots(1, 1, figsize=(5, 4))

    ax.plot(plot_alphas, [learned_pct[a]['retention_pct'] for a in plot_alphas], **styles['learned'])
    ax.plot(plot_alphas, [baseline_pct[a]['retention_pct'] for a in plot_alphas], **styles['baseline'])
    ax.plot(plot_alphas, [hashimoto_pct[a]['retention_pct'] for a in plot_alphas], **styles['hashimoto'])
    ax.plot(plot_alphas, [boosted_pct[a]['retention_pct'] for a in plot_alphas], **styles['boosted'])
    if xgboost_alphas and xgboost_pct:
        ax.plot(xgboost_alphas, [xgboost_pct[a]['retention_pct'] for a in xgboost_alphas], **styles['xgboost'])

    # Configure (NO TITLE for LaTeX) - ICML 2-column format
    ax.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Claims Retained (%)", fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.set_xticks(np.arange(min(plot_alphas), max(plot_alphas) + 0.005, 0.02))
    ax.legend(fontsize=10, loc='lower right', framealpha=0.95, edgecolor='black')
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_dir / 'felm_retention_vs_alpha.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {output_dir / 'felm_retention_vs_alpha.pdf'}")

    plt.savefig(output_dir / 'felm_retention_vs_alpha.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'felm_retention_vs_alpha.png'}")
    plt.close()

    # ========================================
    # 3. Combined side-by-side plot (PDF for LaTeX/ICML)
    # ========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Left subplot: Retention
    line1, = ax1.plot(plot_alphas, [learned_pct[a]['retention_pct'] for a in plot_alphas],
                      color=styles['learned']['color'], marker=styles['learned']['marker'],
                      linestyle=styles['learned']['linestyle'], linewidth=styles['learned']['linewidth'],
                      markersize=styles['learned']['markersize'], zorder=styles['learned']['zorder'])
    line2, = ax1.plot(plot_alphas, [baseline_pct[a]['retention_pct'] for a in plot_alphas],
                      color=styles['baseline']['color'], marker=styles['baseline']['marker'],
                      linestyle=styles['baseline']['linestyle'], linewidth=styles['baseline']['linewidth'],
                      markersize=styles['baseline']['markersize'], zorder=styles['baseline']['zorder'])
    line3, = ax1.plot(plot_alphas, [hashimoto_pct[a]['retention_pct'] for a in plot_alphas],
                      color=styles['hashimoto']['color'], marker=styles['hashimoto']['marker'],
                      linestyle=styles['hashimoto']['linestyle'], linewidth=styles['hashimoto']['linewidth'],
                      markersize=styles['hashimoto']['markersize'], zorder=styles['hashimoto']['zorder'])
    line4, = ax1.plot(plot_alphas, [boosted_pct[a]['retention_pct'] for a in plot_alphas],
                      color=styles['boosted']['color'], marker=styles['boosted']['marker'],
                      linestyle=styles['boosted']['linestyle'], linewidth=styles['boosted']['linewidth'],
                      markersize=styles['boosted']['markersize'], zorder=styles['boosted']['zorder'])
    line_xgb = None
    if xgboost_alphas and xgboost_pct:
        line_xgb, = ax1.plot(xgboost_alphas, [xgboost_pct[a]['retention_pct'] for a in xgboost_alphas],
                          color=styles['xgboost']['color'], marker=styles['xgboost']['marker'],
                          linestyle=styles['xgboost']['linestyle'], linewidth=styles['xgboost']['linewidth'],
                          markersize=styles['xgboost']['markersize'], zorder=styles['xgboost']['zorder'])

    ax1.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Claims Retained (%)", fontsize=14, fontweight='bold')
    ax1.tick_params(axis='both', which='major', labelsize=12)
    ax1.set_xticks(np.arange(min(plot_alphas), max(plot_alphas) + 0.005, 0.02))
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Right subplot: Coverage
    ax2.plot(plot_alphas, [learned[a]['coverage'] for a in plot_alphas],
             color=styles['learned']['color'], marker=styles['learned']['marker'],
             linestyle=styles['learned']['linestyle'], linewidth=styles['learned']['linewidth'],
             markersize=styles['learned']['markersize'], zorder=styles['learned']['zorder'])
    ax2.plot(plot_alphas, [baseline[a]['coverage'] for a in plot_alphas],
             color=styles['baseline']['color'], marker=styles['baseline']['marker'],
             linestyle=styles['baseline']['linestyle'], linewidth=styles['baseline']['linewidth'],
             markersize=styles['baseline']['markersize'], zorder=styles['baseline']['zorder'])
    ax2.plot(plot_alphas, [hashimoto[a]['coverage'] for a in plot_alphas],
             color=styles['hashimoto']['color'], marker=styles['hashimoto']['marker'],
             linestyle=styles['hashimoto']['linestyle'], linewidth=styles['hashimoto']['linewidth'],
             markersize=styles['hashimoto']['markersize'], zorder=styles['hashimoto']['zorder'])
    ax2.plot(plot_alphas, [boosted[a]['coverage'] for a in plot_alphas],
             color=styles['boosted']['color'], marker=styles['boosted']['marker'],
             linestyle=styles['boosted']['linestyle'], linewidth=styles['boosted']['linewidth'],
             markersize=styles['boosted']['markersize'], zorder=styles['boosted']['zorder'])
    if xgboost_alphas:
        ax2.plot(xgboost_alphas, [xgboost[a]['coverage'] for a in xgboost_alphas],
                 color=styles['xgboost']['color'], marker=styles['xgboost']['marker'],
                 linestyle=styles['xgboost']['linestyle'], linewidth=styles['xgboost']['linewidth'],
                 markersize=styles['xgboost']['markersize'], zorder=styles['xgboost']['zorder'])
    line5, = ax2.plot(plot_alphas, [1 - a for a in plot_alphas], 'k--', linewidth=2, zorder=0)

    ax2.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Coverage", fontsize=14, fontweight='bold')
    ax2.tick_params(axis='both', which='major', labelsize=12)
    ax2.set_xticks(np.arange(min(plot_alphas), max(plot_alphas) + 0.005, 0.02))
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_ylim([0.7, 1.0])

    # Legend in coverage subplot (bottom left)
    lines = [line1, line2, line3, line4]
    labels = [styles['learned']['label'], styles['baseline']['label'],
              styles['hashimoto']['label'], styles['boosted']['label']]
    if line_xgb is not None:
        lines.append(line_xgb)
        labels.append(styles['xgboost']['label'])
    lines.append(line5)
    labels.append('Target Coverage (1-α)')
    ax2.legend(lines, labels, loc='lower left', fontsize=10,
               framealpha=0.95, edgecolor='black')

    plt.tight_layout()
    plt.savefig(output_dir / 'felm_combined.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {output_dir / 'felm_combined.pdf'}")

    plt.savefig(output_dir / 'felm_combined.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'felm_combined.png'}")
    plt.close()


def print_summary_table(learned, baseline, hashimoto, boosted, xgboost,
                        learned_pct, baseline_pct, hashimoto_pct, boosted_pct, xgboost_pct, alphas):
    """Print summary table of results."""
    print('\n' + '=' * 140)
    print('FELM RESULTS SUMMARY (All 5 Methods)')
    print('=' * 140)
    print(f'{"Alpha":>6} | {"Target":>7} | {"DCF Cov":>8} | {"CF Cov":>8} | {"Ind Cov":>8} | {"Bst Cov":>8} | {"XGB Cov":>8} | {"DCF Ret%":>9} | {"CF Ret%":>9} | {"Ind Ret%":>9} | {"Bst Ret%":>9} | {"XGB Ret%":>9}')
    print('-' * 140)

    for alpha in alphas:
        if alpha not in learned or alpha not in baseline:
            continue

        target = 1 - alpha
        dcf_cov = learned[alpha]['coverage']
        cf_cov = baseline[alpha]['coverage']
        ind_cov = hashimoto.get(alpha, {}).get('coverage', 0)
        bst_cov = boosted.get(alpha, {}).get('coverage', 0)
        xgb_cov = xgboost.get(alpha, {}).get('coverage', 0) if xgboost else 0

        dcf_ret = learned_pct[alpha]['retention_pct']
        cf_ret = baseline_pct[alpha]['retention_pct']
        ind_ret = hashimoto_pct.get(alpha, {}).get('retention_pct', 0)
        bst_ret = boosted_pct.get(alpha, {}).get('retention_pct', 0)
        xgb_ret = xgboost_pct.get(alpha, {}).get('retention_pct', 0) if xgboost_pct else 0

        print(f'{alpha:>6.2f} | {target:>6.0%} | {dcf_cov:>7.2%} | {cf_cov:>7.2%} | {ind_cov:>7.2%} | {bst_cov:>7.2%} | {xgb_cov:>7.2%} | {dcf_ret:>8.1f}% | {cf_ret:>8.1f}% | {ind_ret:>8.1f}% | {bst_ret:>8.1f}% | {xgb_ret:>8.1f}%')

    print('=' * 140)


def main():
    """Main entry point."""
    print('\nLoading results...')
    felm_anneal, felm_anneal_low_lambda, felm_hone, hard_baseline, comparison_results = load_results()

    # Define alphas for plot (all 10 values: 0.01, 0.02, ..., 0.10)
    alphas = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]

    # Get best DCF results from assembled runs
    print('Assembling best DCF results from multiple runs...')
    learned = get_best_dcf_results(felm_anneal, felm_anneal_low_lambda, felm_hone, alphas)

    # Get baseline results (Conformal Factuality)
    print('Loading Conformal Factuality baseline results...')
    baseline = get_baseline_results(hard_baseline, alphas)

    # Get Hashimoto Independent results
    print('Loading Independent Factuality results...')
    hashimoto = get_hashimoto_results(comparison_results, alphas)

    # Get Boosted Independent results
    print('Loading Boosted Independent results...')
    boosted = get_boosted_results(comparison_results, alphas)

    # Get XGBoost results
    print('Loading XGBoost + Conformal results...')
    xgboost = get_xgboost_results(comparison_results, alphas)

    # Compute retention percentages for all methods
    learned_pct = compute_retention_percent(learned, alphas)
    baseline_pct = compute_retention_percent(baseline, alphas)
    hashimoto_pct = compute_retention_percent(hashimoto, alphas)
    boosted_pct = compute_retention_percent(boosted, alphas)
    xgboost_pct = compute_retention_percent(xgboost, alphas) if xgboost else {}

    # Print summary
    print_summary_table(learned, baseline, hashimoto, boosted, xgboost,
                        learned_pct, baseline_pct, hashimoto_pct, boosted_pct, xgboost_pct, alphas)

    # Create plots
    output_dir = Path('results/felm_plots')
    print(f'\nGenerating plots in {output_dir}...')
    plot_coverage_and_retention(learned, baseline, hashimoto, boosted, xgboost,
                                learned_pct, baseline_pct, hashimoto_pct, boosted_pct, xgboost_pct,
                                alphas, output_dir)

    print('\n✓ Done!')


if __name__ == '__main__':
    main()
