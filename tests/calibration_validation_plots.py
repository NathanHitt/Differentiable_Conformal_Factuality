"""
Plotting Functions for Calibration Validation Analysis

Generates comprehensive visualizations comparing hard vs soft calibration:
- Scatter plots (individual tau values)
- Coverage validation
- Convergence analysis
- Error distributions
- Outlier analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from typing import Dict, List, Tuple


def setup_plot_style(dpi=300):
    """Set up consistent plot styling."""
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.rcParams['figure.dpi'] = dpi
    plt.rcParams['savefig.dpi'] = dpi
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['legend.fontsize'] = 10


def plot_hard_vs_soft_scatter(
    results: Dict,
    output_dir: Path,
    show_regression: bool = True
):
    """
    Scatter plot: Hard vs Soft individual tau values.

    Args:
        results: Dict with 'individual' containing per-alpha per-example results
        output_dir: Output directory for plots
        show_regression: Whether to show regression line
    """
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    individual = results['individual']
    alphas = sorted(individual.keys())

    for idx, alpha in enumerate(alphas):
        ax = axes[idx]
        data = individual[alpha]

        hard_taus = [ex['hard_tau'] for ex in data['examples']]
        soft_taus = [ex['soft_tau'] for ex in data['examples']]

        # Scatter plot
        ax.scatter(hard_taus, soft_taus, alpha=0.6, s=30, color='C0')

        # Diagonal reference line
        min_val = min(min(hard_taus), min(soft_taus))
        max_val = max(max(hard_taus), max(soft_taus))
        ax.plot([min_val, max_val], [min_val, max_val],
                'k--', linewidth=1.5, label='y=x')

        # Regression line
        if show_regression and len(hard_taus) > 1:
            slope, intercept, r_value, _, _ = stats.linregress(hard_taus, soft_taus)
            line_x = np.array([min_val, max_val])
            line_y = slope * line_x + intercept
            ax.plot(line_x, line_y, 'r-', linewidth=1.5, alpha=0.7,
                   label=f'R²={r_value**2:.4f}')

        ax.set_xlabel('Hard τ')
        ax.set_ylabel('Soft τ')
        ax.set_title(f'α={alpha:.2f}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / 'scatter_hard_vs_soft_individual.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_coverage_validation(
    results: Dict,
    output_dir: Path
):
    """
    Coverage validation plot: Empirical coverage vs target (1-α).

    Shows both hard and soft methods achieve correct coverage guarantees.
    """
    coverage_data = results['coverage']
    alphas = sorted(coverage_data.keys())

    target_coverage = [1 - alpha for alpha in alphas]
    hard_coverage = [coverage_data[alpha]['hard_coverage'] for alpha in alphas]
    soft_coverage = [coverage_data[alpha]['soft_coverage'] for alpha in alphas]

    plt.figure(figsize=(10, 8))

    # Plot target diagonal
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Target (diagonal)', zorder=1)

    # Plot empirical coverage
    plt.scatter([1-a for a in alphas], hard_coverage,
               s=100, marker='o', label='Hard Coverage', zorder=3, alpha=0.8)
    plt.scatter([1-a for a in alphas], soft_coverage,
               s=100, marker='s', label='Soft Coverage', zorder=3, alpha=0.8)

    # Connect points
    plt.plot([1-a for a in alphas], hard_coverage, '-', alpha=0.3, color='C0')
    plt.plot([1-a for a in alphas], soft_coverage, '-', alpha=0.3, color='C1')

    plt.xlabel('Target Coverage (1-α)', fontsize=14)
    plt.ylabel('Empirical Coverage', fontsize=14)
    plt.title('Coverage Validation: Hard vs Soft Calibration', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.xlim([0.85, 1.0])
    plt.ylim([0.85, 1.0])

    plt.tight_layout()
    output_path = output_dir / 'coverage_validation.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_quantile_threshold_comparison(
    results: Dict,
    output_dir: Path
):
    """
    Bar plot comparing hard vs soft quantile thresholds (aggregated).

    These are the actual thresholds used for prediction.
    """
    aggregate_data = results['aggregate']
    alphas = sorted(aggregate_data.keys())

    hard_thresholds = [aggregate_data[alpha]['hard_threshold'] for alpha in alphas]
    soft_thresholds = [aggregate_data[alpha]['soft_threshold'] for alpha in alphas]

    x = np.arange(len(alphas))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))

    bars1 = ax.bar(x - width/2, hard_thresholds, width, label='Hard Threshold', alpha=0.8)
    bars2 = ax.bar(x + width/2, soft_thresholds, width, label='Soft Threshold', alpha=0.8)

    ax.set_xlabel('Alpha (Miscoverage Level)', fontsize=12)
    ax.set_ylabel('Quantile Threshold τ̂', fontsize=12)
    ax.set_title('Quantile Threshold Comparison (Post-Aggregation)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{a:.2f}' for a in alphas])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # Add difference annotations
    for i, (h, s) in enumerate(zip(hard_thresholds, soft_thresholds)):
        diff = abs(h - s)
        if diff > 0.01:  # Only annotate if difference is meaningful
            ax.text(i, max(h, s) + 0.1, f'Δ={diff:.3f}',
                   ha='center', fontsize=8, color='red')

    plt.tight_layout()
    output_path = output_dir / 'quantile_threshold_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_convergence_analysis(
    results: Dict,
    output_dir: Path
):
    """
    Convergence plot: Mean relative error vs temperature.

    Shows soft → hard as temp → 0.
    """
    convergence_data = results['convergence']

    # Group by alpha
    alphas = sorted(set(item['alpha'] for item in convergence_data))
    temps = sorted(set(item['temp'] for item in convergence_data))

    plt.figure(figsize=(10, 6))

    for alpha in alphas:
        alpha_data = [item for item in convergence_data if item['alpha'] == alpha]
        alpha_data.sort(key=lambda x: x['temp'])

        temps_alpha = [item['temp'] for item in alpha_data]
        errors_alpha = [item['mean_rel_diff'] for item in alpha_data]

        plt.plot(temps_alpha, errors_alpha, 'o-', label=f'α={alpha:.2f}',
                linewidth=2, markersize=8)

    plt.xlabel('Temperature (T_p)', fontsize=12)
    plt.ylabel('Mean Relative Error', fontsize=12)
    plt.title('Convergence Analysis: Error vs Temperature', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.xscale('log')
    plt.yscale('log')

    # Add annotation
    plt.text(0.95, 0.95, 'Error → 0 as T → 0',
            transform=plt.gca().transAxes,
            fontsize=11, ha='right', va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    output_path = output_dir / 'convergence_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_error_distribution(
    results: Dict,
    output_dir: Path,
    exact_match_epsilon: float = 1e-6
):
    """
    Histogram/violin plot of relative errors across all alphas.

    Annotates with % exact match, % within 1%, etc.
    """
    individual = results['individual']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Collect all relative errors
    all_rel_diffs = []
    alpha_labels = []

    for alpha in sorted(individual.keys()):
        rel_diffs = [ex['rel_diff'] for ex in individual[alpha]['examples']]
        all_rel_diffs.extend(rel_diffs)
        alpha_labels.extend([f'{alpha:.2f}'] * len(rel_diffs))

    # Left plot: Overall histogram
    ax1.hist(all_rel_diffs, bins=50, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Relative Error', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Error Distribution (All Alphas)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    # Compute statistics
    exact_match_pct = np.mean(np.array(all_rel_diffs) < exact_match_epsilon) * 100
    within_1pct = np.mean(np.array(all_rel_diffs) < 0.01) * 100
    within_5pct = np.mean(np.array(all_rel_diffs) < 0.05) * 100

    # Add text box with stats
    stats_text = f'Exact match: {exact_match_pct:.1f}%\n'
    stats_text += f'Within 1%: {within_1pct:.1f}%\n'
    stats_text += f'Within 5%: {within_5pct:.1f}%'

    ax1.text(0.98, 0.98, stats_text,
            transform=ax1.transAxes,
            fontsize=11, ha='right', va='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

    # Right plot: Violin plot by alpha
    alphas_sorted = sorted(individual.keys())
    rel_diffs_by_alpha = [[ex['rel_diff'] for ex in individual[alpha]['examples']]
                           for alpha in alphas_sorted]

    parts = ax2.violinplot(rel_diffs_by_alpha, positions=range(len(alphas_sorted)),
                          showmeans=True, showmedians=True)

    ax2.set_xlabel('Alpha', fontsize=12)
    ax2.set_ylabel('Relative Error', fontsize=12)
    ax2.set_title('Error Distribution by Alpha', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(alphas_sorted)))
    ax2.set_xticklabels([f'{a:.2f}' for a in alphas_sorted], rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    output_path = output_dir / 'error_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_outlier_analysis(
    results: Dict,
    output_dir: Path,
    outlier_threshold: float = 0.1
):
    """
    Scatter plot: Relative error vs tau magnitude.

    Investigates whether small tau values lead to large relative errors.
    """
    individual = results['individual']

    # Collect data
    tau_magnitudes = []
    rel_errors = []
    is_outlier = []

    for alpha in individual.keys():
        for ex in individual[alpha]['examples']:
            tau_magnitudes.append(ex['hard_tau'])
            rel_errors.append(ex['rel_diff'])
            is_outlier.append(ex['rel_diff'] > outlier_threshold)

    tau_magnitudes = np.array(tau_magnitudes)
    rel_errors = np.array(rel_errors)
    is_outlier = np.array(is_outlier)

    plt.figure(figsize=(10, 6))

    # Plot non-outliers
    plt.scatter(tau_magnitudes[~is_outlier], rel_errors[~is_outlier],
               alpha=0.5, s=30, label='Normal', color='C0')

    # Plot outliers
    if np.any(is_outlier):
        plt.scatter(tau_magnitudes[is_outlier], rel_errors[is_outlier],
                   alpha=0.8, s=50, label='Outliers', color='red', marker='x')

    plt.xlabel('Hard τ Magnitude', fontsize=12)
    plt.ylabel('Relative Error', fontsize=12)
    plt.title('Outlier Analysis: Error vs Tau Magnitude', fontsize=14, fontweight='bold')
    plt.axhline(y=outlier_threshold, color='red', linestyle='--', linewidth=1.5,
               label=f'Outlier threshold ({outlier_threshold*100:.0f}%)')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    # Add text box with outlier count
    outlier_count = np.sum(is_outlier)
    total_count = len(is_outlier)
    outlier_pct = outlier_count / total_count * 100

    stats_text = f'Outliers: {outlier_count}/{total_count} ({outlier_pct:.1f}%)'
    plt.text(0.02, 0.98, stats_text,
            transform=plt.gca().transAxes,
            fontsize=11, ha='left', va='top',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    plt.tight_layout()
    output_path = output_dir / 'outlier_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def plot_tau_distributions(
    results: Dict,
    output_dir: Path
):
    """
    KDE plot comparing distributions of hard vs soft tau values.
    """
    individual = results['individual']

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    for idx, alpha in enumerate(sorted(individual.keys())):
        ax = axes[idx]
        data = individual[alpha]

        hard_taus = [ex['hard_tau'] for ex in data['examples']]
        soft_taus = [ex['soft_tau'] for ex in data['examples']]

        # KDE plots
        if len(hard_taus) > 1:
            kde_hard = stats.gaussian_kde(hard_taus)
            kde_soft = stats.gaussian_kde(soft_taus)

            x_range = np.linspace(min(min(hard_taus), min(soft_taus)),
                                 max(max(hard_taus), max(soft_taus)), 200)

            ax.plot(x_range, kde_hard(x_range), label='Hard', linewidth=2)
            ax.plot(x_range, kde_soft(x_range), label='Soft', linewidth=2, linestyle='--')

        ax.set_xlabel('τ Value')
        ax.set_ylabel('Density')
        ax.set_title(f'α={alpha:.2f}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / 'tau_distribution_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def generate_all_plots(results: Dict, output_dir: Path, config: Dict):
    """
    Generate all plots for calibration validation.

    Args:
        results: Dictionary containing all analysis results
        output_dir: Output directory for plots
        config: Configuration dictionary
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_plot_style(config.get('dpi', 300))

    print("\nGenerating plots...")
    print(f"Output directory: {output_dir}\n")

    # Core plots
    plot_hard_vs_soft_scatter(results, output_dir)
    plot_coverage_validation(results, output_dir)
    plot_quantile_threshold_comparison(results, output_dir)
    plot_error_distribution(results, output_dir, config.get('exact_match_epsilon', 1e-6))

    # Convergence analysis (if available)
    if 'convergence' in results and results['convergence']:
        plot_convergence_analysis(results, output_dir)

    # Secondary plots
    plot_outlier_analysis(results, output_dir, config.get('outlier_threshold', 0.1))
    plot_tau_distributions(results, output_dir)

    print(f"\n✅ All plots generated successfully!")
    print(f"📁 {output_dir}/")
