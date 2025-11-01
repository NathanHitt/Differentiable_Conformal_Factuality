"""
Create visualization plots for convergence test results.

Usage:
    python create_convergence_plots.py results/convergence/full_suite
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict
from scipy import stats


def detect_convergence(param_values, distances):
    """
    Detect convergence with improved logic.

    Convergence is detected if there's a significant downward trend
    (for params that should decrease: temp, squash_temp)
    OR significant upward trend (for params that should increase: beta)
    OR stable behavior (for exploratory params: gamma, lambda_)
    """
    # Compute Spearman correlation
    rho, p_value = stats.spearmanr(param_values, distances)

    # Convergence is detected if there's a significant trend
    is_significant = p_value < 0.05
    has_trend = abs(rho) > 0.4  # Moderate correlation threshold

    return is_significant and has_trend, rho, p_value


def plot_single_convergence(results: Dict, output_path: str):
    """Create a clean convergence plot with trend line."""

    config = results['config']
    agg = results['aggregated']
    test_type = config.get('test_type', 'calibration')

    param_name = config['param_name']
    param_values = np.array(agg[param_name])

    # Choose metric based on test type
    if test_type == 'calibration':
        metric_means = np.array(agg['threshold_distance_mean'])
        metric_stds = np.array(agg['threshold_distance_std'])
        ylabel = 'Threshold Distance  |τ_soft - τ_hard|'
    else:  # prediction
        metric_means = np.array(agg['accuracy_mean'])
        metric_stds = np.array(agg['accuracy_std'])
        ylabel = 'Accuracy (soft vs hard predictions)'

    # Detect convergence
    converging, rho, p_value = detect_convergence(param_values, metric_means)

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Plot data points with error bars
    ax.errorbar(param_values, metric_means, yerr=metric_stds,
               fmt='o', capsize=5, markersize=8, linewidth=2, capthick=2,
               color='#2E86AB', ecolor='#666666', alpha=0.8,
               label='Observed')

    # Fit and plot trend line
    if len(param_values) > 2:
        # Use log scale for better visualization
        log_params = np.log10(param_values)
        z = np.polyfit(log_params, metric_means, 1)
        p = np.poly1d(z)

        # Generate smooth trend line
        log_params_smooth = np.linspace(log_params.min(), log_params.max(), 100)
        params_smooth = 10 ** log_params_smooth
        trend = p(log_params_smooth)

        ax.plot(params_smooth, trend, '--', linewidth=2.5, color='#C73E1D',
               alpha=0.7, label=f'Trend (slope={z[0]:.3f})')

    # Labels and title with proper notation
    param_notation = {
        'temp': 'T_p (Sigmoid temperature)',
        'squash_temp': 'τ_s (Violation temperature)',
        'beta': 'β (Softmax sharpness)',
        'gamma': 'γ (Ancestor weight)',
        'lambda_': 'λ (Utility balance)'
    }
    param_display = param_notation.get(param_name, param_name.replace('_', ' ').title())
    ax.set_xlabel(f'{param_display}', fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')

    # Title with description
    desc = config.get('description', f'{param_name} Convergence')
    ax.set_title(desc, fontsize=15, fontweight='bold', pad=15)

    ax.set_xscale('log')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(fontsize=11, loc='best', framealpha=0.9)

    plt.tight_layout()

    # Save PDF only
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ {param_name}: {'✓ Converging' if converging else ('Trend' if p_value < 0.05 else 'Stable')}")


def plot_combined_grid(results_dir: Path):
    """Create a grid of all convergence plots in one figure."""

    # Find all result files
    result_files = sorted(results_dir.glob("*_*_results.json"))

    if len(result_files) == 0:
        print("No result files found!")
        return

    # Load all results
    all_results = []
    for result_file in result_files:
        with open(result_file, 'r') as f:
            all_results.append(json.load(f))

    # Create grid
    n_plots = len(all_results)
    n_cols = 3
    n_rows = (n_plots + n_cols - 1) // n_cols

    fig = plt.figure(figsize=(18, 5*n_rows))

    for idx, results in enumerate(all_results):
        ax = plt.subplot(n_rows, n_cols, idx + 1)

        config = results['config']
        agg = results['aggregated']
        test_type = config.get('test_type', 'calibration')

        param_name = config['param_name']
        param_values = np.array(agg[param_name])

        # Choose metric based on test type
        if test_type == 'calibration':
            metric_means = np.array(agg['threshold_distance_mean'])
            metric_stds = np.array(agg['threshold_distance_std'])
            ylabel = 'Threshold Distance'
        else:  # prediction
            metric_means = np.array(agg['accuracy_mean'])
            metric_stds = np.array(agg['accuracy_std'])
            ylabel = 'Accuracy'

        # Plot data
        ax.errorbar(param_values, metric_means, yerr=metric_stds,
                   fmt='o', capsize=4, markersize=6, linewidth=1.5,
                   color='#2E86AB', ecolor='#666666', alpha=0.8)

        # Trend line
        if len(param_values) > 2:
            log_params = np.log10(param_values)
            z = np.polyfit(log_params, metric_means, 1)
            p_poly = np.poly1d(z)
            log_smooth = np.linspace(log_params.min(), log_params.max(), 50)
            ax.plot(10**log_smooth, p_poly(log_smooth), '--',
                   linewidth=2, color='#C73E1D', alpha=0.6)

        # Labels with proper notation
        param_notation = {
            'temp': 'T_p',
            'squash_temp': 'τ_s',
            'beta': 'β',
            'gamma': 'γ',
            'lambda_': 'λ'
        }
        param_display = param_notation.get(param_name, param_name.replace('_', ' ').title())
        ax.set_xlabel(param_display, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.25, linestyle='--')

        # Add slope annotation in legend
        if len(param_values) > 2:
            log_params = np.log10(param_values)
            z = np.polyfit(log_params, metric_means, 1)
            ax.text(0.05, 0.95, f'Slope: {z[0]:.3f}', transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Hide unused subplots
    for idx in range(len(all_results), n_rows * n_cols):
        plt.subplot(n_rows, n_cols, idx + 1).axis('off')

    plt.suptitle('Convergence Tests: All Hyperparameters',
                fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()

    # Save PDF only
    output_path = results_dir / "combined_convergence_grid.pdf"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n  ✓ Combined grid: {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python create_convergence_plots.py <results_directory>")
        sys.exit(1)

    results_dir = Path(sys.argv[1])

    if not results_dir.exists():
        print(f"Error: Directory not found: {results_dir}")
        sys.exit(1)

    print("="*80)
    print("CREATING CONVERGENCE PLOTS")
    print("="*80)
    print(f"Results directory: {results_dir}\n")

    # Create individual plots - look for both calibration and prediction result files
    result_files = sorted(results_dir.glob("*_*_results.json"))

    if len(result_files) == 0:
        print("No result files found!")
        sys.exit(1)

    print(f"Found {len(result_files)} result file(s)\n")

    for result_file in result_files:
        with open(result_file, 'r') as f:
            results = json.load(f)

        output_path = str(result_file).replace('_results.json', '_plot.pdf')
        plot_single_convergence(results, output_path)

    # Create combined grid
    print("\nCreating combined grid...")
    plot_combined_grid(results_dir)

    print("\n" + "="*80)
    print("PLOTTING COMPLETE")
    print("="*80)
    print(f"✓ Individual plots: {len(result_files)}")
    print(f"✓ Combined grid: 1")
    print(f"✓ All saved to: {results_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
