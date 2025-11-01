"""
Convergence Plotting Utilities

Creates visualization of convergence behavior as smoothness parameters
approach their limits.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scipy import stats
from scipy.optimize import curve_fit


def _fit_convergence_trend(
    param_values: np.ndarray,
    metric_mean: np.ndarray,
    metric_std: np.ndarray,
    param_name: str,
    ax,
    color
) -> Dict:
    """
    Fit convergence trend and compute statistical measures.

    Returns:
        Dict with correlation, p-value, and fit quality
    """
    if len(param_values) < 3:
        return {}

    # Compute Spearman correlation (monotonic relationship, robust to outliers)
    if param_name in ['temp', 'squash_temp']:
        # For temp → 0, expect negative correlation (smaller temp → smaller distance)
        correlation, p_value = stats.spearmanr(param_values, metric_mean)
    elif param_name == 'beta':
        # For beta → ∞, expect positive correlation with log(beta)
        log_params = np.log(param_values)
        correlation, p_value = stats.spearmanr(log_params, metric_mean)
    else:
        correlation, p_value = stats.spearmanr(param_values, metric_mean)

    # Fit exponential decay or power law trend
    try:
        if param_name in ['temp', 'squash_temp']:
            # Exponential: y = a * exp(-b * x) + c
            def exp_decay(x, a, b, c):
                return a * np.exp(-b * x) + c

            # Initial guess
            p0 = [max(metric_mean), 1.0, min(metric_mean)]
            popt, _ = curve_fit(exp_decay, param_values, metric_mean, p0=p0, maxfev=5000)

            # Generate smooth curve for plotting
            x_smooth = np.linspace(min(param_values), max(param_values), 100)
            y_smooth = exp_decay(x_smooth, *popt)

            ax.plot(x_smooth, y_smooth, '--', color=color, alpha=0.4, linewidth=1.5)

        elif param_name == 'beta':
            # Power law: y = a * x^(-b) + c
            def power_law(x, a, b, c):
                return a * np.power(x, -b) + c

            p0 = [max(metric_mean), 0.5, min(metric_mean)]
            popt, _ = curve_fit(power_law, param_values, metric_mean, p0=p0, maxfev=5000)

            x_smooth = np.logspace(np.log10(min(param_values)), np.log10(max(param_values)), 100)
            y_smooth = power_law(x_smooth, *popt)

            ax.plot(x_smooth, y_smooth, '--', color=color, alpha=0.4, linewidth=1.5)

    except Exception:
        # If fitting fails, just skip the trend line
        pass

    return {
        'correlation': correlation,
        'p_value': p_value,
        'significant': p_value < 0.05
    }


def plot_convergence_curves(
    exp_results: Dict,
    output_path: Path,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
):
    """
    Plot convergence curves showing distance metrics vs parameter values.

    Creates a multi-panel figure with:
    - Threshold distance
    - Prediction Hamming distance
    - Jaccard similarity
    - L1 distance

    Args:
        exp_results: Experiment results dict
        output_path: Where to save the plot
        title: Optional title for the figure
        figsize: Figure size (width, height)
    """
    # Extract data
    alphas = list(exp_results.get('alphas', {}).keys())
    if not alphas:
        print("No alpha results to plot")
        return

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    metrics_to_plot = [
        ('threshold_distance', 'Threshold Distance |τ_soft - τ_hard|', axes[0]),
        ('prediction_hamming_distance', 'Prediction Hamming Distance', axes[1]),
        ('prediction_jaccard_similarity', 'Jaccard Similarity', axes[2]),
        ('L1_prediction_distance', 'L1 Prediction Distance', axes[3])
    ]

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(alphas)))

    for metric_name, metric_label, ax in metrics_to_plot:
        for alpha_str, color in zip(alphas, colors):
            alpha_data = exp_results['alphas'][alpha_str]
            agg = alpha_data.get('aggregated', {})

            param_values = agg.get('parameter_values', [])
            metric_mean = agg.get(f'{metric_name}_mean', [])
            metric_std = agg.get(f'{metric_name}_std', [])

            if not param_values or not metric_mean:
                continue

            param_values = np.array(param_values)
            metric_mean = np.array(metric_mean)
            metric_std = np.array(metric_std)

            # Plot with error bars
            ax.errorbar(
                param_values, metric_mean, yerr=metric_std,
                marker='o', linestyle='', linewidth=2, markersize=6,
                label=f'α={alpha_str}', color=color, capsize=3, alpha=0.8
            )

            # Fit trend line and compute statistics
            stats_text = _fit_convergence_trend(
                param_values, metric_mean, metric_std,
                exp_results['config']['parameter'], ax, color
            )

        # Configure axis
        param_name = exp_results['config']['parameter']
        ax.set_xlabel(f"{param_name}", fontsize=11)
        ax.set_ylabel(metric_label, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc='best')

        # Log scale for x-axis if parameter is beta
        if param_name == 'beta':
            ax.set_xscale('log')

        # Add zero line for distance metrics
        if 'distance' in metric_name.lower():
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)

    # Super title
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)

    plt.tight_layout()

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Don't print here - runner will print
    pass


def compute_convergence_statistics(
    exp_results: Dict,
    output_path: Path
) -> Dict:
    """
    Compute statistical measures of convergence.

    Computes:
    - Spearman correlation coefficients
    - p-values for significance
    - Trend line fits
    - Convergence rates

    Returns:
        Dict with statistical results per alpha and metric
    """
    stats_results = {}
    param_name = exp_results['config']['parameter']

    for alpha_str, alpha_data in exp_results['alphas'].items():
        agg = alpha_data.get('aggregated', {})
        param_values = np.array(agg.get('parameter_values', []))

        if len(param_values) < 3:
            continue

        alpha_stats = {}

        # List of metrics to analyze
        metrics = [
            'threshold_distance',
            'prediction_hamming_distance',
            'prediction_jaccard_similarity',
            'L1_prediction_distance',
            'L2_prediction_distance',
            'coverage_difference',
            'retention_difference',
            'violation_entropy',
            'softmax_concentration'
        ]

        for metric_name in metrics:
            metric_mean = np.array(agg.get(f'{metric_name}_mean', []))
            if len(metric_mean) == 0 or len(metric_mean) != len(param_values):
                continue

            # Compute Spearman correlation
            if param_name == 'beta':
                # For beta → ∞, use log scale
                log_params = np.log(param_values)
                correlation, p_value = stats.spearmanr(log_params, metric_mean)
            else:
                correlation, p_value = stats.spearmanr(param_values, metric_mean)

            # Determine if converging (moving toward 0 or expected limit)
            is_converging = False
            expected_direction = None

            if param_name in ['temp', 'squash_temp']:
                # Expect negative correlation for distance metrics (smaller param → smaller distance)
                if 'distance' in metric_name or 'entropy' in metric_name or 'concentration' in metric_name:
                    expected_direction = 'negative'
                    is_converging = correlation < 0 and p_value < 0.05
                elif 'similarity' in metric_name:
                    expected_direction = 'positive'
                    is_converging = correlation > 0 and p_value < 0.05
            elif param_name == 'beta':
                # Expect negative correlation for concentration/entropy (higher beta → lower entropy)
                if 'concentration' in metric_name or 'entropy' in metric_name:
                    expected_direction = 'negative'
                    is_converging = correlation < 0 and p_value < 0.05

            alpha_stats[metric_name] = {
                'correlation': float(correlation) if not np.isnan(correlation) else None,
                'p_value': float(p_value) if not np.isnan(p_value) else None,
                'significant': bool(p_value < 0.05) if not np.isnan(p_value) else False,
                'expected_direction': expected_direction,
                'is_converging': bool(is_converging),
                'n_points': int(len(param_values)),
                'start_value': float(metric_mean[0]),
                'end_value': float(metric_mean[-1]),
                'total_change': float(metric_mean[-1] - metric_mean[0]),
                'percent_change': float((metric_mean[-1] - metric_mean[0]) / (metric_mean[0] + 1e-10) * 100)
            }

        stats_results[alpha_str] = alpha_stats

    # Save to JSON
    import json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(stats_results, f, indent=2)

    return stats_results


def plot_joint_convergence_heatmap(
    exp_results: Dict,
    output_path: Path,
    metric_name: str = 'threshold_distance',
    title: Optional[str] = None
):
    """
    Plot heatmap showing convergence with two varying parameters.

    Args:
        exp_results: Experiment results dict
        output_path: Where to save the plot
        metric_name: Which metric to visualize
        title: Optional title
    """
    # This requires joint parameter sweeps (e.g., temp + beta grid)
    # Implementation depends on having gridded parameter values
    # For now, we'll create a placeholder

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Placeholder implementation
    ax.text(0.5, 0.5, 'Joint Convergence Heatmap\n(To be implemented with gridded sweeps)',
            ha='center', va='center', fontsize=14)

    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_end_to_end_trajectory(
    exp_results_list: List[Dict],
    output_path: Path,
    title: str = "End-to-End Convergence Trajectory"
):
    """
    Plot trajectory of multiple metrics as system converges.

    Args:
        exp_results_list: List of experiment results (different parameter stages)
        output_path: Where to save the plot
        title: Plot title
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    metrics = [
        'threshold_distance',
        'prediction_hamming_distance',
        'coverage_difference',
        'retention_difference'
    ]
    labels = [
        'Threshold Distance',
        'Prediction Hamming Distance',
        'Coverage Difference',
        'Retention Difference'
    ]

    stages = list(range(len(exp_results_list)))

    for ax, metric, label in zip(axes, metrics, labels):
        # Extract metric values across stages
        values = []
        for exp_results in exp_results_list:
            # Get first alpha for simplicity
            first_alpha = list(exp_results['alphas'].keys())[0]
            agg = exp_results['alphas'][first_alpha]['aggregated']
            metric_mean = agg.get(f'{metric}_mean', [])
            if metric_mean:
                # Take last value (most converged)
                values.append(metric_mean[-1] if isinstance(metric_mean, list) else metric_mean)
            else:
                values.append(0)

        ax.plot(stages, values, marker='o', linestyle='-', linewidth=2, markersize=8)
        ax.set_xlabel("Convergence Stage", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_violation_sharpening(
    violation_scores: List[np.ndarray],
    parameter_values: List[float],
    tau_values: np.ndarray,
    output_path: Path,
    title: str = "Violation Function Sharpening"
):
    """
    Plot violation function V(τ) for different parameter values.

    Shows progression from smooth to step function.

    Args:
        violation_scores: List of V arrays [T] for each parameter value
        parameter_values: List of parameter values (e.g., squash_temp values)
        tau_values: Threshold values [T]
        output_path: Where to save the plot
        title: Plot title
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    colors = plt.cm.coolwarm(np.linspace(0, 1, len(parameter_values)))

    for V, param, color in zip(violation_scores, parameter_values, colors):
        ax.plot(tau_values, V, linewidth=2, label=f'param={param:.3f}', color=color)

    ax.set_xlabel("Threshold τ", fontsize=12)
    ax.set_ylabel("Violation Score V(τ)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def create_all_plots(
    experiment_results: Dict[str, Dict],
    output_dir: Path
):
    """
    Create all convergence plots from experiment results.

    Args:
        experiment_results: Dict mapping experiment names to results
        output_dir: Directory to save plots
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 80}")
    print(f"GENERATING CONVERGENCE PLOTS")
    print(f"{'=' * 80}\n")

    for exp_name, exp_results in experiment_results.items():
        print(f"  Plotting: {exp_name}")

        # Main convergence curves (PDF only for publication)
        plot_convergence_curves(
            exp_results,
            output_dir / f'{exp_name}_convergence.pdf',
            title=exp_results.get('config', {}).get('description', exp_name)
        )

    print(f"\n✓ All plots saved to: {output_dir}\n")
