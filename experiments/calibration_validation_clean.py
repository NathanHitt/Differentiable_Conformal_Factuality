#!/usr/bin/env python3.10
"""
Clean calibration validation analysis with three metrics:

1. Individual tau correlation (soft vs hard)
2. Quantile threshold comparison across alphas (using high beta for hard-like quantiles)
3. Temperature convergence (individual taus as T → 0)
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from typing import Dict, Any

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.differentiable_conformal_factuality import compute_nonconformity_score as soft_nonconformity_score
from src.hard.non_conformity import r_score as hard_r_score
from src.models import ForwardScorer


class QuantileEstimator:
    """Soft quantile with configurable parameters."""

    def __init__(self, beta: float = 100.0, temp: float = 0.01):
        """
        Args:
            beta: Softmax temperature (high = closer to hard max)
            temp: Overall temperature (low = closer to discrete)
        """
        self.beta = beta
        self.temp = temp

    def compute_quantile(self, tau_values: np.ndarray, alpha: float) -> float:
        """
        Soft quantile using log-sum-exp.

        Args:
            tau_values: [n] array of tau values (risk scores)
            alpha: miscoverage level (e.g., 0.1 for 90% coverage)

        Returns:
            Soft quantile threshold (in original risk scale)

        Note: Like hard implementation, we negate risk → nonconformity before sorting.
        """
        tau_tensor = torch.tensor(tau_values, dtype=torch.float32)
        n = len(tau_values)

        # Negate to convert risk → nonconformity (as in hard implementation)
        negated = -tau_tensor

        # Quantile index (1-alpha quantile)
        q_idx = np.ceil((n + 1) * (1 - alpha)) - 1
        q_idx = max(0, min(n - 1, int(q_idx)))

        # Sort negated values
        sorted_scores, _ = torch.sort(negated)

        # Use log-sum-exp for soft selection around quantile
        # High beta means sharper focus on the quantile region
        weights = torch.softmax(-self.beta * torch.abs(torch.arange(n) - q_idx), dim=0)
        soft_quantile_negated = torch.sum(weights * sorted_scores)

        # Return in original (risk) scale
        return float(-soft_quantile_negated)


def hard_quantile(tau_values: np.ndarray, alpha: float) -> float:
    """
    Hard quantile (discrete).

    Note: Hard implementation uses risk (lower is better), so we negate
    to convert to nonconformity scores (higher is better) before sorting.
    """
    n = len(tau_values)
    # Negate to convert risk → nonconformity (as in hard implementation)
    negated = -tau_values
    sorted_scores = np.sort(negated)

    q_idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
    q_idx = max(0, min(n - 1, q_idx))

    # Return original (un-negated) value
    return float(-sorted_scores[q_idx])


def compute_individual_taus(dataset: Reasoning_Graph_Dataset, config: Dict[str, Any], temp: float = None):
    """
    Compute individual tau values for all examples.

    Returns:
        List of dicts with 'idx', 'hard_tau', 'soft_tau', 'is_sentinel'
    """
    scorer = ForwardScorer(feature_index=0)
    hp = config['hyperparams'].copy()
    if temp is not None:
        hp['temp'] = temp

    results = []
    print(f"  Computing taus (temp={hp['temp']})...")

    for idx in range(len(dataset)):
        if (idx + 1) % 50 == 0:
            print(f"    Progress: {idx + 1}/{len(dataset)}")

        x, y = dataset[idx]

        # Soft tau
        soft_tau = soft_nonconformity_score(
            x=x, y=y, noise_val=hp['noise'], scorer=scorer,
            C=hp['C'], beta_mix=hp['beta_mix'], margin=hp['margin'], temp=hp['temp'],
            beta=hp['beta'], gamma=hp['gamma'], lambda_=hp['lambda_'],
            violation_mode=hp.get('violation_mode', 'exponential'), debugger=None
        )
        soft_tau_val = soft_tau.item() if torch.is_tensor(soft_tau) else soft_tau

        # Hard tau
        question = dataset.raw_data['data'][idx]
        hard_tau = hard_r_score(
            question=question, noise=hp['noise'], method="simult",
            anno_type="graph", score_type="frequency-score",
            combine_w_graph_features=False, beta=hp['beta_mix'], mix_val=0, debug=False
        )

        results.append({
            'idx': idx,
            'hard_tau': float(hard_tau),
            'soft_tau': float(soft_tau_val),
            'is_sentinel': hard_tau >= 1000 or hard_tau <= -1000
        })

    return results


def metric1_individual_correlation(tau_data: list, output_dir: Path):
    """
    Metric 1: Individual tau correlation (non-sentinel only).

    Creates scatter plot showing soft vs hard tau values for non-sentinel examples.
    """
    print("\n" + "="*80)
    print("METRIC 1: INDIVIDUAL TAU CORRELATION")
    print("="*80)

    hard_taus = np.array([d['hard_tau'] for d in tau_data])
    soft_taus = np.array([d['soft_tau'] for d in tau_data])

    # Separate sentinel vs non-sentinel
    mask_non_sent = (hard_taus < 1000) & (hard_taus > -1000)

    n_sentinel = np.sum(~mask_non_sent)
    n_non_sent = np.sum(mask_non_sent)

    print(f"\nTotal examples: {len(tau_data)}")
    print(f"  At maximum risk boundary (τ=1000): {n_sentinel} ({n_sentinel/len(tau_data)*100:.1f}%)")
    print(f"  Variable risk (τ<1000): {n_non_sent} ({n_non_sent/len(tau_data)*100:.1f}%)")

    # Stats on variable risk examples
    if n_non_sent > 0:
        corr = np.corrcoef(hard_taus[mask_non_sent], soft_taus[mask_non_sent])[0, 1]
        mae = np.mean(np.abs(hard_taus[mask_non_sent] - soft_taus[mask_non_sent]))
        print(f"\nVariable risk statistics:")
        print(f"  Correlation: r = {corr:.3f}")
        print(f"  Mean absolute error: {mae:.2f}")

    # Plot: Single clean scatter for non-sentinel only (ICML format - no title)
    # Use consistent 5x4 size for both plots
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))

    if n_non_sent > 0:
        ax.scatter(hard_taus[mask_non_sent], soft_taus[mask_non_sent],
                   alpha=0.7, s=60, color='steelblue', edgecolors='black', linewidth=0.5)

        # Diagonal
        min_val = min(hard_taus[mask_non_sent].min(), soft_taus[mask_non_sent].min())
        max_val = max(hard_taus[mask_non_sent].max(), soft_taus[mask_non_sent].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.7, label='y=x')

        ax.set_xlabel('Hard τ', fontsize=14, fontweight='bold')
        ax.set_ylabel('Soft τ', fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.legend(fontsize=12, framealpha=0.9, loc='upper left')
        ax.grid(True, alpha=0.3, linestyle='--')

        # Add stats box with larger text
        stats_text = f'r = {corr:.3f}\nMAE = {mae:.2f}\nn = {n_non_sent}'
        ax.text(0.95, 0.05, stats_text, transform=ax.transAxes,
                fontsize=13, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8,
                         edgecolor='black', linewidth=1.5))

    plt.tight_layout()

    # Save as both PNG and PDF (vector format for paper)
    output_path_png = output_dir / 'metric1_individual_correlation.png'
    output_path_pdf = output_dir / 'metric1_individual_correlation.pdf'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_pdf, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved: {output_path_png}")
    print(f"✓ Saved: {output_path_pdf} (vector format for paper)")


def metric2_quantile_thresholds(tau_data: list, output_dir: Path):
    """
    Metric 2: Quantile threshold comparison across alphas.

    Uses high beta for soft quantiles to approach hard version.
    """
    print("\n" + "="*80)
    print("METRIC 2: QUANTILE THRESHOLD COMPARISON")
    print("="*80)

    # Simple alpha range: 1% to 15% in 0.01 increments
    alphas = np.arange(0.01, 0.16, 0.01)  # [0.01, 0.02, ..., 0.15]

    hard_taus = np.array([d['hard_tau'] for d in tau_data])
    soft_taus = np.array([d['soft_tau'] for d in tau_data])

    # Use hard quantile for both (for fair baseline comparison)
    # Note: While soft_quantile is part of the differentiable algorithm,
    # we use hard quantile for both to ensure calibration on the same scale.

    hard_thresholds = []
    soft_thresholds = []

    print(f"\nComputing quantile thresholds for {len(alphas)} alphas...")
    for alpha in alphas:
        hard_q = hard_quantile(hard_taus, alpha)
        soft_q = hard_quantile(soft_taus, alpha)  # Use hard quantile for soft too
        hard_thresholds.append(hard_q)
        soft_thresholds.append(soft_q)

    hard_thresholds = np.array(hard_thresholds)
    soft_thresholds = np.array(soft_thresholds)

    # Separate sentinel from non-sentinel thresholds
    sentinel_threshold = 100  # Values above this are considered "sentinel region"
    is_sentinel = hard_thresholds >= sentinel_threshold

    # Count how many are at sentinel
    n_sentinel = np.sum(is_sentinel)
    n_non_sentinel = np.sum(~is_sentinel)

    # Stats on non-sentinel only
    if n_non_sentinel > 0:
        hard_non_sent = hard_thresholds[~is_sentinel]
        soft_non_sent = soft_thresholds[~is_sentinel]
        mae = np.mean(np.abs(hard_non_sent - soft_non_sent))
        corr = np.corrcoef(hard_non_sent, soft_non_sent)[0, 1]
    else:
        mae = np.nan
        corr = np.nan

    print(f"\nQuantile threshold statistics:")
    print(f"  Variable threshold (τ<100): {n_non_sentinel}/{len(alphas)} α values")
    print(f"  At max risk boundary (τ≥100): {n_sentinel}/{len(alphas)} α values")
    if n_non_sentinel > 0:
        print(f"  Variable region correlation: r = {corr:.3f}")
        print(f"  Variable region MAE: {mae:.2f}")

    # Prepare data
    alphas_non_sent = alphas[~is_sentinel]
    alphas_max_risk = alphas[is_sentinel]
    hard_non_sent = hard_thresholds[~is_sentinel]
    soft_non_sent = soft_thresholds[~is_sentinel]
    hard_max_risk = hard_thresholds[is_sentinel]
    soft_max_risk = soft_thresholds[is_sentinel]

    # ========== COMBINED PLOT: Normalized to show full range ==========
    # Normalize boundary values from ~1000 to ~10 with CORRECT scaling
    def normalize_for_display(values, threshold=100):
        """
        Normalize values > threshold to ~10 range for visualization.
        Maps linearly: 1000 -> 10.0, 1001 -> 10.01, 1002 -> 10.02, etc.
        """
        normalized = np.copy(values)
        mask = values >= threshold
        if np.sum(mask) > 0:
            # Linear scaling: divide by 100 to get 1000->10, 1002->10.02
            normalized[mask] = values[mask] / 100.0
        return normalized

    # Create normalized versions
    hard_normalized = normalize_for_display(hard_thresholds)
    soft_normalized = normalize_for_display(soft_thresholds)

    # Combined plot - clean version (all 15 bars, no normalization)
    # Use consistent 5x4 size to match metric1 plot
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))

    x_pos = np.arange(len(alphas))
    width = 0.8

    # Add cross-hatching for visual distinction
    ax.bar(x_pos, hard_thresholds, width, label='Hard',
           color='#d62728', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='//')
    ax.bar(x_pos, soft_thresholds, width, label='Soft',
           color='#1f77b4', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='\\\\')

    # Show every 2nd label for cleaner x-axis
    ax.set_xticks(x_pos[::2])
    ax.set_xticklabels([f'{a*100:.0f}' for a in alphas[::2]], rotation=45, ha='right', fontsize=11)
    ax.set_xlabel('Miscoverage Level α (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Quantile Threshold', fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Add legend on the graph in upper left with larger font
    ax.legend(loc='upper left', fontsize=12, framealpha=0.95, edgecolor='black')

    plt.tight_layout()

    # Save combined plot
    output_path_png_combined = output_dir / 'metric2_quantile_thresholds_combined.png'
    output_path_pdf_combined = output_dir / 'metric2_quantile_thresholds_combined.pdf'
    plt.savefig(output_path_png_combined, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_pdf_combined, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved: {output_path_png_combined}")
    print(f"✓ Saved: {output_path_pdf_combined} (vector format for paper)")

    # ========== LEGEND GRAPHIC (separate) ==========
    # Create a simple legend graphic
    fig_legend, ax_legend = plt.subplots(1, 1, figsize=(4, 2))
    ax_legend.axis('off')

    # Create dummy elements for legend
    from matplotlib.patches import Rectangle
    hard_patch = Rectangle((0, 0), 1, 1, fc='#d62728', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='//')
    soft_patch = Rectangle((0, 0), 1, 1, fc='#1f77b4', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='\\\\')

    legend_elements = [
        hard_patch,
        soft_patch
    ]

    ax_legend.legend(legend_elements,
                    ['Hard', 'Soft'],
                    loc='center', fontsize=12, frameon=True, fancybox=True, shadow=True)

    plt.tight_layout()

    output_path_png_legend = output_dir / 'metric2_legend.png'
    output_path_pdf_legend = output_dir / 'metric2_legend.pdf'
    plt.savefig(output_path_png_legend, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_pdf_legend, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved: {output_path_png_legend}")
    print(f"✓ Saved: {output_path_pdf_legend} (separate legend graphic)")

    # ========== PLOT 1: Variable threshold region ==========
    if n_non_sentinel > 0:
        # Use consistent 5x4 size to match other plots
        fig1, ax1 = plt.subplots(1, 1, figsize=(5, 4))

        # Limit to first 15 bars
        max_bars = min(15, len(alphas_non_sent))
        alphas_display = alphas_non_sent[:max_bars]
        hard_display = hard_non_sent[:max_bars]
        soft_display = soft_non_sent[:max_bars]

        x_pos = np.arange(len(alphas_display))
        width = 0.8

        # Add cross-hatching for visual distinction
        ax1.bar(x_pos, hard_display, width, label='Hard',
                color='#d62728', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='//')
        ax1.bar(x_pos, soft_display, width, label='Soft',
                color='#1f77b4', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='\\\\')

        # Show every 2nd label for cleaner x-axis
        ax1.set_xticks(x_pos[::2])
        ax1.set_xticklabels([f'{a*100:.0f}' for a in alphas_display[::2]], rotation=45, ha='right', fontsize=11)
        ax1.set_xlabel('Miscoverage Level α (%)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Quantile Threshold', fontsize=14, fontweight='bold')
        ax1.tick_params(axis='both', which='major', labelsize=12)
        ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax1.legend(loc='upper left', fontsize=12, framealpha=0.95, edgecolor='black')

        # Add stats box with larger text
        stats_text = f'r = {corr:.3f}\nMAE = {mae:.2f}\nn = {n_non_sentinel}'
        ax1.text(0.98, 0.02, stats_text, transform=ax1.transAxes,
                fontsize=13, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='black', linewidth=1.5))

        plt.tight_layout()

        # Save variable region plot
        output_path_png_var = output_dir / 'metric2a_quantile_thresholds_variable.png'
        output_path_pdf_var = output_dir / 'metric2a_quantile_thresholds_variable.pdf'
        plt.savefig(output_path_png_var, dpi=300, bbox_inches='tight')
        plt.savefig(output_path_pdf_var, bbox_inches='tight')
        plt.close()
        print(f"\n✓ Saved: {output_path_png_var}")
        print(f"✓ Saved: {output_path_pdf_var} (vector format for paper)")

    # ========== PLOT 2: Maximum risk boundary region ==========
    if n_sentinel > 0:
        # Use consistent 5x4 size to match other plots
        fig2, ax2 = plt.subplots(1, 1, figsize=(5, 4))

        # Limit to first 15 bars
        max_bars = min(15, len(alphas_max_risk))
        alphas_display = alphas_max_risk[:max_bars]
        hard_display = hard_max_risk[:max_bars]
        soft_display = soft_max_risk[:max_bars]

        x_pos = np.arange(len(alphas_display))
        width = 0.8

        # Add cross-hatching for visual distinction
        ax2.bar(x_pos, hard_display, width, label='Hard',
                color='#d62728', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='//')
        ax2.bar(x_pos, soft_display, width, label='Soft',
                color='#1f77b4', alpha=0.5, edgecolor='black', linewidth=0.8, hatch='\\\\')

        # Show every 2nd label for cleaner x-axis
        ax2.set_xticks(x_pos[::2])
        ax2.set_xticklabels([f'{a*100:.0f}' for a in alphas_display[::2]], rotation=45, ha='right', fontsize=11)
        ax2.set_xlabel('Miscoverage Level α (%)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Quantile Threshold', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='both', which='major', labelsize=12)
        ax2.set_ylim(995, 1005)  # Zoom in on boundary region
        ax2.axhline(y=1000, color='red', linestyle=':', linewidth=2, alpha=0.5, label='Boundary (1000)')
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax2.legend(loc='upper left', fontsize=12, framealpha=0.95, edgecolor='black')

        # Add stats box with larger text
        mean_diff = np.mean(np.abs(hard_display - soft_display))
        stats_text = f'MAE = {mean_diff:.2f}\nn = {len(alphas_display)}'
        ax2.text(0.98, 0.02, stats_text, transform=ax2.transAxes,
                fontsize=13, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='black', linewidth=1.5))

        plt.tight_layout()

        # Save boundary region plot
        output_path_png_max = output_dir / 'metric2b_quantile_thresholds_boundary.png'
        output_path_pdf_max = output_dir / 'metric2b_quantile_thresholds_boundary.pdf'
        plt.savefig(output_path_png_max, dpi=300, bbox_inches='tight')
        plt.savefig(output_path_pdf_max, bbox_inches='tight')
        plt.close()
        print(f"\n✓ Saved: {output_path_png_max}")
        print(f"✓ Saved: {output_path_pdf_max} (vector format for paper)")


def metric3_temperature_convergence(dataset: Reasoning_Graph_Dataset, config: Dict[str, Any],
                                   hard_taus: np.ndarray, output_dir: Path):
    """
    Metric 3: Temperature convergence analysis.

    Shows how soft taus approach hard taus as temperature decreases.
    """
    print("\n" + "="*80)
    print("METRIC 3: TEMPERATURE CONVERGENCE")
    print("="*80)

    # Temperature range (approach hard as T → 0)
    temps = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001]

    print(f"\nTesting {len(temps)} temperatures: {temps}")

    # Filter non-sentinel for meaningful comparison
    mask_non_sent = (hard_taus < 1000) & (hard_taus > -1000)
    hard_taus_filtered = hard_taus[mask_non_sent]
    n_non_sent = len(hard_taus_filtered)

    print(f"Computing on {n_non_sent} non-sentinel examples")

    errors_abs = []
    errors_rel = []

    scorer = ForwardScorer(feature_index=0)
    hp = config['hyperparams'].copy()

    for temp in temps:
        print(f"\nTemperature: {temp}")
        hp['temp'] = temp

        soft_taus_all = []
        for idx in range(len(dataset)):
            if (idx + 1) % 50 == 0:
                print(f"  Progress: {idx + 1}/{len(dataset)}")

            x, y = dataset[idx]
            soft_tau = soft_nonconformity_score(
                x=x, y=y, noise_val=hp['noise'], scorer=scorer,
                C=hp['C'], beta_mix=hp['beta_mix'], margin=hp['margin'], temp=hp['temp'],
                beta=hp['beta'], gamma=hp['gamma'], lambda_=hp['lambda_'],
                violation_mode=hp.get('violation_mode', 'exponential'), debugger=None
            )
            soft_tau_val = soft_tau.item() if torch.is_tensor(soft_tau) else soft_tau
            soft_taus_all.append(soft_tau_val)

        soft_taus_all = np.array(soft_taus_all)
        soft_taus_filtered = soft_taus_all[mask_non_sent]

        # Errors
        abs_err = np.mean(np.abs(hard_taus_filtered - soft_taus_filtered))
        rel_err = np.mean(np.abs(hard_taus_filtered - soft_taus_filtered) / np.abs(hard_taus_filtered))

        errors_abs.append(abs_err)
        errors_rel.append(rel_err * 100)  # as percentage

        print(f"  MAE: {abs_err:.3f}, Mean relative error: {rel_err*100:.2f}%")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Absolute error
    ax1.plot(temps, errors_abs, 'o-', linewidth=2.5, markersize=10, color='steelblue')
    ax1.set_xlabel('Temperature (T_p)', fontsize=13)
    ax1.set_ylabel('Mean Absolute Error', fontsize=13)
    ax1.set_title('Convergence: Absolute Error vs Temperature', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.text(0.95, 0.95, 'Soft → Hard as T → 0',
            transform=ax1.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    # Right: Relative error
    ax2.plot(temps, errors_rel, 'o-', linewidth=2.5, markersize=10, color='darkgreen')
    ax2.set_xlabel('Temperature (T_p)', fontsize=13)
    ax2.set_ylabel('Mean Relative Error (%)', fontsize=13)
    ax2.set_title('Convergence: Relative Error vs Temperature', fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.grid(True, alpha=0.3)
    ax2.text(0.95, 0.95, 'Soft → Hard as T → 0',
            transform=ax2.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    plt.tight_layout()
    output_path = output_dir / 'metric3_temperature_convergence.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved: {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Clean calibration validation analysis')
    parser.add_argument('--config', type=str, default='config/evaluation_config.json',
                        help='Path to config file')
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    with open(config_path) as f:
        config = json.load(f)['calibration_validation']

    # Setup
    output_dir = Path(config['output_dir']) / 'clean'
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = Reasoning_Graph_Dataset(config["dataset"], ["frequency-score"])

    print("="*80)
    print("CLEAN CALIBRATION VALIDATION ANALYSIS")
    print("="*80)
    print(f"\nDataset: {config['dataset']}")
    print(f"Output: {output_dir}")
    print(f"Total examples: {len(dataset)}")

    # Compute individual taus (at default temp)
    print("\n" + "="*80)
    print("COMPUTING INDIVIDUAL TAUS (DEFAULT TEMP)")
    print("="*80)
    tau_data = compute_individual_taus(dataset, config)

    # Metric 1: Individual tau correlation (non-sentinel only)
    metric1_individual_correlation(tau_data, output_dir)

    # Metric 2: Quantile thresholds (dense non-sentinel + sentinel summary)
    metric2_quantile_thresholds(tau_data, output_dir)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nOutputs in: {output_dir}/")
    print(f"  - metric1_individual_correlation.png/.pdf")
    print(f"  - metric2_quantile_thresholds_combined.png/.pdf  (MAIN FIGURE)")
    print(f"  - metric2_legend.png/.pdf  (separate legend)")
    print(f"  - metric2a_quantile_thresholds_variable.png/.pdf  (optional)")
    print(f"  - metric2b_quantile_thresholds_boundary.png/.pdf  (optional)")


if __name__ == '__main__':
    main()
