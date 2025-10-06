#!/usr/bin/env python3
"""
Generate publication-quality plots from saved alpha sweep results.

Usage:
    python plot_results.py

This will load results from saved_models/finqa/ and generate plots in plots/finqa/
"""

import sys
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']


def load_results(results_dir: str) -> Dict:
    """Load saved alpha sweep results from disk."""

    print(f"Loading results from: {results_dir}")

    # Load plotting data
    with open(os.path.join(results_dir, 'plotting_data.json'), 'r') as f:
        plotting_data = json.load(f)

    # Load all results
    all_results = pd.read_csv(os.path.join(results_dir, 'alpha_sweep_all_results.csv'))

    # Load summary
    summary = pd.read_csv(os.path.join(results_dir, 'alpha_sweep_summary.csv'))

    # Load baseline results
    with open(os.path.join(results_dir, 'hard_baseline_results.json'), 'r') as f:
        hard_baseline = json.load(f)

    # Extract alpha levels
    alpha_levels = plotting_data['learned_hard']['alpha']

    print(f"✓ Loaded results for {len(alpha_levels)} alpha levels")

    return {
        'plotting_data': plotting_data,
        'all_results': all_results,
        'summary': summary,
        'hard_baseline': hard_baseline,
        'alpha_levels': alpha_levels
    }


def plot_calibration(results: Dict, save_path: str = None, figsize=(12, 7)):
    """Plot calibration curve: Target Coverage vs Realized Coverage."""
    fig, ax = plt.subplots(figsize=figsize)

    # Plot learned model (hard metrics)
    learned_data = results['plotting_data']['learned_hard']
    target_fact = learned_data['target_factuality']
    learned_coverage = learned_data['realized_coverage']

    ax.plot(target_fact, learned_coverage, 'o-',
            label='Learned Scorer', linewidth=3,
            color='#2E86AB', markersize=10, markeredgewidth=2, markeredgecolor='white')

    # Plot baseline if available
    if 'baseline_hard' in results['plotting_data']:
        baseline_data = results['plotting_data']['baseline_hard']
        baseline_coverage = baseline_data['realized_coverage']
        baseline_std = baseline_data['coverage_std']

        ax.errorbar(target_fact, baseline_coverage, yerr=baseline_std,
                   fmt='s-', label='Frequency + Descendant Median (Baseline)', linewidth=3,
                   color='#A23B72', markersize=10, capsize=6, capthick=2,
                   markeredgewidth=2, markeredgecolor='white')

    # Plot conformal bounds
    x_vals = np.linspace(min(target_fact) - 0.02, max(target_fact) + 0.02, 100)
    ax.plot(x_vals, x_vals, '--', label='Perfect Calibration',
            linewidth=2.5, color='#555555', alpha=0.7)

    # Add theoretical upper bound (for finite sample)
    n_cal = len(results['all_results']) // len(results['alpha_levels'])
    upper_bound = np.clip(x_vals + 1.0 / (n_cal + 1), 0, 1)
    ax.fill_between(x_vals, x_vals, upper_bound, alpha=0.15, color='gray',
                    label=f'Conformal Bound (n={n_cal})')

    ax.set_xlabel('Target Factuality (1 - α)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Realized Coverage', fontsize=14, fontweight='bold')
    ax.set_title('Calibration: Does the Model Meet Coverage Guarantees?',
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)

    # Set reasonable axis limits with padding
    min_val = max(0, min(min(target_fact), min(learned_coverage)) - 0.05)
    max_val = min(1.05, max(max(target_fact), max(learned_coverage)) + 0.05)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)

    # Add diagonal line for reference
    ax.plot([min_val, max_val], [min_val, max_val], 'k-', alpha=0.1, linewidth=1, zorder=0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Saved: {save_path}")

    plt.show()


def plot_claims_vs_coverage(results: Dict, save_path: str = None, figsize=(12, 7)):
    """Plot Claims Retained vs Realized Coverage."""
    fig, ax = plt.subplots(figsize=figsize)

    # Plot learned model (hard metrics)
    learned_data = results['plotting_data']['learned_hard']
    learned_coverage = learned_data['realized_coverage']
    learned_claims = learned_data['claims_retained']

    ax.plot(learned_coverage, learned_claims, 'o-',
            label='Learned Scorer', linewidth=3,
            color='#2E86AB', markersize=10, markeredgewidth=2, markeredgecolor='white')

    # Plot baseline if available
    if 'baseline_hard' in results['plotting_data']:
        baseline_data = results['plotting_data']['baseline_hard']
        baseline_coverage = baseline_data['realized_coverage']
        baseline_claims = baseline_data['claims_retained']
        baseline_std = baseline_data['set_size_std']

        ax.errorbar(baseline_coverage, baseline_claims, yerr=baseline_std,
                   fmt='s-', label='Frequency + Descendant Median (Baseline)', linewidth=3,
                   color='#A23B72', markersize=10, capsize=6, capthick=2,
                   markeredgewidth=2, markeredgecolor='white')

    ax.set_xlabel('Realized Coverage', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Claims Retained per Question', fontsize=14, fontweight='bold')
    ax.set_title('Efficiency: More Claims Retained at Same Coverage = Better',
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)

    # Add shaded region showing "good" performance (upper area)
    ylim = ax.get_ylim()
    ax.axhspan(max(learned_claims + baseline_claims) / 2, ylim[1],
              alpha=0.05, color='green', zorder=0)
    ax.text(0.02, 0.98, '← Higher is Better', transform=ax.transAxes,
           fontsize=10, verticalalignment='top', style='italic', color='green')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Saved: {save_path}")

    plt.show()


def plot_claims_vs_target(results: Dict, save_path: str = None, figsize=(12, 7)):
    """Plot Claims Retained vs Target Coverage (1-α)."""
    fig, ax = plt.subplots(figsize=figsize)

    # Plot learned model (hard metrics)
    learned_data = results['plotting_data']['learned_hard']
    target_fact = learned_data['target_factuality']
    learned_claims = learned_data['claims_retained']

    ax.plot(target_fact, learned_claims, 'o-',
            label='Learned Scorer', linewidth=3,
            color='#2E86AB', markersize=10, markeredgewidth=2, markeredgecolor='white')

    # Plot baseline if available
    if 'baseline_hard' in results['plotting_data']:
        baseline_data = results['plotting_data']['baseline_hard']
        baseline_claims = baseline_data['claims_retained']
        baseline_std = baseline_data['set_size_std']

        ax.errorbar(target_fact, baseline_claims, yerr=baseline_std,
                   fmt='s-', label='Frequency + Descendant Median (Baseline)', linewidth=3,
                   color='#A23B72', markersize=10, capsize=6, capthick=2,
                   markeredgewidth=2, markeredgecolor='white')

    ax.set_xlabel('Target Factuality (1 - α)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Claims Retained per Question', fontsize=14, fontweight='bold')
    ax.set_title('Claim Retention vs Error Tolerance',
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)

    # Add annotation about tradeoff
    ax.text(0.98, 0.02, 'Higher α → More Claims, Less Strict →',
           transform=ax.transAxes, fontsize=10,
           horizontalalignment='right', style='italic', color='gray')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Saved: {save_path}")

    plt.show()


def plot_improvement_comparison(results: Dict, save_path: str = None, figsize=(12, 7)):
    """Plot improvement of learned model over frequency baseline."""
    if 'baseline_hard' not in results['plotting_data']:
        print("⚠️ Baseline not available")
        return

    fig, ax = plt.subplots(figsize=figsize)

    learned_data = results['plotting_data']['learned_hard']
    baseline_data = results['plotting_data']['baseline_hard']

    alphas = learned_data['alpha']
    improvement = [l - b for l, b in zip(learned_data['claims_retained'],
                                          baseline_data['claims_retained'])]

    # Calculate percentage improvement
    pct_improvement = [(l - b) / b * 100 if b > 0 else 0
                      for l, b in zip(learned_data['claims_retained'],
                                     baseline_data['claims_retained'])]

    # Bar plot with gradient colors
    colors = ['#2D6A4F' if x > 0 else '#9D0208' for x in improvement]
    bars = ax.bar(range(len(alphas)), improvement, color=colors, alpha=0.8,
                  edgecolor='black', linewidth=1.5)

    # Formatting
    ax.axhline(y=0, color='black', linestyle='-', linewidth=2)
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f'α={a:.2f}\n(1-α={1-a:.2f})' for a in alphas], fontsize=11)
    ax.set_xlabel('Miscoverage Rate (α) and Target Factuality (1-α)',
                 fontsize=14, fontweight='bold')
    ax.set_ylabel('Δ Claims Retained (Learned - Baseline)',
                 fontsize=14, fontweight='bold')
    ax.set_title('Learned Scorer Improvement Over Frequency + Descendant Median Baseline',
                fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, axis='y', alpha=0.3, linestyle='--', linewidth=0.7)

    # Add value labels on bars
    for i, (v, pct) in enumerate(zip(improvement, pct_improvement)):
        if abs(v) > 0.01:  # Only show if meaningful
            y_pos = v + (0.03 if v > 0 else -0.03)
            ax.text(i, y_pos, f'{v:+.3f}\n({pct:+.1f}%)',
                   ha='center', va='bottom' if v > 0 else 'top',
                   fontsize=10, fontweight='bold')

    # Add legend explaining colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2D6A4F', edgecolor='black', label='Improvement'),
                      Patch(facecolor='#9D0208', edgecolor='black', label='Degradation')]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=11, frameon=True, shadow=True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Saved: {save_path}")

    plt.show()


def main():
    """Main function to generate all plots."""

    # Paths
    results_dir = 'saved_models/finqa'
    output_dir = 'plots/finqa'

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print("="*80)
    print("GENERATING PUBLICATION-QUALITY PLOTS")
    print("="*80)
    print()

    # Load results
    results = load_results(results_dir)

    print()
    print(f"Output directory: {output_dir}")
    print()

    # Generate plots
    print("1. Calibration Plot")
    print("   → Shows if models meet coverage guarantees")
    plot_calibration(results, save_path=os.path.join(output_dir, 'calibration.png'))

    print("\n2. Claims Retained vs Coverage")
    print("   → Shows efficiency: more claims at same coverage is better")
    plot_claims_vs_coverage(results, save_path=os.path.join(output_dir, 'claims_vs_coverage.png'))

    print("\n3. Claims Retained vs Target Coverage")
    print("   → Shows tradeoff between strictness and claim retention")
    plot_claims_vs_target(results, save_path=os.path.join(output_dir, 'claims_vs_target.png'))

    print("\n4. Improvement Comparison")
    print("   → Direct comparison showing where learned scorer wins")
    plot_improvement_comparison(results, save_path=os.path.join(output_dir, 'improvement.png'))

    print("\n" + "="*80)
    print("✅ ALL PLOTS GENERATED!")
    print(f"📁 Plots saved to: {output_dir}")
    print("="*80)


if __name__ == '__main__':
    main()
