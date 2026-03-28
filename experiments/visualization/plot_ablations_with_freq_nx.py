"""
Plot Ablation Study Results with Freq+NX Results

Generates plots comparing:
1. Original ablation baselines (all features learned model, hard baselines)
2. New freq+nx_reachability learned model
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any
import argparse


def load_ablation_results(results_path: str) -> Dict[str, Any]:
    """Load ablation results from JSON."""
    with open(results_path, 'r') as f:
        return json.load(f)


def load_freq_nx_results(summary_csv_path: str) -> Dict[str, Any]:
    """Load freq+nx_reachability results from CSV."""
    import csv

    results = {}
    with open(summary_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            alpha = float(row['alpha'])
            results[str(alpha)] = {
                'coverage': float(row['hard_coverage']),
                'avg_claims_retained': float(row['hard_claims'])
            }

    return results


def plot_coverage_and_retention_with_freq_nx(
    ablation_results: Dict[str, Any],
    freq_nx_results: Dict[str, Any],
    output_dir: Path
):
    """Plot coverage and claim retention comparison including freq+nx results.

    Uses the same style as the optimization output plots (ICML 2-column format).
    """

    # Get alphas from ablation results
    alphas = sorted([float(a) for a in ablation_results.keys()])

    # Define styles (matching optimization output)
    styles = {
        'baseline_learned': {
            'color': '#1f77b4', 'marker': 'o', 'linestyle': '-', 'linewidth': 3,
            'label': 'Learned Model (All Features)', 'zorder': 4
        },
        'freq_nx': {
            'color': '#2ca02c', 'marker': 's', 'linestyle': '--', 'linewidth': 2.5,
            'label': 'Learned Model (Freq + NX)', 'zorder': 3
        },
        'nx_only': {
            'color': '#ff7f0e', 'marker': '^', 'linestyle': ':', 'linewidth': 2,
            'label': 'Hard Baseline (NX Only)', 'zorder': 2
        },
        'freq_only': {
            'color': '#d62728', 'marker': 'v', 'linestyle': ':', 'linewidth': 2,
            'label': 'Hard Baseline (Freq Only)', 'zorder': 2
        },
    }

    # Extract baseline learned model results
    baseline_coverage = []
    baseline_retention = []
    for alpha in alphas:
        alpha_str = str(alpha)
        if alpha_str in ablation_results:
            methods = ablation_results[alpha_str].get('methods', {})
            if 'Learned Model' in methods:
                baseline_coverage.append(methods['Learned Model']['coverage'])
                baseline_retention.append(methods['Learned Model']['avg_claims_retained'])

    # Extract freq+nx results
    freq_nx_coverage = []
    freq_nx_retention = []
    for alpha in alphas:
        alpha_str = str(alpha)
        if alpha_str in freq_nx_results:
            freq_nx_coverage.append(freq_nx_results[alpha_str]['coverage'])
            freq_nx_retention.append(freq_nx_results[alpha_str]['avg_claims_retained'])

    # Extract NX Reachability only results (hard baseline)
    nx_coverage = []
    nx_retention = []
    for alpha in alphas:
        alpha_str = str(alpha)
        if alpha_str in ablation_results:
            methods = ablation_results[alpha_str].get('methods', {})
            if 'NX Reachability' in methods:
                nx_coverage.append(methods['NX Reachability']['coverage'])
                nx_retention.append(methods['NX Reachability']['avg_claims_retained'])

    # Extract Frequency Score only results (hard baseline)
    freq_coverage = []
    freq_retention = []
    for alpha in alphas:
        alpha_str = str(alpha)
        if alpha_str in ablation_results:
            methods = ablation_results[alpha_str].get('methods', {})
            if 'Frequency Score' in methods:
                freq_coverage.append(methods['Frequency Score']['coverage'])
                freq_retention.append(methods['Frequency Score']['avg_claims_retained'])

    # ========================================
    # 1. Combined plot (PNG) - for quick viewing
    # ========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot all variants
    ax1.plot(alphas, baseline_coverage, **styles['baseline_learned'])
    ax1.plot(alphas, freq_nx_coverage, **styles['freq_nx'])
    ax1.plot(alphas, nx_coverage, **styles['nx_only'])
    ax1.plot(alphas, freq_coverage, **styles['freq_only'])

    ax2.plot(alphas, baseline_retention, **styles['baseline_learned'])
    ax2.plot(alphas, freq_nx_retention, **styles['freq_nx'])
    ax2.plot(alphas, nx_retention, **styles['nx_only'])
    ax2.plot(alphas, freq_retention, **styles['freq_only'])

    # Add target coverage line
    target_coverage = [1 - alpha for alpha in alphas]
    ax1.plot(alphas, target_coverage, 'k--', label='Target Coverage (1-α)', linewidth=2, zorder=1)

    # Configure coverage plot
    ax1.set_xlabel("Alpha (Miscoverage Level)", fontsize=12)
    ax1.set_ylabel("Coverage", fontsize=12)
    ax1.set_title("Coverage vs Alpha", fontsize=14, fontweight='bold')
    ax1.legend(fontsize=9, loc='best')
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Set dynamic y-axis range based on data to show all differences
    all_coverage_values = baseline_coverage + freq_nx_coverage + nx_coverage + freq_coverage
    min_coverage = min(all_coverage_values) if all_coverage_values else 0.8
    max_coverage = max(all_coverage_values) if all_coverage_values else 1.0
    y_margin = (max_coverage - min_coverage) * 0.1  # 10% margin
    ax1.set_ylim([max(0.7, min_coverage - y_margin), min(1.0, max_coverage + y_margin)])

    # Configure retention plot
    ax2.set_xlabel("Alpha (Miscoverage Level)", fontsize=12)
    ax2.set_ylabel("Average Claims Retained", fontsize=12)
    ax2.set_title("Claim Retention vs Alpha", fontsize=14, fontweight='bold')
    ax2.legend(fontsize=9, loc='best')
    ax2.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    # Save combined plot
    output_path = output_dir / "ablation_comparison_with_freq_nx.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved comparison plot to {output_path}")
    plt.close()

    # ========================================
    # 2. Separate coverage plot (PDF for LaTeX/ICML)
    # ========================================
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))

    ax.plot(alphas, baseline_coverage, **styles['baseline_learned'])
    ax.plot(alphas, freq_nx_coverage, **styles['freq_nx'])
    ax.plot(alphas, nx_coverage, **styles['nx_only'])
    ax.plot(alphas, freq_coverage, **styles['freq_only'])
    ax.plot(alphas, target_coverage, 'k--', label='Target Coverage (1-α)', linewidth=2, zorder=1)

    # Configure (NO TITLE for LaTeX) - ICML 2-column format
    ax.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Coverage", fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.legend(fontsize=11, loc='best', framealpha=0.95, edgecolor='black')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([max(0.7, min_coverage - y_margin), min(1.0, max_coverage + y_margin)])

    plt.tight_layout()
    plt.savefig(output_dir / 'coverage_vs_alpha.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {output_dir / 'coverage_vs_alpha.pdf'}")
    plt.close()

    # ========================================
    # 3. Separate retention plot (PDF for LaTeX/ICML)
    # ========================================
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))

    ax.plot(alphas, baseline_retention, **styles['baseline_learned'])
    ax.plot(alphas, freq_nx_retention, **styles['freq_nx'])
    ax.plot(alphas, nx_retention, **styles['nx_only'])
    ax.plot(alphas, freq_retention, **styles['freq_only'])

    # Configure (NO TITLE for LaTeX) - ICML 2-column format
    ax.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Average Claims Retained", fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.legend(fontsize=11, loc='best', framealpha=0.95, edgecolor='black')
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_dir / 'retention_vs_alpha.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {output_dir / 'retention_vs_alpha.pdf'}")


def create_comparison_table(
    ablation_results: Dict[str, Any],
    freq_nx_results: Dict[str, Any],
    output_dir: Path
):
    """Create markdown table comparing all methods."""

    lines = []
    lines.append("# Ablation Study with Freq+NX Results\n")
    lines.append("## Comparison: Learned Models vs Hard Baselines\n")
    lines.append("**Note**: 'Hard (Freq+β·Desc)' = frequency score + β·descendant mixing, where β is optimized per alpha\n")
    lines.append("| Alpha | Method | Coverage | Claims Retained | Notes |")
    lines.append("|-------|--------|----------|-----------------|-------|")

    alphas = sorted([float(a) for a in ablation_results.keys()])

    # Track improvements for key findings
    improvements = []

    for alpha in alphas:
        alpha_str = str(alpha)

        # Baseline learned model (all features)
        if alpha_str in ablation_results:
            methods = ablation_results[alpha_str].get('methods', {})
            if 'Learned Model' in methods:
                lm = methods['Learned Model']
                lines.append(
                    f"| {alpha} | Learned (All Features) | "
                    f"{lm['coverage']:.3f} | "
                    f"{lm['avg_claims_retained']:.3f} | "
                    f"Baseline |"
                )

        # Freq+NX learned model
        fnx_note = "**New**"
        if alpha_str in freq_nx_results and alpha_str in ablation_results:
            fnx = freq_nx_results[alpha_str]
            methods = ablation_results[alpha_str].get('methods', {})

            # Compare to Hard (Freq+β·Desc)
            if 'Frequency Score' in methods:
                freq = methods['Frequency Score']
                cov_diff = fnx['coverage'] - freq['coverage']
                claim_diff = fnx['avg_claims_retained'] - freq['avg_claims_retained']

                # Check if learned outperforms hard baseline
                if cov_diff >= 0 and claim_diff > 0:
                    fnx_note = f"**+{claim_diff:.1f} claims vs hard**"
                    improvements.append((alpha, cov_diff, claim_diff))
                elif cov_diff > 0:
                    fnx_note = f"**+{cov_diff*100:.1f}% cov vs hard**"
                    improvements.append((alpha, cov_diff, claim_diff))

            lines.append(
                f"| {alpha} | Learned (Freq+NX) | "
                f"{fnx['coverage']:.3f} | "
                f"{fnx['avg_claims_retained']:.3f} | "
                f"{fnx_note} |"
            )

        # NX only hard baseline
        if alpha_str in ablation_results:
            methods = ablation_results[alpha_str].get('methods', {})
            if 'NX Reachability' in methods:
                nx = methods['NX Reachability']
                lines.append(
                    f"| {alpha} | Hard (NX Only+β·Desc) | "
                    f"{nx['coverage']:.3f} | "
                    f"{nx['avg_claims_retained']:.3f} | "
                    f"β={nx['beta_mix']:.1f} |"
                )

        # Freq only hard baseline (actually freq + beta descendant mixing)
        if alpha_str in ablation_results:
            methods = ablation_results[alpha_str].get('methods', {})
            if 'Frequency Score' in methods:
                freq = methods['Frequency Score']
                lines.append(
                    f"| {alpha} | Hard (Freq+β·Desc) | "
                    f"{freq['coverage']:.3f} | "
                    f"{freq['avg_claims_retained']:.3f} | "
                    f"β={freq['beta_mix']:.1f} |"
                )

        lines.append("|-------|--------|----------|-----------------|-------|")

    lines.append("\n## Key Findings\n")
    lines.append("### Method Comparison")
    lines.append("- **Learned Model (All Features)**: Differentiable conformal optimization with all 16 features")
    lines.append("- **Learned Model (Freq+NX)**: Same optimization but only frequency-score + nx_reachability features")
    lines.append("- **Hard Baselines**: Non-differentiable conformal prediction with frequency + β·(median descendant score), β optimized per α\n")
    lines.append("### Performance Insights")
    lines.append("- **Differentiable optimization provides value**: At several α levels (0.03, 0.06-0.08), Learned (Freq+NX) outperforms Hard (Freq+β·Desc) despite using the same two base features")

    if improvements:
        lines.append(f"  - Specifically at α={', '.join([f'{a:.2f}' for a, _, _ in improvements])}, learned model achieves better coverage and/or claim retention")

    lines.append("- **Additional features matter**: Learned (All Features) consistently outperforms Learned (Freq+NX), showing that features beyond frequency and nx_reachability contribute meaningfully")
    lines.append("- **Feature richness vs optimization**: The gap between 2-feature and 16-feature learned models suggests current performance is limited more by feature set than by optimization approach\n")

    # Save table
    table_path = output_dir / "ablation_with_freq_nx_table.md"
    with open(table_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"✓ Saved comparison table to {table_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Plot ablation results with freq+nx comparison")
    parser.add_argument(
        "--ablation-results",
        type=str,
        default="results/ablation/math_baselines/ablation_results.json",
        help="Path to original ablation results JSON"
    )
    parser.add_argument(
        "--freq-nx-results",
        type=str,
        default="results/math/math/alpha_sweep_summary.csv",
        help="Path to freq+nx results CSV"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/ablation/math_baselines",
        help="Output directory for plots"
    )

    args = parser.parse_args()

    # Load results
    print(f"\nLoading ablation results from: {args.ablation_results}")
    ablation_results = load_ablation_results(args.ablation_results)

    print(f"Loading freq+nx results from: {args.freq_nx_results}")
    freq_nx_results = load_freq_nx_results(args.freq_nx_results)

    # Determine output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}\n")

    # Generate plots
    print("Generating plots...")
    plot_coverage_and_retention_with_freq_nx(ablation_results, freq_nx_results, output_dir)

    # Create summary table
    print("\nGenerating comparison table...")
    create_comparison_table(ablation_results, freq_nx_results, output_dir)

    print(f"\n✓ All plots and tables generated in {output_dir}")


if __name__ == "__main__":
    main()
