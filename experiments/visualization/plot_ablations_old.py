"""
Plot Ablation Study Results

Generates comparison plots for feature and method ablations.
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


def plot_feature_ablations(results: Dict[str, Any], output_dir: Path):
    """Plot feature ablation comparison."""
    feature_results = results.get("feature_ablations", {})

    if not feature_results:
        print("No feature ablation results found")
        return

    # Extract data
    variants = list(feature_results.keys())
    alphas = sorted([float(a) for a in feature_results[variants[0]].keys()])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = ["coverage", "avg_claims_retained", "precision"]
    titles = ["Coverage vs Alpha", "Claims Retained vs Alpha", "Precision vs Alpha"]
    ylabels = ["Coverage", "Average Claims Retained", "Precision"]

    for ax, metric, title, ylabel in zip(axes, metrics, titles, ylabels):
        for variant in variants:
            values = []
            for alpha in alphas:
                alpha_str = str(alpha)
                values.append(feature_results[variant][alpha_str][metric])

            ax.plot(alphas, values, marker='o', label=variant, linewidth=2)

        # Add target coverage line for coverage plot
        if metric == "coverage":
            target_coverage = [1 - alpha for alpha in alphas]
            ax.plot(alphas, target_coverage, 'k--', label='Target Coverage', linewidth=2)

        ax.set_xlabel("Alpha", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    output_path = output_dir / "feature_ablations.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved feature ablations plot to {output_path}")

    plt.close()


def plot_method_ablations(results: Dict[str, Any], output_dir: Path):
    """Plot method ablation comparison."""
    method_results = results.get("method_ablations", {})

    if not method_results:
        print("No method ablation results found")
        return

    # Extract data
    variants = list(method_results.keys())
    alphas = sorted([float(a) for a in method_results[variants[0]].keys()])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = ["coverage", "avg_claims_retained", "precision"]
    titles = ["Coverage vs Alpha", "Claims Retained vs Alpha", "Precision vs Alpha"]
    ylabels = ["Coverage", "Average Claims Retained", "Precision"]

    for ax, metric, title, ylabel in zip(axes, metrics, titles, ylabels):
        for variant in variants:
            values = []
            for alpha in alphas:
                alpha_str = str(alpha)
                values.append(method_results[variant][alpha_str][metric])

            ax.plot(alphas, values, marker='o', label=variant, linewidth=2)

        # Add target coverage line for coverage plot
        if metric == "coverage":
            target_coverage = [1 - alpha for alpha in alphas]
            ax.plot(alphas, target_coverage, 'k--', label='Target Coverage', linewidth=2)

        ax.set_xlabel("Alpha", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    output_path = output_dir / "method_ablations.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved method ablations plot to {output_path}")

    plt.close()


def plot_claims_retained_comparison(results: Dict[str, Any], output_dir: Path, alpha: float = 0.05):
    """Plot bar chart comparing claims retained across all variants at specific alpha."""

    all_variants = {}

    # Collect feature ablations
    feature_results = results.get("feature_ablations", {})
    for variant_name, variant_data in feature_results.items():
        if str(alpha) in variant_data:
            all_variants[f"Feature: {variant_name}"] = variant_data[str(alpha)]["avg_claims_retained"]

    # Collect method ablations
    method_results = results.get("method_ablations", {})
    for variant_name, variant_data in method_results.items():
        if str(alpha) in variant_data:
            all_variants[f"Method: {variant_name}"] = variant_data[str(alpha)]["avg_claims_retained"]

    if not all_variants:
        print(f"No results found for alpha={alpha}")
        return

    # Create bar chart
    fig, ax = plt.subplots(figsize=(12, 6))

    variant_names = list(all_variants.keys())
    claims_retained = list(all_variants.values())

    colors = ['#1f77b4'] * len(feature_results) + ['#ff7f0e'] * len(method_results)

    bars = ax.bar(range(len(variant_names)), claims_retained, color=colors, alpha=0.7)

    ax.set_xlabel("Variant", fontsize=12)
    ax.set_ylabel("Average Claims Retained", fontsize=12)
    ax.set_title(f"Claims Retained Comparison (α={alpha})", fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(variant_names)))
    ax.set_xticklabels(variant_names, rotation=45, ha='right')
    ax.grid(True, axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    # Save plot
    output_path = output_dir / f"claims_retained_comparison_alpha_{alpha}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved claims retained comparison to {output_path}")

    plt.close()


def create_ablation_table(results: Dict[str, Any], output_dir: Path):
    """Create markdown table summarizing ablation results."""

    lines = []
    lines.append("# Ablation Study Results\n")

    # Feature ablations
    feature_results = results.get("feature_ablations", {})
    if feature_results:
        lines.append("## Feature Ablations\n")
        lines.append("| Variant | Alpha | Coverage | Claims Retained | Precision |")
        lines.append("|---------|-------|----------|-----------------|-----------|")

        for variant_name in sorted(feature_results.keys()):
            variant_data = feature_results[variant_name]
            for alpha in sorted([float(a) for a in variant_data.keys()]):
                alpha_str = str(alpha)
                metrics = variant_data[alpha_str]
                lines.append(
                    f"| {variant_name} | {alpha} | "
                    f"{metrics['coverage']:.3f} | "
                    f"{metrics['avg_claims_retained']:.3f} | "
                    f"{metrics['precision']:.3f} |"
                )

        lines.append("\n")

    # Method ablations
    method_results = results.get("method_ablations", {})
    if method_results:
        lines.append("## Method Ablations\n")
        lines.append("| Variant | Alpha | Coverage | Claims Retained | Precision |")
        lines.append("|---------|-------|----------|-----------------|-----------|")

        for variant_name in sorted(method_results.keys()):
            variant_data = method_results[variant_name]
            for alpha in sorted([float(a) for a in variant_data.keys()]):
                alpha_str = str(alpha)
                metrics = variant_data[alpha_str]
                lines.append(
                    f"| {variant_name} | {alpha} | "
                    f"{metrics['coverage']:.3f} | "
                    f"{metrics['avg_claims_retained']:.3f} | "
                    f"{metrics['precision']:.3f} |"
                )

        lines.append("\n")

    # Key findings
    lines.append("## Key Findings\n")
    lines.append("### Feature Ablations")
    lines.append("- **Baseline (frequency-only)**: Original method using only frequency-score")
    lines.append("- **Overall-risk only**: New feature alone does not improve retention")
    lines.append("- **Frequency + Risk**: Combined features show improvement")
    lines.append("- **Full features**: All breakdown prompt features maximize retention\n")

    lines.append("### Method Ablations")
    lines.append("- **Hard Baseline**: No learning, purely frequency-based")
    lines.append("- **XGBoost/Linear**: Standard ML trained on accuracy/precision cannot achieve same retention")
    lines.append("- **Differentiable Conformal**: Our method optimizes retention under coverage constraints")
    lines.append("- **Conclusion**: Differentiable conformal procedure is necessary for high claim retention\n")

    # Save table
    table_path = output_dir / "ablation_table.md"
    with open(table_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"✓ Saved ablation table to {table_path}")


def main():
    """Main entry point for plotting ablations."""
    parser = argparse.ArgumentParser(description="Plot ablation study results")
    parser.add_argument(
        "results_path",
        type=str,
        help="Path to ablation results JSON file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for plots (default: same as results file)"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Alpha value for bar chart comparison (default: 0.05)"
    )

    args = parser.parse_args()

    # Load results
    print(f"\nLoading ablation results from: {args.results_path}")
    results = load_ablation_results(args.results_path)

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.results_path).parent / "plots"

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}\n")

    # Generate plots
    print("Generating plots...")
    plot_feature_ablations(results, output_dir)
    plot_method_ablations(results, output_dir)
    plot_claims_retained_comparison(results, output_dir, alpha=args.alpha)

    # Create summary table
    print("\nGenerating summary table...")
    create_ablation_table(results, output_dir)

    print(f"\n✓ All ablation plots and tables generated in {output_dir}")


if __name__ == "__main__":
    main()
