"""
Plot Results from Optimization or Evaluation

This script generates plots from results in standard format, supporting both:
1. Optimization results (fold-averaged CV metrics on held-out sets)
2. Evaluation results (retrained models)

Usage:
    # Plot from optimization results (recommended)
    python plot_results.py --from-optimization results/finqa/optimization_results.json

    # Plot from evaluation results
    python plot_results.py --from-evaluation tests/plots/retrained/evaluation_results.json

    # Custom output directory
    python plot_results.py --from-optimization results/finqa/optimization_results.json --output plots/final/
"""

import sys
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Add project root for src imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.optimization.results_manager import ResultsManager, StandardResults


def plot_coverage_vs_alpha(results: StandardResults, output_dir: Path):
    """Plot coverage vs alpha for learned and baseline methods."""
    alphas = sorted(results.results_by_alpha.keys())

    learned_coverage = [results.results_by_alpha[a].learned.coverage for a in alphas]
    baseline_coverage = [results.results_by_alpha[a].baseline.coverage for a in alphas]
    target_coverage = [results.results_by_alpha[a].target_coverage for a in alphas]

    plt.figure(figsize=(7, 5))
    plt.plot(alphas, learned_coverage, 'o-', label='Learned Model', linewidth=2, markersize=8)
    plt.plot(alphas, baseline_coverage, 's--', label='Baseline', linewidth=2, markersize=8)
    plt.plot(alphas, target_coverage, 'k--', label='Target Coverage (1-α)', linewidth=1)

    plt.xlabel('Alpha (Miscoverage Level)', fontsize=12)
    plt.ylabel('Coverage', fontsize=12)
    plt.title('Training: Coverage Validation', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(np.arange(min(alphas), max(alphas) + 0.005, 0.01))
    plt.tight_layout()

    output_path = output_dir / 'coverage_vs_alpha.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {output_path}")


def plot_claims_vs_alpha(results: StandardResults, output_dir: Path):
    """Plot average claims retained vs alpha."""
    alphas = sorted(results.results_by_alpha.keys())

    learned_claims = [results.results_by_alpha[a].learned.avg_claims_retained for a in alphas]
    baseline_claims = [results.results_by_alpha[a].baseline.avg_claims_retained for a in alphas]

    plt.figure(figsize=(7, 5))
    plt.plot(alphas, learned_claims, 'o-', label='Learned Model', linewidth=2, markersize=8)
    plt.plot(alphas, baseline_claims, 's--', label='Baseline', linewidth=2, markersize=8)

    plt.xlabel('Alpha (Miscoverage Level)', fontsize=12)
    plt.ylabel('Avg Claims Retained', fontsize=12)
    plt.title('Training: Learned vs Baseline', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(np.arange(min(alphas), max(alphas) + 0.005, 0.01))
    plt.tight_layout()

    output_path = output_dir / 'claims_vs_alpha.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {output_path}")


def plot_metrics_table(results: StandardResults, output_dir: Path):
    """Generate a metrics table plot."""
    alphas = sorted(results.results_by_alpha.keys())

    # Prepare data
    table_data = []
    for alpha in alphas:
        result = results.results_by_alpha[alpha]
        table_data.append([
            f"{alpha:.3f}",
            f"{result.target_coverage:.3f}",
            f"{result.learned.coverage:.3f}",
            f"{result.baseline.coverage:.3f}",
            f"{result.learned.avg_claims_retained:.2f}",
            f"{result.baseline.avg_claims_retained:.2f}",
            f"{result.learned.avg_claims_retained - result.baseline.avg_claims_retained:+.2f}"
        ])

    fig, ax = plt.subplots(figsize=(14, len(alphas) * 0.6 + 1))
    ax.axis('tight')
    ax.axis('off')

    headers = ['Alpha', 'Target\nCoverage', 'Learned\nCoverage', 'Baseline\nCoverage',
               'Learned\nClaims', 'Baseline\nClaims', 'Improvement']

    table = ax.table(cellText=table_data, colLabels=headers,
                    cellLoc='center', loc='center',
                    colWidths=[0.1, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Style improvement column
    for i, row in enumerate(table_data, 1):
        improvement = float(row[-1])
        if improvement > 0:
            table[(i, 6)].set_facecolor('#E8F5E9')
        elif improvement < 0:
            table[(i, 6)].set_facecolor('#FFEBEE')

    plt.title('Evaluation Metrics Summary', fontsize=14, pad=20)

    output_path = output_dir / 'metrics_table.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {output_path}")


def generate_all_plots(results: StandardResults, output_dir: Path):
    """Generate all plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating plots...")
    print(f"Output directory: {output_dir}\n")

    plot_coverage_vs_alpha(results, output_dir)
    plot_claims_vs_alpha(results, output_dir)
    plot_metrics_table(results, output_dir)

    # Save metadata
    metadata_path = output_dir / 'plot_metadata.txt'
    with open(metadata_path, 'w') as f:
        f.write("Plot Generation Metadata\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Source: {results.global_metadata.get('source', 'unknown')}\n")
        f.write(f"Dataset: {results.global_metadata.get('dataset', 'unknown')}\n")
        f.write(f"Method: {results.global_metadata.get('evaluation_method', 'unknown')}\n")
        f.write(f"Timestamp: {results.global_metadata.get('timestamp', 'unknown')}\n")
        if 'n_folds' in results.global_metadata:
            f.write(f"N Folds: {results.global_metadata['n_folds']}\n")

    print(f"\n✅ All plots generated successfully!")
    print(f"📁 {output_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description='Generate plots from optimization or evaluation results',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Source selection (mutually exclusive)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        '--from-optimization',
        type=str,
        metavar='PATH',
        help='Path to optimization_results.json file'
    )
    source_group.add_argument(
        '--from-evaluation',
        type=str,
        metavar='PATH',
        help='Path to evaluation_results.json file'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for plots (default: auto-generated based on source)'
    )

    args = parser.parse_args()

    # Determine source
    if args.from_optimization:
        results_path = Path(args.from_optimization)
        default_output = Path('tests/plots/from_optimization')
        source_type = 'optimization'
    else:
        results_path = Path(args.from_evaluation)
        default_output = Path('tests/plots/from_evaluation')
        source_type = 'evaluation'

    # Load results
    print(f"\nLoading results from {source_type}...")
    print(f"File: {results_path}")

    if not results_path.exists():
        print(f"❌ Error: File not found: {results_path}")
        return 1

    try:
        results = ResultsManager.load(results_path)
        print(f"✅ Loaded {len(results.results_by_alpha)} alpha levels")
    except Exception as e:
        print(f"❌ Error loading results: {e}")
        return 1

    # Determine output directory
    output_dir = Path(args.output) if args.output else default_output

    # Generate plots
    generate_all_plots(results, output_dir)

    return 0


if __name__ == '__main__':
    sys.exit(main())
