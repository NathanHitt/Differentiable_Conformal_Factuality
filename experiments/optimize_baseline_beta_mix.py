"""
Optimize beta_mix for Hard Baseline using 20-fold Cross-Validation

This script finds the optimal beta_mix value (mixing between claim-level and
descendant-level scores) for the hard conformal baseline that uses only
frequency-score. This ensures a fair comparison with the learned model.

The optimization:
- Tests beta_mix values from 0.0 to 1.0 in 0.1 increments (11 values)
- Uses 20-fold cross-validation with 50/50 cal/test splits
- Uses GRAPH COVERAGE: checks if predicted subgraph is coherently factual
  (i.e., exists in graph_annotations['y'])
- Selects best beta_mix per alpha that maximizes claims retained while meeting coverage

Usage:
    python experiments/optimize_baseline_beta_mix.py \
        --dataset data/MATH_generated_annotations_with_nx_features.json \
        --output results/baseline_beta_mix_optimization.json
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile


def evaluate_beta_mix_single_fold(
    dataset: Reasoning_Graph_Dataset,
    cal_indices: List[int],
    test_indices: List[int],
    alpha: float,
    beta_mix: float,
    noise_dict: Dict[int, float]
) -> Dict[str, float]:
    """
    Evaluate a single fold with given beta_mix.

    Returns:
        Dictionary with coverage and avg_claims_retained
    """
    # Compute calibration scores
    cal_scores = []
    for idx in cal_indices:
        q = dataset.raw_data['data'][idx]
        score = r_score(q, noise_dict[idx], method='simult', anno_type='graph',
                       beta=beta_mix, score_type='frequency-score')
        cal_scores.append(score)

    # Get quantile threshold
    quantile = compute_quantile(cal_scores, alpha)

    # Evaluate on test set
    test_coverages = []
    test_claims_retained = []

    for idx in test_indices:
        question = dataset.raw_data['data'][idx]

        # Get prediction set
        pred_set = highest_risk_graph(quantile, noise_dict[idx], question,
                                     method='simult', beta=beta_mix,
                                     score_type='frequency-score')

        # Compute coverage (is predicted subgraph coherently factual?)
        # Build binary subgraph representation
        pred_subgraph = [0] * len(question['claims'])
        for i in pred_set:
            pred_subgraph[i] = 1

        # Check if this subgraph is in the list of coherently factual subgraphs
        covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])

        test_coverages.append(1.0 if covered else 0.0)
        test_claims_retained.append(len(pred_set))

    return {
        'coverage': np.mean(test_coverages),
        'avg_claims_retained': np.mean(test_claims_retained)
    }


def optimize_beta_mix_for_alpha(
    dataset: Reasoning_Graph_Dataset,
    alpha: float,
    n_folds: int = 20,
    beta_mix_values: List[float] = None,
    seed: int = 42
) -> Dict:
    """
    Optimize beta_mix for a single alpha using n-fold CV.

    Args:
        dataset: Dataset object
        alpha: Target miscoverage level
        n_folds: Number of cross-validation folds
        beta_mix_values: List of beta_mix values to try (default: 0.0 to 1.0 in 0.1 increments)
        seed: Random seed

    Returns:
        Dictionary with best beta_mix and all results
    """
    if beta_mix_values is None:
        beta_mix_values = [round(x * 0.1, 1) for x in range(11)]  # [0.0, 0.1, ..., 1.0]

    print(f"\n{'='*80}")
    print(f"OPTIMIZING BETA_MIX FOR α = {alpha}")
    print(f"{'='*80}")
    print(f"Testing {len(beta_mix_values)} beta_mix values: {beta_mix_values}")
    print(f"Using {n_folds}-fold cross-validation\n")

    # Generate noise once (fixed across all beta_mix values for consistency)
    np.random.seed(seed)
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

    # Storage for results per beta_mix
    results_by_beta_mix = defaultdict(lambda: {'coverage': [], 'claims': []})

    # Generate fold indices
    all_indices = list(range(len(dataset)))
    np.random.seed(seed)

    # For each fold
    for fold in range(n_folds):
        if (fold + 1) % 5 == 0:
            print(f"  Fold {fold+1}/{n_folds}...")

        # Shuffle and split 50/50
        np.random.shuffle(all_indices)
        mid = len(all_indices) // 2
        cal_indices = all_indices[:mid]
        test_indices = all_indices[mid:]

        # Evaluate each beta_mix on this fold
        for beta_mix in beta_mix_values:
            fold_result = evaluate_beta_mix_single_fold(
                dataset, cal_indices, test_indices, alpha, beta_mix, noise_dict
            )
            results_by_beta_mix[beta_mix]['coverage'].append(fold_result['coverage'])
            results_by_beta_mix[beta_mix]['claims'].append(fold_result['avg_claims_retained'])

    # Aggregate results across folds
    aggregated_results = []
    for beta_mix in beta_mix_values:
        mean_cov = np.mean(results_by_beta_mix[beta_mix]['coverage'])
        std_cov = np.std(results_by_beta_mix[beta_mix]['coverage'])
        mean_claims = np.mean(results_by_beta_mix[beta_mix]['claims'])
        std_claims = np.std(results_by_beta_mix[beta_mix]['claims'])

        aggregated_results.append({
            'beta_mix': beta_mix,
            'coverage_mean': float(mean_cov),
            'coverage_std': float(std_cov),
            'claims_mean': float(mean_claims),
            'claims_std': float(std_claims)
        })

    # Select best beta_mix:
    # 1. Find beta_mix values that meet conformal guarantee (coverage >= 1-alpha)
    # 2. Among those, select the one with most claims retained
    # 3. If none meet guarantee, select the one with highest coverage (gets closest)
    target_coverage = 1 - alpha

    # Filter candidates that meet the conformal guarantee
    valid_candidates = [
        r for r in aggregated_results
        if r['coverage_mean'] >= target_coverage
    ]

    if not valid_candidates:
        # No beta_mix meets the guarantee - this is expected for hard baseline
        # Select the beta_mix that gets closest to meeting the guarantee (highest coverage)
        print(f"  WARNING: No beta_mix achieved target coverage {target_coverage:.2f}")
        print(f"           Selecting beta_mix with highest coverage as best effort")
        best_result = max(aggregated_results, key=lambda r: r['coverage_mean'])
    else:
        # Among valid candidates that meet guarantee, maximize claims retained
        print(f"  Found {len(valid_candidates)} beta_mix values meeting coverage >= {target_coverage:.2f}")
        best_result = max(valid_candidates, key=lambda r: r['claims_mean'])

    # Print summary
    print(f"\n  Results Summary:")
    print(f"  {'beta_mix':<10} {'Coverage':<15} {'Claims Retained':<20}")
    print(f"  {'-'*50}")
    for r in aggregated_results:
        marker = " * BEST" if r['beta_mix'] == best_result['beta_mix'] else ""
        print(f"  {r['beta_mix']:<10.1f} "
              f"{r['coverage_mean']:.3f} ± {r['coverage_std']:.3f}    "
              f"{r['claims_mean']:.3f} ± {r['claims_std']:.3f}"
              f"{marker}")

    print(f"\n  SELECTED: beta_mix = {best_result['beta_mix']} "
          f"(coverage={best_result['coverage_mean']:.3f}, "
          f"claims={best_result['claims_mean']:.3f})")

    # Find baseline (beta_mix=0.5) for comparison
    baseline_result = next((r for r in aggregated_results if r['beta_mix'] == 0.5), None)

    if baseline_result:
        absolute_diff = best_result['claims_mean'] - baseline_result['claims_mean']
        percent_diff = (absolute_diff / baseline_result['claims_mean']) * 100 if baseline_result['claims_mean'] > 0 else 0.0

        print(f"\n  Comparison to baseline (beta_mix=0.5):")
        print(f"    Baseline claims: {baseline_result['claims_mean']:.3f}")
        print(f"    Best claims: {best_result['claims_mean']:.3f}")
        print(f"    Absolute improvement: {absolute_diff:+.3f}")
        print(f"    Percent improvement: {percent_diff:+.2f}%")
    else:
        absolute_diff = None
        percent_diff = None
        baseline_result = None

    return {
        'alpha': alpha,
        'best_beta_mix': best_result['beta_mix'],
        'best_coverage': best_result['coverage_mean'],
        'best_coverage_std': best_result['coverage_std'],
        'best_claims': best_result['claims_mean'],
        'best_claims_std': best_result['claims_std'],
        'baseline_beta_mix': 0.5,
        'baseline_coverage': baseline_result['coverage_mean'] if baseline_result else None,
        'baseline_claims': baseline_result['claims_mean'] if baseline_result else None,
        'absolute_improvement': float(absolute_diff) if absolute_diff is not None else None,
        'percent_improvement': float(percent_diff) if percent_diff is not None else None,
        'all_results': aggregated_results
    }


def create_improvement_plots(results: Dict, alphas: List[float], output_path: Path):
    """
    Create plots showing improvement over baseline (beta_mix=0.5).

    Args:
        results: Dictionary with optimization results
        alphas: List of alpha values
        output_path: Path to save the plot
    """
    # Extract data
    alpha_vals = []
    best_beta_mix = []
    absolute_improvements = []
    percent_improvements = []
    baseline_claims = []
    best_claims = []

    for alpha in alphas:
        alpha_str = str(alpha)
        r = results['results_by_alpha'][alpha_str]

        if r['absolute_improvement'] is not None:
            alpha_vals.append(alpha)
            best_beta_mix.append(r['best_beta_mix'])
            absolute_improvements.append(r['absolute_improvement'])
            percent_improvements.append(r['percent_improvement'])
            baseline_claims.append(r['baseline_claims'])
            best_claims.append(r['best_claims'])

    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    # Plot 1: Absolute improvement
    ax1 = axes[0]
    bars1 = ax1.bar(range(len(alpha_vals)), absolute_improvements, color='steelblue', alpha=0.7)
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    ax1.set_xticks(range(len(alpha_vals)))
    ax1.set_xticklabels([f'{a:.2f}' for a in alpha_vals])
    ax1.set_xlabel('Miscoverage Level α', fontsize=12)
    ax1.set_ylabel('Absolute Improvement\n(Claims Retained)', fontsize=12)
    ax1.set_title('Improvement Over Baseline (beta_mix=0.5): Absolute Claims', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars1, absolute_improvements)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:+.2f}',
                ha='center', va='bottom' if val >= 0 else 'top', fontsize=9)

    # Plot 2: Percent improvement
    ax2 = axes[1]
    bars2 = ax2.bar(range(len(alpha_vals)), percent_improvements, color='coral', alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    ax2.set_xticks(range(len(alpha_vals)))
    ax2.set_xticklabels([f'{a:.2f}' for a in alpha_vals])
    ax2.set_xlabel('Miscoverage Level α', fontsize=12)
    ax2.set_ylabel('Percent Improvement (%)', fontsize=12)
    ax2.set_title('Improvement Over Baseline (beta_mix=0.5): Percentage', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars2, percent_improvements)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:+.1f}%',
                ha='center', va='bottom' if val >= 0 else 'top', fontsize=9)

    # Plot 3: Claims comparison (baseline vs best)
    ax3 = axes[2]
    x = np.arange(len(alpha_vals))
    width = 0.35
    bars3a = ax3.bar(x - width/2, baseline_claims, width, label='Baseline (β_mix=0.5)',
                     color='gray', alpha=0.6)
    bars3b = ax3.bar(x + width/2, best_claims, width, label='Optimized β_mix',
                     color='green', alpha=0.7)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'{a:.2f}' for a in alpha_vals])
    ax3.set_xlabel('Miscoverage Level α', fontsize=12)
    ax3.set_ylabel('Average Claims Retained', fontsize=12)
    ax3.set_title('Claims Retained: Baseline vs Optimized', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(axis='y', alpha=0.3)

    # Add best beta_mix labels on top of green bars
    for i, (bar, beta) in enumerate(zip(bars3b, best_beta_mix)):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'β={beta:.1f}',
                ha='center', va='bottom', fontsize=8, color='darkgreen', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Created improvement plots")


def main():
    parser = argparse.ArgumentParser(description="Optimize beta_mix for hard baseline")
    parser.add_argument('--dataset', default='data/MATH_generated_annotations_with_nx_features.json',
                       help='Path to dataset')
    parser.add_argument('--output', default='results/baseline_beta_mix_optimization.json',
                       help='Output path for results')
    parser.add_argument('--alphas', nargs='+', type=float,
                       default=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
                       help='List of alpha values to optimize')
    parser.add_argument('--n-folds', type=int, default=20,
                       help='Number of CV folds')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    print("="*80)
    print("BASELINE BETA_MIX OPTIMIZATION")
    print("="*80)
    print(f"Dataset: {args.dataset}")
    print(f"Alphas: {args.alphas}")
    print(f"Folds: {args.n_folds}")
    print(f"Seed: {args.seed}")
    print(f"Output: {args.output}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = Reasoning_Graph_Dataset(args.dataset, ['frequency-score'])
    print(f"✓ Loaded {len(dataset)} examples")

    # Optimize for each alpha
    results = {
        'config': {
            'dataset': args.dataset,
            'n_folds': args.n_folds,
            'seed': args.seed,
            'beta_mix_range': [0.0, 1.0],
            'beta_mix_step': 0.1
        },
        'results_by_alpha': {}
    }

    for alpha in args.alphas:
        alpha_result = optimize_beta_mix_for_alpha(
            dataset, alpha, n_folds=args.n_folds, seed=args.seed
        )
        results['results_by_alpha'][str(alpha)] = alpha_result

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*80}")
    print("OPTIMIZATION COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to: {output_path}")

    # Print summary table
    print("\n\nSUMMARY: Best beta_mix per alpha")
    print("="*80)
    print(f"{'Alpha':<10} {'beta_mix':<12} {'Coverage':<15} {'Claims Retained':<20}")
    print("-"*80)
    for alpha in args.alphas:
        alpha_str = str(alpha)
        r = results['results_by_alpha'][alpha_str]
        print(f"{alpha:<10.2f} {r['best_beta_mix']:<12.1f} "
              f"{r['best_coverage']:<15.3f} {r['best_claims']:<20.3f}")

    # Print improvement comparison table
    print("\n\nIMPROVEMENT OVER BASELINE (beta_mix=0.5)")
    print("="*80)
    print(f"{'Alpha':<10} {'Best beta_mix':<15} {'Baseline Claims':<18} {'Best Claims':<15} {'Abs Diff':<12} {'% Diff':<10}")
    print("-"*80)
    for alpha in args.alphas:
        alpha_str = str(alpha)
        r = results['results_by_alpha'][alpha_str]
        if r['absolute_improvement'] is not None:
            print(f"{alpha:<10.2f} {r['best_beta_mix']:<15.1f} "
                  f"{r['baseline_claims']:<18.3f} {r['best_claims']:<15.3f} "
                  f"{r['absolute_improvement']:<12.3f} {r['percent_improvement']:<10.2f}%")

    # Generate plots
    plot_path = output_path.parent / f"{output_path.stem}_plots.pdf"
    create_improvement_plots(results, args.alphas, plot_path)
    print(f"\nPlots saved to: {plot_path}")


if __name__ == '__main__':
    main()
