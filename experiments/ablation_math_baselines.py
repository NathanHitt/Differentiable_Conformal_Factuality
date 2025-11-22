#!/usr/bin/env python3
"""
Ablation study comparing different conformal factuality methods on MATH dataset.

Compares:
1. Differentiable conformal factuality (learned model) - from existing results
2. Hard conformal with NX reachability features only
3. Hard conformal with claim index only
4. Hard conformal with frequency-score only

For each baseline, we find the optimal beta_mix parameter using proper 20-fold CV.

Methodology:
- Uses 20-fold cross-validation (matching optimize_baseline_beta_mix.py)
- Fixed noise across all folds and beta values for fair comparison
- Sequential fold assignment: fold i uses examples [i*N/20 : (i+1)*N/20] as test
- Graph-level coverage: checks if predicted subgraph is coherently factual
- Selects beta_mix that maximizes claims retained while meeting coverage target
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, List, Tuple
import copy
import random

from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile, generate_kfold_splits


def evaluate_baseline_with_beta_sweep(
    data_path: str,
    alpha: float,
    score_type: str,
    beta_values: List[float],
    n_folds: int = 50,
    seed: int = 42
) -> Tuple[float, Dict]:
    """
    Sweep over beta_mix values to find optimal one for a given baseline using proper K-fold CV.

    Uses the same methodology as optimize_baseline_beta_mix.py:
    - Fixed noise across all folds and beta values
    - Proper K-fold CV with random fold assignment using sklearn KFold
    - Each fold: 1/K test, (K-1)/K calibration
    - Selects beta_mix that maximizes claims retained while meeting coverage target
    - Default: 50-fold CV for more reliable statistical estimates

    Returns:
        optimal_beta: best beta_mix value
        results: dict with metrics for optimal beta
    """
    with open(data_path, "r") as f:
        data = json.load(f)
    questions = data.get("data", data) if isinstance(data, dict) else data

    random.seed(seed)
    np.random.seed(seed)

    # Generate fixed noise ONCE for all folds and all beta values
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(questions))}

    # Storage for aggregated results per beta
    results_by_beta = {}

    print(f"\n  Sweeping beta_mix for {score_type}:")

    # Generate random K-fold splits once (same as optimization)
    fold_assignments = generate_kfold_splits(len(questions), n_folds=n_folds, seed=seed)

    for beta in tqdm(beta_values, desc=f"  Beta sweep"):
        all_coverage, all_total_retained = [], []

        # Proper K-fold cross-validation using random splits
        for fold in range(n_folds):
            # Test set for this fold (1/K of data, randomly assigned)
            test_idx = fold_assignments[fold]
            # Calibration set is all remaining folds ((K-1)/K of data)
            cal_idx = [i for i in range(len(questions)) if i not in test_idx]

            # Calibration
            cal_scores = [
                r_score(questions[i], noise_dict[i], 'simult', 'graph',
                       beta=beta, score_type=score_type)
                for i in cal_idx
            ]
            quantile = compute_quantile(cal_scores, alpha)

            # Prediction on test fold
            for pred_i in test_idx:
                question = questions[pred_i]
                U_filt = highest_risk_graph(
                    quantile, noise_dict[pred_i], question, 'simult',
                    beta=beta, score_type=score_type
                )

                # Check coverage (graph-level: is predicted subgraph coherently factual?)
                pred_subgraph = [0] * len(question['claims'])
                for i in U_filt:
                    pred_subgraph[i] = 1

                covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
                all_coverage.append(1.0 if covered else 0.0)

                # Track total claims retained
                all_total_retained.append(len(U_filt))

        coverage = np.mean(all_coverage)
        avg_total_retained = np.mean(all_total_retained)

        results_by_beta[beta] = {
            'coverage': coverage,
            'coverage_std': np.std(all_coverage),
            'avg_claims_retained': avg_total_retained,
            'set_size_std': np.std(all_total_retained),
            'beta_mix': beta
        }

    # Select best beta_mix:
    # 1. Find beta values that meet conformal guarantee (coverage >= 1-alpha)
    # 2. Among those, select the one with most claims retained
    # 3. If none meet guarantee, select the one with highest coverage
    target_coverage = 1 - alpha

    valid_candidates = [
        (beta, res['avg_claims_retained'])
        for beta, res in results_by_beta.items()
        if res['coverage'] >= target_coverage
    ]

    if not valid_candidates:
        # No beta_mix meets the guarantee - select the one with highest coverage
        print(f"    Warning: No beta achieved target coverage {target_coverage:.2f}")
        best_beta = max(results_by_beta.items(), key=lambda x: x[1]['coverage'])[0]
    else:
        # Among valid candidates, maximize claims retained
        best_beta = max(valid_candidates, key=lambda x: x[1])[0]

    best_results = results_by_beta[best_beta]

    print(f"    Optimal beta_mix={best_beta:.2f}, coverage={best_results['coverage']:.3f}, claims_retained={best_results['avg_claims_retained']:.2f}")
    return best_beta, best_results


def run_ablation_study(
    data_path: str,
    alphas: List[float],
    learned_results_path: str,
    output_dir: str = "results/ablation/math_baselines",
    seed: int = 42
):
    """Run complete ablation study comparing all methods."""

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load learned model results
    with open(learned_results_path, 'r') as f:
        learned_data = json.load(f)

    # Beta values to sweep
    beta_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Methods to compare
    baseline_methods = {
        'NX Reachability': 'nx_reachability',
        'Claim Index': 'claim_index',
        'Frequency Score': 'frequency-score'
    }

    all_results = {}

    for alpha in alphas:
        print(f"\n{'='*80}")
        print(f"Alpha = {alpha}")
        print(f"{'='*80}")

        alpha_key = str(alpha)
        all_results[alpha_key] = {
            'alpha': alpha,
            'methods': {}
        }

        # Get learned model results
        if alpha_key in learned_data.get('results', {}):
            learned = learned_data['results'][alpha_key]['learned']

            all_results[alpha_key]['methods']['Learned Model'] = {
                'coverage': learned['coverage'],
                'coverage_std': 0.0,  # Not available in results
                'avg_claims_retained': learned['avg_claims_retained'],
                'set_size_std': 0.0,  # Not available in results
                'beta_mix': learned_data['results'][alpha_key]['hyperparams'].get('beta_mix', 0.0)
            }
            print(f"\nLearned Model: coverage={learned['coverage']:.3f}, claims_retained={learned['avg_claims_retained']:.2f}")

        # Evaluate each baseline method with beta sweep
        for method_name, score_type in baseline_methods.items():
            print(f"\nEvaluating {method_name}...")
            optimal_beta, results = evaluate_baseline_with_beta_sweep(
                data_path, alpha, score_type, beta_values, n_folds=50, seed=seed
            )
            all_results[alpha_key]['methods'][method_name] = results

    # Save results
    results_file = Path(output_dir) / "ablation_results.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nResults saved to: {results_file}")

    return all_results


def plot_ablation_results(results: Dict, output_dir: str):
    """Generate comparison plots."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_style("whitegrid")

    alphas = sorted([float(k) for k in results.keys()])
    methods = list(results[str(alphas[0])]['methods'].keys())

    # Plot 1: Coverage vs Alpha
    fig1, ax1 = plt.subplots(1, 1, figsize=(8, 6))

    for method in methods:
        coverages = [results[str(alpha)]['methods'][method]['coverage'] for alpha in alphas]
        ax1.plot(alphas, coverages, marker='o', label=method, linewidth=2)

    # Target coverage line
    target_coverages = [1 - alpha for alpha in alphas]
    ax1.plot(alphas, target_coverages, 'k--', label='Target Coverage', linewidth=2)

    ax1.set_xlabel('Alpha (Miscoverage Level)', fontsize=12)
    ax1.set_ylabel('Coverage', fontsize=12)
    ax1.set_title('Coverage vs Alpha', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save coverage plot
    plot_file_coverage = Path(output_dir) / "ablation_coverage_vs_alpha.pdf"
    plt.savefig(plot_file_coverage, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {plot_file_coverage}")

    plot_file_coverage_png = Path(output_dir) / "ablation_coverage_vs_alpha.png"
    plt.savefig(plot_file_coverage_png, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {plot_file_coverage_png}")

    plt.close()

    # Plot 2: Avg Claims Retained vs Alpha
    fig2, ax2 = plt.subplots(1, 1, figsize=(8, 6))

    for method in methods:
        avg_claims = [results[str(alpha)]['methods'][method]['avg_claims_retained'] for alpha in alphas]
        ax2.plot(alphas, avg_claims, marker='o', label=method, linewidth=2)

    ax2.set_xlabel('Alpha (Miscoverage Level)', fontsize=12)
    ax2.set_ylabel('Avg Claims (%)', fontsize=12)
    ax2.set_title('Claims Retained vs Alpha', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save claims retained plot
    plot_file_retention = Path(output_dir) / "ablation_retention_vs_alpha.pdf"
    plt.savefig(plot_file_retention, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {plot_file_retention}")

    plot_file_retention_png = Path(output_dir) / "ablation_retention_vs_alpha.png"
    plt.savefig(plot_file_retention_png, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {plot_file_retention_png}")

    plt.close()


if __name__ == '__main__':
    # Configuration
    data_path = 'data/MATH_generated_annotations_with_nx_features.json'
    learned_results_path = 'results/math/optimization_results_all_graph.json'
    output_dir = 'results/ablation/math_baselines'

    # Alpha levels to test
    alphas = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]

    print("="*80)
    print("ABLATION STUDY: MATH Dataset Baseline Comparison")
    print("="*80)
    print(f"\nDataset: {data_path}")
    print(f"Learned results: {learned_results_path}")
    print(f"Alpha values: {alphas}")
    print(f"\nMethods:")
    print("  1. Learned Model (differentiable conformal factuality)")
    print("  2. NX Reachability (hard conformal, nx_reachability only)")
    print("  3. Claim Index (hard conformal, claim_index only)")
    print("  4. Frequency Score (hard conformal, frequency-score only)")
    print("\nMethodology:")
    print("  - 50-fold cross-validation with random fold assignment (sklearn KFold, seed=42)")
    print("  - For each baseline, sweep beta_mix ∈ [0.0, 0.1, 0.2, ..., 0.9, 1.0] (11 values)")
    print("  - Select beta_mix that maximizes claims retained while meeting coverage target")
    print("  - Graph-level coverage: checks if predicted subgraph is coherently factual")

    # Run ablation
    results = run_ablation_study(data_path, alphas, learned_results_path, output_dir)

    # Generate plots
    print(f"\n{'='*80}")
    print("Generating plots...")
    print(f"{'='*80}")
    plot_ablation_results(results, output_dir)

    print(f"\n{'='*80}")
    print("DONE!")
    print(f"{'='*80}")
