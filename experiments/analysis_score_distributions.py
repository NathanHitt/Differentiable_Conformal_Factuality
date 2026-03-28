"""
Score Distribution and Threshold Analysis for DCF Mechanism Understanding

This script analyzes WHY DCF achieves better retention than baselines by examining:
1. Score distributions for true vs false claims
2. Conformal threshold dynamics across methods
3. Score "headroom" - how much space exists between threshold and true claims

Usage:
    python experiments/analysis_score_distributions.py --dataset math
    python experiments/analysis_score_distributions.py --dataset felm
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from src.training import Trainer, HardEvaluator
from src.models import LogisticClaimScorer
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.utilities import set_seed, split_dataset, get_data_batch, compute_quantile
from src.hard.non_conformity import r_score


def get_dataset_config(dataset_name):
    """Get dataset-specific configuration."""
    if dataset_name == 'math':
        return {
            'path': 'data/MATH_generated_annotations_with_nx_features.json',
            'feature_cols': [
                "frequency-score", "claim_index", "coherent_to_ancestors",
                "inference_gap_size", "has_missing_dependencies",
                "has_unnecessary_dependencies", "problem_relevance",
                "uses_problem_data", "linear_equations", "quadratic_equations",
                "polynomial_algebra", "rational_expressions", "exponents_logarithms",
                "inequalities", "sequences_series", "functions", "word_problems",
                "coordinate_geometry", "abstract_algebra", "complex_numbers",
                "nx_in_degree", "nx_out_degree", "nx_pagerank", "nx_betweenness",
                "nx_closeness", "nx_clustering", "nx_is_source", "nx_is_sink",
                "nx_reachability", "nx_depth_from_sources"
            ],
            'avg_claims': 7.27
        }
    elif dataset_name == 'felm':
        return {
            'path': 'data/felm_no_writing_with_nx_features.json',
            'feature_cols': [
                "frequency-score", "claim_index", "coherent_to_ancestors",
                "inference_gap_size", "nx_reachability", "nx_depth_from_sources",
                "nx_pagerank"
            ],
            'avg_claims': 4.0
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def train_model(dataset, train_idx, val_idx, noise_dict, hparams, alpha, device, loss_type='retention', n_features=None):
    """Train a model and return it."""
    if n_features is None:
        n_features = dataset.x[0]['features'].shape[1]
    model = LogisticClaimScorer(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    trainer = Trainer(model, optimizer, scheduler, hparams, loss_type=loss_type)
    trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=hparams['n_epochs'],
        alpha=alpha,
        cal_ratio=0.5,
        device=device,
        patience=hparams.get('patience', 10)
    )

    return trainer.model


def get_claim_scores(model, dataset, indices, device):
    """Get model scores for all claims in given indices."""
    model.eval()
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for idx in indices:
            features = torch.as_tensor(dataset.x[idx]['features'], device=device)
            scores = model(features).squeeze(-1).cpu().numpy()
            labels = dataset.y[idx].numpy()

            # Handle both scalar and array cases
            scores_list = np.atleast_1d(scores).tolist()
            labels_list = np.atleast_1d(labels).tolist()
            all_scores.extend(scores_list)
            all_labels.extend(labels_list)

    return np.array(all_scores), np.array(all_labels)


def get_frequency_scores(dataset, indices):
    """Get frequency scores (baseline) for all claims."""
    all_scores = []
    all_labels = []

    for idx in indices:
        question = dataset.raw_data['data'][idx]
        for claim in question['claims']:
            all_scores.append(claim.get('frequency-score', 0.5))
            all_labels.append(int(claim['manual_annotation']))

    return np.array(all_scores), np.array(all_labels)


def compute_threshold(scores, labels, alpha):
    """
    Compute the conformal threshold for given scores and alpha.

    For simplicity, we use a basic quantile-based threshold on the non-conformity scores.
    Higher score = more likely true, so threshold is (1-alpha) quantile.
    """
    # Non-conformity score: lower is better (more likely true)
    # We want to keep claims with score > threshold
    n = len(scores)
    q = np.ceil((n + 1) * (1 - alpha)) / n
    threshold = np.quantile(scores, 1 - q)
    return threshold


def analyze_score_distributions(dcf_scores, dcf_labels, baseline_scores, baseline_labels,
                                 alpha, output_dir):
    """Analyze and plot score distributions."""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. DCF Score Distribution
    ax = axes[0, 0]
    dcf_true = dcf_scores[dcf_labels == 1]
    dcf_false = dcf_scores[dcf_labels == 0]

    ax.hist(dcf_true, bins=30, alpha=0.7, label=f'True Claims (n={len(dcf_true)})', color='green', density=True)
    ax.hist(dcf_false, bins=30, alpha=0.7, label=f'False Claims (n={len(dcf_false)})', color='red', density=True)
    ax.axvline(np.median(dcf_true), color='green', linestyle='--', linewidth=2, label=f'True Median: {np.median(dcf_true):.3f}')
    ax.axvline(np.median(dcf_false), color='red', linestyle='--', linewidth=2, label=f'False Median: {np.median(dcf_false):.3f}')
    ax.set_xlabel('Score', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('DCF (Retention Loss) Score Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2. Baseline Score Distribution
    ax = axes[0, 1]
    base_true = baseline_scores[baseline_labels == 1]
    base_false = baseline_scores[baseline_labels == 0]

    ax.hist(base_true, bins=30, alpha=0.7, label=f'True Claims (n={len(base_true)})', color='green', density=True)
    ax.hist(base_false, bins=30, alpha=0.7, label=f'False Claims (n={len(base_false)})', color='red', density=True)
    ax.axvline(np.median(base_true), color='green', linestyle='--', linewidth=2, label=f'True Median: {np.median(base_true):.3f}')
    ax.axvline(np.median(base_false), color='red', linestyle='--', linewidth=2, label=f'False Median: {np.median(base_false):.3f}')
    ax.set_xlabel('Score', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Baseline (Frequency Score) Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 3. Score Separation Comparison (CDFs)
    ax = axes[1, 0]
    # Plot CDFs for true claims
    dcf_true_sorted = np.sort(dcf_true)
    base_true_sorted = np.sort(base_true)
    ax.plot(dcf_true_sorted, np.linspace(0, 1, len(dcf_true_sorted)),
            label='DCF True Claims', color='blue', linewidth=2)
    ax.plot(base_true_sorted, np.linspace(0, 1, len(base_true_sorted)),
            label='Baseline True Claims', color='orange', linewidth=2, linestyle='--')

    # Add threshold lines
    dcf_thresh = compute_threshold(dcf_scores, dcf_labels, alpha)
    base_thresh = compute_threshold(baseline_scores, baseline_labels, alpha)
    ax.axvline(dcf_thresh, color='blue', linestyle=':', linewidth=2, label=f'DCF τ: {dcf_thresh:.3f}')
    ax.axvline(base_thresh, color='orange', linestyle=':', linewidth=2, label=f'Base τ: {base_thresh:.3f}')

    ax.set_xlabel('Score', fontsize=12)
    ax.set_ylabel('CDF', fontsize=12)
    ax.set_title(f'True Claim Score CDFs (α={alpha})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 4. Headroom Analysis
    ax = axes[1, 1]
    # Headroom = how far true claims are above the threshold
    dcf_headroom = dcf_true - dcf_thresh
    base_headroom = base_true - base_thresh

    ax.hist(dcf_headroom, bins=30, alpha=0.7, label=f'DCF (mean={np.mean(dcf_headroom):.3f})', color='blue', density=True)
    ax.hist(base_headroom, bins=30, alpha=0.7, label=f'Baseline (mean={np.mean(base_headroom):.3f})', color='orange', density=True)
    ax.axvline(0, color='black', linestyle='-', linewidth=2, label='Threshold (τ)')
    ax.set_xlabel('Score - Threshold (Headroom)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Headroom: True Claims Above Threshold', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'score_distribution_alpha_{alpha:.2f}.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'score_distribution_alpha_{alpha:.2f}.pdf', bbox_inches='tight')
    plt.close()

    # Compute statistics
    stats = {
        'dcf': {
            'true_mean': float(np.mean(dcf_true)),
            'true_std': float(np.std(dcf_true)),
            'false_mean': float(np.mean(dcf_false)),
            'false_std': float(np.std(dcf_false)),
            'separation': float(np.mean(dcf_true) - np.mean(dcf_false)),
            'threshold': float(dcf_thresh),
            'true_above_thresh': float(np.mean(dcf_true > dcf_thresh)),
            'false_above_thresh': float(np.mean(dcf_false > dcf_thresh)),
            'headroom_mean': float(np.mean(dcf_headroom)),
            'headroom_std': float(np.std(dcf_headroom)),
        },
        'baseline': {
            'true_mean': float(np.mean(base_true)),
            'true_std': float(np.std(base_true)),
            'false_mean': float(np.mean(base_false)),
            'false_std': float(np.std(base_false)),
            'separation': float(np.mean(base_true) - np.mean(base_false)),
            'threshold': float(base_thresh),
            'true_above_thresh': float(np.mean(base_true > base_thresh)),
            'false_above_thresh': float(np.mean(base_false > base_thresh)),
            'headroom_mean': float(np.mean(base_headroom)),
            'headroom_std': float(np.std(base_headroom)),
        }
    }

    return stats


def analyze_threshold_dynamics(dataset, train_idx, val_idx, test_idx, noise_dict,
                                hparams, alphas, device, output_dir):
    """Analyze how thresholds change across alpha values for different methods."""

    results = {
        'dcf': {'thresholds': [], 'retention_rates': []},
        'baseline': {'thresholds': [], 'retention_rates': []},
    }

    # Get baseline scores (fixed)
    baseline_scores, baseline_labels = get_frequency_scores(dataset, test_idx)

    for alpha in tqdm(alphas, desc="Analyzing alphas"):
        # Train DCF model
        dcf_model = train_model(dataset, train_idx, val_idx, noise_dict, hparams, alpha, device, loss_type='retention')
        dcf_scores, dcf_labels = get_claim_scores(dcf_model, dataset, test_idx, device)

        # Compute thresholds
        dcf_thresh = compute_threshold(dcf_scores, dcf_labels, alpha)
        base_thresh = compute_threshold(baseline_scores, baseline_labels, alpha)

        # Compute retention rates for true claims
        dcf_retention = np.mean(dcf_scores[dcf_labels == 1] > dcf_thresh)
        base_retention = np.mean(baseline_scores[baseline_labels == 1] > base_thresh)

        results['dcf']['thresholds'].append(dcf_thresh)
        results['dcf']['retention_rates'].append(dcf_retention)
        results['baseline']['thresholds'].append(base_thresh)
        results['baseline']['retention_rates'].append(base_retention)

    # Plot threshold dynamics
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Threshold vs Alpha
    ax = axes[0]
    ax.plot(alphas, results['dcf']['thresholds'], 'o-', label='DCF', linewidth=2, markersize=8, color='#1f77b4')
    ax.plot(alphas, results['baseline']['thresholds'], 's--', label='Baseline (Freq)', linewidth=2, markersize=8, color='#ff7f0e')
    ax.set_xlabel('α (Miscoverage Level)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Threshold (τ)', fontsize=14, fontweight='bold')
    ax.set_title('Conformal Threshold vs α', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')

    # Retention Rate vs Alpha
    ax = axes[1]
    ax.plot(alphas, results['dcf']['retention_rates'], 'o-', label='DCF', linewidth=2, markersize=8, color='#1f77b4')
    ax.plot(alphas, results['baseline']['retention_rates'], 's--', label='Baseline (Freq)', linewidth=2, markersize=8, color='#ff7f0e')
    ax.plot(alphas, [1 - a for a in alphas], 'k--', label='Target (1-α)', linewidth=1)
    ax.set_xlabel('α (Miscoverage Level)', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Claim Retention Rate', fontsize=14, fontweight='bold')
    ax.set_title('True Claim Retention vs α', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_dir / 'threshold_dynamics.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'threshold_dynamics.pdf', bbox_inches='tight')
    plt.close()

    return results


def run_full_analysis(dataset_name, alphas, output_dir):
    """Run the full score distribution and threshold analysis."""

    config = get_dataset_config(dataset_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    print(f"\nLoading dataset: {config['path']}")
    dataset = Reasoning_Graph_Dataset(config['path'], config['feature_cols'])
    print(f"Loaded {len(dataset)} examples")

    # Hyperparameters
    hparams = {
        'C': 6.0,
        'beta_mix': 0.0,
        'temp': 1.0,
        'beta': 1.0,
        'gamma': 1.0,
        'lambda_': 1.0,
        'margin': 20.0,
        'lr': 0.01,
        'n_epochs': 50,  # Reduced for faster analysis
        'patience': 10,
        'violation_mode': 'exponential',
        'squash_temp': 0.8,
        'cutoff_temp': 0.01
    }

    # Set seed and split
    set_seed(42)
    train_idx, val_idx, test_idx = split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, seed=42)

    # Create noise dict
    noise_dict = {}
    for idx in list(train_idx) + list(val_idx) + list(test_idx):
        noise_dict[idx] = np.random.normal(0, 1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_stats = {}

    # Analyze for each alpha
    for alpha in alphas:
        print(f"\n{'='*60}")
        print(f"Analyzing α = {alpha}")
        print(f"{'='*60}")

        # Train DCF model
        print("Training DCF model...")
        dcf_model = train_model(dataset, train_idx, val_idx, noise_dict, hparams, alpha, device, loss_type='retention')

        # Get scores
        dcf_scores, dcf_labels = get_claim_scores(dcf_model, dataset, test_idx, device)
        baseline_scores, baseline_labels = get_frequency_scores(dataset, test_idx)

        # Analyze distributions
        stats = analyze_score_distributions(
            dcf_scores, dcf_labels,
            baseline_scores, baseline_labels,
            alpha, output_dir
        )
        all_stats[alpha] = stats

        # Print summary
        print(f"\n  DCF:")
        print(f"    True/False separation: {stats['dcf']['separation']:.4f}")
        print(f"    Threshold: {stats['dcf']['threshold']:.4f}")
        print(f"    True claims above τ: {stats['dcf']['true_above_thresh']:.1%}")
        print(f"    Headroom (mean): {stats['dcf']['headroom_mean']:.4f}")

        print(f"\n  Baseline:")
        print(f"    True/False separation: {stats['baseline']['separation']:.4f}")
        print(f"    Threshold: {stats['baseline']['threshold']:.4f}")
        print(f"    True claims above τ: {stats['baseline']['true_above_thresh']:.1%}")
        print(f"    Headroom (mean): {stats['baseline']['headroom_mean']:.4f}")

    # Threshold dynamics analysis (across all alphas)
    print(f"\n{'='*60}")
    print("Running threshold dynamics analysis...")
    print(f"{'='*60}")

    threshold_results = analyze_threshold_dynamics(
        dataset, train_idx, val_idx, test_idx, noise_dict,
        hparams, alphas, device, output_dir
    )

    # Save all results
    results = {
        'dataset': dataset_name,
        'alphas': alphas,
        'score_stats': {str(k): v for k, v in all_stats.items()},
        'threshold_dynamics': {
            'dcf_thresholds': threshold_results['dcf']['thresholds'],
            'baseline_thresholds': threshold_results['baseline']['thresholds'],
            'dcf_retention_rates': threshold_results['dcf']['retention_rates'],
            'baseline_retention_rates': threshold_results['baseline']['retention_rates'],
        }
    }

    with open(output_dir / 'analysis_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {output_dir}")
    return results


def print_summary(results):
    """Print a summary table of the analysis."""
    print("\n" + "="*80)
    print("SCORE DISTRIBUTION ANALYSIS SUMMARY")
    print("="*80)

    print(f"\n{'Alpha':>6} | {'DCF Sep':>8} | {'Base Sep':>8} | {'DCF τ':>8} | {'Base τ':>8} | {'DCF Head':>9} | {'Base Head':>9}")
    print("-"*80)

    for alpha_str, stats in results['score_stats'].items():
        alpha = float(alpha_str)
        dcf = stats['dcf']
        base = stats['baseline']

        print(f"{alpha:>6.2f} | {dcf['separation']:>8.4f} | {base['separation']:>8.4f} | "
              f"{dcf['threshold']:>8.4f} | {base['threshold']:>8.4f} | "
              f"{dcf['headroom_mean']:>9.4f} | {base['headroom_mean']:>9.4f}")

    print("="*80)

    # Additional table: False claim rejection rates
    print(f"\n{'Alpha':>6} | {'DCF True>τ':>10} | {'Base True>τ':>11} | {'DCF False>τ':>11} | {'Base False>τ':>12}")
    print("-"*70)

    for alpha_str, stats in results['score_stats'].items():
        alpha = float(alpha_str)
        dcf = stats['dcf']
        base = stats['baseline']

        print(f"{alpha:>6.2f} | {dcf['true_above_thresh']:>10.1%} | {base['true_above_thresh']:>11.1%} | "
              f"{dcf['false_above_thresh']:>11.1%} | {base['false_above_thresh']:>12.1%}")

    print("="*70)

    print("\nKey insights:")
    print("- 'Sep' = Mean(true scores) - Mean(false scores)")
    print("- 'τ' = Conformal threshold")
    print("- 'Head' = Average headroom of true claims above threshold")
    print("- 'True>τ' = Fraction of true claims above threshold (want high)")
    print("- 'False>τ' = Fraction of false claims above threshold (want low)")
    print("\nNOTE: This is CLAIM-level analysis. DCF optimizes GRAPH-level coherence.")
    print("The actual gains come from scores that work well with ancestor coherence,")
    print("not just claim-level thresholding. See graph coverage results for full picture.")


def main():
    parser = argparse.ArgumentParser(description='Score Distribution Analysis for DCF')
    parser.add_argument('--dataset', type=str, default='math', choices=['math', 'felm'],
                        help='Dataset to analyze')
    parser.add_argument('--output-dir', type=str, default='results/analysis/score_distributions',
                        help='Output directory')
    args = parser.parse_args()

    # Analyze at key alpha values
    alphas = [0.05, 0.10]  # Key alphas for quick analysis

    results = run_full_analysis(
        dataset_name=args.dataset,
        alphas=alphas,
        output_dir=args.output_dir
    )

    print_summary(results)
    print("\nDone!")


if __name__ == '__main__':
    main()
