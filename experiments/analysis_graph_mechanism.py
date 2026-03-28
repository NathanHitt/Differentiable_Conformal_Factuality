"""
Graph-Level Mechanism Analysis for DCF

This script analyzes HOW DCF achieves better graph-level retention by examining:
1. How scores interact with ancestor coherence during prediction
2. Per-graph analysis of where DCF wins vs baseline
3. The relationship between graph structure and DCF advantage

Usage:
    python experiments/analysis_graph_mechanism.py --dataset felm
    python experiments/analysis_graph_mechanism.py --dataset math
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
from src.hard.non_conformity import r_score, highest_risk_graph
from src.hard.simult import simult_search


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


def train_dcf_model(dataset, train_idx, val_idx, noise_dict, hparams, alpha, device):
    """Train a DCF model."""
    n_features = dataset.x[0]['features'].shape[1]
    model = LogisticClaimScorer(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    trainer = Trainer(model, optimizer, scheduler, hparams, loss_type='retention')
    trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=hparams['n_epochs'],
        alpha=alpha,
        cal_ratio=0.5,
        device=device,
        patience=hparams.get('patience', 10)
    )
    return trainer.model


def inject_learned_scores(dataset, indices, model, device):
    """Inject learned scores into claims."""
    model.eval()
    with torch.no_grad():
        for idx in indices:
            features = torch.as_tensor(dataset.x[idx]['features'], device=device)
            scores = model(features).squeeze(-1).cpu().numpy()
            scores_list = np.atleast_1d(scores).tolist()
            for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                claim['learned_scores'] = scores_list[claim_idx]


def cleanup_learned_scores(dataset, indices):
    """Remove injected learned scores."""
    for idx in indices:
        for claim in dataset.raw_data['data'][idx]['claims']:
            claim.pop('learned_scores', None)


def get_graph_predictions(dataset, indices, noise_dict, threshold, score_type, beta=1.0):
    """
    Get graph-level predictions for each example.

    Returns list of dicts with:
    - prediction: list of claim indices in predicted set
    - n_claims: total claims in example
    - n_true: number of true claims
    - n_retained: number of claims retained
    - is_valid: whether prediction is in valid set
    - r_score: non-conformity score for this example
    """
    results = []

    for idx in indices:
        question = dataset.raw_data['data'][idx]
        noise = noise_dict[idx]

        # Get predicted subgraph using the threshold
        U_filt = highest_risk_graph(
            threshold, noise, question, 'simult',
            beta=beta, score_type=score_type
        )

        # Get claim labels
        labels = [int(c['manual_annotation']) for c in question['claims']]
        n_true = sum(labels)

        # Check if prediction is valid
        pred_subgraph = [0] * len(question['claims'])
        for i in U_filt:
            pred_subgraph[i] = 1
        is_valid = pred_subgraph in question.get('graph_annotations', {}).get('y', [])

        # Get non-conformity score
        score = r_score(question, noise, 'simult', 'graph',
                       score_type=score_type, beta=beta)

        # Count true claims retained
        true_retained = sum(1 for i in U_filt if labels[i] == 1)

        results.append({
            'idx': idx,
            'prediction': list(U_filt),
            'n_claims': len(question['claims']),
            'n_true': n_true,
            'n_retained': len(U_filt),
            'true_retained': true_retained,
            'is_valid': is_valid,
            'r_score': score,
            'labels': labels,
        })

    return results


def analyze_per_graph_differences(dcf_results, baseline_results, dataset):
    """
    Analyze where DCF wins/loses compared to baseline at the graph level.
    """
    analysis = {
        'dcf_wins': [],      # DCF valid, baseline invalid
        'baseline_wins': [], # Baseline valid, DCF invalid
        'both_valid': [],    # Both valid - compare retention
        'both_invalid': [],  # Both invalid
    }

    for dcf, base in zip(dcf_results, baseline_results):
        assert dcf['idx'] == base['idx']

        record = {
            'idx': dcf['idx'],
            'n_claims': dcf['n_claims'],
            'n_true': dcf['n_true'],
            'dcf_retained': dcf['n_retained'],
            'base_retained': base['n_retained'],
            'dcf_true_retained': dcf['true_retained'],
            'base_true_retained': base['true_retained'],
            'dcf_valid': dcf['is_valid'],
            'base_valid': base['is_valid'],
            'dcf_r_score': dcf['r_score'],
            'base_r_score': base['r_score'],
        }

        if dcf['is_valid'] and not base['is_valid']:
            analysis['dcf_wins'].append(record)
        elif base['is_valid'] and not dcf['is_valid']:
            analysis['baseline_wins'].append(record)
        elif dcf['is_valid'] and base['is_valid']:
            analysis['both_valid'].append(record)
        else:
            analysis['both_invalid'].append(record)

    return analysis


def compute_calibration_threshold(dataset, cal_indices, noise_dict, alpha, score_type, beta=1.0):
    """Compute the conformal calibration threshold."""
    cal_scores = []
    for idx in cal_indices:
        question = dataset.raw_data['data'][idx]
        score = r_score(question, noise_dict[idx], 'simult', 'graph',
                       score_type=score_type, beta=beta)
        cal_scores.append(score)

    threshold = compute_quantile(cal_scores, alpha)
    return threshold, cal_scores


def analyze_score_patterns(dcf_results, baseline_results, dataset, device):
    """
    Analyze patterns in how DCF and baseline scores differ.
    """
    patterns = {
        'dcf_scores': [],
        'baseline_scores': [],
        'dcf_ranks': [],      # Rank of each claim's score within its example
        'baseline_ranks': [],
        'labels': [],
        'graph_depths': [],   # Depth of claim in dependency graph
    }

    for dcf, base in zip(dcf_results, baseline_results):
        idx = dcf['idx']
        question = dataset.raw_data['data'][idx]

        for i, claim in enumerate(question['claims']):
            patterns['dcf_scores'].append(claim.get('learned_scores', 0))
            patterns['baseline_scores'].append(claim.get('frequency-score', 0))
            patterns['labels'].append(int(claim['manual_annotation']))

            # Compute depth from sources (if available)
            depth = claim.get('nx_depth_from_sources', 0)
            patterns['graph_depths'].append(depth)

    return patterns


def plot_mechanism_analysis(analysis, patterns, alpha, output_dir):
    """Generate mechanism analysis plots."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Validity breakdown pie chart
    ax = axes[0, 0]
    sizes = [len(analysis['dcf_wins']), len(analysis['baseline_wins']),
             len(analysis['both_valid']), len(analysis['both_invalid'])]
    labels = [f'DCF wins\n({sizes[0]})', f'Baseline wins\n({sizes[1]})',
              f'Both valid\n({sizes[2]})', f'Both invalid\n({sizes[3]})']
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#95a5a6']
    ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax.set_title(f'Graph-Level Validity Comparison (α={alpha})', fontsize=14, fontweight='bold')

    # 2. Retention comparison for both-valid cases
    ax = axes[0, 1]
    if analysis['both_valid']:
        dcf_ret = [r['dcf_true_retained'] for r in analysis['both_valid']]
        base_ret = [r['base_true_retained'] for r in analysis['both_valid']]

        ax.scatter(base_ret, dcf_ret, alpha=0.6, s=50)
        max_val = max(max(dcf_ret), max(base_ret)) + 1
        ax.plot([0, max_val], [0, max_val], 'k--', label='Equal retention')
        ax.set_xlabel('Baseline True Claims Retained', fontsize=12)
        ax.set_ylabel('DCF True Claims Retained', fontsize=12)
        ax.set_title('When Both Valid: True Claim Retention', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add summary stats
        dcf_better = sum(1 for d, b in zip(dcf_ret, base_ret) if d > b)
        base_better = sum(1 for d, b in zip(dcf_ret, base_ret) if b > d)
        equal = sum(1 for d, b in zip(dcf_ret, base_ret) if d == b)
        ax.text(0.05, 0.95, f'DCF better: {dcf_better}\nBaseline better: {base_better}\nEqual: {equal}',
                transform=ax.transAxes, verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    else:
        ax.text(0.5, 0.5, 'No cases where\nboth are valid', ha='center', va='center')

    # 3. Score distribution by label
    ax = axes[1, 0]
    dcf_true = [s for s, l in zip(patterns['dcf_scores'], patterns['labels']) if l == 1]
    dcf_false = [s for s, l in zip(patterns['dcf_scores'], patterns['labels']) if l == 0]
    base_true = [s for s, l in zip(patterns['baseline_scores'], patterns['labels']) if l == 1]
    base_false = [s for s, l in zip(patterns['baseline_scores'], patterns['labels']) if l == 0]

    positions = [1, 2, 4, 5]
    bp = ax.boxplot([dcf_true, dcf_false, base_true, base_false], positions=positions, widths=0.6,
                    patch_artist=True)  # Enable patch_artist for coloring
    ax.set_xticks([1.5, 4.5])
    ax.set_xticklabels(['DCF', 'Baseline'])
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Score Distributions by Claim Truth', fontsize=14, fontweight='bold')

    # Color the boxes
    colors = ['#2ecc71', '#e74c3c', '#2ecc71', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.legend([plt.Rectangle((0,0),1,1,fc='#2ecc71',alpha=0.5),
               plt.Rectangle((0,0),1,1,fc='#e74c3c',alpha=0.5)],
              ['True Claims', 'False Claims'], loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

    # 4. R-score comparison
    ax = axes[1, 1]
    dcf_r = [r['dcf_r_score'] for r in analysis['both_valid'] + analysis['dcf_wins'] + analysis['baseline_wins'] + analysis['both_invalid']]
    base_r = [r['base_r_score'] for r in analysis['both_valid'] + analysis['dcf_wins'] + analysis['baseline_wins'] + analysis['both_invalid']]

    # Filter out extreme values (1000 = invalid)
    valid_pairs = [(d, b) for d, b in zip(dcf_r, base_r) if d < 100 and b < 100]
    if valid_pairs:
        dcf_r_filt, base_r_filt = zip(*valid_pairs)
        ax.scatter(base_r_filt, dcf_r_filt, alpha=0.5, s=30)
        max_val = max(max(dcf_r_filt), max(base_r_filt)) * 1.1
        ax.plot([0, max_val], [0, max_val], 'k--', label='Equal r-score')
        ax.set_xlabel('Baseline r-score', fontsize=12)
        ax.set_ylabel('DCF r-score', fontsize=12)
        ax.set_title('Non-Conformity Scores (lower = easier)', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Count
        dcf_lower = sum(1 for d, b in valid_pairs if d < b)
        base_lower = sum(1 for d, b in valid_pairs if b < d)
        ax.text(0.05, 0.95, f'DCF lower: {dcf_lower}\nBaseline lower: {base_lower}',
                transform=ax.transAxes, verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_dir / f'mechanism_analysis_alpha_{alpha:.2f}.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'mechanism_analysis_alpha_{alpha:.2f}.pdf', bbox_inches='tight')
    plt.close()


def run_analysis(dataset_name, alphas, output_dir, n_folds=5):
    """Run the full graph-level mechanism analysis."""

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
        'n_epochs': 50,
        'patience': 10,
        'violation_mode': 'exponential',
        'squash_temp': 0.8,
        'cutoff_temp': 0.01
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for alpha in alphas:
        print(f"\n{'='*70}")
        print(f"Analyzing α = {alpha}")
        print(f"{'='*70}")

        # Aggregate across folds
        fold_analyses = []

        for fold_idx in tqdm(range(n_folds), desc="Folds"):
            set_seed(42 + fold_idx)

            # Split dataset
            train_idx, val_idx, test_idx = split_dataset(
                dataset, train_ratio=0.7, val_ratio=0.15,
                seed=42, fold_idx=fold_idx, n_folds=n_folds
            )

            # Create noise dict
            noise_dict = {}
            all_idx = list(train_idx) + list(val_idx) + list(test_idx)
            for idx in all_idx:
                noise_dict[idx] = np.random.normal(0, 1)

            # Train DCF model
            dcf_model = train_dcf_model(dataset, train_idx, val_idx, noise_dict, hparams, alpha, device)

            # Inject learned scores
            inject_learned_scores(dataset, all_idx, dcf_model, device)

            # Calibrate with DCF scores
            dcf_threshold, dcf_cal_scores = compute_calibration_threshold(
                dataset, list(val_idx), noise_dict, alpha, 'learned_scores', beta=hparams['beta']
            )

            # Calibrate with baseline scores
            base_threshold, base_cal_scores = compute_calibration_threshold(
                dataset, list(val_idx), noise_dict, alpha, 'frequency-score', beta=hparams['beta']
            )

            # Get predictions on test set
            dcf_results = get_graph_predictions(
                dataset, list(test_idx), noise_dict, dcf_threshold,
                'learned_scores', beta=hparams['beta']
            )

            baseline_results = get_graph_predictions(
                dataset, list(test_idx), noise_dict, base_threshold,
                'frequency-score', beta=hparams['beta']
            )

            # Analyze differences
            analysis = analyze_per_graph_differences(dcf_results, baseline_results, dataset)
            fold_analyses.append({
                'analysis': analysis,
                'dcf_threshold': dcf_threshold,
                'base_threshold': base_threshold,
                'dcf_results': dcf_results,
                'baseline_results': baseline_results,
            })

            # Cleanup
            cleanup_learned_scores(dataset, all_idx)

        # Aggregate results
        total_dcf_wins = sum(len(f['analysis']['dcf_wins']) for f in fold_analyses)
        total_base_wins = sum(len(f['analysis']['baseline_wins']) for f in fold_analyses)
        total_both_valid = sum(len(f['analysis']['both_valid']) for f in fold_analyses)
        total_both_invalid = sum(len(f['analysis']['both_invalid']) for f in fold_analyses)
        total = total_dcf_wins + total_base_wins + total_both_valid + total_both_invalid

        # Compute coverage
        dcf_coverage = (total_dcf_wins + total_both_valid) / total if total > 0 else 0
        base_coverage = (total_base_wins + total_both_valid) / total if total > 0 else 0

        # Compute retention for both-valid cases
        all_both_valid = []
        for f in fold_analyses:
            all_both_valid.extend(f['analysis']['both_valid'])

        if all_both_valid:
            dcf_retention_bv = np.mean([r['dcf_true_retained'] for r in all_both_valid])
            base_retention_bv = np.mean([r['base_true_retained'] for r in all_both_valid])
        else:
            dcf_retention_bv = base_retention_bv = 0

        print(f"\n  Summary (aggregated over {n_folds} folds):")
        print(f"    DCF wins (valid when baseline invalid):  {total_dcf_wins} ({100*total_dcf_wins/total:.1f}%)")
        print(f"    Baseline wins:                           {total_base_wins} ({100*total_base_wins/total:.1f}%)")
        print(f"    Both valid:                              {total_both_valid} ({100*total_both_valid/total:.1f}%)")
        print(f"    Both invalid:                            {total_both_invalid} ({100*total_both_invalid/total:.1f}%)")
        print(f"\n    DCF coverage:      {dcf_coverage:.1%}")
        print(f"    Baseline coverage: {base_coverage:.1%}")
        print(f"    Target coverage:   {1-alpha:.1%}")

        if all_both_valid:
            print(f"\n    When both valid - avg true claims retained:")
            print(f"      DCF:      {dcf_retention_bv:.2f}")
            print(f"      Baseline: {base_retention_bv:.2f}")

        all_results[alpha] = {
            'dcf_wins': total_dcf_wins,
            'baseline_wins': total_base_wins,
            'both_valid': total_both_valid,
            'both_invalid': total_both_invalid,
            'dcf_coverage': dcf_coverage,
            'base_coverage': base_coverage,
            'dcf_retention_both_valid': dcf_retention_bv,
            'base_retention_both_valid': base_retention_bv,
        }

        # Generate plot for last fold (representative)
        last_fold = fold_analyses[-1]
        patterns = analyze_score_patterns(
            last_fold['dcf_results'], last_fold['baseline_results'], dataset, device
        )
        plot_mechanism_analysis(last_fold['analysis'], patterns, alpha, output_dir)

    # Save results
    with open(output_dir / 'mechanism_analysis_results.json', 'w') as f:
        json.dump({str(k): v for k, v in all_results.items()}, f, indent=2)

    print(f"\n✓ Results saved to {output_dir}")
    return all_results


def print_summary_table(results):
    """Print summary table."""
    print("\n" + "="*90)
    print("GRAPH-LEVEL MECHANISM ANALYSIS SUMMARY")
    print("="*90)
    print(f"{'Alpha':>6} | {'DCF Wins':>9} | {'Base Wins':>10} | {'Both Valid':>11} | {'DCF Cov':>8} | {'Base Cov':>9}")
    print("-"*90)

    for alpha_str, stats in results.items():
        alpha = float(alpha_str)
        total = stats['dcf_wins'] + stats['baseline_wins'] + stats['both_valid'] + stats['both_invalid']

        print(f"{alpha:>6.2f} | {stats['dcf_wins']:>9} | {stats['baseline_wins']:>10} | "
              f"{stats['both_valid']:>11} | {stats['dcf_coverage']:>7.1%} | {stats['base_coverage']:>8.1%}")

    print("="*90)
    print("\nKey insight: 'DCF Wins' = cases where DCF produces valid prediction but baseline doesn't.")
    print("This shows DCF learns scores that enable finding valid coherent subgraphs more often.")


def main():
    parser = argparse.ArgumentParser(description='Graph-Level Mechanism Analysis')
    parser.add_argument('--dataset', type=str, default='felm', choices=['math', 'felm'])
    parser.add_argument('--output-dir', type=str, default='results/analysis/graph_mechanism')
    parser.add_argument('--n-folds', type=int, default=5, help='Number of cross-validation folds')
    args = parser.parse_args()

    alphas = [0.05, 0.10]

    results = run_analysis(
        dataset_name=args.dataset,
        alphas=alphas,
        output_dir=args.output_dir,
        n_folds=args.n_folds
    )

    print_summary_table(results)
    print("\nDone!")


if __name__ == '__main__':
    main()
