"""
Ablation Study: Retention Loss vs Accuracy Loss in DCF

This experiment compares:
1. DCF with retention loss (current default) - optimizes for true claim retention
2. DCF with accuracy loss (ablation) - optimizes for classification accuracy

Hypothesis: Accuracy loss achieves good coverage but worse retention because:
- Accuracy optimizes for score separation between true/false claims
- But separation alone doesn't guarantee efficient prediction set sizes
- Retention loss directly optimizes what we care about

Usage:
    python experiments/ablation_loss_type.py --dataset math
    python experiments/ablation_loss_type.py --dataset felm
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from src.training import Trainer, Metrics
from src.models import LogisticClaimScorer
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.utilities import set_seed, split_dataset, get_data_batch
from src.hard.conformal import HardConformalPredictor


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
            'avg_claims': 7.27  # for retention % (actual: 7.27)
        }
    elif dataset_name == 'felm':
        return {
            'path': 'data/felm_no_writing_with_nx_features.json',
            'feature_cols': [
                "frequency-score", "claim_index", "coherent_to_ancestors",
                "inference_gap_size", "nx_reachability", "nx_depth_from_sources",
                "nx_pagerank"
            ],
            'avg_claims': 4.0  # for retention % (actual: 3.99)
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def run_single_experiment(dataset, train_idx, val_idx, test_idx, noise_dict,
                          hparams, alpha, loss_type, device):
    """Run a single train/test experiment with given loss type."""

    # Create model
    n_features = len(dataset.feature_cols)
    model = LogisticClaimScorer(n_features).to(device)

    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams['lr'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    # Create trainer with specified loss type
    trainer = Trainer(model, optimizer, scheduler, hparams, loss_type=loss_type)

    # Train
    trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=hparams['n_epochs'],
        alpha=alpha,
        cal_ratio=0.5,
        device=device,
        patience=hparams.get('patience', 10)
    )

    # Evaluate on test set using hard predictions
    predictor = HardConformalPredictor(dataset, trainer.model, device=device)
    metrics = predictor.evaluate_hard(
        cal_indices=val_idx,
        test_indices=test_idx,
        noise_dict=noise_dict,
        alpha=alpha,
        hparams=hparams
    )

    return metrics


def run_ablation(dataset_name, alphas, n_folds=10, output_dir=None):
    """Run the full ablation study comparing retention vs accuracy loss."""

    config = get_dataset_config(dataset_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    print(f"\nLoading dataset: {config['path']}")
    dataset = Reasoning_Graph_Dataset(config['path'], config['feature_cols'])
    print(f"Loaded {len(dataset)} examples")

    # Hyperparameters (use proven good values)
    hparams = {
        'C': 6.0,
        'beta_mix': 0.0,
        'temp': 1.0,
        'beta': 1.0,
        'gamma': 1.0,
        'lambda_': 1.0,
        'margin': 20.0,
        'lr': 0.01,
        'n_epochs': 100,
        'patience': 10,
        'violation_mode': 'exponential',
        'squash_temp': 0.8,
        'cutoff_temp': 0.01
    }

    results = {
        'retention_loss': [],
        'accuracy_loss': []
    }

    for alpha in alphas:
        print(f"\n{'='*60}")
        print(f"Alpha: {alpha}")
        print(f"{'='*60}")

        retention_results = []
        accuracy_results = []

        for fold_idx in tqdm(range(n_folds), desc=f"Folds"):
            set_seed(42 + fold_idx)

            # Split dataset
            train_idx, val_idx, test_idx = split_dataset(
                dataset, train_ratio=0.7, val_ratio=0.15,
                seed=42, fold_idx=fold_idx, n_folds=n_folds
            )

            # Create noise dict
            noise_dict = {}
            for idx in list(train_idx) + list(val_idx) + list(test_idx):
                noise_dict[idx] = np.random.normal(0, 1)

            # Run with retention loss
            ret_metrics = run_single_experiment(
                dataset, train_idx, val_idx, test_idx, noise_dict,
                hparams, alpha, loss_type='retention', device=device
            )
            retention_results.append(ret_metrics)

            # Run with accuracy loss
            acc_metrics = run_single_experiment(
                dataset, train_idx, val_idx, test_idx, noise_dict,
                hparams, alpha, loss_type='accuracy', device=device
            )
            accuracy_results.append(acc_metrics)

        # Aggregate results
        results['retention_loss'].append({
            'alpha': alpha,
            'coverage': np.mean([r['hard_coverage'] for r in retention_results]),
            'coverage_std': np.std([r['hard_coverage'] for r in retention_results]),
            'avg_claims_retained': np.mean([r['hard_avg_claims_retained'] for r in retention_results]),
            'avg_claims_std': np.std([r['hard_avg_claims_retained'] for r in retention_results]),
            'precision': np.mean([r['hard_precision'] for r in retention_results]),
            'precision_std': np.std([r['hard_precision'] for r in retention_results]),
        })

        results['accuracy_loss'].append({
            'alpha': alpha,
            'coverage': np.mean([r['hard_coverage'] for r in accuracy_results]),
            'coverage_std': np.std([r['hard_coverage'] for r in accuracy_results]),
            'avg_claims_retained': np.mean([r['hard_avg_claims_retained'] for r in accuracy_results]),
            'avg_claims_std': np.std([r['hard_avg_claims_retained'] for r in accuracy_results]),
            'precision': np.mean([r['hard_precision'] for r in accuracy_results]),
            'precision_std': np.std([r['hard_precision'] for r in accuracy_results]),
        })

        # Print comparison
        ret = results['retention_loss'][-1]
        acc = results['accuracy_loss'][-1]
        print(f"\n  Retention Loss: Cov={ret['coverage']:.3f}, Claims={ret['avg_claims_retained']:.2f}")
        print(f"  Accuracy Loss:  Cov={acc['coverage']:.3f}, Claims={acc['avg_claims_retained']:.2f}")

    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results_path = output_dir / f'loss_type_ablation_{dataset_name}.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {results_path}")

    return results


def print_summary_table(results, avg_claims):
    """Print a summary comparison table."""
    print("\n" + "="*80)
    print("SUMMARY: Retention Loss vs Accuracy Loss")
    print("="*80)
    print(f"{'Alpha':>6} | {'Ret Cov':>8} | {'Ret %':>8} | {'Acc Cov':>8} | {'Acc %':>8} | {'Diff %':>8}")
    print("-"*80)

    for ret, acc in zip(results['retention_loss'], results['accuracy_loss']):
        alpha = ret['alpha']
        ret_cov = ret['coverage']
        ret_pct = (ret['avg_claims_retained'] / avg_claims) * 100
        acc_cov = acc['coverage']
        acc_pct = (acc['avg_claims_retained'] / avg_claims) * 100
        diff = ret_pct - acc_pct

        print(f"{alpha:>6.2f} | {ret_cov:>7.1%} | {ret_pct:>7.1f}% | {acc_cov:>7.1%} | {acc_pct:>7.1f}% | {diff:>+7.1f}%")

    print("="*80)


def main():
    parser = argparse.ArgumentParser(description='Ablation: Retention vs Accuracy Loss')
    parser.add_argument('--dataset', type=str, default='math', choices=['math', 'felm'],
                        help='Dataset to use')
    parser.add_argument('--n-folds', type=int, default=10,
                        help='Number of cross-validation folds')
    parser.add_argument('--output-dir', type=str, default='results/ablation/loss_type',
                        help='Output directory')
    args = parser.parse_args()

    alphas = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]

    results = run_ablation(
        dataset_name=args.dataset,
        alphas=alphas,
        n_folds=args.n_folds,
        output_dir=args.output_dir
    )

    config = get_dataset_config(args.dataset)
    print_summary_table(results, config['avg_claims'])

    print("\nDone!")


if __name__ == '__main__':
    main()
