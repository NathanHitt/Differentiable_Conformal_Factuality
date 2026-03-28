"""
Script to add XGBoost results to FELM comparison and regenerate plots.
Uses precomputed results for DCF and hard_baseline, only runs XGBoost fresh.

Usage:
    python3.10 experiments/add_xgboost_to_comparison_felm.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from src.ablation.methods import XGBoostAccuracy
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.utilities import split_dataset, compute_quantile


def load_precomputed_results(hyperparams_path, alphas, dataset, method_type='learned'):
    """Load precomputed results from hyperparameter tuning."""
    with open(hyperparams_path, 'r') as f:
        data = json.load(f)

    results_key = 'learned' if method_type == 'learned' else 'baseline'

    # Compute average number of claims per example
    avg_claims_per_example = sum(len(ex['claims']) for ex in dataset.raw_data['data']) / len(dataset.raw_data['data'])
    avg_true_claims_per_example = sum(
        sum(1 for c in ex['claims'] if int(c['manual_annotation']) == 1)
        for ex in dataset.raw_data['data']
    ) / len(dataset.raw_data['data'])

    results = []
    for alpha in alphas:
        alpha_str = str(alpha)
        if alpha_str not in data['results']:
            print(f"  WARNING: No precomputed results for alpha={alpha}, skipping")
            continue

        alpha_data = data['results'][alpha_str][results_key]

        # Convert avg_claims_retained from absolute count to fraction
        avg_claims_absolute = alpha_data['avg_claims_retained']
        avg_retention_fraction = avg_claims_absolute / avg_claims_per_example

        # Compute true_retention from precision
        precision = alpha_data.get('precision', 0.0)
        true_claims_retained = precision * avg_claims_absolute
        true_retention = true_claims_retained / avg_true_claims_per_example if avg_true_claims_per_example > 0 else 0.0

        result = {
            'alpha': alpha,
            'seed': -1,
            'coverage': alpha_data['coverage'],
            'marginal_coverage': alpha_data.get('marginal_coverage', 0.0),
            'avg_retention': avg_retention_fraction,
            'true_retention': true_retention,
            'n_examples': -1,
        }
        results.append(result)

    return results


def main():
    # Config paths
    config_path = "config/ablation/final_comparison_felm.json"
    output_dir = Path("results/ablation/final_felm")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Load dataset
    print(f"Loading dataset: {config['dataset_path']}")
    dataset = Reasoning_Graph_Dataset(
        config['dataset_path'],
        config['feature_cols']
    )
    print(f"✓ Loaded {len(dataset)} examples")

    alphas = config['alphas']

    # Initialize results dict
    results = {
        'differentiable_coherent': [],
        'hard_baseline': [],
        'hashimoto_independent': [],
        'boosted_independent': [],
        'xgboost_accuracy': []
    }

    # Load precomputed results for DCF and hard_baseline
    hyperparams_path = config['methods']['differentiable_coherent']['hyperparams_path']
    print(f"\nLoading precomputed results from: {hyperparams_path}")

    results['differentiable_coherent'] = load_precomputed_results(
        hyperparams_path, alphas, dataset, 'learned'
    )
    print(f"✓ Loaded {len(results['differentiable_coherent'])} DCF results")

    results['hard_baseline'] = load_precomputed_results(
        hyperparams_path, alphas, dataset, 'baseline'
    )
    print(f"✓ Loaded {len(results['hard_baseline'])} hard_baseline results")

    # Check if we have existing results for hashimoto and boosted
    existing_results_path = output_dir / "comparison_results.json"
    if existing_results_path.exists():
        print(f"\nLoading existing results from: {existing_results_path}")
        with open(existing_results_path, 'r') as f:
            existing = json.load(f)

        if 'hashimoto_independent' in existing and len(existing['hashimoto_independent']) > 0:
            results['hashimoto_independent'] = existing['hashimoto_independent']
            print(f"✓ Loaded {len(results['hashimoto_independent'])} hashimoto results")

        if 'boosted_independent' in existing and len(existing['boosted_independent']) > 0:
            results['boosted_independent'] = existing['boosted_independent']
            print(f"✓ Loaded {len(results['boosted_independent'])} boosted results")

        if 'xgboost_accuracy' in existing and len(existing['xgboost_accuracy']) > 0:
            results['xgboost_accuracy'] = existing['xgboost_accuracy']
            print(f"✓ Loaded {len(results['xgboost_accuracy'])} xgboost results")

    # Run XGBoost if not already cached
    if len(results['xgboost_accuracy']) == 0:
        print(f"\n{'=' * 80}")
        print("Running XGBoost evaluation...")
        print(f"{'=' * 80}")

        xgb_config = config['methods']['xgboost_accuracy']
        n_folds = xgb_config.get('n_folds', 20)
        train_ratio = config['evaluation_protocol']['train_ratio']

        method_config = {
            'C': xgb_config['hyperparams']['C'],
            'feature_cols': config['feature_cols'],
            'dataset': dataset,
            'learning_config': xgb_config.get('learning_config', {})
        }

        for alpha in alphas:
            print(f"\n  Alpha: {alpha}")

            for fold_idx in tqdm(range(n_folds), desc=f"  Folds"):
                method = XGBoostAccuracy(method_config)

                train_idx, val_idx, test_idx = split_dataset(
                    dataset,
                    train_ratio=train_ratio,
                    val_ratio=1.0 - train_ratio,
                    seed=42,
                    fold_idx=fold_idx,
                    n_folds=n_folds
                )

                combined_train_idx = list(train_idx) + list(val_idx)

                X_train, Y_train, noise_train = [], [], []
                for idx in combined_train_idx:
                    example, labels = dataset[idx]
                    X_train.append(example)
                    Y_train.append(labels)
                noise_train = np.random.normal(0, 1, len(combined_train_idx)).tolist()

                X_cal, Y_cal, noise_cal = [], [], []
                for idx in val_idx:
                    example, labels = dataset[idx]
                    X_cal.append(example)
                    Y_cal.append(labels)
                noise_cal = np.random.normal(0, 1, len(val_idx)).tolist()

                X_test, Y_test, noise_test = [], [], []
                for idx in test_idx:
                    example, labels = dataset[idx]
                    X_test.append(example)
                    Y_test.append(labels)
                noise_test = np.random.normal(0, 1, len(test_idx)).tolist()

                noise_dict = {}
                for i, idx in enumerate(combined_train_idx):
                    noise_dict[idx] = noise_train[i]
                for i, idx in enumerate(val_idx):
                    noise_dict[idx] = noise_cal[i]
                for i, idx in enumerate(test_idx):
                    noise_dict[idx] = noise_test[i]

                try:
                    threshold = method.calibrate(
                        X_cal, Y_cal, noise_cal, alpha,
                        X_train=X_train, Y_train=Y_train, noise_train=noise_train,
                        cal_indices=list(val_idx), noise_dict=noise_dict
                    )

                    predictions = method.predict(X_test, noise_test, threshold, alpha=alpha, test_indices=list(test_idx))
                    metrics = method.evaluate(predictions, Y_test, test_indices=test_idx, dataset=dataset)
                    metrics['alpha'] = alpha
                    metrics['fold_idx'] = fold_idx

                    results['xgboost_accuracy'].append(metrics)

                except Exception as e:
                    print(f"ERROR: {e}")

    # Save results
    with open(output_dir / 'comparison_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved results to {output_dir / 'comparison_results.json'}")

    # Generate plots
    print("\nGenerating plots...")
    from src.ablation.comparison_runner import ComparisonRunner
    runner = ComparisonRunner(config_path)
    runner.results = results
    runner.create_plots()

    print("\n✓ Done!")


if __name__ == "__main__":
    main()
