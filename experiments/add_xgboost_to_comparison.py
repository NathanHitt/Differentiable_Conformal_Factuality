"""
Script to add XGBoost results to existing comparison_results.json without re-running other methods.

Usage:
    python3.10 experiments/add_xgboost_to_comparison.py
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


def main():
    # Config paths
    config_path = "config/ablation/final_comparison.json"
    results_path = "results/ablation/final/comparison_results.json"

    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Load existing results
    with open(results_path, 'r') as f:
        results = json.load(f)

    # Load dataset
    print(f"Loading dataset: {config['dataset_path']}")
    dataset = Reasoning_Graph_Dataset(
        config['dataset_path'],
        config['feature_cols']
    )
    print(f"✓ Loaded {len(dataset)} examples")

    # Get XGBoost config
    xgb_config = config['methods']['xgboost_accuracy']
    n_folds = xgb_config.get('n_folds', 20)
    alphas = config['alphas']
    train_ratio = config['evaluation_protocol']['train_ratio']

    # Prepare XGBoost method config
    method_config = {
        'C': xgb_config['hyperparams']['C'],
        'feature_cols': config['feature_cols'],
        'dataset': dataset,
        'learning_config': xgb_config.get('learning_config', {})
    }

    # Run XGBoost evaluation
    print(f"\n{'=' * 80}")
    print("METHOD: xgboost_accuracy")
    print(f"{'=' * 80}")
    print(f"  Using {n_folds}-fold CV")

    xgb_results = []

    for alpha in alphas:
        print(f"\n  Alpha: {alpha}")

        for fold_idx in tqdm(range(n_folds), desc=f"  Folds ({n_folds})"):
            # Create fresh XGBoost method for each fold
            method = XGBoostAccuracy(method_config)

            # Split data using same methodology as other methods
            train_idx, val_idx, test_idx = split_dataset(
                dataset,
                train_ratio=train_ratio,
                val_ratio=1.0 - train_ratio,
                seed=42,
                fold_idx=fold_idx,
                n_folds=n_folds
            )

            # Combine train + val for training (same as boosted_independent)
            combined_train_idx = list(train_idx) + list(val_idx)

            # Prepare data splits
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

            # Create noise dict
            noise_dict = {}
            for i, idx in enumerate(combined_train_idx):
                noise_dict[idx] = noise_train[i]
            for i, idx in enumerate(val_idx):
                noise_dict[idx] = noise_cal[i]
            for i, idx in enumerate(test_idx):
                noise_dict[idx] = noise_test[i]

            try:
                # Calibrate
                threshold = method.calibrate(
                    X_cal, Y_cal, noise_cal, alpha,
                    X_train=X_train, Y_train=Y_train, noise_train=noise_train,
                    cal_indices=list(val_idx), noise_dict=noise_dict
                )

                # Predict
                predictions = method.predict(X_test, noise_test, threshold, alpha=alpha, test_indices=list(test_idx))

                # Evaluate
                metrics = method.evaluate(predictions, Y_test, test_indices=test_idx, dataset=dataset)
                metrics['alpha'] = alpha
                metrics['fold_idx'] = fold_idx

                xgb_results.append(metrics)

            except Exception as e:
                print(f"ERROR in xgboost_accuracy (alpha={alpha}, fold={fold_idx}): {e}")
                import traceback
                traceback.print_exc()

    # Add XGBoost results to existing results
    results['xgboost_accuracy'] = xgb_results

    # Save updated results
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved updated results: {results_path}")

    # Regenerate plots using comparison_runner
    print("\n" + "=" * 80)
    print("Regenerating plots...")
    print("=" * 80)

    from src.ablation.comparison_runner import ComparisonRunner
    runner = ComparisonRunner(config_path)
    runner.results = results
    runner.create_plots()

    print("\n✓ Done!")


if __name__ == "__main__":
    main()
