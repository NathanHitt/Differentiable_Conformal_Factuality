#!/usr/bin/env python3
"""
Add XGBoost baseline to existing ablation results without rerunning other baselines.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import numpy as np
from tqdm import tqdm
import random

from src.utilities import compute_quantile, generate_kfold_splits

# XGBoost feature columns for MATH
MATH_FEATURE_COLS = [
    'frequency-score',
    'claim_index',
    'coherent_to_ancestors',
    'inference_gap_size',
    'has_missing_dependencies',
    'has_unnecessary_dependencies',
    'problem_relevance',
    'uses_problem_data',
    'nx_in_degree',
    'nx_out_degree',
    'nx_pagerank',
    'nx_betweenness',
    'nx_closeness',
    'nx_clustering',
    'nx_is_source',
    'nx_is_sink',
    'nx_reachability',
    'nx_depth_from_sources',
]

# XGBoost feature columns for FELM (different domain-specific features)
FELM_FEATURE_COLS = [
    'frequency-score',
    'claim_index',
    'coherent_to_ancestors',
    'inference_gap_size',
    'has_missing_dependencies',
    'has_unnecessary_dependencies',
    'problem_relevance',
    'uses_problem_data',
    'requires_scientific_knowledge',
    'cites_specific_facts',
    'makes_causal_claim',
    'quantitative_claim',
    'domain_science',
    'domain_reasoning',
    'nx_in_degree',
    'nx_out_degree',
    'nx_pagerank',
    'nx_betweenness',
    'nx_closeness',
    'nx_clustering',
    'nx_is_source',
    'nx_is_sink',
    'nx_reachability',
    'nx_depth_from_sources',
]


def evaluate_xgboost_baseline(
    data_path: str,
    alpha: float,
    feature_cols: list,
    n_folds: int = 20,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15
) -> dict:
    """
    Evaluate XGBoost classifier with post-hoc conformal calibration.
    """
    import xgboost as xgb

    with open(data_path, "r") as f:
        data = json.load(f)
    questions = data.get("data", data) if isinstance(data, dict) else data

    random.seed(seed)
    np.random.seed(seed)

    # Generate K-fold splits
    fold_assignments = generate_kfold_splits(len(questions), n_folds=n_folds, seed=seed)

    all_coverage = []
    all_total_retained = []

    for fold in tqdm(range(n_folds), desc=f"  XGBoost folds (α={alpha})"):
        test_idx = fold_assignments[fold]

        remaining = [i for i in range(len(questions)) if i not in test_idx]
        train_end = int(len(remaining) * train_ratio / (train_ratio + val_ratio))
        train_idx = remaining[:train_end]
        cal_idx = remaining[train_end:]

        # Extract features and labels for training
        X_train, y_train = [], []
        for idx in train_idx:
            for claim in questions[idx]['claims']:
                features = []
                for col in feature_cols:
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value) if value is not None else 0.0)
                X_train.append(features)
                # Handle both string "1" and int 1 formats
                label = claim.get("manual_annotation", 0)
                if isinstance(label, str):
                    label = int(label == "1")
                y_train.append(int(label))

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        # Train XGBoost classifier
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            max_depth=6,
            learning_rate=0.1,
            n_estimators=100,
            random_state=seed + fold,
            verbosity=0
        )
        model.fit(X_train, y_train)

        # Calibration scores
        cal_scores = []
        for idx in cal_idx:
            for claim in questions[idx]['claims']:
                features = []
                for col in feature_cols:
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value) if value is not None else 0.0)

                X = np.array([features])
                prob_correct = model.predict_proba(X)[0, 1]
                label = claim.get("manual_annotation", 0)
                if isinstance(label, str):
                    label = int(label == "1")

                if label == 1:
                    nonconf = 1 - prob_correct
                else:
                    nonconf = prob_correct
                cal_scores.append(nonconf)

        quantile = compute_quantile(cal_scores, alpha)

        # Predict on test set
        for test_i in test_idx:
            question = questions[test_i]
            prediction_set = []

            for claim_i, claim in enumerate(question['claims']):
                features = []
                for col in feature_cols:
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value) if value is not None else 0.0)

                X = np.array([features])
                prob_correct = model.predict_proba(X)[0, 1]

                nonconf = 1 - prob_correct
                if nonconf <= quantile:
                    prediction_set.append(claim_i)

            pred_subgraph = [0] * len(question['claims'])
            for i in prediction_set:
                pred_subgraph[i] = 1

            covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
            all_coverage.append(1.0 if covered else 0.0)
            all_total_retained.append(len(prediction_set))

    return {
        'coverage': np.mean(all_coverage),
        'coverage_std': np.std(all_coverage),
        'avg_claims_retained': np.mean(all_total_retained),
        'set_size_std': np.std(all_total_retained),
        'beta_mix': 'N/A (XGBoost)'
    }


def add_xgboost_to_results(
    data_path: str,
    existing_results_path: str,
    feature_cols: list,
    learned_results_path: str = None
):
    """Add XGBoost results to existing ablation results."""

    # Load existing results
    with open(existing_results_path, 'r') as f:
        results = json.load(f)

    # Load learned model results if provided
    learned_data = None
    if learned_results_path and Path(learned_results_path).exists():
        with open(learned_results_path, 'r') as f:
            learned_data = json.load(f)

    alphas = sorted([float(k) for k in results.keys()])

    print(f"Adding XGBoost baseline to {existing_results_path}")
    print(f"Alphas: {alphas}")

    for alpha in alphas:
        alpha_key = str(alpha)
        print(f"\n{'='*60}")
        print(f"Alpha = {alpha}")
        print(f"{'='*60}")

        # Add learned model results if available and not already present
        if learned_data and 'Learned Model' not in results[alpha_key]['methods']:
            if alpha_key in learned_data.get('results', {}):
                learned = learned_data['results'][alpha_key]['learned']
                results[alpha_key]['methods']['Learned Model'] = {
                    'coverage': learned['coverage'],
                    'coverage_std': learned.get('coverage_std', 0.0),
                    'avg_claims_retained': learned['avg_claims_retained'],
                    'set_size_std': learned.get('avg_claims_retained_std', 0.0),
                    'beta_mix': learned_data['results'][alpha_key].get('hyperparams', {}).get('beta_mix', 0.0)
                }
                print(f"  Added Learned Model: coverage={learned['coverage']:.3f}, claims={learned['avg_claims_retained']:.2f}")

        # Run XGBoost evaluation
        xgb_results = evaluate_xgboost_baseline(
            data_path, alpha, feature_cols, n_folds=20, seed=42,
            train_ratio=0.7, val_ratio=0.15
        )
        results[alpha_key]['methods']['XGBoost (Accuracy)'] = xgb_results
        print(f"  XGBoost: coverage={xgb_results['coverage']:.3f}, claims={xgb_results['avg_claims_retained']:.2f}")

    # Save updated results
    with open(existing_results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Updated results saved to {existing_results_path}")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Add XGBoost baseline to existing ablation results')
    parser.add_argument('--dataset', type=str, choices=['math', 'felm', 'both'], default='both',
                       help='Which dataset(s) to process')
    args = parser.parse_args()

    if args.dataset in ['math', 'both']:
        print("\n" + "="*80)
        print("MATH DATASET")
        print("="*80)
        add_xgboost_to_results(
            data_path='data/MATH_generated_annotations_with_nx_features.json',
            existing_results_path='results/ablation/math_baselines/ablation_results.json',
            feature_cols=MATH_FEATURE_COLS,
            learned_results_path='results/math_best_optimization_results.json'
        )

    if args.dataset in ['felm', 'both']:
        print("\n" + "="*80)
        print("FELM DATASET")
        print("="*80)
        add_xgboost_to_results(
            data_path='data/felm_no_writing_with_nx_features.json',
            existing_results_path='results/ablation/felm_baselines/ablation_results.json',
            feature_cols=FELM_FEATURE_COLS,
            learned_results_path='results/felm_best_optimization_results.json'
        )

    print("\n" + "="*80)
    print("DONE! Now run the ablation scripts with --replot to update plots")
    print("="*80)
