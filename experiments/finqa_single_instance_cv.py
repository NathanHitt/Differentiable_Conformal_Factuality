#!/usr/bin/env python3
"""
Maximum training data experiment for FinQA with a single hyperparameter config.

This tests whether the learned model can beat baseline when using maximum
training data (90% train = 180 questions) instead of the usual 70% (140 questions).
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import numpy as np
import torch
from tqdm import tqdm

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.training import train_conformal_scorer, evaluate_hard_baseline
from src.utilities import set_seed


def single_instance_cv(
    dataset_path: str,
    feature_cols: list,
    hyperparams: dict,
    training_config: dict,
    alpha: float = 0.05,
    n_folds: int = 200,
    seed: int = 42
):
    """
    Leave-one-out CV: train on N-1 questions, test on 1.

    Args:
        dataset_path: Path to dataset
        feature_cols: List of feature column names
        hyperparams: Model hyperparameters (C, beta_mix, etc.)
        training_config: Training config (n_epochs, lr, etc.)
        alpha: Miscoverage level
        n_folds: Number of CV folds (default 200 for all questions)
        seed: Random seed

    Returns:
        dict with averaged results
    """
    set_seed(seed)

    # Load dataset
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    total_questions = len(dataset)

    print(f"Dataset: {total_questions} questions")
    print(f"Running {n_folds}-fold leave-one-out CV...")
    print(f"Features: {feature_cols}")
    print(f"Hyperparams: {hyperparams}")
    print(f"Alpha: {alpha}")
    print()

    all_results = []

    for fold in tqdm(range(min(n_folds, total_questions)), desc="CV Folds"):
        # Leave one out
        test_idx = fold
        train_idx = [i for i in range(total_questions) if i != test_idx]

        # Create noise dict
        noise_dict = {i: np.random.normal(0, 1) for i in range(total_questions)}

        # Train on 199, minimal validation
        try:
            model, metrics = train_conformal_scorer(
                dataset=dataset,
                hyperparams=hyperparams,
                verbose=False,
                alpha=alpha,
                seed=seed + fold,  # Different seed per fold
                **training_config
            )

            # Hard evaluation on the single test instance
            from src.hard.non_conformity import r_score, highest_risk_graph
            from src.utilities import compute_quantile

            # Inject learned scores
            model.eval()
            with torch.no_grad():
                for idx in train_idx + [test_idx]:
                    scores = model(dataset.x[idx]['features']).squeeze(-1).cpu().numpy()
                    scores_list = np.atleast_1d(scores).tolist()
                    for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                        claim['learned_scores'] = scores_list[claim_idx]

            # Calibration on train set
            cal_scores = [
                r_score(dataset.raw_data['data'][i], noise_dict[i], 'simult', 'graph',
                       beta=hyperparams.get('beta_mix', 0.0), score_type='learned_scores')
                for i in train_idx
            ]
            quantile = compute_quantile(cal_scores, alpha)

            # Test on held-out question
            question = dataset.raw_data['data'][test_idx]
            U_filt = highest_risk_graph(
                quantile, noise_dict[test_idx], question, 'simult',
                beta=hyperparams.get('beta_mix', 0.0), score_type='learned_scores'
            )

            # Compute metrics
            pred_subgraph = [0] * len(question['claims'])
            for i in U_filt:
                pred_subgraph[i] = 1

            coverage = 1.0 if pred_subgraph in question.get('graph_annotations', {}).get('y', []) else 0.0
            claims_retained = len(U_filt)

            correct_claims = {i for i, c in enumerate(question['claims'])
                            if int(c['manual_annotation']) == 1}
            precision = len(correct_claims & set(U_filt)) / len(U_filt) if U_filt else 0.0

            all_results.append({
                'fold': fold,
                'coverage': coverage,
                'claims_retained': claims_retained,
                'precision': precision
            })

            # Cleanup
            for idx in train_idx + [test_idx]:
                for claim in dataset.raw_data['data'][idx]['claims']:
                    claim.pop('learned_scores', None)

        except Exception as e:
            print(f"\nFold {fold} failed: {e}")
            continue

    # Aggregate results
    if not all_results:
        return None

    return {
        'coverage': np.mean([r['coverage'] for r in all_results]),
        'coverage_std': np.std([r['coverage'] for r in all_results]),
        'claims_retained': np.mean([r['claims_retained'] for r in all_results]),
        'claims_retained_std': np.std([r['claims_retained'] for r in all_results]),
        'precision': np.mean([r['precision'] for r in all_results]),
        'precision_std': np.std([r['precision'] for r in all_results]),
        'n_folds': len(all_results)
    }


if __name__ == '__main__':
    # Configuration
    dataset_path = 'data/finqa_with_rule_features.json'
    feature_cols = ['frequency-score', 'is_suspicious_op', 'composite_risk_score']
    alpha = 0.05

    hyperparams = {
        'C': 6.0,
        'beta_mix': 0.0,
        'temp': 0.5,
        'beta': 1,
        'gamma': 1,
        'lambda_': 0.8,
        'violation_mode': 'exponential',
        'squash_temp': 0.8,
        'cutoff_temp': 0.01,
    }

    training_config = {
        'n_epochs': 50,
        'lr': 0.015,
        'train_ratio': 0.90,  # 180 questions for training
        'val_ratio': 0.05,    # 10 questions for validation
        'cal_ratio': 0.7      # 126 calibration samples (vs 70 originally)
    }

    print("=" * 80)
    print("SINGLE-INSTANCE CROSS-VALIDATION FOR FINQA")
    print("=" * 80)
    print()

    # Run learned model
    learned_results = single_instance_cv(
        dataset_path, feature_cols, hyperparams, training_config,
        alpha=alpha, n_folds=200, seed=42
    )

    print("\n" + "=" * 80)
    print("LEARNED MODEL RESULTS")
    print("=" * 80)
    if learned_results:
        print(f"Coverage: {learned_results['coverage']:.3f} ± {learned_results['coverage_std']:.3f}")
        print(f"Claims retained: {learned_results['claims_retained']:.3f} ± {learned_results['claims_retained_std']:.3f}")
        print(f"Precision: {learned_results['precision']:.3f} ± {learned_results['precision_std']:.3f}")
        print(f"Folds completed: {learned_results['n_folds']}/200")
    else:
        print("All folds failed!")

    # Run baseline for comparison
    print("\n" + "=" * 80)
    print("BASELINE (frequency-score only)")
    print("=" * 80)

    baseline_results = evaluate_hard_baseline(
        data_path=dataset_path,
        alpha=alpha,
        score_type='frequency-score',
        seed=42,
        n_trials=100,
        beta=0.5
    )

    print(f"Coverage: {baseline_results['coverage']:.3f}")
    print(f"Claims retained: {baseline_results['avg_claims_retained']:.3f}")
    print(f"Precision: {baseline_results['precision']:.3f}")

    # Compare
    if learned_results:
        print("\n" + "=" * 80)
        print("COMPARISON")
        print("=" * 80)
        improvement = learned_results['claims_retained'] - baseline_results['avg_claims_retained']
        print(f"Claims retained improvement: {improvement:+.3f}")
        print(f"Learned beats baseline: {'YES ✓' if improvement > 0 else 'NO ✗'}")
