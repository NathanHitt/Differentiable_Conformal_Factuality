"""
Measure TRUE vs FALSE Claim Separability

Evaluates how well learned models and baseline methods separate true from false claims
across different alpha levels using 20-fold cross-validation with optimized hyperparameters.

Usage:
    python3.10 experiments/measure_claim_separability.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from typing import Dict, List, Tuple

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer
from src.utilities import set_seed


def compute_separation(scores_true: np.ndarray, scores_false: np.ndarray) -> Dict[str, float]:
    """
    Compute separation metrics between TRUE and FALSE claim scores.

    Args:
        scores_true: Scores for TRUE claims
        scores_false: Scores for FALSE claims

    Returns:
        Dictionary with separation metrics
    """
    # Basic statistics
    mean_true = scores_true.mean()
    mean_false = scores_false.mean()
    std_true = scores_true.std()
    std_false = scores_false.std()

    # Primary separation metric: difference in means
    separation = mean_true - mean_false

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((std_true**2 + std_false**2) / 2)
    cohens_d = separation / pooled_std if pooled_std > 0 else 0.0

    # Overlap coefficient (smaller is better separation)
    # Approximate using normal distribution
    from scipy import stats
    overlap = 0.0
    if std_true > 0 and std_false > 0:
        # Compute overlap area between two normal distributions
        min_score = min(scores_true.min(), scores_false.min())
        max_score = max(scores_true.max(), scores_false.max())
        x = np.linspace(min_score, max_score, 1000)

        pdf_true = stats.norm.pdf(x, mean_true, std_true)
        pdf_false = stats.norm.pdf(x, mean_false, std_false)

        # Overlap is integral of minimum of two PDFs
        overlap = np.trapz(np.minimum(pdf_true, pdf_false), x)

    return {
        'mean_true': float(mean_true),
        'mean_false': float(mean_false),
        'std_true': float(std_true),
        'std_false': float(std_false),
        'separation': float(separation),
        'cohens_d': float(cohens_d),
        'overlap': float(overlap),
        'n_true': int(len(scores_true)),
        'n_false': int(len(scores_false))
    }


def evaluate_learned_model_fold(
    dataset: Reasoning_Graph_Dataset,
    fold_idx: int,
    alpha: float,
    hyperparams: Dict,
    n_folds: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Train and evaluate learned model on one fold.

    Returns:
        (scores_true, scores_false) arrays
    """
    n_total = len(dataset)
    fold_size = n_total // n_folds

    # Create fold split
    test_start = fold_idx * fold_size
    test_end = (fold_idx + 1) * fold_size if fold_idx < n_folds - 1 else n_total

    all_indices = list(range(n_total))
    test_idx = all_indices[test_start:test_end]
    train_val_idx = all_indices[:test_start] + all_indices[test_end:]

    # Split train/val from remaining
    np.random.seed(42 + fold_idx)
    np.random.shuffle(train_val_idx)
    n_train = int(0.8 * len(train_val_idx))
    train_idx = train_val_idx[:n_train]
    val_idx = train_val_idx[n_train:]

    # Create noise dict
    noise_dict = {i: np.random.uniform(-1, 1) for i in range(n_total)}

    # Get feature dimension
    sample_x, _ = dataset[0]
    input_dim = sample_x['features'].shape[1]

    # Train model
    model = LogisticClaimScorer(input_dim=input_dim)
    optimizer = optim.Adam(model.parameters(), lr=hyperparams.get('lr', 0.015))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    trainer = Trainer(model, optimizer, scheduler, hyperparams)
    device = torch.device('cpu')

    best_state, _ = trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=100, alpha=alpha, cal_ratio=hyperparams.get('cal_ratio', 0.5),
        device=device, patience=10
    )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Collect scores on test set
    scores_true = []
    scores_false = []

    with torch.no_grad():
        for idx in test_idx:
            x, y = dataset[idx]
            scores = model(x['features']).squeeze(-1).cpu().numpy()
            labels = y.cpu().numpy()

            for score, label in zip(np.atleast_1d(scores), np.atleast_1d(labels)):
                if label:
                    scores_true.append(score)
                else:
                    scores_false.append(score)

    return np.array(scores_true), np.array(scores_false)


def evaluate_baseline_trial(
    dataset: Reasoning_Graph_Dataset,
    trial_idx: int,
    beta_mix: float = 0.5,
    C: float = 6.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate baseline (frequency-score + descendant mixing) on one trial.

    Returns:
        (scores_true, scores_false) arrays
    """
    n_total = len(dataset)
    all_indices = list(range(n_total))

    # Random shuffle for this trial
    np.random.seed(1000 + trial_idx)
    np.random.shuffle(all_indices)

    scores_true = []
    scores_false = []

    for idx in all_indices:
        x, y = dataset[idx]
        question = dataset.raw_data['data'][idx]
        adj = x['adj']
        labels = y.cpu().numpy()
        n_claims = len(question['claims'])

        # Get base frequency scores
        base_scores = np.array([claim.get('frequency-score', 0.5) for claim in question['claims']])

        # Convert to risks
        base_risks = C - base_scores

        # Apply descendant mixing
        mixed_risks = base_risks.copy()
        for i in range(n_claims):
            desc_indices = np.where(adj[i, :] == 1)[0]
            if len(desc_indices) > 0:
                descendant_median = np.median(base_risks[desc_indices])
                mixed_risks[i] = (1 - beta_mix) * base_risks[i] + beta_mix * descendant_median

        # Convert back to scores
        mixed_scores = C - mixed_risks

        # Collect by label
        for score, label in zip(mixed_scores, labels):
            if label:
                scores_true.append(score)
            else:
                scores_false.append(score)

    return np.array(scores_true), np.array(scores_false)


def main():
    print("="*80)
    print("CLAIM SEPARABILITY MEASUREMENT")
    print("="*80)

    # Configuration
    dataset_path = 'data/MATH_generated_annotations_with_nx_features.json'
    config_path = 'config/optimization/hyperparam_search_math_all_graph.json'
    results_path = 'results/math/optimization_results_all_graph.json'
    output_dir = Path('results/separability_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print(f"\nLoading dataset: {dataset_path}")
    with open(config_path, 'r') as f:
        config = json.load(f)

    feature_cols = config.get('feature_cols', [])
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    print(f"✓ Loaded {len(dataset)} examples")

    # Load optimization results for hyperparameters
    print(f"\nLoading hyperparameters: {results_path}")
    with open(results_path, 'r') as f:
        opt_results = json.load(f)

    # Alphas to evaluate
    alphas = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
    n_folds = 20
    n_baseline_trials = 50

    results = {
        'alphas': alphas,
        'n_folds': n_folds,
        'n_baseline_trials': n_baseline_trials,
        'learned': {},
        'baseline': {}
    }

    # Evaluate baseline (same across all alphas)
    print(f"\n{'='*80}")
    print(f"EVALUATING BASELINE ({n_baseline_trials} trials)")
    print(f"{'='*80}")

    all_baseline_true = []
    all_baseline_false = []

    for trial in range(n_baseline_trials):
        if (trial + 1) % 10 == 0:
            print(f"  Trial {trial+1}/{n_baseline_trials}")

        scores_true, scores_false = evaluate_baseline_trial(dataset, trial)
        all_baseline_true.extend(scores_true)
        all_baseline_false.extend(scores_false)

    baseline_metrics = compute_separation(
        np.array(all_baseline_true),
        np.array(all_baseline_false)
    )

    print(f"\n  Baseline Separation Metrics:")
    print(f"    Separation (μ_true - μ_false): {baseline_metrics['separation']:.4f}")
    print(f"    Cohen's d: {baseline_metrics['cohens_d']:.4f}")
    print(f"    Overlap: {baseline_metrics['overlap']:.4f}")
    print(f"    n_true: {baseline_metrics['n_true']}, n_false: {baseline_metrics['n_false']}")

    results['baseline'] = baseline_metrics

    # Evaluate learned model for each alpha
    for alpha in alphas:
        print(f"\n{'='*80}")
        print(f"ALPHA = {alpha:.2f}")
        print(f"{'='*80}")

        # Get hyperparameters
        alpha_key = str(alpha)
        if alpha_key in opt_results['results']:
            hp = opt_results['results'][alpha_key]['hyperparams'].copy()
        else:
            hp = {}

        # Add defaults
        hp.setdefault('C', 6.0)
        hp.setdefault('beta_mix', 0.0)
        hp.setdefault('margin', 20.0)
        hp.setdefault('cal_ratio', 0.5)
        hp.setdefault('temp', 0.2)
        hp.setdefault('beta', 8.0)
        hp.setdefault('gamma', 1.0)
        hp.setdefault('lambda_', 1.0)
        hp.setdefault('violation_mode', 'exponential')
        hp.setdefault('squash_temp', 1.0)
        hp.setdefault('lr', 0.015)

        print(f"  Hyperparameters: temp={hp['temp']}, beta={hp['beta']}, lr={hp['lr']}")
        print(f"  Running {n_folds}-fold cross-validation...")

        # Collect scores across all folds
        all_learned_true = []
        all_learned_false = []

        for fold in range(n_folds):
            if (fold + 1) % 5 == 0:
                print(f"    Fold {fold+1}/{n_folds}")

            scores_true, scores_false = evaluate_learned_model_fold(
                dataset, fold, alpha, hp, n_folds
            )

            all_learned_true.extend(scores_true)
            all_learned_false.extend(scores_false)

        # Compute separation metrics
        learned_metrics = compute_separation(
            np.array(all_learned_true),
            np.array(all_learned_false)
        )

        print(f"\n  Learned Model Separation Metrics:")
        print(f"    Separation (μ_true - μ_false): {learned_metrics['separation']:.4f}")
        print(f"    Cohen's d: {learned_metrics['cohens_d']:.4f}")
        print(f"    Overlap: {learned_metrics['overlap']:.4f}")
        print(f"    n_true: {learned_metrics['n_true']}, n_false: {learned_metrics['n_false']}")

        # Compute improvement over baseline
        improvement = {
            'separation_improvement': learned_metrics['separation'] - baseline_metrics['separation'],
            'separation_ratio': learned_metrics['separation'] / baseline_metrics['separation'] if baseline_metrics['separation'] != 0 else float('inf'),
            'cohens_d_improvement': learned_metrics['cohens_d'] - baseline_metrics['cohens_d'],
            'overlap_reduction': baseline_metrics['overlap'] - learned_metrics['overlap']
        }

        print(f"\n  Improvement over Baseline:")
        print(f"    Separation improvement: {improvement['separation_improvement']:+.4f}")
        print(f"    Separation ratio: {improvement['separation_ratio']:.2f}x")
        print(f"    Cohen's d improvement: {improvement['cohens_d_improvement']:+.4f}")
        print(f"    Overlap reduction: {improvement['overlap_reduction']:+.4f}")

        results['learned'][alpha_key] = {
            'metrics': learned_metrics,
            'improvement': improvement,
            'hyperparams': {
                'temp': hp['temp'],
                'beta': hp['beta'],
                'gamma': hp['gamma'],
                'lambda_': hp['lambda_'],
                'lr': hp['lr']
            }
        }

    # Save results
    output_file = output_dir / 'separability_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"RESULTS SAVED")
    print(f"{'='*80}")
    print(f"  {output_file}")

    # Create summary
    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    print(f"\nBaseline Separation: {baseline_metrics['separation']:.4f}")
    print(f"\nLearned Model Performance:")
    print(f"{'Alpha':<8} {'Separation':<12} {'Ratio':<10} {'Cohen d':<10} {'Overlap':<10}")
    print(f"{'-'*60}")
    for alpha in alphas:
        alpha_key = str(alpha)
        metrics = results['learned'][alpha_key]['metrics']
        improvement = results['learned'][alpha_key]['improvement']
        print(f"{alpha:<8.2f} {metrics['separation']:<12.4f} {improvement['separation_ratio']:<10.2f} {metrics['cohens_d']:<10.4f} {metrics['overlap']:<10.4f}")

    print(f"\n✓ Analysis complete!")


if __name__ == '__main__':
    main()
