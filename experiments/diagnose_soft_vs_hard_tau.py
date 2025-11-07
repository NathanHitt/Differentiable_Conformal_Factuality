"""
Diagnose why soft tau diverges from hard tau at low alpha.

This script compares the hard and soft pipelines step-by-step to identify
where the tau values diverge.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer
from src.differentiable_conformal_factuality import (
    calibrate, compute_nonconformity_score, soft_quantile
)
from src.hard.non_conformity import r_score
from src.utilities import compute_quantile


def train_model_once(dataset, hp, alpha, seed=42):
    """Train model once and return model + calibration data."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Get feature dimension
    sample_x, sample_y = dataset[0]
    input_dim = sample_x['features'].shape[1]

    # Create model
    model = LogisticClaimScorer(input_dim=input_dim)

    # Setup training
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.get('lr', 0.01))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=False
    )
    trainer = Trainer(model, optimizer, scheduler, hp)

    # Split data
    n = len(dataset)
    indices = np.arange(n)
    np.random.shuffle(indices)

    n_train = int(0.6 * n)
    n_val = int(0.2 * n)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    cal_idx = indices[n_train+n_val:]

    # Create noise dict
    noise_dict = {i: np.random.uniform(-1, 1) for i in range(n)}

    # Train
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal_ratio = hp.get('cal_ratio', 0.5)

    best_state, _ = trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=150, alpha=alpha, cal_ratio=cal_ratio,
        device=device, patience=20
    )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, cal_idx, dataset, noise_dict


def diagnose_single_alpha(dataset, hp, alpha, seed=42):
    """
    Diagnose tau divergence for a single alpha value.

    Compares:
    1. Hard nonconformity scores vs soft nonconformity scores
    2. Hard quantile vs soft quantile on same scores
    3. Hard quantile vs soft quantile on different scores
    """
    print(f"\n{'='*80}")
    print(f"DIAGNOSING ALPHA = {alpha:.3f}")
    print(f"{'='*80}")

    # Train model
    print("\nTraining model...")
    model, cal_idx, dataset, noise_dict = train_model_once(dataset, hp, alpha, seed)
    print(f"✓ Model trained (cal_size={len(cal_idx)})")

    # Inject learned scores into dataset
    model.eval()
    with torch.no_grad():
        for idx in cal_idx:
            scores = model(dataset.x[idx]['features']).squeeze(-1).cpu().numpy()
            scores_list = np.atleast_1d(scores).tolist()
            for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                claim['learned_scores'] = scores_list[claim_idx]

    # ========================================================================
    # STEP 1: Compute nonconformity scores using HARD pipeline
    # ========================================================================
    print("\n" + "-"*80)
    print("STEP 1: Computing HARD nonconformity scores (r_score)")
    print("-"*80)

    hard_scores = []
    for idx in cal_idx:
        score = r_score(
            dataset.raw_data['data'][idx],
            noise_dict[idx],
            'simult',
            'graph',
            beta=hp.get('beta_mix', 0.0),
            score_type='learned_scores'
        )
        hard_scores.append(score)

    hard_scores = np.array(hard_scores)
    print(f"Hard scores: n={len(hard_scores)}")
    print(f"  Range: [{hard_scores.min():.4f}, {hard_scores.max():.4f}]")
    print(f"  Mean: {hard_scores.mean():.4f}, Std: {hard_scores.std():.4f}")
    print(f"  Scores: {hard_scores[:5]}...")

    # ========================================================================
    # STEP 2: Compute nonconformity scores using SOFT pipeline
    # ========================================================================
    print("\n" + "-"*80)
    print("STEP 2: Computing SOFT nonconformity scores (compute_nonconformity_score)")
    print("-"*80)

    soft_scores = []
    X_cal = []
    Y_cal = []
    noise_cal = []

    for idx in cal_idx:
        x, y = dataset[idx]
        X_cal.append(x)
        Y_cal.append(y)
        noise_cal.append(noise_dict[idx])

        score = compute_nonconformity_score(
            x, y, noise_dict[idx], model,
            C=hp.get('C', 6.0),
            beta_mix=hp.get('beta_mix', 0.0),
            margin=hp.get('margin', 20.0),
            temp=hp.get('temp', 0.2),
            beta=hp.get('beta', 8.0),
            gamma=hp.get('gamma', 1.0),
            lambda_=hp.get('lambda_', 1.0),
            violation_mode=hp.get('violation_mode', 'minmax'),
            squash_temp=hp.get('squash_temp', 1.0)
        )
        soft_scores.append(score.item())

    soft_scores = np.array(soft_scores)
    print(f"Soft scores: n={len(soft_scores)}")
    print(f"  Range: [{soft_scores.min():.4f}, {soft_scores.max():.4f}]")
    print(f"  Mean: {soft_scores.mean():.4f}, Std: {soft_scores.std():.4f}")
    print(f"  Scores: {soft_scores[:5]}...")

    # ========================================================================
    # STEP 3: Compare nonconformity scores
    # ========================================================================
    print("\n" + "-"*80)
    print("STEP 3: Comparing nonconformity scores")
    print("-"*80)

    score_diff = soft_scores - hard_scores
    print(f"Difference (soft - hard):")
    print(f"  Mean: {score_diff.mean():.4f}")
    print(f"  Std: {score_diff.std():.4f}")
    print(f"  Max: {score_diff.max():.4f}")
    print(f"  Min: {score_diff.min():.4f}")

    # ========================================================================
    # STEP 4: Compute tau using HARD quantile on HARD scores
    # ========================================================================
    print("\n" + "-"*80)
    print("STEP 4: Computing tau - HARD quantile on HARD scores")
    print("-"*80)

    hard_tau_hard_scores = compute_quantile(hard_scores.tolist(), alpha)
    print(f"Hard tau (hard quantile on hard scores): {hard_tau_hard_scores:.4f}")

    # ========================================================================
    # STEP 5: Compute tau using HARD quantile on SOFT scores
    # ========================================================================
    print("\n" + "-"*80)
    print("STEP 5: Computing tau - HARD quantile on SOFT scores")
    print("-"*80)

    n_cal = len(soft_scores)
    q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
    q_clipped = min(max(q, 0.0), 1.0)

    soft_scores_tensor = torch.tensor(soft_scores)
    hard_tau_soft_scores = torch.quantile(soft_scores_tensor, q_clipped).item()

    print(f"q = {q:.4f}, q_clipped = {q_clipped:.4f}")
    print(f"Hard tau (hard quantile on soft scores): {hard_tau_soft_scores:.4f}")

    # ========================================================================
    # STEP 6: Compute tau using SOFT quantile on SOFT scores (via calibrate)
    # ========================================================================
    print("\n" + "-"*80)
    print("STEP 6: Computing tau - SOFT quantile on SOFT scores (calibrate)")
    print("-"*80)

    soft_tau_soft_scores = calibrate(
        X=X_cal,
        Y=Y_cal,
        noise=noise_cal,
        scorer=model,
        alpha=alpha,
        C=hp.get('C', 6.0),
        beta_mix=hp.get('beta_mix', 0.0),
        margin=hp.get('margin', 20.0),
        temp=hp.get('temp', 0.2),
        beta=hp.get('beta', 8.0),
        gamma=hp.get('gamma', 1.0),
        lambda_=hp.get('lambda_', 1.0),
        violation_mode=hp.get('violation_mode', 'minmax'),
        squash_temp=hp.get('squash_temp', 1.0),
        regularization_strength=1e-4
    ).item()

    print(f"Soft tau (soft quantile on soft scores): {soft_tau_soft_scores:.4f}")

    # ========================================================================
    # STEP 7: Test SOFT quantile directly on SOFT scores
    # ========================================================================
    print("\n" + "-"*80)
    print("STEP 7: Computing tau - SOFT quantile directly on SOFT score tensor")
    print("-"*80)

    soft_tau_direct = soft_quantile(
        soft_scores_tensor,
        q,
        regularization_strength=1e-4
    ).item()

    print(f"Soft tau (soft_quantile on soft score tensor): {soft_tau_direct:.4f}")

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    results = {
        'alpha': alpha,
        'n_cal': len(cal_idx),
        'q': q,
        'hard_scores': {
            'mean': float(hard_scores.mean()),
            'std': float(hard_scores.std()),
            'min': float(hard_scores.min()),
            'max': float(hard_scores.max())
        },
        'soft_scores': {
            'mean': float(soft_scores.mean()),
            'std': float(soft_scores.std()),
            'min': float(soft_scores.min()),
            'max': float(soft_scores.max())
        },
        'score_difference': {
            'mean': float(score_diff.mean()),
            'std': float(score_diff.std())
        },
        'tau_values': {
            'hard_quantile_hard_scores': hard_tau_hard_scores,
            'hard_quantile_soft_scores': hard_tau_soft_scores,
            'soft_quantile_soft_scores_calibrate': soft_tau_soft_scores,
            'soft_quantile_soft_scores_direct': soft_tau_direct
        }
    }

    print(f"\nTau values:")
    print(f"  1. Hard quantile on hard scores:     {hard_tau_hard_scores:.4f}")
    print(f"  2. Hard quantile on soft scores:     {hard_tau_soft_scores:.4f}")
    print(f"  3. Soft quantile on soft scores (calibrate): {soft_tau_soft_scores:.4f}")
    print(f"  4. Soft quantile on soft scores (direct):    {soft_tau_direct:.4f}")

    print(f"\nDifferences:")
    print(f"  (2) - (1) = {hard_tau_soft_scores - hard_tau_hard_scores:.4f}  [effect of score computation]")
    print(f"  (3) - (2) = {soft_tau_soft_scores - hard_tau_soft_scores:.4f}  [effect of soft quantile]")
    print(f"  (3) - (1) = {soft_tau_soft_scores - hard_tau_hard_scores:.4f}  [total difference]")

    return results


def main():
    # Load dataset
    dataset_path = 'data/MATH_generated_annotations_with_nx_features.json'
    print(f"Loading dataset: {dataset_path}")

    # Load config to get feature_cols
    config_path = 'config/optimization/hyperparam_search_math_all_graph.json'
    with open(config_path, 'r') as f:
        config = json.load(f)

    feature_cols = config.get('feature_cols', [])
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    print(f"✓ Loaded {len(dataset)} examples")

    # Load results to get hyperparameters
    results_path = 'results/math/optimization_results_all_graph.json'
    with open(results_path, 'r') as f:
        opt_results = json.load(f)

    # Test multiple alphas
    alphas = [0.01, 0.03, 0.05, 0.1]

    all_results = {}

    for alpha in alphas:
        # Get hyperparameters for this alpha
        alpha_key = str(alpha)
        if alpha_key in opt_results['results']:
            hp = opt_results['results'][alpha_key]['hyperparams'].copy()
        else:
            hp = {}

        # Add defaults
        hp.setdefault('temp', 0.2)
        hp.setdefault('beta', 8.0)
        hp.setdefault('gamma', 1.0)
        hp.setdefault('lambda_', 1.0)
        hp.setdefault('C', 6.0)
        hp.setdefault('beta_mix', 0.0)
        hp.setdefault('margin', 20.0)
        hp.setdefault('violation_mode', 'minmax')
        hp.setdefault('squash_temp', 1.0)
        hp.setdefault('lr', 0.01)
        hp.setdefault('cal_ratio', 0.5)

        # Diagnose this alpha
        results = diagnose_single_alpha(dataset, hp, alpha, seed=42)
        all_results[alpha] = results

    # Save results
    output_dir = Path('results/soft_vs_hard_tau_diagnosis')
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'diagnosis_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"DIAGNOSIS COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to {output_dir}")

    # Create summary visualization
    create_visualization(all_results, output_dir)


def create_visualization(all_results, output_dir):
    """Create visualization comparing tau values across methods."""

    alphas = sorted(all_results.keys())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Soft vs Hard Tau Diagnosis', fontsize=14, fontweight='bold')

    # Plot 1: Tau values across alphas
    ax = axes[0, 0]
    for method in ['hard_quantile_hard_scores', 'hard_quantile_soft_scores',
                   'soft_quantile_soft_scores_calibrate']:
        taus = [all_results[a]['tau_values'][method] for a in alphas]
        label = method.replace('_', ' ').title()
        ax.plot(alphas, taus, 'o-', label=label, linewidth=2, markersize=8)

    ax.set_xlabel('Alpha', fontsize=11)
    ax.set_ylabel('Tau Threshold', fontsize=11)
    ax.set_title('Tau Values Across Methods', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 2: Score statistics
    ax = axes[0, 1]
    hard_means = [all_results[a]['hard_scores']['mean'] for a in alphas]
    soft_means = [all_results[a]['soft_scores']['mean'] for a in alphas]
    ax.plot(alphas, hard_means, 'o-', label='Hard scores', linewidth=2, markersize=8)
    ax.plot(alphas, soft_means, 's-', label='Soft scores', linewidth=2, markersize=8)
    ax.set_xlabel('Alpha', fontsize=11)
    ax.set_ylabel('Mean Nonconformity Score', fontsize=11)
    ax.set_title('Score Statistics', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Tau differences
    ax = axes[1, 0]
    diff_scores = []
    diff_quantile = []
    diff_total = []

    for a in alphas:
        tv = all_results[a]['tau_values']
        diff_scores.append(tv['hard_quantile_soft_scores'] - tv['hard_quantile_hard_scores'])
        diff_quantile.append(tv['soft_quantile_soft_scores_calibrate'] - tv['hard_quantile_soft_scores'])
        diff_total.append(tv['soft_quantile_soft_scores_calibrate'] - tv['hard_quantile_hard_scores'])

    ax.plot(alphas, diff_scores, 'o-', label='Score computation effect', linewidth=2, markersize=8)
    ax.plot(alphas, diff_quantile, 's-', label='Soft quantile effect', linewidth=2, markersize=8)
    ax.plot(alphas, diff_total, '^-', label='Total difference', linewidth=2, markersize=8)
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xlabel('Alpha', fontsize=11)
    ax.set_ylabel('Tau Difference', fontsize=11)
    ax.set_title('Decomposition of Tau Differences', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Score difference statistics
    ax = axes[1, 1]
    diff_means = [all_results[a]['score_difference']['mean'] for a in alphas]
    diff_stds = [all_results[a]['score_difference']['std'] for a in alphas]
    ax.errorbar(alphas, diff_means, yerr=diff_stds, fmt='o-', capsize=5,
                linewidth=2, markersize=8, label='Soft - Hard')
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xlabel('Alpha', fontsize=11)
    ax.set_ylabel('Score Difference (Soft - Hard)', fontsize=11)
    ax.set_title('Nonconformity Score Differences', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'tau_diagnosis.pdf')
    plt.savefig(output_dir / 'tau_diagnosis.png', dpi=300)
    print(f"✓ Saved visualization: {output_dir / 'tau_diagnosis.pdf'}")


if __name__ == '__main__':
    main()
