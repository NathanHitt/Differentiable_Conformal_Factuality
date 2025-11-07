"""
Test different regularization_strength values for soft_quantile at low alpha.

Goal: Find a regularization_strength that brings soft tau closer to hard tau at low alpha.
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
from src.differentiable_conformal_factuality import calibrate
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
        n_epochs=50, alpha=alpha, cal_ratio=cal_ratio,
        device=device, patience=10
    )

    model.load_state_dict(best_state)
    model.eval()

    # Get calibration data
    X_cal = []
    Y_cal = []
    noise_cal = []
    cal_idx_list = []

    for idx in cal_idx:
        x, y = dataset[idx]
        X_cal.append(x)
        Y_cal.append(y)
        noise_cal.append(noise_dict[idx])
        cal_idx_list.append(idx)

    return model, X_cal, Y_cal, noise_cal, cal_idx_list, hp, dataset, noise_dict


def test_regularization_strengths(model, cal_idx_list, dataset, noise_dict, hp, alpha, reg_strengths):
    """Test different regularization strengths and compare to hard quantile."""

    print(f"\nTesting {len(reg_strengths)} regularization strengths at α={alpha}")
    print(f"Calibration set size: {len(cal_idx_list)}")

    # Inject learned scores into dataset for hard evaluation
    model.eval()
    with torch.no_grad():
        for idx in cal_idx_list:
            scores = model(dataset.x[idx]['features']).squeeze(-1).cpu().numpy()
            scores_list = np.atleast_1d(scores).tolist()
            for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                claim['learned_scores'] = scores_list[claim_idx]

    # Compute HARD tau using hard conformal pipeline
    cal_scores = [r_score(dataset.raw_data['data'][i], noise_dict[i],
                          'simult', 'graph', beta=hp.get('beta_mix', 0.0), score_type='learned_scores')
                  for i in cal_idx_list]
    hard_tau = compute_quantile(cal_scores, alpha)

    print(f"\nHard quantile (using hard conformal pipeline):")
    print(f"  Hard tau = {hard_tau:.4f}")
    print(f"  Tau range: [{min(cal_scores):.4f}, {max(cal_scores):.4f}]")

    # Get X_cal, Y_cal, noise_cal for soft pipeline
    X_cal = []
    Y_cal = []
    noise_cal = []

    for idx in cal_idx_list:
        x, y = dataset[idx]
        X_cal.append(x)
        Y_cal.append(y)
        noise_cal.append(noise_dict[idx])

    # Test each regularization strength for SOFT quantile
    results = []

    for reg_strength in reg_strengths:
        # Compute soft tau using calibrate with this reg_strength
        tau_soft = calibrate(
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
            regularization_strength=reg_strength
        ).item()

        error = abs(tau_soft - hard_tau)

        results.append({
            'reg_strength': reg_strength,
            'tau_soft': tau_soft,
            'tau_hard': hard_tau,
            'error': error
        })

        print(f"  reg_strength={reg_strength:.1e}: tau_soft={tau_soft:.4f}, error={error:.4f}")

    return results, hard_tau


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

    # Load results to get hyperparameters per alpha
    results_path = 'results/math/optimization_results_all_graph.json'
    with open(results_path, 'r') as f:
        opt_results = json.load(f)

    # Test alphas
    alphas = [0.01, 0.02, 0.03, 0.05]

    # Regularization strengths to test (from very soft to very hard)
    reg_strengths = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]

    all_results = {}

    for alpha in alphas:
        print(f"\n{'='*80}")
        print(f"ALPHA = {alpha:.3f}")
        print(f"{'='*80}")

        # Get hyperparameters for this alpha
        alpha_key = str(alpha)
        if alpha_key in opt_results['results']:
            hp = opt_results['results'][alpha_key]['hyperparams'].copy()
        else:
            hp = {}

        # Add defaults for missing hyperparameters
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

        print(f"Hyperparameters (with defaults): temp={hp['temp']}, beta={hp['beta']}, gamma={hp['gamma']}, lambda={hp['lambda_']}")

        # Train model once
        print("\nTraining model...")
        model, X_cal, Y_cal, noise_cal, cal_idx_list, hp_alpha, ds, nd = train_model_once(dataset, hp, alpha, seed=42)
        print("✓ Model trained")

        # Test regularization strengths
        results, hard_tau = test_regularization_strengths(
            model, cal_idx_list, ds, nd, hp_alpha, alpha, reg_strengths
        )

        all_results[alpha] = {
            'hard_tau': hard_tau,
            'results': results
        }

        # Find best regularization strength
        best_result = min(results, key=lambda r: r['error'])
        print(f"\n✓ Best reg_strength: {best_result['reg_strength']:.1e}")
        print(f"  tau_soft = {best_result['tau_soft']:.4f}")
        print(f"  tau_hard = {best_result['tau_hard']:.4f}")
        print(f"  error = {best_result['error']:.4f}")

    # Save results
    output_dir = Path('results/soft_quantile_regularization_test')
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✓ Results saved to {output_dir}")

    # Create visualization
    create_visualization(all_results, output_dir)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


def create_visualization(all_results, output_dir):
    """Create plots comparing soft vs hard tau across regularization strengths."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Soft Quantile Regularization Strength Analysis', fontsize=14, fontweight='bold')

    alphas = sorted(all_results.keys())

    for idx, alpha in enumerate(alphas):
        ax = axes[idx // 2, idx % 2]

        data = all_results[alpha]
        hard_tau = data['hard_tau']
        results = data['results']

        reg_strengths = [r['reg_strength'] for r in results]
        tau_softs = [r['tau_soft'] for r in results]
        errors = [r['error'] for r in results]

        # Plot tau values
        ax.semilogx(reg_strengths, tau_softs, 'o-', label='Soft tau', linewidth=2, markersize=8)
        ax.axhline(hard_tau, color='red', linestyle='--', linewidth=2, label=f'Hard tau ({hard_tau:.2f})')

        ax.set_xlabel('Regularization Strength', fontsize=11)
        ax.set_ylabel('Tau Threshold', fontsize=11)
        ax.set_title(f'α = {alpha:.3f}', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'tau_comparison.pdf')
    plt.savefig(output_dir / 'tau_comparison.png', dpi=300)
    print(f"✓ Saved visualization: {output_dir / 'tau_comparison.pdf'}")

    # Create error plot
    fig, ax = plt.subplots(figsize=(10, 6))

    for alpha in alphas:
        data = all_results[alpha]
        results = data['results']

        reg_strengths = [r['reg_strength'] for r in results]
        errors = [r['error'] for r in results]

        ax.loglog(reg_strengths, errors, 'o-', label=f'α = {alpha:.3f}', linewidth=2, markersize=8)

    ax.set_xlabel('Regularization Strength', fontsize=12)
    ax.set_ylabel('|Soft tau - Hard tau|', fontsize=12)
    ax.set_title('Error vs Regularization Strength', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'error_analysis.pdf')
    plt.savefig(output_dir / 'error_analysis.png', dpi=300)
    print(f"✓ Saved error analysis: {output_dir / 'error_analysis.pdf'}")


if __name__ == '__main__':
    main()
