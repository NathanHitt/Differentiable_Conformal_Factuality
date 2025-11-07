"""
Diagnose why the optimized model produces tau ~22-24 vs freshly trained model producing tau ~5.

This compares:
1. Nonconformity scores from optimized model (from optimization results)
2. Nonconformity scores from freshly trained model
3. The actual tau values from calibrate()
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
from pathlib import Path

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer
from src.differentiable_conformal_factuality import (
    calibrate, compute_nonconformity_score
)


def train_fresh_model(dataset, hp, alpha, seed=42):
    """Train a fresh model."""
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

    return model, cal_idx, noise_dict


def train_optimized_model(dataset, hp, alpha, seed=42):
    """Train model using the SAME procedure as optimization."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Get feature dimension
    sample_x, sample_y = dataset[0]
    input_dim = sample_x['features'].shape[1]

    # Create model
    model = LogisticClaimScorer(input_dim=input_dim)

    # Setup training EXACTLY as optimization does
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.get('lr', 0.01))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=False
    )
    trainer = Trainer(model, optimizer, scheduler, hp)

    # Use SAME split as optimization (from optimization framework)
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

    # Train EXACTLY as optimization does
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal_ratio = hp.get('cal_ratio', 0.5)

    print(f"  Training with: lr={hp.get('lr')}, n_epochs=100")
    print(f"  Hyperparams: temp={hp.get('temp')}, beta={hp.get('beta')}, lambda={hp.get('lambda_')}")

    best_state, _ = trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=100, alpha=alpha, cal_ratio=cal_ratio,
        device=device, patience=10
    )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, cal_idx, noise_dict


def analyze_model(model, dataset, cal_idx, noise_dict, hp, alpha, label):
    """Analyze nonconformity scores and tau from a model."""
    print(f"\n{'='*80}")
    print(f"ANALYZING: {label}")
    print(f"{'='*80}")

    # Get calibration data
    X_cal = []
    Y_cal = []
    noise_cal = []

    for idx in cal_idx:
        x, y = dataset[idx]
        X_cal.append(x)
        Y_cal.append(y)
        noise_cal.append(noise_dict[idx])

    # Compute nonconformity scores
    print(f"\nComputing nonconformity scores (n={len(cal_idx)})...")
    scores = []

    for x, y, n in zip(X_cal, Y_cal, noise_cal):
        score = compute_nonconformity_score(
            x, y, n, model,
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
        scores.append(score.item())

    scores = np.array(scores)

    print(f"Nonconformity scores:")
    print(f"  Range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"  Mean: {scores.mean():.4f}, Std: {scores.std():.4f}")
    print(f"  First 10: {scores[:10]}")

    # Compute tau using calibrate()
    print(f"\nComputing tau via calibrate()...")
    tau = calibrate(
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

    print(f"Tau: {tau:.4f}")

    # Inspect model scores on first example
    print(f"\nModel scores on first calibration example:")
    x_first = X_cal[0]
    model_scores = model(x_first['features']).squeeze(-1).detach().cpu().numpy()
    print(f"  Model scores: {model_scores}")
    print(f"  Range: [{model_scores.min():.4f}, {model_scores.max():.4f}]")

    return {
        'scores': scores.tolist(),
        'tau': tau,
        'model_scores_first_example': model_scores.tolist()
    }


def main():
    # Load dataset
    dataset_path = 'data/MATH_generated_annotations_with_nx_features.json'
    print(f"Loading dataset: {dataset_path}")

    # Load config
    config_path = 'config/optimization/hyperparam_search_math_all_graph.json'
    with open(config_path, 'r') as f:
        config = json.load(f)

    feature_cols = config.get('feature_cols', [])
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    print(f"✓ Loaded {len(dataset)} examples\n")

    # Load optimization results
    results_path = 'results/math/optimization_results_all_graph.json'
    with open(results_path, 'r') as f:
        opt_results = json.load(f)

    # Test alpha
    alpha = 0.01

    print(f"{'='*80}")
    print(f"TESTING ALPHA = {alpha:.3f}")
    print(f"{'='*80}")

    # Get hyperparameters from optimization results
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

    print(f"\nHyperparameters from optimization:")
    print(f"  temp={hp['temp']}, beta={hp['beta']}, gamma={hp['gamma']}")
    print(f"  lambda={hp['lambda_']}, violation_mode={hp['violation_mode']}")
    print(f"  lr={hp['lr']}, margin={hp['margin']}")

    # Train model using optimization procedure
    print(f"\n{'='*80}")
    print("TRAINING MODEL (using optimization procedure)")
    print(f"{'='*80}")
    model_opt, cal_idx, noise_dict = train_optimized_model(dataset, hp, alpha, seed=42)

    # Analyze optimized model
    results_opt = analyze_model(model_opt, dataset, cal_idx, noise_dict, hp, alpha,
                                 "OPTIMIZED MODEL (same procedure as optimization)")

    # Train fresh model for comparison
    print(f"\n{'='*80}")
    print("TRAINING FRESH MODEL (150 epochs, patience=20)")
    print(f"{'='*80}")
    model_fresh, cal_idx_fresh, noise_dict_fresh = train_fresh_model(dataset, hp, alpha, seed=43)

    # Analyze fresh model
    results_fresh = analyze_model(model_fresh, dataset, cal_idx_fresh, noise_dict_fresh, hp, alpha,
                                   "FRESH MODEL (150 epochs)")

    # Save results
    output_dir = Path('results/optimized_model_diagnosis')
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        'alpha': alpha,
        'hyperparameters': hp,
        'optimized_model': results_opt,
        'fresh_model': results_fresh,
        'comparison': {
            'tau_difference': results_opt['tau'] - results_fresh['tau'],
            'score_mean_difference': np.mean(results_opt['scores']) - np.mean(results_fresh['scores'])
        }
    }

    with open(output_dir / 'diagnosis.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*80}")
    print("COMPARISON")
    print(f"{'='*80}")
    print(f"Optimized model tau: {results_opt['tau']:.4f}")
    print(f"Fresh model tau:     {results_fresh['tau']:.4f}")
    print(f"Difference:          {results['comparison']['tau_difference']:.4f}")
    print(f"\nOptimized model score mean: {np.mean(results_opt['scores']):.4f}")
    print(f"Fresh model score mean:     {np.mean(results_fresh['scores']):.4f}")
    print(f"Difference:                 {results['comparison']['score_mean_difference']:.4f}")

    print(f"\n✓ Results saved to {output_dir}")


if __name__ == '__main__':
    main()
