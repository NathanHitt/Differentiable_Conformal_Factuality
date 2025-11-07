"""
Test Soft Quantile Temperature Values

Simple experiment: Does lowering the temperature (regularization_strength) in soft_quantile
prevent tau from exceeding margin at low alpha, while maintaining differentiability?

Tests different regularization_strength values:
- 1e-2 (very soft, current-ish)
- 1e-3 (softer)
- 1e-4 (default)
- 1e-5 (harder)
- 1e-6 (very hard, closer to true quantile)

Usage:
    python experiments/test_soft_quantile_temperatures.py \
        --alphas 0.01 0.02 0.03 0.05 0.1 \
        --output results/soft_quantile_temperature_test/
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, List

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.differentiable_conformal_factuality import calibrate
from src.training import Trainer

plt.rcParams['figure.dpi'] = 150


def load_hyperparameters(results_path: str, config_path: str, alpha: float) -> Dict[str, Any]:
    """Load hyperparameters for a given alpha."""
    with open(results_path, 'r') as f:
        results = json.load(f)

    alpha_key = None
    for key in results['results'].keys():
        if abs(float(key) - alpha) < 1e-6:
            alpha_key = key
            break

    if alpha_key is None:
        raise ValueError(f"Alpha {alpha} not found in results")

    hp = results['results'][alpha_key]['hyperparams'].copy()
    hp.setdefault('C', 6.0)
    hp.setdefault('beta_mix', 0.0)
    hp.setdefault('margin', 20.0)
    hp.setdefault('cutoff_temp', 0.01)
    hp.setdefault('train_ratio', 0.7)
    hp.setdefault('val_ratio', 0.15)

    return hp


def train_model_once(dataset: Reasoning_Graph_Dataset,
                     hp: Dict[str, Any],
                     alpha: float,
                     seed: int = 42):
    """Train model once and return model + calibration data."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Initialize model
    sample_x, _ = dataset[0]
    input_dim = sample_x['features'].shape[1]
    model = LogisticClaimScorer(input_dim=input_dim)

    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.get('lr', 0.01))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=False
    )

    # Split data
    n = len(dataset)
    n_train = int(n * hp['train_ratio'])
    n_val = int(n * hp['val_ratio'])

    indices = torch.randperm(n).tolist()
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    cal_idx = indices[n_train + n_val:]

    noise_dict = {i: np.random.uniform(0, 1) for i in range(n)}

    # Train
    trainer = Trainer(model, optimizer, scheduler, hp)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal_ratio = hp.get('cal_ratio', 0.5)

    print(f"  Training model...")
    best_state, _ = trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=50, alpha=alpha, cal_ratio=cal_ratio,
        device=device, patience=10
    )

    model.load_state_dict(best_state)
    model.eval()

    # Prepare calibration data
    cal_data_raw = [dataset[i] for i in cal_idx]
    X_cal = [x for x, y in cal_data_raw]
    Y_cal = [y for x, y in cal_data_raw]
    noise_cal = [noise_dict[i] for i in cal_idx]

    return model, X_cal, Y_cal, noise_cal, hp


def test_all_temperatures(model, X_cal, Y_cal, noise_cal, hp, alpha, temperatures):
    """Test all temperatures with the same trained model."""
    from src.differentiable_conformal_factuality import compute_nonconformity_score

    # Compute hard tau for reference
    taus = []
    for x, y, n in zip(X_cal, Y_cal, noise_cal):
        tau_est = compute_nonconformity_score(
            x, y, n, model,
            C=hp['C'],
            beta_mix=hp['beta_mix'],
            margin=hp.get('margin', 20.0),
            temp=hp['temp'],
            beta=hp['beta'],
            gamma=hp['gamma'],
            lambda_=hp['lambda_'],
            violation_mode=hp.get('violation_mode', 'exponential'),
            squash_temp=hp.get('squash_temp', 1.0),
            eps_keep=1e-8,
            eps_val=1e-6
        )
        taus.append(tau_est.item())

    taus_tensor = torch.tensor(taus)
    n_cal = len(taus)
    q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
    q = min(max(q, 0.0), 1.0)

    hard_tau = torch.quantile(taus_tensor, q).item()
    margin = hp.get('margin', 20.0)
    hard_exceeds = hard_tau > margin

    print(f"  Hard tau = {hard_tau:.4f} {'⚠️ EXCEEDS' if hard_exceeds else '✓'}")

    # Test each temperature
    results = []
    for temp in temperatures:
        print(f"  Testing reg_strength={temp}...", end=" ")

        tau_tilde = calibrate(
            X=X_cal,
            Y=Y_cal,
            noise=noise_cal,
            scorer=model,
            alpha=alpha,
            C=hp['C'],
            beta_mix=hp['beta_mix'],
            margin=hp.get('margin', 20.0),
            temp=hp['temp'],
            squash_temp=hp.get('squash_temp', 1.0),
            gamma=hp['gamma'],
            lambda_=hp['lambda_'],
            violation_mode=hp.get('violation_mode', 'exponential'),
            regularization_strength=temp
        )

        tau_val = tau_tilde.item()
        exceeds_margin = tau_val > margin

        print(f"τ={tau_val:.4f} {'⚠️' if exceeds_margin else '✓'}")

        results.append({
            'alpha': alpha,
            'reg_strength': temp,
            'tau_soft': tau_val,
            'tau_hard': hard_tau,
            'margin': margin,
            'exceeds_margin': exceeds_margin,
            'hard_exceeds_margin': hard_exceeds,
            'can_train': True
        })

    return results


def run_experiment(dataset: Reasoning_Graph_Dataset,
                   results_path: str,
                   config_path: str,
                   alphas: List[float],
                   temperatures: List[float],
                   output_dir: Path,
                   seed: int = 42):
    """Test temperatures across alphas."""

    print("=" * 80)
    print("SOFT QUANTILE TEMPERATURE EXPERIMENT")
    print("=" * 80)
    print(f"Testing {len(temperatures)} temperatures: {temperatures}")
    print(f"Across {len(alphas)} alphas: {alphas}")
    print()

    all_results = []

    for alpha in alphas:
        print(f"\n{'=' * 80}")
        print(f"ALPHA = {alpha:.3f} ({alpha*100:.1f}% miscoverage)")
        print(f"{'=' * 80}")

        hp = load_hyperparameters(results_path, config_path, alpha)

        # Train model ONCE for this alpha
        model, X_cal, Y_cal, noise_cal, hp = train_model_once(dataset, hp, alpha, seed)

        # Test ALL temperatures with this same model
        alpha_results = test_all_temperatures(model, X_cal, Y_cal, noise_cal, hp, alpha, temperatures)
        all_results.extend(alpha_results)

    return {'results': all_results}


def create_visualizations(experiment_results: Dict[str, Any], output_dir: Path):
    """Create visualization showing tau vs temperature."""

    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)

    results = experiment_results['results']
    alphas = sorted(list(set(r['alpha'] for r in results)))
    temps = sorted(list(set(r['reg_strength'] for r in results)))

    fig, ax = plt.subplots(figsize=(14, 7))

    # Plot soft tau for each alpha
    for alpha in alphas:
        alpha_results = [r for r in results if r['alpha'] == alpha]
        alpha_results = sorted(alpha_results, key=lambda x: x['reg_strength'])

        taus_soft = [r['tau_soft'] for r in alpha_results]
        temps_plot = [r['reg_strength'] for r in alpha_results]

        # Plot soft tau line
        ax.plot(temps_plot, taus_soft, 'o-', label=f'Soft α={alpha:.2f}',
                linewidth=2, markersize=8)

        # Mark which exceed margin with colors
        for i, r in enumerate(alpha_results):
            color = 'red' if r['exceeds_margin'] else 'green'
            ax.scatter(temps_plot[i], taus_soft[i], c=color, s=150,
                      edgecolors='black', zorder=10, alpha=0.7)

        # Plot hard tau as horizontal dashed line (same for all temps)
        hard_tau = alpha_results[0]['tau_hard']
        hard_color = 'red' if alpha_results[0]['hard_exceeds_margin'] else 'darkgreen'
        ax.axhline(hard_tau, color=hard_color, linestyle=':', linewidth=2,
                  alpha=0.6, label=f'Hard α={alpha:.2f}')

    # Add margin line
    if len(results) > 0:
        margin = results[0]['margin']
        ax.axhline(margin, color='black', linestyle='--', linewidth=3,
                  label=f'Margin = {margin}', zorder=5)

    ax.set_xscale('log')
    ax.set_xlabel('Regularization Strength (lower = harder quantile)', fontsize=13)
    ax.set_ylabel('Tau Threshold', fontsize=13)
    ax.set_title('Soft vs Hard Quantile: Effect of Temperature on Tau',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, ncol=2, loc='best')
    ax.grid(True, alpha=0.3)

    # Add text annotation
    ax.text(0.02, 0.98, 'Green = within margin\nRed = exceeds margin',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_dir / 'temperature_comparison.pdf')
    plt.savefig(output_dir / 'temperature_comparison.png')
    plt.close()
    print("  ✓ Saved: temperature_comparison.pdf")

    print("\n✓ Visualization created")


def save_report(experiment_results: Dict[str, Any], output_dir: Path):
    """Save report."""

    report_path = output_dir / 'temperature_report.txt'
    results = experiment_results['results']

    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("SOFT QUANTILE TEMPERATURE EXPERIMENT REPORT\n")
        f.write("=" * 80 + "\n\n")

        alphas = sorted(list(set(r['alpha'] for r in results)))

        for alpha in alphas:
            alpha_results = [r for r in results if r['alpha'] == alpha]
            alpha_results = sorted(alpha_results, key=lambda x: x['reg_strength'])

            f.write(f"\n{'=' * 80}\n")
            f.write(f"ALPHA = {alpha:.3f}\n")
            f.write(f"{'=' * 80}\n\n")

            # Show hard tau first
            hard_tau = alpha_results[0]['tau_hard']
            hard_exceeds = "YES" if alpha_results[0]['hard_exceeds_margin'] else "no"
            f.write(f"Hard Tau (reference): {hard_tau:.4f} (exceeds: {hard_exceeds})\n\n")

            f.write(f"{'Reg Strength':<15s} {'Soft Tau':<12s} {'Hard Tau':<12s} {'Exceeds':<10s}\n")
            f.write("-" * 55 + "\n")

            for r in alpha_results:
                exceeds = "YES" if r['exceeds_margin'] else "no"
                f.write(f"{r['reg_strength']:<15.2e} {r['tau_soft']:<12.4f} "
                       f"{r['tau_hard']:<12.4f} {exceeds:<10s}\n")

        # Summary
        f.write("\n" + "=" * 80 + "\n")
        f.write("SUMMARY: Which temperatures prevent collapse at low alpha?\n")
        f.write("=" * 80 + "\n\n")

        low_alphas = [a for a in alphas if a <= 0.03]

        for alpha in low_alphas:
            alpha_results = [r for r in results if r['alpha'] == alpha]
            working = [r for r in alpha_results if not r['exceeds_margin']]

            f.write(f"Alpha {alpha:.3f}:\n")
            if working:
                temps_working = [r['reg_strength'] for r in working]
                f.write(f"  ✓ Temperatures that work: {temps_working}\n")
            else:
                f.write(f"  ✗ No temperatures prevent collapse\n")
            f.write("\n")

    print(f"✓ Saved report: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Test soft quantile temperatures")
    parser.add_argument('--results', default='results/math/optimization_results_all_graph.json',
                       help="Path to optimization results JSON")
    parser.add_argument('--config', default='config/optimization/hyperparam_search_math_all_graph.json',
                       help="Path to config JSON")
    parser.add_argument('--dataset', default=None, help="Dataset path")
    parser.add_argument('--alphas', nargs='+', type=float,
                       default=[0.01, 0.02, 0.03, 0.05, 0.1],
                       help="Alpha values to test")
    parser.add_argument('--temps', nargs='+', type=float,
                       default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
                       help="Regularization strengths to test")
    parser.add_argument('--output', required=True, help="Output directory")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")

    args = parser.parse_args()

    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)

    if args.dataset is None:
        args.dataset = config.get('dataset_path')

    feature_cols = config.get('feature_cols', [])

    print(f"Loading dataset: {args.dataset}")
    dataset = Reasoning_Graph_Dataset(args.dataset, feature_cols)
    print(f"✓ Loaded {len(dataset)} examples\n")

    # Run experiment
    experiment_results = run_experiment(
        dataset=dataset,
        results_path=args.results,
        config_path=args.config,
        alphas=args.alphas,
        temperatures=args.temps,
        output_dir=output_dir,
        seed=args.seed
    )

    # Create visualizations
    create_visualizations(experiment_results, output_dir)

    # Save report
    save_report(experiment_results, output_dir)

    # Save JSON
    with open(output_dir / 'temperature_results.json', 'w') as f:
        json.dump(experiment_results, f, indent=2)
    print(f"✓ Saved JSON: {output_dir / 'temperature_results.json'}")

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print(f"All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
