"""
Test Bounded Soft Quantile Variants

Investigates different soft quantile formulations that prevent tau from exceeding margin
while maintaining differentiability.

Variants to test:
1. Current: Gaussian weights (can extrapolate)
2. Sigmoid-bounded: Apply sigmoid to constrain output to data range
3. Clipped weights: Zero out weights outside data range
4. Higher temperature: Increase regularization_strength
5. Tighter sigma: Reduce Gaussian sigma for more localized weights
6. Max-based: Blend with hard max to provide upper bound

Usage:
    python experiments/test_bounded_soft_quantile.py \
        --results results/math/optimization_results_all_graph.json \
        --config config/optimization/hyperparam_search_math_all_graph.json \
        --output results/bounded_quantile_experiment/
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, List, Tuple
import torchsort

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.differentiable_conformal_factuality import calibrate, compute_nonconformity_score
from src.training import Trainer

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150


def soft_quantile_original(values: torch.Tensor, q: float, reg_strength: float = 1e-4) -> torch.Tensor:
    """Original soft quantile (can extrapolate)."""
    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    # Same formula as main codebase
    target_idx = np.ceil((n + 1) * (1 - q)) - 1

    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32, device=values.device)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    result = (weights * sorted_vals[0]).sum()
    return result


def soft_quantile_bounded(values: torch.Tensor, q: float, reg_strength: float = 1e-4) -> torch.Tensor:
    """Soft quantile with sigmoid bounding to data range."""
    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = np.ceil((n + 1) * (1 - q)) - 1

    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32, device=values.device)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    # Compute unbounded result
    unbounded = (weights * sorted_vals[0]).sum()

    # Apply soft bounding using sigmoid to keep within [min, max]
    data_min = sorted_vals[0].min()
    data_max = sorted_vals[0].max()
    data_range = data_max - data_min + 1e-8

    # Sigmoid to map unbounded to [0, 1], then scale to [min, max]
    normalized = (unbounded - data_min) / data_range
    bounded_normalized = torch.sigmoid(normalized * 10 - 5)  # Steeper sigmoid
    result = data_min + bounded_normalized * data_range

    return result


def soft_quantile_clipped_weights(values: torch.Tensor, q: float, reg_strength: float = 1e-4) -> torch.Tensor:
    """Soft quantile with weights clipped to not extrapolate beyond max."""
    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = np.ceil((n + 1) * (1 - q)) - 1

    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32, device=values.device)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)

    # Zero out weights beyond the max index to prevent extrapolation
    weights = weights * (indices <= (n - 1))
    weights = weights / weights.sum()

    result = (weights * sorted_vals[0]).sum()
    return result


def soft_quantile_tight_sigma(values: torch.Tensor, q: float, reg_strength: float = 1e-4) -> torch.Tensor:
    """Soft quantile with tighter sigma (more localized)."""
    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = np.ceil((n + 1) * (1 - q)) - 1

    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32, device=values.device)
    sigma = 0.1  # Tighter! (was 0.5)
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    result = (weights * sorted_vals[0]).sum()
    return result


def soft_quantile_max_blend(values: torch.Tensor, q: float, reg_strength: float = 1e-4, blend: float = 0.1) -> torch.Tensor:
    """Soft quantile blended with hard max to provide upper bound."""
    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = np.ceil((n + 1) * (1 - q)) - 1

    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32, device=values.device)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    soft_result = (weights * sorted_vals[0]).sum()
    hard_max = sorted_vals[0].max()

    # Blend: mostly soft, but pull toward max to prevent exceeding
    result = (1 - blend) * soft_result + blend * hard_max
    return result


def soft_quantile_high_temp(values: torch.Tensor, q: float, reg_strength: float = 1e-2) -> torch.Tensor:
    """Soft quantile with higher temperature (more regularization)."""
    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = np.ceil((n + 1) * (1 - q)) - 1

    # Higher regularization strength (was 1e-4, now 1e-2)
    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32, device=values.device)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    result = (weights * sorted_vals[0]).sum()
    return result


def soft_quantile_lower_temp(values: torch.Tensor, q: float, reg_strength: float = 1e-6) -> torch.Tensor:
    """Soft quantile with LOWER temperature (less regularization, closer to hard)."""
    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = np.ceil((n + 1) * (1 - q)) - 1

    # LOWER regularization strength (closer to hard quantile)
    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32, device=values.device)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    result = (weights * sorted_vals[0]).sum()
    return result


QUANTILE_VARIANTS = {
    'original': (soft_quantile_original, "Original (reg=1e-4, σ=0.5)"),
    'lower_temp': (soft_quantile_lower_temp, "Lower Temp (reg=1e-6, closer to hard)"),
    'bounded': (soft_quantile_bounded, "Sigmoid-Bounded"),
    'clipped': (soft_quantile_clipped_weights, "Clipped Weights"),
    'tight_sigma': (soft_quantile_tight_sigma, "Tight Sigma (σ=0.1)"),
    'max_blend': (soft_quantile_max_blend, "Max-Blended (10%)"),
    'high_temp': (soft_quantile_high_temp, "High Temperature (reg=1e-2)")
}


def test_quantile_variant(variant_name: str, variant_func,
                          dataset: Reasoning_Graph_Dataset,
                          hp: Dict[str, Any],
                          alpha: float,
                          model: nn.Module,
                          X_cal: List, Y_cal: List,
                          noise_cal: List[float],
                          cal_idx: List[int]) -> Dict[str, Any]:
    """Test a single quantile variant."""

    # Compute nonconformity scores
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
        taus.append(tau_est)

    taus_tensor = torch.stack(taus)
    n_cal = len(taus)
    q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal

    # Clip q to valid range [0, 1]
    q = min(max(q, 0.0), 1.0)

    # Compute hard quantile for reference
    hard_tau = torch.quantile(taus_tensor, q).item()
    tau_min = taus_tensor.min().item()
    tau_max = taus_tensor.max().item()

    # Compute soft quantile using this variant
    soft_tau = variant_func(taus_tensor, q).item()

    # Check if exceeds margin
    margin = hp.get('margin', 20.0)
    exceeds_margin = soft_tau > margin
    exceeds_max = soft_tau > tau_max

    # Check how much it extrapolates
    extrapolation = max(0, soft_tau - tau_max)
    extrapolation_pct = (extrapolation / tau_max * 100) if tau_max > 0 else 0

    return {
        'variant': variant_name,
        'soft_tau': soft_tau,
        'hard_tau': hard_tau,
        'tau_min': tau_min,
        'tau_max': tau_max,
        'margin': margin,
        'exceeds_margin': exceeds_margin,
        'exceeds_max': exceeds_max,
        'extrapolation': extrapolation,
        'extrapolation_pct': extrapolation_pct,
        'alpha': alpha,
        'q': q
    }


def run_experiment(dataset: Reasoning_Graph_Dataset,
                   results_path: str,
                   alphas: List[float],
                   output_dir: Path,
                   seed: int = 42) -> Dict[str, Any]:
    """Test all quantile variants across alpha values."""

    print("=" * 80)
    print("BOUNDED SOFT QUANTILE EXPERIMENT")
    print("=" * 80)
    print(f"Testing {len(QUANTILE_VARIANTS)} quantile variants:")
    for name, (_, desc) in QUANTILE_VARIANTS.items():
        print(f"  - {name}: {desc}")
    print(f"\nAcross {len(alphas)} alpha values: {alphas}")
    print()

    all_results = []

    for alpha in alphas:
        print(f"\n{'=' * 80}")
        print(f"ALPHA = {alpha:.3f}")
        print(f"{'=' * 80}")

        # Load hyperparameters
        with open(results_path, 'r') as f:
            results = json.load(f)

        alpha_key = None
        for key in results['results'].keys():
            if abs(float(key) - alpha) < 1e-6:
                alpha_key = key
                break

        if alpha_key is None:
            print(f"  ⚠️ Alpha {alpha} not found in results, skipping")
            continue

        hp = results['results'][alpha_key]['hyperparams'].copy()
        hp.setdefault('C', 6.0)
        hp.setdefault('beta_mix', 0.0)
        hp.setdefault('margin', 20.0)
        hp.setdefault('cutoff_temp', 0.01)
        hp.setdefault('train_ratio', 0.7)
        hp.setdefault('val_ratio', 0.15)

        print(f"Margin: {hp['margin']}")

        # Train model
        torch.manual_seed(seed)
        np.random.seed(seed)

        sample_x, _ = dataset[0]
        input_dim = sample_x['features'].shape[1]
        model = LogisticClaimScorer(input_dim=input_dim)

        optimizer = torch.optim.Adam(model.parameters(), lr=hp.get('lr', 0.01))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, verbose=False
        )

        n = len(dataset)
        n_train = int(n * hp['train_ratio'])
        n_val = int(n * hp['val_ratio'])

        indices = torch.randperm(n).tolist()
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        cal_idx = indices[n_train + n_val:]

        noise_dict = {i: np.random.uniform(0, 1) for i in range(n)}

        trainer = Trainer(model, optimizer, scheduler, hp)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        cal_ratio = hp.get('cal_ratio', 0.5)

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

        print(f"Testing {len(QUANTILE_VARIANTS)} variants...")

        # Test each variant
        for variant_name, (variant_func, variant_desc) in QUANTILE_VARIANTS.items():
            result = test_quantile_variant(
                variant_name, variant_func,
                dataset, hp, alpha, model,
                X_cal, Y_cal, noise_cal, cal_idx
            )
            result['description'] = variant_desc
            all_results.append(result)

            # Print result
            status = "✓" if not result['exceeds_margin'] else "✗ EXCEEDS MARGIN"
            extrap_str = f"(+{result['extrapolation_pct']:.1f}%)" if result['exceeds_max'] else ""
            print(f"  {variant_name:12s}: τ̃={result['soft_tau']:6.2f} (hard={result['hard_tau']:6.2f}) "
                  f"{status} {extrap_str}")

    return {'results': all_results}


def create_visualizations(experiment_results: Dict[str, Any], output_dir: Path):
    """Create visualizations comparing quantile variants."""

    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)

    results = experiment_results['results']

    # Organize by alpha
    alphas = sorted(list(set(r['alpha'] for r in results)))
    variants = list(QUANTILE_VARIANTS.keys())

    # 1. Tau values by variant and alpha
    fig, ax = plt.subplots(figsize=(12, 6))

    x_pos = np.arange(len(alphas))
    width = 0.12

    for i, variant in enumerate(variants):
        variant_results = [r for r in results if r['variant'] == variant]
        variant_results = sorted(variant_results, key=lambda x: x['alpha'])

        soft_taus = [r['soft_tau'] for r in variant_results]
        exceeds = [r['exceeds_margin'] for r in variant_results]

        colors = ['red' if e else 'green' for e in exceeds]

        ax.bar(x_pos + i * width, soft_taus, width,
               label=QUANTILE_VARIANTS[variant][1], alpha=0.8)

    # Add margin line
    if len(results) > 0:
        margin = results[0]['margin']
        ax.axhline(margin, color='black', linestyle='--', linewidth=2,
                   label=f'Margin = {margin}')

    ax.set_xlabel('Alpha (miscoverage rate)', fontsize=12)
    ax.set_ylabel('Tau threshold', fontsize=12)
    ax.set_title('Soft Quantile Variants: Tau vs Alpha', fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos + width * (len(variants) - 1) / 2)
    ax.set_xticklabels([f'{a:.2f}' for a in alphas])
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_dir / 'variant_comparison.pdf')
    plt.savefig(output_dir / 'variant_comparison.png')
    plt.close()
    print("  ✓ Saved: variant_comparison.pdf")

    # 2. Extrapolation amounts
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, variant in enumerate(variants):
        variant_results = [r for r in results if r['variant'] == variant]
        variant_results = sorted(variant_results, key=lambda x: x['alpha'])

        extrap_pcts = [r['extrapolation_pct'] for r in variant_results]

        ax.plot([r['alpha'] for r in variant_results], extrap_pcts,
                'o-', label=QUANTILE_VARIANTS[variant][1], linewidth=2, markersize=6)

    ax.set_xlabel('Alpha (miscoverage rate)', fontsize=12)
    ax.set_ylabel('Extrapolation beyond max(%)', fontsize=12)
    ax.set_title('Extrapolation: How Much Does Soft Tau Exceed Data Max?',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'extrapolation_amounts.pdf')
    plt.savefig(output_dir / 'extrapolation_amounts.png')
    plt.close()
    print("  ✓ Saved: extrapolation_amounts.pdf")

    print("\n✓ All visualizations created")


def save_report(experiment_results: Dict[str, Any], output_dir: Path):
    """Save detailed report."""

    report_path = output_dir / 'experiment_report.txt'
    results = experiment_results['results']

    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("BOUNDED SOFT QUANTILE EXPERIMENT REPORT\n")
        f.write("=" * 80 + "\n\n")

        alphas = sorted(list(set(r['alpha'] for r in results)))

        for alpha in alphas:
            alpha_results = [r for r in results if r['alpha'] == alpha]

            f.write(f"\n{'=' * 80}\n")
            f.write(f"ALPHA = {alpha:.3f}\n")
            f.write(f"{'=' * 80}\n\n")

            margin = alpha_results[0]['margin']
            f.write(f"Margin: {margin}\n\n")

            f.write(f"{'Variant':<15s} {'Soft Tau':<12s} {'Hard Tau':<12s} {'Exceeds':<10s} {'Extrap %':<12s}\n")
            f.write("-" * 70 + "\n")

            for r in alpha_results:
                exceeds_str = "YES" if r['exceeds_margin'] else "no"
                f.write(f"{r['variant']:<15s} {r['soft_tau']:<12.4f} {r['hard_tau']:<12.4f} "
                       f"{exceeds_str:<10s} {r['extrapolation_pct']:<12.2f}\n")

        # Summary
        f.write("\n" + "=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        for variant in QUANTILE_VARIANTS.keys():
            variant_results = [r for r in results if r['variant'] == variant]
            n_exceeds = sum(1 for r in variant_results if r['exceeds_margin'])
            avg_extrap = np.mean([r['extrapolation_pct'] for r in variant_results])

            f.write(f"{variant}:\n")
            f.write(f"  Exceeds margin: {n_exceeds}/{len(variant_results)} alphas\n")
            f.write(f"  Avg extrapolation: {avg_extrap:.2f}%\n\n")

    print(f"✓ Saved report: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Test bounded soft quantile variants")
    parser.add_argument('--results', required=True, help="Path to optimization results JSON")
    parser.add_argument('--config', required=True, help="Path to config JSON")
    parser.add_argument('--dataset', default=None, help="Dataset path (inferred from config)")
    parser.add_argument('--alphas', nargs='+', type=float,
                       default=[0.01, 0.02, 0.03, 0.05, 0.1],
                       help="Alpha values to test")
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
        alphas=args.alphas,
        output_dir=output_dir,
        seed=args.seed
    )

    # Create visualizations
    create_visualizations(experiment_results, output_dir)

    # Save report
    save_report(experiment_results, output_dir)

    # Save JSON
    with open(output_dir / 'experiment_results.json', 'w') as f:
        json.dump(experiment_results, f, indent=2)
    print(f"✓ Saved JSON: {output_dir / 'experiment_results.json'}")

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print(f"All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
