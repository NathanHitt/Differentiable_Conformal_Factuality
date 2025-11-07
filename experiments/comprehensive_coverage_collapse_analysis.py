"""
Comprehensive Coverage Collapse Analysis

Investigates why coverage collapses (model rejects all claims) at low alpha values (0.01-0.03).

Produces:
1. Model weight analysis across alphas
2. Score distribution comparisons
3. Tau threshold progression
4. Detailed example traces
5. Paper-ready visualizations

Usage:
    python experiments/comprehensive_coverage_collapse_analysis.py \
        --results results/math/optimization_results_all_graph.json \
        --config config/optimization/hyperparam_search_math_all_graph.json \
        --output results/coverage_collapse_analysis/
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
from collections import defaultdict

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.differentiable_conformal_factuality import calibrate, predict
from src.training import Trainer

# Set style for paper-quality plots
sns.set_style("whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,  # TrueType fonts for papers
    'ps.fonttype': 42
})


def load_hyperparameters_for_alpha(results_path: str, alpha: float) -> Dict[str, Any]:
    """Load optimal hyperparameters for a given alpha value."""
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

    # Add defaults
    hp.setdefault('C', 6.0)
    hp.setdefault('beta_mix', 0.0)
    hp.setdefault('margin', 20.0)
    hp.setdefault('cutoff_temp', 0.01)
    hp.setdefault('train_ratio', 0.6)
    hp.setdefault('val_ratio', 0.2)

    return hp


def train_and_analyze_model(dataset: Reasoning_Graph_Dataset,
                            hp: Dict[str, Any],
                            alpha: float,
                            seed: int = 42) -> Dict[str, Any]:
    """Train model and extract comprehensive analysis."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Get feature dimension from first example
    sample_x, sample_y = dataset[0]
    input_dim = sample_x['features'].shape[1]  # [num_claims, num_features]

    # Initialize model
    model = LogisticClaimScorer(input_dim=input_dim)

    # Setup optimizer and scheduler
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

    # Generate noise
    noise_dict = {i: np.random.uniform(0, 1) for i in range(n)}

    # Prepare calibration data (unpack tuples into X and Y lists)
    cal_data_raw = [dataset[i] for i in cal_idx]
    X_cal = [x for x, y in cal_data_raw]
    Y_cal = [y for x, y in cal_data_raw]

    # Train
    trainer = Trainer(model, optimizer, scheduler, hp)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal_ratio = hp.get('cal_ratio', 0.5)

    best_state, _ = trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs=50, alpha=alpha, cal_ratio=cal_ratio,
        device=device, patience=10
    )

    # Load best model
    model.load_state_dict(best_state)

    # Extract model weights
    weights = {}
    for name, param in model.named_parameters():
        weights[name] = param.detach().cpu().numpy()

    # Compute scores on calibration set
    model.eval()
    cal_scores_logit = []
    cal_scores_prob = []
    cal_labels = []

    with torch.no_grad():
        for x_dict, y_labels in cal_data_raw:
            # x_dict contains 'features', 'adj', 'ancestors'
            # y_labels is a tensor of claim labels
            logit = model(x_dict['features']).squeeze()  # Model expects features tensor
            prob = torch.sigmoid(logit)

            # Store per-claim scores and labels
            if logit.dim() == 0:  # Single claim
                cal_scores_logit.append(logit.item())
                cal_scores_prob.append(prob.item())
                cal_labels.append(y_labels.item())
            else:  # Multiple claims
                cal_scores_logit.extend(logit.tolist())
                cal_scores_prob.extend(prob.tolist())
                cal_labels.extend(y_labels.tolist())

    # Compute tau_tilde using proper format
    noise_cal = [noise_dict[i] for i in cal_idx]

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
        beta=hp['beta'],
        squash_temp=hp.get('squash_temp', 1.0),
        gamma=hp['gamma'],
        lambda_=hp['lambda_'],
        violation_mode=hp.get('violation_mode', 'exponential')
    )

    # Test predictions on a few examples
    n_test = min(10, len(X_cal))
    X_test = X_cal[:n_test]
    Y_test = Y_cal[:n_test]
    noise_test = noise_cal[:n_test]

    pred_probs = predict(
        X=X_test,
        noise=noise_test,
        scorer=model,
        tau_tilde=tau_tilde,
        C=hp['C'],
        beta_mix=hp['beta_mix'],
        margin=hp.get('margin', 20.0),
        temp=hp['temp'],
        beta=hp['beta'],
        gamma=hp['gamma'],
        cutoff_temp=hp.get('cutoff_temp', 0.01)
    )

    # Extract probabilities (pred_probs is list of tensors, one per example)
    pred_probs_list = []
    for prob_tensor in pred_probs:
        if prob_tensor.dim() == 0:
            pred_probs_list.append(prob_tensor.item())
        else:
            pred_probs_list.extend(prob_tensor.tolist())

    # Check for collapse
    is_collapsed = max(pred_probs_list) < 0.01 if len(pred_probs_list) > 0 else True

    # Extract test labels
    test_labels = []
    for y_tensor in Y_test:
        if y_tensor.dim() == 0:
            test_labels.append(y_tensor.item())
        else:
            test_labels.extend(y_tensor.tolist())

    return {
        'model': model,
        'weights': weights,
        'cal_scores_logit': np.array(cal_scores_logit),
        'cal_scores_prob': np.array(cal_scores_prob),
        'cal_labels': cal_labels,
        'tau_tilde': tau_tilde.item(),
        'pred_probs': pred_probs_list,
        'test_labels': test_labels,
        'is_collapsed': is_collapsed,
        'n_train': len(train_idx),
        'n_val': len(val_idx),
        'n_cal': len(cal_idx)
    }


def analyze_across_alphas(dataset: Reasoning_Graph_Dataset,
                          results_path: str,
                          alphas: List[float],
                          seed: int = 42) -> Dict[str, Any]:
    """Run comprehensive analysis across multiple alpha values."""

    print("=" * 80)
    print("COMPREHENSIVE COVERAGE COLLAPSE ANALYSIS")
    print("=" * 80)
    print(f"Analyzing {len(alphas)} alpha values: {alphas}")
    print(f"Dataset: {len(dataset)} examples")
    print()

    analysis = {
        'alphas': alphas,
        'results': {}
    }

    for alpha in alphas:
        print(f"\n{'=' * 80}")
        print(f"ALPHA = {alpha:.3f} ({alpha*100:.1f}% miscoverage)")
        print(f"{'=' * 80}")

        # Load hyperparameters
        hp = load_hyperparameters_for_alpha(results_path, alpha)
        print(f"Hyperparameters: temp={hp['temp']}, beta={hp['beta']}, "
              f"gamma={hp['gamma']}, lambda={hp['lambda_']}")

        # Train and analyze
        print("Training and analyzing model...")
        result = train_and_analyze_model(dataset, hp, alpha, seed)

        print(f"  ✓ Model trained: {result['n_train']} train, "
              f"{result['n_val']} val, {result['n_cal']} cal")
        print(f"  ✓ Tau threshold: {result['tau_tilde']:.4f}")
        print(f"  ✓ Cal score range: [{result['cal_scores_prob'].min():.3f}, "
              f"{result['cal_scores_prob'].max():.3f}]")
        print(f"  ✓ Prediction prob range: [{min(result['pred_probs']):.3f}, "
              f"{max(result['pred_probs']):.3f}]")

        if result['is_collapsed']:
            print(f"  ⚠️  COLLAPSED: All predictions near 0!")

        analysis['results'][alpha] = result

    return analysis


def create_visualizations(analysis: Dict[str, Any], output_dir: Path):
    """Create comprehensive visualizations for paper."""

    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)

    alphas = analysis['alphas']
    results = analysis['results']

    # 1. Tau threshold vs alpha
    fig, ax = plt.subplots(figsize=(8, 5))
    tau_values = [results[a]['tau_tilde'] for a in alphas]

    ax.plot(alphas, tau_values, 'o-', linewidth=2.5, markersize=8,
            color='#2E86AB', markerfacecolor='white', markeredgewidth=2)
    ax.set_xlabel('Miscoverage rate (α)', fontsize=13)
    ax.set_ylabel('Calibration threshold (τ̃)', fontsize=13)
    ax.set_title('Threshold vs Miscoverage Rate', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / 'tau_vs_alpha.pdf')
    plt.savefig(output_dir / 'tau_vs_alpha.png')
    plt.close()
    print("  ✓ Saved: tau_vs_alpha.pdf")

    # 2. Score distributions across alphas
    n_alphas = len(alphas)
    ncols = 3
    nrows = (n_alphas + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4*nrows))
    axes = axes.flatten() if n_alphas > 1 else [axes]

    for i, alpha in enumerate(alphas):
        ax = axes[i]
        probs = results[alpha]['cal_scores_prob']
        labels = results[alpha]['cal_labels']

        # Separate by label
        true_probs = [p for p, l in zip(probs, labels) if l]
        false_probs = [p for p, l in zip(probs, labels) if not l]

        ax.hist(true_probs, bins=30, alpha=0.6, label='True claims',
                color='#06A77D', edgecolor='black', linewidth=0.5)
        ax.hist(false_probs, bins=30, alpha=0.6, label='False claims',
                color='#D62828', edgecolor='black', linewidth=0.5)
        ax.axvline(0.5, color='black', linestyle='--', linewidth=1.5,
                   label='Decision boundary')

        ax.set_xlabel('Model probability score', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(f'α = {alpha:.3f}, τ̃ = {results[alpha]["tau_tilde"]:.2f}',
                     fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.2, linestyle='--')

        # Mark if collapsed
        if results[alpha]['is_collapsed']:
            ax.text(0.5, 0.95, '⚠ COLLAPSED', transform=ax.transAxes,
                   ha='center', va='top', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='orange', alpha=0.8))

    # Hide empty subplots
    for i in range(len(alphas), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / 'score_distributions.pdf')
    plt.savefig(output_dir / 'score_distributions.png')
    plt.close()
    print("  ✓ Saved: score_distributions.pdf")

    # 3. Prediction probability distributions
    fig, ax = plt.subplots(figsize=(10, 6))

    positions = []
    pred_data = []
    labels_plot = []
    colors = []

    for i, alpha in enumerate(alphas):
        pred_probs = results[alpha]['pred_probs']
        positions.extend([i] * len(pred_probs))
        pred_data.extend(pred_probs)

        if results[alpha]['is_collapsed']:
            colors.extend(['red'] * len(pred_probs))
        else:
            colors.extend(['green'] * len(pred_probs))

        labels_plot.append(f'{alpha:.3f}')

    scatter = ax.scatter(positions, pred_data, c=colors, alpha=0.6, s=80, edgecolors='black')
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1.5, label='Keep threshold')
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels(labels_plot)
    ax.set_xlabel('Miscoverage rate (α)', fontsize=13)
    ax.set_ylabel('Prediction probability', fontsize=13)
    ax.set_title('Prediction Probabilities Across α Values', fontsize=14, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.6, label='Normal'),
        Patch(facecolor='red', alpha=0.6, label='Collapsed')
    ]
    ax.legend(handles=legend_elements, fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / 'prediction_probs.pdf')
    plt.savefig(output_dir / 'prediction_probs.png')
    plt.close()
    print("  ✓ Saved: prediction_probs.pdf")

    # 4. Weight magnitude analysis
    fig, ax = plt.subplots(figsize=(10, 6))

    weight_norms = defaultdict(list)
    for alpha in alphas:
        weights = results[alpha]['weights']
        for name, w in weights.items():
            if 'weight' in name:
                norm = np.linalg.norm(w)
                weight_norms[name].append(norm)

    for name, norms in weight_norms.items():
        layer_name = name.replace('.weight', '').replace('layers.', 'Layer ')
        ax.plot(alphas, norms, 'o-', label=layer_name, linewidth=2, markersize=7)

    ax.set_xlabel('Miscoverage rate (α)', fontsize=13)
    ax.set_ylabel('L2 norm', fontsize=13)
    ax.set_title('Model Weight Magnitudes vs α', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / 'weight_magnitudes.pdf')
    plt.savefig(output_dir / 'weight_magnitudes.png')
    plt.close()
    print("  ✓ Saved: weight_magnitudes.pdf")

    # 5. Summary table visualization
    fig, ax = plt.subplots(figsize=(12, 3 + 0.4*len(alphas)))
    ax.axis('tight')
    ax.axis('off')

    table_data = []
    table_data.append(['α', 'τ̃', 'Score Mean', 'Score Std', 'Pred Mean', 'Status'])

    for alpha in alphas:
        r = results[alpha]
        status = '⚠ COLLAPSED' if r['is_collapsed'] else '✓ Normal'
        table_data.append([
            f'{alpha:.3f}',
            f'{r["tau_tilde"]:.4f}',
            f'{r["cal_scores_prob"].mean():.4f}',
            f'{r["cal_scores_prob"].std():.4f}',
            f'{np.mean(r["pred_probs"]):.4f}',
            status
        ])

    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.1, 0.15, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header
    for i in range(6):
        table[(0, i)].set_facecolor('#2E86AB')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Style rows
    for i in range(1, len(table_data)):
        if 'COLLAPSED' in table_data[i][-1]:
            for j in range(6):
                table[(i, j)].set_facecolor('#FFCCCB')

    plt.title('Coverage Collapse Analysis Summary', fontsize=14,
              fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(output_dir / 'summary_table.pdf')
    plt.savefig(output_dir / 'summary_table.png')
    plt.close()
    print("  ✓ Saved: summary_table.pdf")

    print("\n✓ All visualizations created")


def save_report(analysis: Dict[str, Any], output_dir: Path):
    """Save detailed text report."""

    report_path = output_dir / 'analysis_report.txt'

    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("COVERAGE COLLAPSE ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")

        alphas = analysis['alphas']
        results = analysis['results']

        # Per-alpha details
        for alpha in alphas:
            r = results[alpha]

            f.write(f"\n{'=' * 80}\n")
            f.write(f"ALPHA = {alpha:.3f} ({alpha*100:.1f}% MISCOVERAGE)\n")
            f.write(f"{'=' * 80}\n\n")

            f.write(f"Status: {'⚠️ COLLAPSED' if r['is_collapsed'] else '✓ Normal'}\n\n")

            f.write(f"Threshold:\n")
            f.write(f"  τ̃ = {r['tau_tilde']:.6f}\n\n")

            f.write(f"Calibration Scores (n={len(r['cal_scores_prob'])}):\n")
            probs = r['cal_scores_prob']
            f.write(f"  Mean:   {probs.mean():.6f}\n")
            f.write(f"  Std:    {probs.std():.6f}\n")
            f.write(f"  Min:    {probs.min():.6f}\n")
            f.write(f"  Max:    {probs.max():.6f}\n")
            f.write(f"  Median: {np.median(probs):.6f}\n\n")

            # By label
            labels = r['cal_labels']
            true_probs = [p for p, l in zip(probs, labels) if l]
            false_probs = [p for p, l in zip(probs, labels) if not l]

            f.write(f"True Claims (n={len(true_probs)}):\n")
            if len(true_probs) > 0:
                f.write(f"  Mean: {np.mean(true_probs):.6f}\n")
                f.write(f"  Std:  {np.std(true_probs):.6f}\n\n")

            f.write(f"False Claims (n={len(false_probs)}):\n")
            if len(false_probs) > 0:
                f.write(f"  Mean: {np.mean(false_probs):.6f}\n")
                f.write(f"  Std:  {np.std(false_probs):.6f}\n\n")

            f.write(f"Prediction Probabilities (n={len(r['pred_probs'])}):\n")
            pred_probs = r['pred_probs']
            f.write(f"  Mean:   {np.mean(pred_probs):.6f}\n")
            f.write(f"  Std:    {np.std(pred_probs):.6f}\n")
            f.write(f"  Min:    {min(pred_probs):.6f}\n")
            f.write(f"  Max:    {max(pred_probs):.6f}\n\n")

        # Summary
        f.write("\n" + "=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        collapsed = [a for a in alphas if results[a]['is_collapsed']]
        normal = [a for a in alphas if not results[a]['is_collapsed']]

        f.write(f"Collapsed alphas: {collapsed}\n")
        f.write(f"Normal alphas: {normal}\n\n")

        f.write("Key Observations:\n")
        f.write("-" * 80 + "\n")

        if collapsed:
            collapse_taus = [results[a]['tau_tilde'] for a in collapsed]
            f.write(f"1. Collapse occurs at α ≤ {max(collapsed):.3f}\n")
            f.write(f"2. Collapsed τ̃ range: [{min(collapse_taus):.4f}, {max(collapse_taus):.4f}]\n")

        if normal:
            normal_taus = [results[a]['tau_tilde'] for a in normal]
            f.write(f"3. Normal operation at α ≥ {min(normal):.3f}\n")
            f.write(f"4. Normal τ̃ range: [{min(normal_taus):.4f}, {max(normal_taus):.4f}]\n")

        f.write("\nHypothesis:\n")
        f.write("-" * 80 + "\n")
        f.write("At low α (strict coverage requirements), the soft quantile computation\n")
        f.write("produces extreme τ̃ values that cause the prediction stage to reject\n")
        f.write("all claims, leading to 100% coverage but 0% retention.\n")

    print(f"✓ Saved report: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Comprehensive coverage collapse analysis")
    parser.add_argument('--results', required=True, help="Path to optimization results JSON")
    parser.add_argument('--config', required=True, help="Path to config JSON")
    parser.add_argument('--dataset', default=None, help="Dataset path (inferred from config if not provided)")
    parser.add_argument('--alphas', nargs='+', type=float,
                       default=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1],
                       help="Alpha values to analyze")
    parser.add_argument('--output', required=True, help="Output directory")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")

    args = parser.parse_args()

    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)

    # Load dataset
    if args.dataset is None:
        args.dataset = config.get('dataset_path')

    feature_cols = config.get('feature_cols', [])

    print(f"Loading dataset: {args.dataset}")
    print(f"Using {len(feature_cols)} feature columns")
    dataset = Reasoning_Graph_Dataset(args.dataset, feature_cols)
    print(f"✓ Loaded {len(dataset)} examples\n")

    # Run analysis
    analysis = analyze_across_alphas(
        dataset=dataset,
        results_path=args.results,
        alphas=args.alphas,
        seed=args.seed
    )

    # Create visualizations
    create_visualizations(analysis, output_dir)

    # Save report
    save_report(analysis, output_dir)

    # Save JSON
    results_json = {
        'alphas': analysis['alphas'],
        'summary': {
            alpha: {
                'tau_tilde': analysis['results'][alpha]['tau_tilde'],
                'is_collapsed': analysis['results'][alpha]['is_collapsed'],
                'cal_score_mean': float(analysis['results'][alpha]['cal_scores_prob'].mean()),
                'cal_score_std': float(analysis['results'][alpha]['cal_scores_prob'].std()),
                'pred_prob_mean': float(np.mean(analysis['results'][alpha]['pred_probs']))
            }
            for alpha in analysis['alphas']
        }
    }

    with open(output_dir / 'analysis_results.json', 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"✓ Saved JSON: {output_dir / 'analysis_results.json'}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
