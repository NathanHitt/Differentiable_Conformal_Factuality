"""
Comprehensive Model Score Analysis

Compares learned model scores vs hard baseline scores across multiple alphas.
Uses same methodology as optimization pipeline:
- 20-fold cross-validation for learned models
- 50 trials for hard baseline
- Produces histograms showing score distributions

Usage:
    python3.10 experiments/model_score_analysis.py [--alphas 0.04 0.05 0.06 0.07 0.08 0.09 0.1]
    python3.10 experiments/model_score_analysis.py --alphas 0.01 0.03 0.05
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from collections import defaultdict

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer

# Parse command line arguments
parser = argparse.ArgumentParser(description='Model Score Analysis')
parser.add_argument('--alphas', type=float, nargs='+',
                    default=[0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1],
                    help='Alpha values to analyze (default: 0.04 to 0.1)')
args = parser.parse_args()

# Load dataset
dataset_path = 'data/MATH_generated_annotations_with_nx_features.json'
config_path = 'config/optimization/hyperparam_search_math_all_graph.json'

print("Loading dataset...")
with open(config_path, 'r') as f:
    config = json.load(f)

feature_cols = config.get('feature_cols', [])
dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
print(f"✓ Loaded {len(dataset)} examples\n")

# Load optimization results for hyperparameters
results_path = 'results/math/optimization_results_all_graph.json'
with open(results_path, 'r') as f:
    opt_results = json.load(f)

# Alphas to analyze (from command line)
alphas = sorted(args.alphas)
print(f"Analyzing alphas: {alphas}\n")

# Storage for all scores with labels: (score, label)
all_learned_scores = defaultdict(list)
all_hard_scores = defaultdict(list)

n_folds = 20
n_hard_trials = 50

# Get all indices
n_total = len(dataset)
all_indices = list(range(n_total))

for alpha in alphas:
    print(f"\n{'='*80}")
    print(f"ALPHA = {alpha:.2f}")
    print(f"{'='*80}\n")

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
    hp.setdefault('violation_mode', 'minmax')
    hp.setdefault('squash_temp', 1.0)
    hp.setdefault('lr', 0.01)

    print(f"Hyperparameters: temp={hp['temp']}, beta={hp['beta']}, lambda={hp['lambda_']}")

    # ========================================================================
    # LEARNED MODEL SCORES (20-fold CV)
    # ========================================================================
    print(f"\nLearned model evaluation ({n_folds}-fold CV)...")

    fold_size = n_total // n_folds

    for fold in range(n_folds):
        if (fold + 1) % 5 == 0:
            print(f"  Fold {fold+1}/{n_folds}...")

        # Create fold split
        test_start = fold * fold_size
        test_end = (fold + 1) * fold_size if fold < n_folds - 1 else n_total

        fold_test_idx = all_indices[test_start:test_end]
        fold_train_val_idx = all_indices[:test_start] + all_indices[test_end:]

        # Split train/val
        np.random.seed(42 + fold)
        np.random.shuffle(fold_train_val_idx)
        fold_n_train = int(0.8 * len(fold_train_val_idx))
        fold_train_idx = fold_train_val_idx[:fold_n_train]
        fold_val_idx = fold_train_val_idx[fold_n_train:]

        # Create noise dict for this fold
        noise_dict = {i: np.random.uniform(-1, 1) for i in range(n_total)}

        # Get feature dimension
        sample_x, sample_y = dataset[0]
        input_dim = sample_x['features'].shape[1]

        # Train model
        model = LogisticClaimScorer(input_dim=input_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        trainer = Trainer(model, optimizer, scheduler, hp)

        device = torch.device('cpu')

        best_state, _ = trainer.fit(
            dataset, fold_train_idx, fold_val_idx, noise_dict,
            n_epochs=100, alpha=alpha, cal_ratio=hp['cal_ratio'],
            device=device, patience=10
        )

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        # Collect learned scores on test set with labels
        with torch.no_grad():
            for idx in fold_test_idx:
                x, y = dataset[idx]
                scores = model(x['features']).squeeze(-1).cpu().numpy()
                labels = y.cpu().numpy()
                # Store (score, label) tuples
                for score, label in zip(np.atleast_1d(scores), np.atleast_1d(labels)):
                    all_learned_scores[alpha].append((float(score), bool(label)))

    print(f"  ✓ Collected {len(all_learned_scores[alpha])} learned scores")

    # ========================================================================
    # HARD BASELINE SCORES (50 trials with beta_mix=0.5)
    # ========================================================================
    print(f"\nHard baseline evaluation ({n_hard_trials} trials with beta_mix=0.5)...")

    beta_mix = 0.5  # Hard baseline mixing parameter
    C = 6.0  # Constant for risk transformation

    for trial in range(n_hard_trials):
        if (trial + 1) % 10 == 0:
            print(f"  Trial {trial+1}/{n_hard_trials}...")

        # Random split for this trial
        np.random.seed(1000 + trial)
        trial_indices = all_indices.copy()
        np.random.shuffle(trial_indices)

        # Collect hard baseline scores with beta_mix descendant median mixing
        for idx in trial_indices:
            x, y = dataset[idx]
            question = dataset.raw_data['data'][idx]
            adj = x['adj']  # [n, n] adjacency matrix (parent->child)
            labels = y.cpu().numpy()
            n_claims = len(question['claims'])

            # Get base scores (frequency-score)
            base_scores = np.array([claim.get('frequency-score', 0.5) for claim in question['claims']])

            # Convert to risks: risk = C - score
            base_risks = C - base_scores

            # Apply beta_mix descendant median mixing (matching soft pipeline)
            mixed_risks = base_risks.copy()
            for i in range(n_claims):
                # Find descendants (children) of this node
                desc_indices = np.where(adj[i, :] == 1)[0]
                if len(desc_indices) > 0:
                    # Compute median of descendant risks
                    descendant_median = np.median(base_risks[desc_indices])
                    # Mix: risk_mixed = (1 - beta_mix) * risk + beta_mix * median(descendants)
                    mixed_risks[i] = (1 - beta_mix) * base_risks[i] + beta_mix * descendant_median

            # Convert back to scores: score = C - risk
            mixed_scores = C - mixed_risks

            # Collect all mixed scores with labels as (score, label) tuples
            for score, label in zip(mixed_scores, labels):
                all_hard_scores[alpha].append((float(score), bool(label)))

    print(f"  ✓ Collected {len(all_hard_scores[alpha])} hard baseline scores (with beta_mix={beta_mix})")

# ============================================================================
# CREATE VISUALIZATIONS
# ============================================================================
print(f"\n{'='*80}")
print("CREATING VISUALIZATIONS")
print(f"{'='*80}\n")

output_dir = Path('results/model_score_analysis')
output_dir.mkdir(parents=True, exist_ok=True)

# Create separate histogram plots for each alpha (split by TRUE/FALSE claims)
for alpha in alphas:
    # Extract scores and labels
    score_label_pairs_learned = all_learned_scores[alpha]
    score_label_pairs_hard = all_hard_scores[alpha]

    # Separate scores by label (TRUE/FALSE)
    learned_scores = np.array([s for s, l in score_label_pairs_learned])
    learned_labels = np.array([l for s, l in score_label_pairs_learned])
    hard_scores = np.array([s for s, l in score_label_pairs_hard])
    hard_labels = np.array([l for s, l in score_label_pairs_hard])

    # Compute z-score normalization (like case study)
    # Compute global mean/std for learned and hard
    learned_mean = learned_scores.mean()
    learned_std = learned_scores.std()
    hard_mean = hard_scores.mean()
    hard_std = hard_scores.std()

    # Normalize to z-scores
    learned_z = (learned_scores - learned_mean) / learned_std if learned_std > 0 else learned_scores
    hard_z = (hard_scores - hard_mean) / hard_std if hard_std > 0 else hard_scores

    # Split by TRUE/FALSE
    learned_z_true = learned_z[learned_labels]
    learned_z_false = learned_z[~learned_labels]
    hard_z_true = hard_z[hard_labels]
    hard_z_false = hard_z[~hard_labels]

    # Determine common bins for z-scores
    all_z_scores = np.concatenate([learned_z, hard_z])
    z_bins = np.linspace(all_z_scores.min(), all_z_scores.max(), 30)

    # Create single combined plot with color-coded bars for better comparison
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Define z-score bins for comparison
    z_bins = np.linspace(-3, 3, 31)  # 30 bins from -3 to 3
    bin_width = z_bins[1] - z_bins[0]

    # Compute histograms
    hist_learned_true, _ = np.histogram(learned_z_true, bins=z_bins, density=True)
    hist_learned_false, _ = np.histogram(learned_z_false, bins=z_bins, density=True)
    hist_hard_true, _ = np.histogram(hard_z_true, bins=z_bins, density=True)
    hist_hard_false, _ = np.histogram(hard_z_false, bins=z_bins, density=True)

    # Bin centers for plotting
    bin_centers = (z_bins[:-1] + z_bins[1:]) / 2

    # Create grouped bar chart with offset positions
    bar_width = bin_width * 0.2  # Each bar takes 20% of bin width

    # Plot bars with different colors and patterns for each combination
    ax.bar(bin_centers - 1.5*bar_width, hist_learned_true, width=bar_width,
           label='Learned (TRUE)', color='#2E7D32', alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.bar(bin_centers - 0.5*bar_width, hist_learned_false, width=bar_width,
           label='Learned (FALSE)', color='#C62828', alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.bar(bin_centers + 0.5*bar_width, hist_hard_true, width=bar_width,
           label='Hard (TRUE)', color='#7CB342', alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.bar(bin_centers + 1.5*bar_width, hist_hard_false, width=bar_width,
           label='Hard (FALSE)', color='#EF5350', alpha=0.85, edgecolor='black', linewidth=0.3)

    # Add mean lines
    ax.axvline(learned_z_true.mean(), color='#2E7D32', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(learned_z_false.mean(), color='#C62828', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(hard_z_true.mean(), color='#7CB342', linestyle=':', linewidth=2, alpha=0.8)
    ax.axvline(hard_z_false.mean(), color='#EF5350', linestyle=':', linewidth=2, alpha=0.8)

    ax.set_xlabel('Z-Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title(f'Score Distribution Comparison (α={alpha:.2f})', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(-3, 3)

    # Add statistics text box (without n= counts)
    stats_text = (
        f'TRUE Claims:\n'
        f'  Learned: μ={learned_z_true.mean():.3f}, σ={learned_z_true.std():.3f}\n'
        f'  Hard: μ={hard_z_true.mean():.3f}, σ={hard_z_true.std():.3f}\n'
        f'  Δμ = {learned_z_true.mean() - hard_z_true.mean():.3f}\n'
        f'\n'
        f'FALSE Claims:\n'
        f'  Learned: μ={learned_z_false.mean():.3f}, σ={learned_z_false.std():.3f}\n'
        f'  Hard: μ={hard_z_false.mean():.3f}, σ={hard_z_false.std():.3f}\n'
        f'  Δμ = {learned_z_false.mean() - hard_z_false.mean():.3f}'
    )
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=7.5, family='monospace')

    plt.tight_layout()
    plt.savefig(output_dir / f'histogram_by_correctness_alpha_{alpha:.2f}.png', dpi=300)
    plt.close()

    # Create PDF version without title
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    ax.bar(bin_centers - 1.5*bar_width, hist_learned_true, width=bar_width,
           label='Learned (TRUE)', color='#2E7D32', alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.bar(bin_centers - 0.5*bar_width, hist_learned_false, width=bar_width,
           label='Learned (FALSE)', color='#C62828', alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.bar(bin_centers + 0.5*bar_width, hist_hard_true, width=bar_width,
           label='Hard (TRUE)', color='#7CB342', alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.bar(bin_centers + 1.5*bar_width, hist_hard_false, width=bar_width,
           label='Hard (FALSE)', color='#EF5350', alpha=0.85, edgecolor='black', linewidth=0.3)

    ax.axvline(learned_z_true.mean(), color='#2E7D32', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(learned_z_false.mean(), color='#C62828', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(hard_z_true.mean(), color='#7CB342', linestyle=':', linewidth=2, alpha=0.8)
    ax.axvline(hard_z_false.mean(), color='#EF5350', linestyle=':', linewidth=2, alpha=0.8)

    ax.set_xlabel('Z-Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    # No title for PDF
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(-3, 3)

    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=7.5, family='monospace')

    plt.tight_layout()
    plt.savefig(output_dir / f'histogram_by_correctness_alpha_{alpha:.2f}.pdf')
    plt.close()

    print(f"✓ Saved: {output_dir / f'histogram_by_correctness_alpha_{alpha:.2f}.pdf'} and .png")

# Create summary statistics comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: Mean scores
ax = axes[0, 0]
learned_means = [np.mean([s for s, l in all_learned_scores[a]]) for a in alphas]
hard_means = [np.mean([s for s, l in all_hard_scores[a]]) for a in alphas]
ax.plot(alphas, learned_means, 'o-', label='Learned Model', linewidth=2, markersize=8)
ax.plot(alphas, hard_means, 's-', label='Hard Baseline', linewidth=2, markersize=8)
ax.set_xlabel('Alpha', fontsize=11)
ax.set_ylabel('Mean Score', fontsize=11)
ax.set_title('Mean Score vs Alpha', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Std scores
ax = axes[0, 1]
learned_stds = [np.std([s for s, l in all_learned_scores[a]]) for a in alphas]
hard_stds = [np.std([s for s, l in all_hard_scores[a]]) for a in alphas]
ax.plot(alphas, learned_stds, 'o-', label='Learned Model', linewidth=2, markersize=8)
ax.plot(alphas, hard_stds, 's-', label='Hard Baseline', linewidth=2, markersize=8)
ax.set_xlabel('Alpha', fontsize=11)
ax.set_ylabel('Std Score', fontsize=11)
ax.set_title('Score Std Dev vs Alpha', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Difference in means
ax = axes[1, 0]
mean_diffs = [learned_means[i] - hard_means[i] for i in range(len(alphas))]
ax.plot(alphas, mean_diffs, 'o-', linewidth=2, markersize=8, color='green')
ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xlabel('Alpha', fontsize=11)
ax.set_ylabel('Mean Difference (Learned - Hard)', fontsize=11)
ax.set_title('Score Mean Difference vs Alpha', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# Plot 4: KL divergence or overlap metric
ax = axes[1, 1]
overlaps = []
for alpha in alphas:
    learned = np.array([s for s, l in all_learned_scores[alpha]])
    hard = np.array([s for s, l in all_hard_scores[alpha]])

    # Compute histogram overlap (Bhattacharyya coefficient)
    bins = np.linspace(min(learned.min(), hard.min()),
                       max(learned.max(), hard.max()), 30)
    hist_learned, _ = np.histogram(learned, bins=bins, density=True)
    hist_hard, _ = np.histogram(hard, bins=bins, density=True)

    # Normalize
    hist_learned = hist_learned / hist_learned.sum()
    hist_hard = hist_hard / hist_hard.sum()

    # Bhattacharyya coefficient (higher = more overlap)
    overlap = np.sum(np.sqrt(hist_learned * hist_hard))
    overlaps.append(overlap)

ax.plot(alphas, overlaps, 'o-', linewidth=2, markersize=8, color='purple')
ax.set_xlabel('Alpha', fontsize=11)
ax.set_ylabel('Distribution Overlap (Bhattacharyya)', fontsize=11)
ax.set_title('Score Distribution Overlap vs Alpha', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'score_statistics.pdf')
plt.savefig(output_dir / 'score_statistics.png', dpi=300)
print(f"✓ Saved: {output_dir / 'score_statistics.pdf'}")

# Save raw data
results = {
    'alphas': alphas,
    'learned_scores': {str(a): [{'score': float(s), 'label': bool(l)} for s, l in all_learned_scores[a]] for a in alphas},
    'hard_scores': {str(a): [{'score': float(s), 'label': bool(l)} for s, l in all_hard_scores[a]] for a in alphas},
    'statistics': {
        str(a): {
            'learned_mean': float(np.mean([s for s, l in all_learned_scores[a]])),
            'learned_std': float(np.std([s for s, l in all_learned_scores[a]])),
            'hard_mean': float(np.mean([s for s, l in all_hard_scores[a]])),
            'hard_std': float(np.std([s for s, l in all_hard_scores[a]])),
            'mean_difference': float(np.mean([s for s, l in all_learned_scores[a]]) - np.mean([s for s, l in all_hard_scores[a]])),
            'n_true_claims': int(sum([l for s, l in all_learned_scores[a]])),
            'n_false_claims': int(sum([not l for s, l in all_learned_scores[a]]))
        }
        for a in alphas
    }
}

with open(output_dir / 'score_analysis.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Saved: {output_dir / 'score_analysis.json'}")

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE")
print(f"{'='*80}")
print(f"Results saved to: {output_dir}")
