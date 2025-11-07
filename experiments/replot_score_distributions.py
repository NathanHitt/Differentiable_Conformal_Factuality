"""
Replot score distributions from saved JSON data with cleaner visualization.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load the saved data
input_file = Path('results/model_score_analysis/score_analysis.json')
output_dir = Path('results/model_score_analysis')
output_dir.mkdir(parents=True, exist_ok=True)

print(f"Loading data from {input_file}...")
with open(input_file, 'r') as f:
    data = json.load(f)

alphas = data['alphas']
print(f"Alphas: {alphas}")

# Process each alpha
for alpha in alphas:
    alpha_key = str(alpha)
    print(f"\nProcessing α={alpha:.2f}...")

    # Extract scores and labels
    learned_data = data['learned_scores'][alpha_key]
    hard_data = data['hard_scores'][alpha_key]

    learned_scores = np.array([d['score'] for d in learned_data])
    learned_labels = np.array([d['label'] for d in learned_data])
    hard_scores = np.array([d['score'] for d in hard_data])
    hard_labels = np.array([d['label'] for d in hard_data])

    # POOLED Z-score normalization (same scale for both learned and hard)
    all_scores = np.concatenate([learned_scores, hard_scores])
    pooled_mean = all_scores.mean()
    pooled_std = all_scores.std()

    learned_z = (learned_scores - pooled_mean) / pooled_std if pooled_std > 0 else learned_scores
    hard_z = (hard_scores - pooled_mean) / pooled_std if pooled_std > 0 else hard_scores

    # Split by correctness
    learned_z_true = learned_z[learned_labels]
    learned_z_false = learned_z[~learned_labels]
    hard_z_true = hard_z[hard_labels]
    hard_z_false = hard_z[~hard_labels]

    # Create 2x2 grid visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Even wider bins for better comparison (16 bins instead of 40)
    all_z = np.concatenate([learned_z, hard_z])
    z_min, z_max = all_z.min(), all_z.max()
    z_bins = np.linspace(z_min, z_max, 16)

    # ========== TOP LEFT: Learned vs Hard for FALSE claims (SWAPPED) ==========
    ax = axes[0, 0]
    ax.hist(hard_z_false, bins=z_bins, alpha=0.6, label='Hard Baseline', color='#FF9800', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_false, bins=z_bins, alpha=0.6, label='Learned', color='#1976D2', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('FALSE Claims: Learned vs Hard Baseline', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)

    # ========== TOP RIGHT: Learned vs Hard for TRUE claims (SWAPPED) ==========
    ax = axes[0, 1]
    ax.hist(hard_z_true, bins=z_bins, alpha=0.6, label='Hard Baseline', color='#FF9800', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_true, bins=z_bins, alpha=0.6, label='Learned', color='#1976D2', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('TRUE Claims: Learned vs Hard Baseline', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)

    # ========== BOTTOM LEFT: TRUE vs FALSE for Hard Baseline (SWAPPED) ==========
    ax = axes[1, 0]
    ax.hist(hard_z_false, bins=z_bins, alpha=0.6, label='FALSE', color='#EF5350', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(hard_z_true, bins=z_bins, alpha=0.6, label='TRUE', color='#66BB6A', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Hard Baseline: TRUE vs FALSE Claims', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)

    # Add separation metric
    separation_hard = hard_z_true.mean() - hard_z_false.mean()
    ax.text(0.02, 0.98, f'Separation = {separation_hard:.3f}', transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=10, fontweight='bold')

    # ========== BOTTOM RIGHT: TRUE vs FALSE for Learned Model (SWAPPED) ==========
    ax = axes[1, 1]
    ax.hist(learned_z_false, bins=z_bins, alpha=0.6, label='FALSE', color='#EF5350', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_true, bins=z_bins, alpha=0.6, label='TRUE', color='#66BB6A', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Learned Model: TRUE vs FALSE Claims', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)

    # Add separation metric
    separation_learned = learned_z_true.mean() - learned_z_false.mean()
    ax.text(0.02, 0.98, f'Separation = {separation_learned:.3f}', transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=10, fontweight='bold')

    # Overall title
    fig.suptitle(f'Score Distribution Comparison (α={alpha:.2f})', fontsize=14, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(output_dir / f'score_comparison_2x2_alpha_{alpha:.2f}.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Also create PDF version without overall title
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ========== TOP LEFT: FALSE claims (SWAPPED) ==========
    ax = axes[0, 0]
    ax.hist(hard_z_false, bins=z_bins, alpha=0.6, label='Hard Baseline', color='#FF9800', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_false, bins=z_bins, alpha=0.6, label='Learned', color='#1976D2', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('FALSE Claims: Learned vs Hard Baseline', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)

    # ========== TOP RIGHT: TRUE claims (SWAPPED) ==========
    ax = axes[0, 1]
    ax.hist(hard_z_true, bins=z_bins, alpha=0.6, label='Hard Baseline', color='#FF9800', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_true, bins=z_bins, alpha=0.6, label='Learned', color='#1976D2', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('TRUE Claims: Learned vs Hard Baseline', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)

    # ========== BOTTOM LEFT: Hard Baseline (SWAPPED) ==========
    ax = axes[1, 0]
    ax.hist(hard_z_false, bins=z_bins, alpha=0.6, label='FALSE', color='#EF5350', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(hard_z_true, bins=z_bins, alpha=0.6, label='TRUE', color='#66BB6A', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Hard Baseline: TRUE vs FALSE Claims', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)
    ax.text(0.02, 0.98, f'Separation = {separation_hard:.3f}', transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=10, fontweight='bold')

    # ========== BOTTOM RIGHT: Learned Model (SWAPPED) ==========
    ax = axes[1, 1]
    ax.hist(learned_z_false, bins=z_bins, alpha=0.6, label='FALSE', color='#EF5350', density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_true, bins=z_bins, alpha=0.6, label='TRUE', color='#66BB6A', density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Learned Model: TRUE vs FALSE Claims', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlim(z_min, z_max)
    ax.text(0.02, 0.98, f'Separation = {separation_learned:.3f}', transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / f'score_comparison_2x2_alpha_{alpha:.2f}.pdf', bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: score_comparison_2x2_alpha_{alpha:.2f}.pdf and .png")

print("\n✓ All plots generated!")
