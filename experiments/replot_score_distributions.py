"""
Replot score distributions from saved JSON data with cleaner visualization.
Optimized for 2-column ICML format with individual plot outputs.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

def create_individual_plots(data, alpha, output_dir):
    """
    Create 4 individual plots for a given alpha, optimized for 2-column format.

    Args:
        data: Loaded JSON data
        alpha: Target alpha value
        output_dir: Output directory path
    """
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

    # Common bin settings
    all_z = np.concatenate([learned_z, hard_z])
    z_min, z_max = all_z.min(), all_z.max()
    z_bins = np.linspace(z_min, z_max, 16)

    # Calculate separation metrics
    separation_hard = hard_z_true.mean() - hard_z_false.mean()
    separation_learned = learned_z_true.mean() - learned_z_false.mean()

    # ========== PLOT 1: FALSE Claims - Learned vs Hard Baseline ==========
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(hard_z_false, bins=z_bins, alpha=0.6, label='Hard Baseline', color='#FF9800',
            density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_false, bins=z_bins, alpha=0.6, label='Learned', color='#1976D2',
            density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=14, fontweight='bold')
    ax.set_ylabel('Density', fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_xlim(z_min, z_max)
    plt.tight_layout()
    plt.savefig(output_dir / f'score_dist_false_claims_alpha_{alpha:.2f}.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'score_dist_false_claims_alpha_{alpha:.2f}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: score_dist_false_claims_alpha_{alpha:.2f}.pdf")

    # ========== PLOT 2: TRUE Claims - Learned vs Hard Baseline ==========
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(hard_z_true, bins=z_bins, alpha=0.6, label='Hard Baseline', color='#FF9800',
            density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_true, bins=z_bins, alpha=0.6, label='Learned', color='#1976D2',
            density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=14, fontweight='bold')
    ax.set_ylabel('Density', fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_xlim(z_min, z_max)
    plt.tight_layout()
    plt.savefig(output_dir / f'score_dist_true_claims_alpha_{alpha:.2f}.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'score_dist_true_claims_alpha_{alpha:.2f}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: score_dist_true_claims_alpha_{alpha:.2f}.pdf")

    # ========== PLOT 3: Hard Baseline - TRUE vs FALSE Claims ==========
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(hard_z_false, bins=z_bins, alpha=0.6, label='FALSE', color='#EF5350',
            density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(hard_z_true, bins=z_bins, alpha=0.6, label='TRUE', color='#66BB6A',
            density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=14, fontweight='bold')
    ax.set_ylabel('Density', fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_xlim(z_min, z_max)
    plt.tight_layout()
    plt.savefig(output_dir / f'score_dist_hard_baseline_alpha_{alpha:.2f}.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'score_dist_hard_baseline_alpha_{alpha:.2f}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: score_dist_hard_baseline_alpha_{alpha:.2f}.pdf")

    # ========== PLOT 4: Learned Model - TRUE vs FALSE Claims ==========
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(learned_z_false, bins=z_bins, alpha=0.6, label='FALSE', color='#EF5350',
            density=True, edgecolor='black', linewidth=0.8, hatch='//')
    ax.hist(learned_z_true, bins=z_bins, alpha=0.6, label='TRUE', color='#66BB6A',
            density=True, edgecolor='black', linewidth=0.8)
    ax.set_xlabel('Z-Score', fontsize=14, fontweight='bold')
    ax.set_ylabel('Density', fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_xlim(z_min, z_max)
    plt.tight_layout()
    plt.savefig(output_dir / f'score_dist_learned_model_alpha_{alpha:.2f}.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'score_dist_learned_model_alpha_{alpha:.2f}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: score_dist_learned_model_alpha_{alpha:.2f}.pdf")


def main():
    parser = argparse.ArgumentParser(description="Replot score distributions with ICML-optimized formatting")
    parser.add_argument('--input', default='results/model_score_analysis/score_analysis.json',
                        help='Path to score analysis JSON')
    parser.add_argument('--output', default='results/model_score_analysis',
                        help='Output directory')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Target alpha value (default: 0.05)')
    parser.add_argument('--all-alphas', action='store_true',
                        help='Process all alphas in the data')

    args = parser.parse_args()

    # Load the saved data
    input_file = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("SCORE DISTRIBUTION REPLOTTING")
    print("="*80)
    print(f"Input: {input_file}")
    print(f"Output: {output_dir}")

    with open(input_file, 'r') as f:
        data = json.load(f)

    available_alphas = data['alphas']
    print(f"Available alphas: {available_alphas}")

    if args.all_alphas:
        alphas_to_process = available_alphas
    else:
        # Check if requested alpha is available
        if args.alpha not in available_alphas:
            print(f"ERROR: Alpha {args.alpha} not found in data")
            print(f"Available alphas: {available_alphas}")
            return
        alphas_to_process = [args.alpha]

    print(f"Processing alphas: {alphas_to_process}")

    # Process each alpha
    for alpha in alphas_to_process:
        create_individual_plots(data, alpha, output_dir)

    print("\n" + "="*80)
    print("COMPLETE")
    print("="*80)
    print(f"Individual plots saved to: {output_dir}")
    print("Files generated per alpha:")
    print("  - score_dist_false_claims_alpha_X.XX.pdf/.png")
    print("  - score_dist_true_claims_alpha_X.XX.pdf/.png")
    print("  - score_dist_hard_baseline_alpha_X.XX.pdf/.png")
    print("  - score_dist_learned_model_alpha_X.XX.pdf/.png")


if __name__ == '__main__':
    main()
