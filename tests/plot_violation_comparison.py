"""
Plot comparison of violation modes across the pipeline stages:
1. Log validity (input)
2. Violation scores (after violation_from_logQ)
3. Soft supremum weights (effect on threshold selection)

Shows differences between minmax vs exponential modes and across squash_temp values.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import matplotlib.pyplot as plt
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import (
    compute_nonconformity_score,
    violation_from_logQ,
    soft_supremum_from_violation
)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
colors = {
    'minmax': '#1f77b4',  # Blue
    'exp_0.5': '#ff7f0e',  # Orange
    'exp_1.0': '#2ca02c',  # Green
    'exp_2.0': '#d62728',  # Red
    'exp_5.0': '#9467bd',  # Purple
}

print("="*80)
print("VIOLATION MODE COMPARISON VISUALIZATION")
print("="*80)

# Load dataset and get example
print("\nLoading dataset...")
dataset_path = "data/MATH_open_subclaims_with_scores_and_semantic_eval.json"
use_cols = ["frequency-score"]
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)

# Use example 3 (same as test_single_example.py)
example_idx = 3
x, y = dataset[example_idx]
scorer = ForwardScorer(feature_index=0)

print(f"Using example {example_idx}: {x['features'].shape[0]} nodes, labels={y.tolist()}")

# Hyperparameters
C = 6.0
beta_mix = 0.5
temp = 0.2
beta = 8.0
gamma = 1.0
lambda_ = 1.0
noise_val = 0.0

# Test configurations
configs = [
    ("minmax", 1.0, "Min-Max"),
    ("exponential", 0.5, "Exp (τ=0.5)"),
    ("exponential", 1.0, "Exp (τ=1.0)"),
    ("exponential", 2.0, "Exp (τ=2.0)"),
    ("exponential", 5.0, "Exp (τ=5.0)"),
]

# Storage for results
results = {}

print("\nComputing nonconformity scores for each configuration...")
for violation_mode, squash_temp, label in configs:
    print(f"  - {label}...")

    # Compute with return_cache to get intermediate values
    nc_score, cache = compute_nonconformity_score(
        x=x, y=y, noise_val=noise_val, scorer=scorer,
        C=C, beta_mix=beta_mix, temp=temp, beta=beta,
        gamma=gamma, lambda_=lambda_,
        violation_mode=violation_mode,
        squash_temp=squash_temp,
        return_cache=True
    )

    results[label] = {
        'mode': violation_mode,
        'temp': squash_temp,
        'nc_score': nc_score.item(),
        'cache': cache
    }

print("\nCreating visualization...")

# Create figure with subplots
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# ==============================================================================
# Row 1: Log Validity and Violation Scores
# ==============================================================================

# Get log_validity from any result (same for all)
log_validity = results[list(results.keys())[0]]['cache']['log_validity']
tau_list = results[list(results.keys())[0]]['cache']['tau_list']

ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(log_validity.numpy(), 'ko-', linewidth=2, markersize=8)
ax1.set_xlabel('Tau Grid Index', fontsize=11)
ax1.set_ylabel('Log Validity', fontsize=11)
ax1.set_title('(a) Log Validity Scores\n(Input to violation_from_logQ)', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='y=0')
ax1.legend()

# Plot violation scores for each mode
ax2 = fig.add_subplot(gs[0, 1])
for label, data in results.items():
    V = data['cache']['V']
    if 'Min-Max' in label:
        ax2.plot(V.numpy(), 'o-', linewidth=2.5, markersize=8, label=label, color=colors['minmax'])
    elif 'τ=0.5' in label:
        ax2.plot(V.numpy(), 's-', linewidth=2, markersize=7, label=label, color=colors['exp_0.5'])
    elif 'τ=1.0' in label:
        ax2.plot(V.numpy(), '^-', linewidth=2, markersize=7, label=label, color=colors['exp_1.0'])
    elif 'τ=2.0' in label:
        ax2.plot(V.numpy(), 'd-', linewidth=2, markersize=7, label=label, color=colors['exp_2.0'])
    elif 'τ=5.0' in label:
        ax2.plot(V.numpy(), 'v-', linewidth=2, markersize=7, label=label, color=colors['exp_5.0'])

ax2.set_xlabel('Tau Grid Index', fontsize=11)
ax2.set_ylabel('Violation V', fontsize=11)
ax2.set_title('(b) Violation Scores\n(Output of violation_from_logQ)', fontsize=12, fontweight='bold')
ax2.legend(loc='best', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_ylim(-0.05, 1.05)

# Plot difference from minmax
ax3 = fig.add_subplot(gs[0, 2])
V_minmax = results['Min-Max']['cache']['V'].numpy()
for label, data in results.items():
    if label == 'Min-Max':
        continue
    V = data['cache']['V'].numpy()
    diff = V - V_minmax

    if 'τ=0.5' in label:
        ax3.plot(diff, 's-', linewidth=2, markersize=7, label=label, color=colors['exp_0.5'])
    elif 'τ=1.0' in label:
        ax3.plot(diff, '^-', linewidth=2, markersize=7, label=label, color=colors['exp_1.0'])
    elif 'τ=2.0' in label:
        ax3.plot(diff, 'd-', linewidth=2, markersize=7, label=label, color=colors['exp_2.0'])
    elif 'τ=5.0' in label:
        ax3.plot(diff, 'v-', linewidth=2, markersize=7, label=label, color=colors['exp_5.0'])

ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
ax3.set_xlabel('Tau Grid Index', fontsize=11)
ax3.set_ylabel('Δ Violation (from Min-Max)', fontsize=11)
ax3.set_title('(c) Violation Difference\n(Exponential - Min-Max)', fontsize=12, fontweight='bold')
ax3.legend(loc='best', fontsize=9)
ax3.grid(True, alpha=0.3)

# ==============================================================================
# Row 2: Soft Supremum Weights and Tau Grid
# ==============================================================================

ax4 = fig.add_subplot(gs[1, 0])
ax4.plot(tau_list.numpy(), 'ko-', linewidth=2, markersize=8)
ax4.set_xlabel('Grid Index', fontsize=11)
ax4.set_ylabel('Tau Value', fontsize=11)
ax4.set_title('(d) Tau Grid\n(Candidate thresholds)', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3)

# Plot softmax weights
ax5 = fig.add_subplot(gs[1, 1])
for label, data in results.items():
    pi = data['cache']['pi']
    if 'Min-Max' in label:
        ax5.plot(pi.numpy(), 'o-', linewidth=2.5, markersize=8, label=label, color=colors['minmax'])
    elif 'τ=0.5' in label:
        ax5.plot(pi.numpy(), 's-', linewidth=2, markersize=7, label=label, color=colors['exp_0.5'])
    elif 'τ=1.0' in label:
        ax5.plot(pi.numpy(), '^-', linewidth=2, markersize=7, label=label, color=colors['exp_1.0'])
    elif 'τ=2.0' in label:
        ax5.plot(pi.numpy(), 'd-', linewidth=2, markersize=7, label=label, color=colors['exp_2.0'])
    elif 'τ=5.0' in label:
        ax5.plot(pi.numpy(), 'v-', linewidth=2, markersize=7, label=label, color=colors['exp_5.0'])

ax5.set_xlabel('Tau Grid Index', fontsize=11)
ax5.set_ylabel('Softmax Weight π', fontsize=11)
ax5.set_title('(e) Soft Supremum Weights\n(Influence on threshold)', fontsize=12, fontweight='bold')
ax5.legend(loc='best', fontsize=9)
ax5.grid(True, alpha=0.3)
ax5.set_yscale('log')

# Plot weighted contributions
ax6 = fig.add_subplot(gs[1, 2])
for label, data in results.items():
    pi = data['cache']['pi'].numpy()
    tau_vals = tau_list.numpy()
    contributions = pi * tau_vals

    if 'Min-Max' in label:
        ax6.bar(range(len(contributions)), contributions, alpha=0.7, label=label, color=colors['minmax'])
    elif 'τ=1.0' in label:
        ax6.bar(range(len(contributions)), contributions, alpha=0.5, label=label, color=colors['exp_1.0'])

ax6.set_xlabel('Tau Grid Index', fontsize=11)
ax6.set_ylabel('π �� τ (Contribution)', fontsize=11)
ax6.set_title('(f) Weighted Contributions\n(Min-Max vs Exp τ=1.0)', fontsize=12, fontweight='bold')
ax6.legend(loc='best', fontsize=9)
ax6.grid(True, alpha=0.3, axis='y')

# ==============================================================================
# Row 3: Summary Statistics and Comparison
# ==============================================================================

# Bar plot of final NC scores
ax7 = fig.add_subplot(gs[2, 0])
labels_list = list(results.keys())
nc_scores = [results[label]['nc_score'] for label in labels_list]
bar_colors = [colors['minmax'] if 'Min-Max' in label else
              colors['exp_0.5'] if 'τ=0.5' in label else
              colors['exp_1.0'] if 'τ=1.0' in label else
              colors['exp_2.0'] if 'τ=2.0' in label else
              colors['exp_5.0'] for label in labels_list]

bars = ax7.bar(range(len(labels_list)), nc_scores, color=bar_colors, alpha=0.7)
ax7.set_xticks(range(len(labels_list)))
ax7.set_xticklabels(labels_list, rotation=45, ha='right', fontsize=9)
ax7.set_ylabel('Nonconformity Score', fontsize=11)
ax7.set_title('(g) Final Nonconformity Scores\n(Lower = more claims retained)', fontsize=12, fontweight='bold')
ax7.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (bar, score) in enumerate(zip(bars, nc_scores)):
    height = bar.get_height()
    ax7.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.3f}',
            ha='center', va='bottom', fontsize=8)

# Comparison table
ax8 = fig.add_subplot(gs[2, 1:])
ax8.axis('off')

table_data = []
table_data.append(['Mode', 'Temp', 'NC Score', 'Δ from Min-Max', 'Max Weight Idx'])

minmax_score = results['Min-Max']['nc_score']
for label, data in results.items():
    mode = 'MinMax' if data['mode'] == 'minmax' else 'Exp'
    temp = f"{data['temp']:.1f}"
    nc = f"{data['nc_score']:.4f}"
    delta = f"{data['nc_score'] - minmax_score:+.4f}"
    max_idx = int(data['cache']['pi'].argmax())

    table_data.append([mode, temp, nc, delta, str(max_idx)])

table = ax8.table(cellText=table_data, cellLoc='center', loc='center',
                 colWidths=[0.15, 0.12, 0.18, 0.22, 0.18])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Style header row
for i in range(5):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Alternate row colors
for i in range(1, len(table_data)):
    for j in range(5):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#E7E6E6')

        # Highlight min-max row
        if 'MinMax' in table_data[i][0]:
            table[(i, j)].set_facecolor('#D9E1F2')

ax8.set_title('(h) Comparison Summary\n', fontsize=12, fontweight='bold', pad=20)

# Main title
fig.suptitle(f'Violation Mode Comparison: Min-Max vs Exponential\nExample {example_idx}, {len(log_validity)} tau grid points',
             fontsize=14, fontweight='bold', y=0.995)

# Save figure
output_path = 'violation_mode_comparison.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n✓ Saved visualization to: {output_path}")

# Print summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"\nNonconformity Scores:")
for label, data in results.items():
    delta = data['nc_score'] - minmax_score
    print(f"  {label:20s}: {data['nc_score']:.4f}  (Δ = {delta:+.4f})")

print(f"\nInterpretation:")
print(f"  - Lower NC score → Lower threshold → More claims retained")
print(f"  - Min-Max: {minmax_score:.4f} (baseline)")
print(f"  - Best retention: {min(results.items(), key=lambda x: x[1]['nc_score'])[0]}")
print(f"  - Worst retention: {max(results.items(), key=lambda x: x[1]['nc_score'])[0]}")

print("\n" + "="*80)
print(f"Visualization saved to: {output_path}")
print("="*80)

# Don't show interactively in non-GUI environments
# plt.show()
