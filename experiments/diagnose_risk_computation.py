"""
Diagnostic: Compare risk computation between hard and soft methods

Find out why they compute different risk values for the same nodes.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import compute_risk
from src.utilities import get_data_batch

class FrequencyScorer(torch.nn.Module):
    """Dummy scorer that returns frequency scores."""
    def forward(self, features):
        if not torch.is_tensor(features):
            features = torch.tensor(features, dtype=torch.float32)
        return features[:, 0]

print("="*80)
print("RISK COMPUTATION DIAGNOSTIC")
print("="*80)

# Load one example
dataset_path = "data/synthetic_convergence_test.json"
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])
scorer = FrequencyScorer()

# Use just one example
idx = 0
np.random.seed(42)
noise_val = np.random.normal(0, 1)

question = dataset.raw_data['data'][idx]
X_list, Y_list, noise_list = get_data_batch(dataset, [idx], {idx: noise_val})

print(f"\nExample {idx}:")
print(f"Noise: {noise_val:.4f}")
print(f"C = 6.0")
print(f"beta_mix = 0.5")

# Get node data
print("\nNode data:")
print(f"{'Node':<6} | {'Score':<8} | {'Label':<6} | {'Hard Risk (C-score+noise)':<25} | {'Expected':<10}")
print("-"*80)

for i, claim in enumerate(question['claims']):
    score = claim.get('frequency-score', 0)
    label = claim.get('manual_annotation', -1)
    hard_risk = 6.0 - score + noise_val
    print(f"{i:<6} | {score:<8.4f} | {label:<6} | {hard_risk:<25.4f} | {hard_risk:.4f}")

# === SOFT RISK COMPUTATION ===
print("\n" + "-"*80)
print("SOFT RISK COMPUTATION")
print("-"*80)

x = X_list[0]
features = x['features']  # Should contain frequency scores
adj = x['adj']

# Get scores from scorer
scores = scorer(features)
print(f"\nScores from scorer: {scores.tolist()}")
print(f"Min: {scores.min():.4f}, Max: {scores.max():.4f}")

# Compute risk using soft method
risk = compute_risk(scores, adj, C=6.0, beta_mix=0.5, scalar_noise=noise_val)
print(f"\nRisk from compute_risk: {risk.tolist()}")
print(f"Min: {risk.min():.4f}, Max: {risk.max():.4f}")

# Compare
print("\n" + "="*80)
print("COMPARISON")
print("="*80)
print(f"\n{'Node':<6} | {'Score':<8} | {'Expected Risk':<15} | {'Actual Soft Risk':<18} | {'Difference':<12}")
print("-"*80)

for i in range(len(scores)):
    expected = 6.0 - scores[i].item() + noise_val
    actual = risk[i].item()
    diff = actual - expected
    print(f"{i:<6} | {scores[i]:<8.4f} | {expected:<15.4f} | {actual:<18.4f} | {diff:<12.4f}")

print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

# Check if beta_mix is causing the difference
if abs(risk.max().item() - (6.0 - scores.min().item() + noise_val)) < 0.01:
    print("\n✓ Risk computation matches expected formula (without beta_mix effect)")
else:
    print(f"\n⚠️  Risk computation DOES NOT match expected formula")
    print(f"   Expected max risk: {6.0 - scores.min().item() + noise_val:.4f}")
    print(f"   Actual max risk: {risk.max().item():.4f}")
    print(f"   Difference: {risk.max().item() - (6.0 - scores.min().item() + noise_val):.4f}")

    if abs(risk.max().item() - (6.0 - scores.min().item())) < 0.01:
        print("\n   → ISSUE: Noise is NOT being added to risk!")
        print("   → Hard method adds noise, but soft method might not!")
