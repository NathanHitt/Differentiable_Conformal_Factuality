"""
Diagnostic: Print out actual tau values in soft calibration

See why tau values are negative.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import compute_nonconformity_score
from src.hard.non_conformity import r_score
from src.utilities import compute_quantile, get_data_batch

class FrequencyScorer(torch.nn.Module):
    """Dummy scorer that returns frequency scores."""
    def forward(self, features):
        if not torch.is_tensor(features):
            features = torch.tensor(features, dtype=torch.float32)
        return features[:, 0]

print("="*80)
print("TAU VALUES DIAGNOSTIC")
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

x = X_list[0]
y = Y_list[0]

print(f"\nExample {idx}:")
print(f"Noise: {noise_val:.4f}")
print(f"Number of nodes: {len(question['claims'])}")

# === HARD VERSION ===
print("\n" + "-"*80)
print("HARD VERSION")
print("-"*80)

hard_score = r_score(question, noise_val, 'simult', 'graph',
                    beta=0.0, score_type='frequency-score')
print(f"Hard r_score (risk τ): {hard_score:.4f}")

# === SOFT VERSION ===
print("\n" + "-"*80)
print("SOFT VERSION (beta=1000.0, all other params converged)")
print("-"*80)

# Compute with return_cache to see internals
tau_tilde, cache = compute_nonconformity_score(
    x, y, noise_val, scorer,
    C=6.0,
    beta_mix=0.5,
    margin=1000.0,  # LARGE margin for compatibility with hard
    temp=0.001,
    beta=1000.0,
    gamma=1.0,
    lambda_=1.0,
    violation_mode='exponential',
    squash_temp=0.001,
    eps_keep=1e-8,
    eps_val=1e-6,
    return_cache=True
)

print(f"\nSoft tau_tilde (from supremum): {tau_tilde:.4f}")
print(f"\nTau list (grid of possible τ values):")
tau_list = cache['tau_list']
print(f"  Min: {tau_list.min():.4f}")
print(f"  Max: {tau_list.max():.4f}")
print(f"  Values: {tau_list.tolist()}")

print(f"\nViolations V:")
V = cache['V']
print(f"  Min: {V.min():.4f}")
print(f"  Max: {V.max():.4f}")
print(f"  Values: {V.tolist()}")

print(f"\nSupremum probabilities π (should concentrate on best τ):")
pi = cache['pi']
top_5 = torch.topk(pi, min(5, len(pi)))
for prob, idx_val in zip(top_5.values, top_5.indices):
    print(f"  τ={tau_list[idx_val]:.4f}: π={prob:.6f} (V={V[idx_val]:.4f})")

print(f"\nRisk scores (before supremum):")
risk = cache['risk']
print(f"  Min: {risk.min():.4f}")
print(f"  Max: {risk.max():.4f}")

print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

if tau_list.min() < 0:
    print("\n⚠️  WARNING: Tau list contains NEGATIVE values!")
    print("This suggests the tau_list construction is wrong.")
    print("Tau should represent RISK, which should be positive.")
else:
    print("\n✓ Tau list is all positive (good)")

if tau_tilde < 0:
    print(f"\n⚠️  WARNING: Soft tau_tilde is NEGATIVE ({tau_tilde:.4f})")
    print("This is incorrect - the supremum should select a positive tau value.")
else:
    print(f"\n✓ Soft tau_tilde is positive ({tau_tilde:.4f})")
