"""
Debug: What's happening with soft calibrate?

Why are all thresholds returning 0.0?
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.differentiable_conformal_factuality import compute_nonconformity_score
from src.utilities import get_data_batch

class FrequencyScorer(torch.nn.Module):
    """Dummy scorer that returns frequency scores."""
    def forward(self, features):
        if not torch.is_tensor(features):
            features = torch.tensor(features, dtype=torch.float32)
        return features[:, 0]

print("="*80)
print("DEBUG SOFT CALIBRATE")
print("="*80)

# Load synthetic data
dataset_path = "data/synthetic_convergence_test.json"
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])
scorer = FrequencyScorer()

# Use first few examples
n = 5
indices = list(range(n))

# Generate noise
np.random.seed(42)
noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

# Prepare data
X_cal, Y_cal, noise_cal = get_data_batch(dataset, indices, noise_dict)

print(f"\nComputing nonconformity scores for {n} examples")
print(f"Parameters: beta_mix=0.0, margin=1000, temp=0.001, beta=1000, lambda=0.1\n")

# Compute nonconformity scores
taus = []
for i, (x, y, n_val) in enumerate(zip(X_cal, Y_cal, noise_cal)):
    print(f"\nExample {i}:")
    tau_est = compute_nonconformity_score(
        x, y, n_val, scorer,
        C=6.0,
        beta_mix=0.0,
        margin=1000.0,
        temp=0.001,
        beta=1000.0,
        gamma=1.0,
        lambda_=0.1,  # Small lambda
        violation_mode='exponential',
        squash_temp=0.001,
        eps_keep=1e-8,
        eps_val=1e-6
    )
    print(f"  Tau: {tau_est:.4f}")
    taus.append(tau_est)

print("\n" + "="*80)
print("ALL NONCONFORMITY SCORES")
print("="*80)

taus_tensor = torch.stack(taus)
print(f"\nTaus: {taus_tensor.tolist()}")
print(f"Min: {taus_tensor.min():.4f}")
print(f"Max: {taus_tensor.max():.4f}")
print(f"Mean: {taus_tensor.mean():.4f}")

# Compute quantile
alpha = 0.05
n_cal = len(taus)
q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
print(f"\nQuantile level q = {q:.4f} (for alpha={alpha})")
print(f"This should select approximately the {int(q*100)}th percentile")

# Hard quantile
hard_quantile_idx = int(np.ceil(q * n_cal)) - 1
hard_quantile = sorted([t.item() for t in taus])[hard_quantile_idx]
print(f"\nHard quantile: {hard_quantile:.4f}")

# Soft quantile
from src.differentiable_conformal_factuality import soft_quantile

soft_quant = soft_quantile(taus_tensor, q, regularization_strength=1e-10)
print(f"Soft quantile (reg=1e-10): {float(soft_quant):.4f}")

soft_quant_default = soft_quantile(taus_tensor, q, regularization_strength=1e-4)
print(f"Soft quantile (reg=1e-4, default): {float(soft_quant_default):.4f}")

print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

if abs(float(soft_quant)) < 1e-6:
    print("\n⚠️  WARNING: Soft quantile is near zero!")
    print("This might indicate:")
    print("  1. Numerical instability with very small regularization_strength")
    print("  2. All tau values are near zero")
    print("  3. Bug in soft_quantile implementation")
