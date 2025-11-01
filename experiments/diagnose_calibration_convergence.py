"""
Diagnostic: Test FULL calibration convergence

Compare hard r_score vs soft calibrate with varying beta.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import calibrate as soft_calibrate
from src.hard.non_conformity import r_score
from src.utilities import compute_quantile, get_data_batch

class FrequencyScorer(torch.nn.Module):
    """Dummy scorer that returns frequency scores."""
    def forward(self, features):
        if not torch.is_tensor(features):
            features = torch.tensor(features, dtype=torch.float32)
        return features[:, 0]

print("="*80)
print("CALIBRATION CONVERGENCE DIAGNOSTIC")
print("="*80)

# Load synthetic data
dataset_path = "data/synthetic_convergence_test.json"
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])
scorer = FrequencyScorer()

print(f"\nDataset: {dataset_path}")
print(f"Total examples: {len(dataset)}")

# Use a small subset for speed
n = 20
indices = list(range(n))
alpha = 0.05

# Generate noise
np.random.seed(42)
noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

# Prepare data
X_cal, Y_cal, noise_cal = get_data_batch(dataset, indices, noise_dict)

print(f"Calibration set size: {len(indices)}")
print(f"Alpha: {alpha}")

# === HARD CALIBRATION ===
print("\n" + "-"*80)
print("HARD CALIBRATION (using r_score)")
print("-"*80)

hard_cal_scores = []
for idx in indices:
    question = dataset.raw_data['data'][idx]
    score = r_score(question, noise_dict[idx], 'simult', 'graph',
                  beta=0.0, score_type='frequency-score')
    hard_cal_scores.append(score)

hard_threshold = compute_quantile(hard_cal_scores, alpha)
print(f"Hard threshold: {hard_threshold:.4f}")
print(f"Hard scores (first 5): {[f'{s:.4f}' for s in hard_cal_scores[:5]]}")

# === SOFT CALIBRATION WITH VARYING BETA ===
print("\n" + "-"*80)
print("SOFT CALIBRATION (varying beta)")
print("-"*80)
print("\nSetting ALL other params to converged values:")
print("  temp = 0.001 (very small)")
print("  squash_temp = 0.001 (very small)")
print("  gamma = 1.0")
print("  lambda_ = 1.0")
print("  beta_mix = 0.0 (NO MIXING - to match hard method)")
print("  margin = 1000.0 (large, to match hard method)")
print()

beta_values = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 2000.0]

print(f"{'Beta':<10} | {'Soft Threshold':<15} | {'Distance':<15} | {'% Difference':<15}")
print("-"*80)

for beta in beta_values:
    soft_threshold = soft_calibrate(
        X_cal, Y_cal, noise_cal, scorer, alpha,
        C=6.0,
        beta_mix=0.0,  # NO MIXING - to match hard!
        margin=1000.0,  # LARGE margin - to match hard!
        temp=0.001,  # CONVERGED
        beta=beta,   # VARYING
        squash_temp=0.001,  # CONVERGED
        gamma=1.0,
        lambda_=1.0,
        violation_mode='exponential'
    )

    distance = abs(float(soft_threshold) - hard_threshold)
    pct_diff = (distance / hard_threshold) * 100 if hard_threshold != 0 else float('inf')

    print(f"{beta:<10.1f} | {float(soft_threshold):<15.4f} | {distance:<15.4f} | {pct_diff:<15.2f}%")

print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

# Test at very high beta
beta_high = 2000.0
soft_threshold_high = soft_calibrate(
    X_cal, Y_cal, noise_cal, scorer, alpha,
    C=6.0, beta_mix=0.0, margin=1000.0, temp=0.001, beta=beta_high,
    squash_temp=0.001, gamma=1.0, lambda_=1.0,
    violation_mode='exponential'
)

distance_final = abs(float(soft_threshold_high) - hard_threshold)
print(f"\nAt beta={beta_high}:")
print(f"  Soft threshold: {float(soft_threshold_high):.6f}")
print(f"  Hard threshold: {hard_threshold:.6f}")
print(f"  Distance: {distance_final:.6f}")

if distance_final < 0.1:
    print(f"\n✓ GOOD CONVERGENCE: Distance < 0.1")
elif distance_final < 0.5:
    print(f"\n~ MODERATE CONVERGENCE: Distance < 0.5 but not tight")
else:
    print(f"\n✗ POOR CONVERGENCE: Distance = {distance_final:.4f}")
    print("\nPossible reasons:")
    print("  1. Other soft operations (sigmoid, coherence) not fully converged")
    print("  2. Violation computation still soft")
    print("  3. Quantile computation using soft relaxation")
