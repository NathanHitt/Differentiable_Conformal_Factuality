"""
Diagnostic: Test effect of lambda on convergence

Maybe we need lambda → ∞ for proper convergence?
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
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
print("LAMBDA EFFECT ON CONVERGENCE")
print("="*80)

# Load synthetic data
dataset_path = "data/synthetic_convergence_test.json"
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])
scorer = FrequencyScorer()

# Use a small subset
n = 20
indices = list(range(n))
alpha = 0.05

# Generate noise
np.random.seed(42)
noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

# Prepare data
X_cal, Y_cal, noise_cal = get_data_batch(dataset, indices, noise_dict)

print(f"\nCalibration set size: {len(indices)}")
print(f"Alpha: {alpha}")

# === HARD CALIBRATION ===
hard_cal_scores = []
for idx in indices:
    question = dataset.raw_data['data'][idx]
    score = r_score(question, noise_dict[idx], 'simult', 'graph',
                  beta=0.0, score_type='frequency-score')
    hard_cal_scores.append(score)

hard_threshold = compute_quantile(hard_cal_scores, alpha)
print(f"\nHard threshold: {hard_threshold:.4f}")

# === SOFT CALIBRATION WITH VARYING LAMBDA ===
print("\n" + "-"*80)
print("SOFT CALIBRATION (varying lambda, beta=1000)")
print("-"*80)
print("\nFixed params: beta_mix=0.0, margin=1000, temp=0.001, beta=1000, squash_temp=0.001, gamma=1.0")
print()

lambda_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0]

print(f"{'Lambda':<10} | {'Soft Threshold':<15} | {'Distance':<15} | {'% Difference':<15}")
print("-"*80)

for lambda_val in lambda_values:
    soft_threshold = soft_calibrate(
        X_cal, Y_cal, noise_cal, scorer, alpha,
        C=6.0,
        beta_mix=0.0,
        margin=1000.0,
        temp=0.001,
        beta=1000.0,
        squash_temp=0.001,
        gamma=1.0,
        lambda_=lambda_val,  # VARYING
        violation_mode='exponential'
    )

    distance = abs(float(soft_threshold) - hard_threshold)
    pct_diff = (distance / hard_threshold) * 100 if hard_threshold != 0 else float('inf')

    print(f"{lambda_val:<10.1f} | {float(soft_threshold):<15.4f} | {distance:<15.4f} | {pct_diff:<15.2f}%")

print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

print("\nTheory: lambda weights the violation penalty in the utility function:")
print("  utility = tau - lambda * V")
print("  As lambda → ∞, violations become infinitely costly")
print("  This should force selection of only valid subgraphs (V ≈ 0)")
