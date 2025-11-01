"""
Find the lambda value where beta convergence works.

Test beta convergence at different lambda values to find the "sweet spot".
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
print("FINDING CONVERGENCE LAMBDA")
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

# === HARD CALIBRATION ===
hard_cal_scores = []
for idx in indices:
    question = dataset.raw_data['data'][idx]
    score = r_score(question, noise_dict[idx], 'simult', 'graph',
                  beta=0.0, score_type='frequency-score')
    hard_cal_scores.append(score)

hard_threshold = compute_quantile(hard_cal_scores, alpha)
print(f"\nHard threshold: {hard_threshold:.4f}")

# === GRID SEARCH OVER LAMBDA ===
print("\n" + "="*80)
print("GRID SEARCH: Testing beta convergence at different lambda values")
print("="*80)

# Try different lambda values
lambda_candidates = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

# For each lambda, test beta sweep
beta_test_values = [1.0, 10.0, 100.0, 1000.0]

print("\nLooking for lambda where threshold DECREASES as beta INCREASES")
print("(indicating convergence to a stable value)\n")

best_lambda = None
best_slope = float('inf')

for lambda_val in lambda_candidates:
    print(f"\nLambda = {lambda_val:.2f}")
    print(f"{'Beta':<10} | {'Threshold':<12}")
    print("-"*30)

    thresholds = []
    for beta_val in beta_test_values:
        soft_threshold = soft_calibrate(
            X_cal, Y_cal, noise_cal, scorer, alpha,
            C=6.0,
            beta_mix=0.0,
            margin=1000.0,
            temp=0.001,
            beta=beta_val,
            squash_temp=0.001,
            gamma=1.0,
            lambda_=lambda_val,
            violation_mode='exponential',
            regularization_strength=1e-10  # Very small for quantile convergence
        )
        thresholds.append(float(soft_threshold))
        print(f"{beta_val:<10.1f} | {float(soft_threshold):<12.4f}")

    # Compute slope (change in threshold per log-unit of beta)
    log_betas = [np.log10(b) for b in beta_test_values]
    slope = (thresholds[-1] - thresholds[0]) / (log_betas[-1] - log_betas[0])

    # Compute distance to hard threshold at highest beta
    distance = abs(thresholds[-1] - hard_threshold)

    print(f"  Slope: {slope:.4f}")
    print(f"  Distance from hard (at beta=1000): {distance:.4f}")

    # Good convergence: small positive slope (stabilizing) and getting closer to hard
    if slope > 0 and slope < 2.0:  # Small positive slope
        if abs(slope) < abs(best_slope):
            best_slope = slope
            best_lambda = lambda_val

print("\n" + "="*80)
print("RESULTS")
print("="*80)

if best_lambda is not None:
    print(f"\nBest lambda: {best_lambda:.2f}")
    print(f"  Slope: {best_slope:.4f}")
    print("\nThis lambda shows the most stable beta convergence.")
else:
    print("\nNo lambda found with good convergence behavior.")
    print("The soft method may require a different formulation.")
