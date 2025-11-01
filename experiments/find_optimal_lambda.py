"""
Find optimal lambda for beta convergence.

Test lambda in range [0.2, 0.6] to find where beta convergence works.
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
print("FINDING OPTIMAL LAMBDA FOR BETA CONVERGENCE")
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
print(f"Calibration set size: {len(indices)}")
print(f"Alpha: {alpha}")

# === GRID SEARCH OVER LAMBDA ===
print("\n" + "="*80)
print("TESTING BETA CONVERGENCE AT DIFFERENT LAMBDA VALUES")
print("="*80)

# Refined lambda search
lambda_candidates = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# Beta sweep for testing convergence
beta_test_values = [0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0]

print("\nFixed params:")
print("  beta_mix = 0.0 (no mixing, matches hard)")
print("  margin = 1000.0 (large, matches hard)")
print("  temp = 0.001 (converged)")
print("  squash_temp = 0.001 (converged)")
print("  gamma = 1.0")
print("  regularization_strength = 1e-4 (default)")
print()

results = {}

for lambda_val in lambda_candidates:
    print(f"\nLambda = {lambda_val:.2f}")
    print(f"{'Beta':<10} | {'Threshold':<12} | {'Distance':<12}")
    print("-"*50)

    thresholds = []
    distances = []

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
            regularization_strength=1e-4  # Default value
        )

        threshold_val = float(soft_threshold)
        distance = abs(threshold_val - hard_threshold)

        thresholds.append(threshold_val)
        distances.append(distance)

        print(f"{beta_val:<10.1f} | {threshold_val:<12.4f} | {distance:<12.4f}")

    # Analyze convergence behavior
    # 1. Is distance decreasing as beta increases?
    initial_distance = distances[0]
    final_distance = distances[-1]
    convergence_improvement = initial_distance - final_distance

    # 2. Is threshold stabilizing (low variance in last few values)?
    last_3_thresholds = thresholds[-3:]
    stability = np.std(last_3_thresholds)

    # 3. Is final threshold close to hard threshold?
    final_closeness = final_distance

    results[lambda_val] = {
        'thresholds': thresholds,
        'distances': distances,
        'convergence_improvement': convergence_improvement,
        'stability': stability,
        'final_closeness': final_closeness,
        'final_threshold': thresholds[-1]
    }

    print(f"  Convergence improvement: {convergence_improvement:.4f}")
    print(f"  Stability (std of last 3): {stability:.4f}")
    print(f"  Final distance from hard: {final_closeness:.4f}")

# === ANALYSIS ===
print("\n" + "="*80)
print("ANALYSIS: FINDING BEST LAMBDA")
print("="*80)

print("\nRanking by different criteria:\n")

# Rank by convergence improvement (distance decreasing)
print("1. Convergence Improvement (initial_dist - final_dist):")
sorted_by_improvement = sorted(results.items(),
                               key=lambda x: x[1]['convergence_improvement'],
                               reverse=True)
for rank, (lam, res) in enumerate(sorted_by_improvement[:5], 1):
    print(f"   {rank}. λ={lam:.2f}: improvement={res['convergence_improvement']:.4f}")

# Rank by stability (low variance in final values)
print("\n2. Stability (lower is better):")
sorted_by_stability = sorted(results.items(),
                             key=lambda x: x[1]['stability'])
for rank, (lam, res) in enumerate(sorted_by_stability[:5], 1):
    print(f"   {rank}. λ={lam:.2f}: stability={res['stability']:.4f}")

# Rank by final closeness to hard threshold
print("\n3. Final Closeness to Hard Threshold:")
sorted_by_closeness = sorted(results.items(),
                             key=lambda x: x[1]['final_closeness'])
for rank, (lam, res) in enumerate(sorted_by_closeness[:5], 1):
    print(f"   {rank}. λ={lam:.2f}: distance={res['final_closeness']:.4f}, threshold={res['final_threshold']:.4f}")

# Compute overall score (weighted combination)
print("\n4. Overall Score (balanced):")
for lam, res in results.items():
    # Normalize metrics
    norm_improvement = res['convergence_improvement'] / max(r['convergence_improvement'] for r in results.values())
    norm_stability = 1 - (res['stability'] / max(r['stability'] for r in results.values()))  # Invert (lower is better)
    norm_closeness = 1 - (res['final_closeness'] / max(r['final_closeness'] for r in results.values()))  # Invert

    # Weighted score: 40% improvement, 30% stability, 30% closeness
    overall_score = 0.4 * norm_improvement + 0.3 * norm_stability + 0.3 * norm_closeness
    results[lam]['overall_score'] = overall_score

sorted_by_overall = sorted(results.items(),
                          key=lambda x: x[1]['overall_score'],
                          reverse=True)

for rank, (lam, res) in enumerate(sorted_by_overall[:5], 1):
    print(f"   {rank}. λ={lam:.2f}: score={res['overall_score']:.4f}")

# === RECOMMENDATION ===
best_lambda = sorted_by_overall[0][0]
best_res = sorted_by_overall[0][1]

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)

print(f"\nBest lambda: {best_lambda:.2f}")
print(f"  Overall score: {best_res['overall_score']:.4f}")
print(f"  Convergence improvement: {best_res['convergence_improvement']:.4f}")
print(f"  Stability: {best_res['stability']:.4f}")
print(f"  Final distance from hard: {best_res['final_closeness']:.4f}")
print(f"  Final threshold: {best_res['final_threshold']:.4f}")
print(f"  Hard threshold: {hard_threshold:.4f}")

print(f"\n✓ Use lambda={best_lambda:.2f} for convergence tests with:")
print(f"   - beta_mix = 0.0")
print(f"   - margin = 1000.0")
print(f"   - regularization_strength = 1e-4")
