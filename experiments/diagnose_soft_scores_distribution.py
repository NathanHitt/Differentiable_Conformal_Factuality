"""
Diagnose why soft_quantile is returning ~325 instead of ~999.
We need to understand the distribution of soft calibration scores.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import matplotlib.pyplot as plt

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import compute_nonconformity_score, soft_quantile
from src.utilities import compute_quantile

# Configuration
DATASET_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
FEATURE_COLS = ['frequency-score']

# Load dataset
print("Loading dataset...")
dataset = Reasoning_Graph_Dataset(DATASET_PATH, FEATURE_COLS)
print(f"✓ Loaded {len(dataset)} examples\n")

# Use zero noise
noise_dict = {i: 0.0 for i in range(len(dataset))}

# Create scorer
scorer = ForwardScorer(feature_index=0)

# Use 50/50 split like in clean_confusion_matrix_cv.py
np.random.seed(42)
all_indices = list(range(len(dataset)))
np.random.shuffle(all_indices)
split_point = len(all_indices) // 2
cal_idx = all_indices[:split_point]

print(f"Calibration set size: {len(cal_idx)} examples")

# Test both margin values
for margin in [20.0, 1000.0]:
    print("\n" + "=" * 80)
    print(f"MARGIN = {margin}")
    print("=" * 80)

    HYPERPARAMS = {
        'C': 6.0,
        'beta_mix': 0.5,
        'temp': 0.01,
        'beta': 1.0,
        'cutoff_temp': 0.001,
        'squash_temp': 0.001,
        'gamma': 1.0,
        'lambda_': 1.0,
        'violation_mode': 'exponential',
        'margin': margin
    }

    # Compute soft calibration scores
    soft_cal_scores = []
    for idx in cal_idx:
        x, y = dataset[idx]
        with torch.no_grad():
            soft_score = compute_nonconformity_score(
                x=x, y=y, noise_val=noise_dict[idx],
                scorer=scorer,
                C=HYPERPARAMS['C'],
                beta_mix=HYPERPARAMS['beta_mix'],
                margin=HYPERPARAMS['margin'],
                temp=HYPERPARAMS['temp'],
                beta=HYPERPARAMS['beta'],
                gamma=HYPERPARAMS['gamma'],
                lambda_=HYPERPARAMS['lambda_'],
                violation_mode=HYPERPARAMS['violation_mode'],
                squash_temp=HYPERPARAMS['squash_temp'],
                debugger=None
            )
        soft_cal_scores.append(soft_score.item())

    print(f"\nSoft calibration scores statistics:")
    print(f"  Count: {len(soft_cal_scores)}")
    print(f"  Min: {min(soft_cal_scores):.4f}")
    print(f"  Max: {max(soft_cal_scores):.4f}")
    print(f"  Mean: {np.mean(soft_cal_scores):.4f}")
    print(f"  Median: {np.median(soft_cal_scores):.4f}")
    print(f"  Std: {np.std(soft_cal_scores):.4f}")
    print(f"  25th percentile: {np.percentile(soft_cal_scores, 25):.4f}")
    print(f"  75th percentile: {np.percentile(soft_cal_scores, 75):.4f}")
    print(f"  90th percentile: {np.percentile(soft_cal_scores, 90):.4f}")
    print(f"  95th percentile: {np.percentile(soft_cal_scores, 95):.4f}")
    print(f"  99th percentile: {np.percentile(soft_cal_scores, 99):.4f}")

    # Distribution
    print(f"\nScore distribution:")
    bins = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    hist, _ = np.histogram(soft_cal_scores, bins=bins)
    for i in range(len(bins)-1):
        print(f"  [{bins[i]:4.0f}, {bins[i+1]:4.0f}): {hist[i]:3d} ({hist[i]/len(soft_cal_scores)*100:.1f}%)")

    # Quantile comparison
    print(f"\nQuantile methods for alpha=0.05:")
    hard_q = compute_quantile(soft_cal_scores, 0.05)
    soft_q = soft_quantile(
        torch.tensor(soft_cal_scores, dtype=torch.float32),
        q=0.05,
        regularization_strength=1e-4
    ).item()

    print(f"  Hard quantile: {hard_q:.4f}")
    print(f"  Soft quantile: {soft_q:.4f}")
    print(f"  Difference: {soft_q - hard_q:.4f}")

    # What index does hard quantile select?
    n = len(soft_cal_scores)
    target_idx = int(np.ceil((n + 1) * (1 - 0.05))) - 1
    sorted_scores = sorted(soft_cal_scores)
    print(f"\nHard quantile calculation:")
    print(f"  Formula: ceil((n+1)*(1-alpha)) - 1 = ceil(({n}+1)*0.95) - 1 = {target_idx}")
    print(f"  Selected score: sorted_scores[{target_idx}] = {sorted_scores[target_idx]:.4f}")
    print(f"  Scores near target: {sorted_scores[max(0,target_idx-2):min(n,target_idx+3)]}")

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)
print("""
The issue is likely that:
1. With margin=1000, most soft scores are still low (not reaching 999)
2. The soft scores distribution is heavily skewed towards lower values
3. Hard quantile picks a specific index that happens to be a low value
4. Soft quantile properly computes the 95th percentile of the actual distribution

The real question: WHY are soft scores not reaching ~999 with margin=1000?
This suggests the soft nonconformity computation itself may not be using margin correctly.
""")
