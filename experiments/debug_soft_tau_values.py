"""
Debug script to understand why soft predictions reject everything.
Compare soft_tau vs hard_tau and their relationship to nonconformity scores.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.hard.non_conformity import r_score as hard_r_score
from src.differentiable_conformal_factuality import compute_nonconformity_score, soft_quantile
from src.utilities import compute_quantile

# Configuration
DATASET_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
FEATURE_COLS = ['frequency-score']
ALPHA = 0.05

# Load dataset
print("Loading dataset...")
dataset = Reasoning_Graph_Dataset(DATASET_PATH, FEATURE_COLS)
print(f"✓ Loaded {len(dataset)} examples\n")

# Use zero noise
noise_dict = {i: 0.0 for i in range(len(dataset))}

# Create scorer
scorer = ForwardScorer(feature_index=0)

# Use first 50 examples as calibration
cal_idx = list(range(50))

# Hyperparameters
HYPERPARAMS = {
    'C': 6.0,
    'beta_mix': 0.5,
    'temp': 0.01,
    'beta': 10.0,
    'cutoff_temp': 0.001,
    'squash_temp': 0.001,
    'gamma': 1.0,
    'lambda_': 1.0,
    'violation_mode': 'exponential',
    'margin': 1000.0
}

print("=" * 80)
print("COMPUTING CALIBRATION SCORES")
print("=" * 80)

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

print(f"\nSoft calibration scores (first 10):")
print(f"  {soft_cal_scores[:10]}")
print(f"  Min: {min(soft_cal_scores):.4f}, Max: {max(soft_cal_scores):.4f}")
print(f"  Mean: {np.mean(soft_cal_scores):.4f}, Std: {np.std(soft_cal_scores):.4f}")

# Compute hard calibration scores
with torch.no_grad():
    for idx in cal_idx:
        scores = scorer(dataset.x[idx]['features']).detach().cpu().numpy()
        scores_list = np.atleast_1d(scores).tolist()
        for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
            claim['frequency-score'] = scores_list[claim_idx]

hard_cal_scores = []
for idx in cal_idx:
    question = dataset.raw_data['data'][idx]
    score = hard_r_score(
        question, noise_dict[idx],
        method='simult', anno_type='graph',
        beta=HYPERPARAMS['beta_mix'],
        score_type='frequency-score'
    )
    hard_cal_scores.append(score)

print(f"\nHard calibration scores (first 10):")
print(f"  {hard_cal_scores[:10]}")
print(f"  Min: {min(hard_cal_scores):.4f}, Max: {max(hard_cal_scores):.4f}")
print(f"  Mean: {np.mean(hard_cal_scores):.4f}, Std: {np.std(hard_cal_scores):.4f}")

# Clean up
for idx in cal_idx:
    for claim in dataset.raw_data['data'][idx]['claims']:
        claim.pop('frequency-score', None)

print("\n" + "=" * 80)
print("COMPARING QUANTILE METHODS")
print("=" * 80)

# Compute taus with different methods
print(f"\nAlpha = {ALPHA}")
print("-" * 80)

# Method 1: Hard quantile for soft scores
soft_tau_hard_quantile = compute_quantile(soft_cal_scores, ALPHA)
print(f"Soft tau (hard quantile):     {soft_tau_hard_quantile:.4f}")

# Method 2: Soft quantile for soft scores (different regularization strengths)
for reg_strength in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
    soft_tau_soft_quantile = soft_quantile(
        torch.tensor(soft_cal_scores, dtype=torch.float32),
        q=ALPHA,
        regularization_strength=reg_strength
    ).item()
    print(f"Soft tau (soft quantile, reg={reg_strength:.0e}): {soft_tau_soft_quantile:.4f}")

# Method 3: Hard quantile for hard scores
hard_tau = compute_quantile(hard_cal_scores, ALPHA)
print(f"\nHard tau (hard quantile):     {hard_tau:.4f}")

print("\n" + "=" * 80)
print("ANALYSIS")
print("=" * 80)

print(f"""
Key observations:
1. Soft scores range: [{min(soft_cal_scores):.2f}, {max(soft_cal_scores):.2f}]
2. Hard scores range: [{min(hard_cal_scores):.2f}, {max(hard_cal_scores):.2f}]
3. Soft tau (hard quantile): {soft_tau_hard_quantile:.2f}
4. Hard tau: {hard_tau:.2f}

The soft nonconformity scores are on a completely different scale than hard scores!
This explains why soft predictions reject everything - the tau threshold doesn't
match the scale of the soft nonconformity scores.
""")
