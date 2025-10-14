"""
Test to demonstrate how tau and violation_offset affect claim retention
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import compute_nonconformity_score

print("="*80)
print("VIOLATION_OFFSET AND TAU PARAMETER EFFECT TEST")
print("="*80)

# Load dataset
dataset_path = "data/MATH_open_subclaims_with_scores_and_semantic_eval.json"
use_cols = ["frequency-score"]
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)

# Get example 3
x, y = dataset[3]
scorer = ForwardScorer(feature_index=0)

print(f"\nExample: index=3, nodes={x['features'].shape[0]}, labels={y.tolist()}")
print()

# Test 1: Effect of tau (with offset=0)
print("="*80)
print("TEST 1: Effect of TAU (with violation_offset=0)")
print("="*80)
print("Lower tau → sharper transition → more selective → higher NC score")
print()

tau_values = [0.1, 0.5, 1.0, 2.0, 5.0]
for tau in tau_values:
    nc_score = compute_nonconformity_score(
        x=x, y=y, noise_val=0.0, scorer=scorer,
        C=6.0, beta_mix=0.5, temp=0.2, beta=8.0,
        gamma=1.0, lambda_=1.0,
        tau=tau, violation_offset=0.0,
        debugger=None
    )
    print(f"  tau={tau:4.1f}, offset={0.0:5.1f} → NC_score={nc_score.item():8.4f}")

# Test 2: Effect of violation_offset (with fixed tau=1.0)
print()
print("="*80)
print("TEST 2: Effect of VIOLATION_OFFSET (with tau=1.0)")
print("="*80)
print("Positive offset → easier to avoid violations → LOWER NC score → HIGHER retention")
print()

offset_values = [-5.0, -2.0, 0.0, 2.0, 5.0, 10.0]
for offset in offset_values:
    nc_score = compute_nonconformity_score(
        x=x, y=y, noise_val=0.0, scorer=scorer,
        C=6.0, beta_mix=0.5, temp=0.2, beta=8.0,
        gamma=1.0, lambda_=1.0,
        tau=1.0, violation_offset=offset,
        debugger=None
    )
    print(f"  tau={1.0:4.1f}, offset={offset:5.1f} → NC_score={nc_score.item():8.4f}")

# Test 3: Joint effect (grid search)
print()
print("="*80)
print("TEST 3: JOINT EFFECT OF TAU AND VIOLATION_OFFSET")
print("="*80)
print()

tau_grid = [0.5, 1.0, 2.0]
offset_grid = [-2.0, 0.0, 2.0, 5.0]

results = []
for tau in tau_grid:
    for offset in offset_grid:
        nc_score = compute_nonconformity_score(
            x=x, y=y, noise_val=0.0, scorer=scorer,
            C=6.0, beta_mix=0.5, temp=0.2, beta=8.0,
            gamma=1.0, lambda_=1.0,
            tau=tau, violation_offset=offset,
            debugger=None
        )
        results.append((tau, offset, nc_score.item()))

# Print as a table
print("      tau  |  offset  |  NC_score  | Note")
print("-----------|----------|------------|------------------------------")
for tau, offset, score in results:
    note = ""
    if offset > 2.0:
        note = "← Higher retention expected"
    elif offset < -1.0:
        note = "← Lower retention expected"
    print(f"      {tau:4.1f} |  {offset:6.1f}  |  {score:8.4f}  | {note}")

print()
print("="*80)
print("SUMMARY")
print("="*80)

min_result = min(results, key=lambda x: x[2])
max_result = max(results, key=lambda x: x[2])

print(f"Lowest NC score:  tau={min_result[0]}, offset={min_result[1]:5.1f} → {min_result[2]:.4f}")
print(f"Highest NC score: tau={max_result[0]}, offset={max_result[1]:5.1f} → {max_result[2]:.4f}")
print(f"Range: {max_result[2] - min_result[2]:.4f}")
print()
print("Lower NC score → Lower threshold → More claims retained")
print("Higher NC score → Higher threshold → Fewer claims retained")
print()
print("✅ To BOOST RETENTION: Use positive violation_offset (e.g., 2.0, 5.0, 10.0)")
print("✅ To REDUCE RETENTION: Use negative violation_offset (e.g., -5.0, -2.0)")
print("="*80)
