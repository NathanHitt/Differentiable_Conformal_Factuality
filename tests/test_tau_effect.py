"""
Test to verify that tau parameter affects violation scores
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import compute_nonconformity_score

print("="*80)
print("TAU PARAMETER EFFECT TEST")
print("="*80)

# Load dataset
dataset_path = "data/MATH_open_subclaims_with_scores_and_semantic_eval.json"
use_cols = ["frequency-score"]
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)

# Get example 3
x, y = dataset[3]
scorer = ForwardScorer(feature_index=0)

# Test with different tau values
tau_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]
results = []

print(f"\nTesting {len(tau_values)} different tau values...")
print(f"Example: index=3, nodes={x['features'].shape[0]}, labels={y}")
print()

for tau in tau_values:
    nc_score = compute_nonconformity_score(
        x=x,
        y=y,
        noise_val=0.0,
        scorer=scorer,
        C=6.0,
        beta_mix=0.5,
        temp=0.2,
        beta=8.0,
        gamma=1.0,
        lambda_=1.0,
        tau=tau,  # This should now have an effect!
        debugger=None  # No debug output
    )
    results.append((tau, nc_score.item()))
    print(f"  tau={tau:6.1f} → nonconformity_score={nc_score.item():8.4f}")

print()
print("="*80)
print("ANALYSIS")
print("="*80)

# Check if tau actually has an effect
unique_scores = set(score for _, score in results)
if len(unique_scores) == 1:
    print("❌ FAILED: All tau values produce the same nonconformity score!")
    print(f"   Score: {results[0][1]}")
else:
    print(f"✅ SUCCESS: tau parameter affects output ({len(unique_scores)} unique scores)")
    print(f"   Min score: {min(results, key=lambda x: x[1])}")
    print(f"   Max score: {max(results, key=lambda x: x[1])}")

    # Check monotonicity
    increasing = all(results[i][1] <= results[i+1][1] for i in range(len(results)-1))
    decreasing = all(results[i][1] >= results[i+1][1] for i in range(len(results)-1))

    if increasing:
        print("   Behavior: Monotonically INCREASING with tau")
    elif decreasing:
        print("   Behavior: Monotonically DECREASING with tau")
    else:
        print("   Behavior: Non-monotonic")

print("="*80)
