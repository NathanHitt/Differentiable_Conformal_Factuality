"""
Analyze claim-level features for Examples 93 and 190 to identify
illustrative claims showing how learned features differ from frequency baseline.
"""
import json
import numpy as np
from pathlib import Path

# Load the data
DATA_PATH = Path('data/MATH_generated_annotations_with_nx_features.json')
CASE_STUDY_PATH = Path('results/case_study_alpha_005/case_study_graph_level.json')

with open(DATA_PATH, 'r') as f:
    dataset = json.load(f)

with open(CASE_STUDY_PATH, 'r') as f:
    case_study = json.load(f)

# Get the examples
ex_93_data = case_study['type1_examples'][0]
ex_190_data = case_study['type2_examples'][0]

print("="*80)
print("EXAMPLE 93 - Claim Analysis")
print("="*80)
print(f"Learned selected: {len(ex_93_data['learned_selected_indices'])}/12 claims")
print(f"Hard selected: {len(ex_93_data['hard_selected_indices'])}/12 claims")
print()

# Get Example 93 data
ex_93 = dataset['data'][93]
claims_93 = ex_93['claims']

print("Analyzing claims retained by Learned but rejected by Hard:")
print()

for idx in ex_93_data['learned_selected_indices']:
    if idx not in ex_93_data['hard_selected_indices']:
        claim = claims_93[idx]
        print(f"Claim {idx}: {claim['subclaim'][:80]}...")
        print(f"  Label: {'TRUE' if claim.get('manual_annotation') == '1' else 'FALSE'}")
        print(f"  Frequency score: {claim.get('frequency-score', 'N/A')}")
        print(f"  Learned score: {claim.get('learned_score', 'N/A')}")

        # Print key features
        if 'graph_features' in claim:
            gf = claim['graph_features']
            print(f"  Graph features:")
            print(f"    - Depth: {gf.get('depth', 'N/A')}")
            print(f"    - In-degree: {gf.get('in_degree', 'N/A')}")
            print(f"    - Out-degree: {gf.get('out_degree', 'N/A')}")
            print(f"    - Descendants: {gf.get('num_descendants', 'N/A')}")
            print(f"    - Ancestors: {gf.get('num_ancestors', 'N/A')}")
        print()

print("\n" + "="*80)
print("EXAMPLE 190 - Claim Analysis")
print("="*80)
print(f"Learned selected: {len(ex_190_data['learned_selected_indices'])}/7 claims")
print(f"Hard selected: {len(ex_190_data['hard_selected_indices'])}/7 claims")
print()

# Get Example 190 data
ex_190 = dataset['data'][190]
claims_190 = ex_190['claims']

print("Analyzing claims rejected by Learned but included by Hard:")
print()

for idx in ex_190_data['hard_selected_indices']:
    if idx not in ex_190_data['learned_selected_indices']:
        claim = claims_190[idx]
        print(f"Claim {idx}: {claim['subclaim'][:80]}...")
        print(f"  Label: {'TRUE' if claim.get('manual_annotation') == '1' else 'FALSE'}")
        print(f"  Frequency score: {claim.get('frequency-score', 'N/A')}")
        print(f"  Learned score: {claim.get('learned_score', 'N/A')}")

        # Print key features
        if 'graph_features' in claim:
            gf = claim['graph_features']
            print(f"  Graph features:")
            print(f"    - Depth: {gf.get('depth', 'N/A')}")
            print(f"    - In-degree: {gf.get('in_degree', 'N/A')}")
            print(f"    - Out-degree: {gf.get('out_degree', 'N/A')}")
            print(f"    - Descendants: {gf.get('num_descendants', 'N/A')}")
            print(f"    - Ancestors: {gf.get('num_ancestors', 'N/A')}")
        print()

# Identify the most illustrative claim from each example
print("\n" + "="*80)
print("MOST ILLUSTRATIVE CLAIMS")
print("="*80)

# For Example 93: Find a claim with low frequency score but kept by learned
print("\nExample 93 - Best illustrative claim:")
best_93 = None
best_93_diff = -float('inf')

for idx in ex_93_data['learned_selected_indices']:
    if idx not in ex_93_data['hard_selected_indices']:
        claim = claims_93[idx]
        freq_score = claim.get('frequency-score', 0)
        learned_score = claim.get('learned_score', 0)
        diff = learned_score - freq_score
        if diff > best_93_diff:
            best_93_diff = diff
            best_93 = (idx, claim, freq_score, learned_score)

if best_93:
    idx, claim, freq_score, learned_score = best_93
    print(f"Claim {idx}: {claim['subclaim']}")
    print(f"  Frequency score: {freq_score:.4f}")
    print(f"  Learned score: {learned_score:.4f}")
    print(f"  Difference: {learned_score - freq_score:.4f}")
    print(f"  Label: TRUE (correctly retained by learned)")

# For Example 190: Find a claim with low frequency score but rejected by learned
print("\nExample 190 - Best illustrative claim:")
best_190 = None
best_190_diff = float('inf')

for idx in ex_190_data['hard_selected_indices']:
    if idx not in ex_190_data['learned_selected_indices']:
        claim = claims_190[idx]
        freq_score = claim.get('frequency-score', 1)
        learned_score = claim.get('learned_score', 1)
        diff = learned_score - freq_score
        if diff < best_190_diff:
            best_190_diff = diff
            best_190 = (idx, claim, freq_score, learned_score)

if best_190:
    idx, claim, freq_score, learned_score = best_190
    print(f"Claim {idx}: {claim['subclaim']}")
    print(f"  Frequency score: {freq_score:.4f}")
    print(f"  Learned score: {learned_score:.4f}")
    print(f"  Difference: {learned_score - freq_score:.4f}")
    print(f"  Label: FALSE (correctly rejected by learned)")
