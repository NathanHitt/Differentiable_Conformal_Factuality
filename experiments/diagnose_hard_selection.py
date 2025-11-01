"""
Diagnostic: What does the hard method actually select?

Understand what subgraph and tau value the hard method selects.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.hard.non_conformity import r_score, simult_search

print("="*80)
print("HARD SELECTION DIAGNOSTIC")
print("="*80)

# Load one example
dataset_path = "data/synthetic_convergence_test.json"
dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])

# Use just one example
idx = 0
np.random.seed(42)
noise_val = np.random.normal(0, 1)

question = dataset.raw_data['data'][idx]

print(f"\nExample {idx}:")
print(f"Noise: {noise_val:.4f}")
print(f"Number of nodes: {len(question['claims'])}")

# Get the actual claims and their frequency scores
print("\nNode frequency scores:")
for i, claim in enumerate(question['claims']):
    score = claim.get('frequency-score', 0)
    label = claim.get('manual_annotation', -1)
    print(f"  Node {i}: score={score:.4f}, label={label}")

print("\nDependency graph:")
dep_graph = question.get('dep_graph', [])
for i, deps in enumerate(dep_graph):
    if any(d == 1 for d in deps):
        dep_nodes = [j for j, d in enumerate(deps) if d == 1]
        print(f"  Node {i} depends on: {dep_nodes}")

# === HARD SELECTION ===
print("\n" + "-"*80)
print("HARD SELECTION (simult_search)")
print("-"*80)

# Call simult_search to get all candidate subgraphs
U = simult_search(question, noise_val, score_type='frequency-score',
                 combine_w_graph_features=False, beta=0.0, mix_val=0, debug=False)

print(f"\nTotal candidate subgraphs: {len(U)}")
print(f"\nStructure of U[0]: {type(U[0])}, value: {U[0]}")
if len(U) > 1:
    print(f"Structure of U[1]: {type(U[1])}, value: {U[1]}")

print("\nAll subgraphs:")
print(f"{'Index':<6} | {'Structure'}")
print("-"*80)

for i, item in enumerate(U):
    print(f"{i:<6} | {item}")

print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

# Get the actual selected one (maximum valid risk)
hard_score = r_score(question, noise_val, 'simult', 'graph',
                    beta=0.0, score_type='frequency-score')

print(f"\nHard r_score returns: τ = {hard_score:.4f}")
print("\nThis should be the MAXIMUM risk among the subgraphs above.")

# Try to understand the structure - try both tuple and dict
if len(U) > 0:
    first = U[0]
    if isinstance(first, tuple) and len(first) == 2:
        print("\nU appears to be list of (nodes, risk) tuples")
        U_sorted = sorted(U, key=lambda x: x[1], reverse=True)
        print("\nTop subgraphs by risk (τ):")
        print(f"{'Rank':<6} | {'Risk (τ)':<10} | {'Nodes':<30}")
        print("-"*80)
        for rank, (nodes, risk) in enumerate(U_sorted[:10], 1):
            node_str = str(nodes)
            if len(node_str) > 28:
                node_str = node_str[:25] + "..."
            print(f"{rank:<6} | {risk:<10.4f} | {node_str:<30}")
