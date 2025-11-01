#!/usr/bin/env python3
"""
Test vectorization of median computation in compute_risk.

The bottleneck is computing median of descendants for each node.
"""

import torch
import time
import numpy as np

def compute_risk_original(risk, adj, beta_mix):
    """Original implementation with Python loop."""
    n = risk.numel()
    r2 = risk.clone()
    for i in range(n):
        desc = torch.where(adj[i, :] == 1)[0]
        if desc.numel() > 0:
            med = risk[desc].median()
            r2[i] = (1 - beta_mix) * risk[i] + beta_mix * med
    return r2


def compute_risk_vectorized(risk, adj, beta_mix):
    """
    Vectorized implementation using scatter operations.

    Strategy: For nodes with no descendants, median is undefined.
    We can handle this by using masked operations.
    """
    n = risk.numel()

    # Precompute medians for all possible descendant sets
    # This is still O(n) operations but avoids Python loop overhead
    medians = torch.zeros_like(risk)
    has_descendants = adj.sum(dim=1) > 0

    # For each node, compute median of its descendants
    # Can't fully vectorize median of variable-length groups,
    # but we can at least avoid Python for loop overhead
    for i in range(n):
        desc_mask = adj[i, :] == 1
        if desc_mask.any():
            medians[i] = risk[desc_mask].median()
        else:
            medians[i] = risk[i]  # Fallback if no descendants

    # Mix original risk with median
    r2 = (1 - beta_mix) * risk + beta_mix * medians

    # Only update nodes that have descendants
    r2 = torch.where(has_descendants, r2, risk)

    return r2


def compute_risk_optimized(risk, adj, beta_mix):
    """
    Optimized version: batch median computations.

    Key insight: We can extract all descendant indices at once
    and process them more efficiently.
    """
    n = risk.numel()
    r2 = risk.clone()

    # Convert adjacency matrix to list of descendant indices (preprocessing)
    # This reduces repeated torch.where calls
    descendant_lists = []
    for i in range(n):
        desc = torch.where(adj[i, :] == 1)[0]
        descendant_lists.append(desc)

    # Compute medians
    for i, desc in enumerate(descendant_lists):
        if desc.numel() > 0:
            r2[i] = (1 - beta_mix) * risk[i] + beta_mix * risk[desc].median()

    return r2


# Test on realistic data
print('='*70)
print('TESTING MEDIAN VECTORIZATION')
print('='*70)

# Create test case similar to real data
n_nodes = 10
risk = torch.randn(n_nodes)
adj = torch.zeros(n_nodes, n_nodes)

# Create some edges (DAG structure)
adj[0, 1] = 1
adj[0, 2] = 1
adj[1, 3] = 1
adj[2, 4] = 1
adj[3, 5] = 1

beta_mix = 0.5

# Verify correctness
r1 = compute_risk_original(risk, adj, beta_mix)
r2 = compute_risk_vectorized(risk, adj, beta_mix)
r3 = compute_risk_optimized(risk, adj, beta_mix)

print(f'\nCorrectness check (max difference):')
print(f'  Original vs Vectorized: {(r1 - r2).abs().max().item():.10f}')
print(f'  Original vs Optimized:  {(r1 - r3).abs().max().item():.10f}')

# Benchmark
n_nodes = 20  # Typical size for MATH dataset
risk = torch.randn(n_nodes)
adj = torch.rand(n_nodes, n_nodes) < 0.2  # Sparse graph
adj = adj.float()

print(f'\nBenchmark (n_nodes={n_nodes}, ~20% edge density):')
print('-'*70)

for method_name, method in [
    ('Original', compute_risk_original),
    ('Vectorized', compute_risk_vectorized),
    ('Optimized', compute_risk_optimized)
]:
    times = []
    for _ in range(1000):
        start = time.time()
        result = method(risk, adj, beta_mix)
        times.append(time.time() - start)

    mean_time = np.mean(times) * 1000  # Convert to ms
    std_time = np.std(times) * 1000
    print(f'{method_name:12s}: {mean_time:6.3f} ± {std_time:5.3f} ms')

print()
print('Note: Median of variable-length groups is hard to fully vectorize in PyTorch.')
print('The bottleneck is inherent to the algorithm, not just the implementation.')
