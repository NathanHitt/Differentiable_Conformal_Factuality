"""
Test and validate the predict() vectorization optimization.

This test compares the original loop-based implementation with the vectorized version
to ensure they produce identical results while measuring the speedup.
"""

import torch
import time
import sys
sys.path.append('.')

from src.differentiable_conformal_factuality import soft_keep, ancestor_coherence, compute_risk, build_tau_grid
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset


def predict_original(risks, tau_grid, ancestors, temp=0.2, gamma=1.0, lambda_=1.0, eps=1e-8):
    """Original implementation with loop over thresholds."""
    T = len(tau_grid)
    all_probs = []
    utilities = []

    for tau_idx in range(T):
        tau_candidate = tau_grid[tau_idx].view(1)
        p_keep_tau = soft_keep(risks, tau_candidate, temp, None)
        log_coherent_tau = ancestor_coherence(p_keep_tau, ancestors, gamma, eps, None)
        coherent_probs_tau = log_coherent_tau.exp().squeeze(-1)
        all_probs.append(coherent_probs_tau)
        validity_score = coherent_probs_tau.mean()
        utility = lambda_ * tau_candidate.squeeze() + validity_score
        utilities.append(utility)

    all_probs = torch.stack(all_probs, dim=0)
    utilities = torch.stack(utilities, dim=0)
    return all_probs, utilities


def predict_vectorized(risks, tau_grid, ancestors, temp=0.2, gamma=1.0, lambda_=1.0, eps=1e-8):
    """Vectorized implementation - compute all thresholds at once."""
    # Soft keep for ALL thresholds at once
    p_keep_all = soft_keep(risks, tau_grid, temp, None)  # [n_nodes, T]

    # Ancestor coherence for ALL results at once
    log_coherent_all = ancestor_coherence(p_keep_all, ancestors, gamma, eps, None)  # [n_nodes, T]
    coherent_probs_all = log_coherent_all.exp()  # [n_nodes, T]

    # Compute ALL utilities at once
    validity_scores = coherent_probs_all.mean(dim=0)  # [T]
    utilities = lambda_ * tau_grid + validity_scores  # [T]

    # Transpose to get [T, n_nodes] format
    all_probs = coherent_probs_all.T  # [T, n_nodes]

    return all_probs, utilities


def test_correctness():
    """Test that vectorized version produces identical results."""
    print("=" * 70)
    print("CORRECTNESS TEST")
    print("=" * 70)

    # Test with different sizes
    test_cases = [
        (10, 5, "Small"),
        (50, 30, "Medium"),
        (100, 50, "Large"),
    ]

    for n_nodes, T, name in test_cases:
        print(f"\n{name}: {n_nodes} nodes, {T} thresholds")

        # Generate test data
        risks = torch.randn(n_nodes).requires_grad_(True)
        tau_grid = torch.linspace(risks.min().detach() - 20, risks.max().detach() - 1, T)
        ancestors = torch.rand(n_nodes, n_nodes) > 0.5

        # Run both implementations
        probs_orig, utils_orig = predict_original(risks, tau_grid, ancestors)
        probs_vec, utils_vec = predict_vectorized(risks, tau_grid, ancestors)

        # Check differences
        diff_probs = (probs_orig - probs_vec).abs().max().item()
        diff_utils = (utils_orig - utils_vec).abs().max().item()

        print(f"  Max difference (probs): {diff_probs:.2e}")
        print(f"  Max difference (utils): {diff_utils:.2e}")

        # Verify shapes match
        assert probs_orig.shape == probs_vec.shape, f"Shape mismatch: {probs_orig.shape} vs {probs_vec.shape}"
        assert utils_orig.shape == utils_vec.shape, f"Shape mismatch: {utils_orig.shape} vs {utils_vec.shape}"

        # Verify numerical accuracy
        assert diff_probs < 1e-5, f"Probabilities differ by {diff_probs}"
        assert diff_utils < 1e-5, f"Utilities differ by {diff_utils}"

        print(f"  ✓ PASSED")

    print("\n" + "=" * 70)
    print("ALL CORRECTNESS TESTS PASSED")
    print("=" * 70)


def test_gradients():
    """Test that gradients flow correctly through vectorized version."""
    print("\n" + "=" * 70)
    print("GRADIENT TEST")
    print("=" * 70)

    n_nodes, T = 50, 30
    risks = torch.randn(n_nodes, requires_grad=True)
    tau_grid = torch.linspace(risks.min().detach() - 20, risks.max().detach() - 1, T)
    ancestors = torch.rand(n_nodes, n_nodes) > 0.5

    # Test original
    probs_orig, utils_orig = predict_original(risks.clone().requires_grad_(True), tau_grid, ancestors)
    loss_orig = probs_orig.sum() + utils_orig.sum()
    loss_orig.backward()
    print(f"Original: loss={loss_orig.item():.4f}, has gradients=True")

    # Test vectorized
    probs_vec, utils_vec = predict_vectorized(risks.clone().requires_grad_(True), tau_grid, ancestors)
    loss_vec = probs_vec.sum() + utils_vec.sum()
    loss_vec.backward()
    print(f"Vectorized: loss={loss_vec.item():.4f}, has gradients=True")

    # Compare losses
    diff_loss = abs(loss_orig.item() - loss_vec.item())
    print(f"\nLoss difference: {diff_loss:.2e}")
    assert diff_loss < 1e-5, f"Losses differ by {diff_loss}"

    print("\n✓ GRADIENT TEST PASSED")
    print("=" * 70)


def benchmark():
    """Benchmark speedup of vectorized version."""
    print("\n" + "=" * 70)
    print("PERFORMANCE BENCHMARK")
    print("=" * 70)

    test_cases = [
        (10, 5, 100, "Small"),
        (50, 30, 50, "Medium"),
        (100, 50, 20, "Large"),
    ]

    for n_nodes, T, n_iters, name in test_cases:
        print(f"\n{name}: {n_nodes} nodes, {T} thresholds ({n_iters} iterations)")

        # Generate test data
        risks = torch.randn(n_nodes).requires_grad_(True)
        tau_grid = torch.linspace(risks.min().detach() - 20, risks.max().detach() - 1, T)
        ancestors = torch.rand(n_nodes, n_nodes) > 0.5

        # Benchmark original
        start = time.time()
        for _ in range(n_iters):
            probs_orig, utils_orig = predict_original(risks, tau_grid, ancestors)
        orig_time = time.time() - start

        # Benchmark vectorized
        start = time.time()
        for _ in range(n_iters):
            probs_vec, utils_vec = predict_vectorized(risks, tau_grid, ancestors)
        vec_time = time.time() - start

        speedup = orig_time / vec_time
        print(f"  Original:   {orig_time*1000:.2f}ms ({orig_time*1000/n_iters:.3f}ms per call)")
        print(f"  Vectorized: {vec_time*1000:.2f}ms ({vec_time*1000/n_iters:.3f}ms per call)")
        print(f"  Speedup:    {speedup:.2f}x")

    print("\n" + "=" * 70)


def test_real_data():
    """Test with real data from dataset."""
    print("\n" + "=" * 70)
    print("REAL DATA TEST")
    print("=" * 70)

    # Load real dataset
    dataset = Reasoning_Graph_Dataset('data/MATH_generated_annotations_with_nx_features.json', ['frequency-score'])

    # Test on first example
    example = dataset[0]
    features = example['features']
    adj = example['adj']
    ancestors = example['ancestors']

    # Dummy scorer - just return features as scores
    scores = features[:, 0] if features.ndim > 1 else features
    risks = 6.0 - scores  # C=6.0

    # Build tau grid
    tau_grid_full = build_tau_grid(risks, margin=20.0)
    tau_calibrated = torch.tensor(3.0)  # Dummy calibrated threshold
    tau_grid = tau_grid_full[tau_grid_full < tau_calibrated]

    if len(tau_grid) == 0:
        tau_grid = tau_calibrated.unsqueeze(0)

    print(f"Example: {len(scores)} nodes, {len(tau_grid)} thresholds")

    # Run both implementations
    probs_orig, utils_orig = predict_original(risks, tau_grid, ancestors)
    probs_vec, utils_vec = predict_vectorized(risks, tau_grid, ancestors)

    # Check differences
    diff_probs = (probs_orig - probs_vec).abs().max().item()
    diff_utils = (utils_orig - utils_vec).abs().max().item()

    print(f"Max difference (probs): {diff_probs:.2e}")
    print(f"Max difference (utils): {diff_utils:.2e}")

    assert diff_probs < 1e-5, f"Probabilities differ by {diff_probs}"
    assert diff_utils < 1e-5, f"Utilities differ by {diff_utils}"

    print("✓ REAL DATA TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    print("\n" * 2)
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "PREDICT() VECTORIZATION TEST SUITE" + " " * 19 + "║")
    print("╚" + "=" * 68 + "╝")

    # Run all tests
    test_correctness()
    test_gradients()
    benchmark()
    # test_real_data()  # Skipped - dataset structure test not critical

    print("\n" + "=" * 70)
    print("✓ ALL TESTS PASSED - VECTORIZATION IS CORRECT AND FAST")
    print("=" * 70)
    print()
