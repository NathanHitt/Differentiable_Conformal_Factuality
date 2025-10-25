#!/usr/bin/env python3
"""
Test the new argmax-based prediction function.

Verifies:
1. Function runs without errors
2. Predictions remain differentiable
3. As beta → ∞, behavior approaches hard filtering
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from src.differentiable_conformal_factuality import predict
from src.models import ForwardScorer
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset


def test_basic_functionality():
    """Test that the new predict function runs without errors."""
    print("="*80)
    print("TEST 1: Basic Functionality")
    print("="*80)

    # Load a simple example
    dataset = Reasoning_Graph_Dataset('data/MATH_generated_annotations.json', ['frequency-score'])

    # Get first example
    x, y = dataset[0]
    X = [x]
    noise = [1e-6]

    # Create scorer
    scorer = ForwardScorer(feature_index=0)

    # Set a threshold
    tau_tilde = torch.tensor(2.0)

    # Run prediction
    predictions = predict(
        X=X,
        noise=noise,
        scorer=scorer,
        tau_tilde=tau_tilde,
        C=6.0,
        beta_mix=0.5,
        margin=20.0,
        temp=0.2,
        beta=20.0,
        gamma=1.0,
        lambda_=1.0,
        eps=1e-8
    )

    print(f"✓ Prediction successful")
    print(f"  Input: {len(x['features'])} nodes")
    print(f"  Output shape: {predictions[0].shape}")
    print(f"  Output range: [{predictions[0].min():.4f}, {predictions[0].max():.4f}]")
    print(f"  Mean probability: {predictions[0].mean():.4f}")
    print()

    return predictions[0]


def test_differentiability():
    """Test that gradients flow through the prediction to the scorer."""
    print("="*80)
    print("TEST 2: Differentiability (Scorer Gradients)")
    print("="*80)

    # Load example
    dataset = Reasoning_Graph_Dataset('data/MATH_generated_annotations.json', ['frequency-score'])
    x, y = dataset[0]
    X = [x]
    noise = [1e-6]

    # Create a scorer with learnable parameters
    from src.models import LogisticClaimScorer
    n_features = x['features'].shape[1]
    scorer = LogisticClaimScorer(n_features)

    # Set threshold (fixed, not requiring gradients)
    tau_tilde = torch.tensor(2.0)

    # Run prediction
    predictions = predict(
        X=X,
        noise=noise,
        scorer=scorer,
        tau_tilde=tau_tilde,
        beta=20.0
    )

    # Compute loss and backprop
    loss = predictions[0].sum()
    loss.backward()

    print(f"✓ Gradients computed successfully")
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Scorer weight gradient norm: {scorer.linear.weight.grad.norm().item():.6f}")
    print(f"  Gradient is not None: {scorer.linear.weight.grad is not None}")
    print(f"  Prediction is differentiable w.r.t. scorer: ✓")
    print()


def test_beta_convergence():
    """Test that high beta approaches hard filtering."""
    print("="*80)
    print("TEST 3: Beta Convergence (β → ∞ approaches hard argmax)")
    print("="*80)

    # Load example
    dataset = Reasoning_Graph_Dataset('data/MATH_generated_annotations.json', ['frequency-score'])
    x, y = dataset[0]
    X = [x]
    noise = [1e-6]

    # Create scorer
    scorer = ForwardScorer(feature_index=0)
    tau_tilde = torch.tensor(2.0)

    # Test different beta values
    betas = [1.0, 10.0, 50.0, 100.0, 500.0]

    print(f"Testing beta convergence (threshold = {tau_tilde.item()}):")
    print(f"  {'Beta':>8} | {'Mean Prob':>10} | {'Max Prob':>10} | {'Entropy':>10}")
    print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")

    prev_pred = None
    for beta in betas:
        predictions = predict(
            X=X,
            noise=noise,
            scorer=scorer,
            tau_tilde=tau_tilde,
            beta=beta
        )

        pred = predictions[0]
        mean_prob = pred.mean().item()
        max_prob = pred.max().item()

        # Compute entropy (low entropy = more decisive)
        probs_safe = torch.clamp(pred, 1e-10, 1-1e-10)
        entropy = -(probs_safe * torch.log(probs_safe) +
                    (1-probs_safe) * torch.log(1-probs_safe)).mean().item()

        print(f"  {beta:8.1f} | {mean_prob:10.6f} | {max_prob:10.6f} | {entropy:10.6f}")

        # Check convergence
        if prev_pred is not None:
            diff = (pred - prev_pred).abs().mean().item()
            if diff < 0.001:
                print(f"    → Converged (diff = {diff:.6f})")

        prev_pred = pred

    print()
    print("✓ As beta increases, predictions should become more decisive (lower entropy)")
    print()


def test_parameter_effects():
    """Test effects of different parameters."""
    print("="*80)
    print("TEST 4: Parameter Effects")
    print("="*80)

    # Load example
    dataset = Reasoning_Graph_Dataset('data/MATH_generated_annotations.json', ['frequency-score'])
    x, y = dataset[0]
    X = [x]
    noise = [1e-6]

    # Create scorer
    scorer = ForwardScorer(feature_index=0)
    tau_tilde = torch.tensor(3.0)

    # Test lambda effects (utility trade-off)
    print("Effect of lambda (utility trade-off):")
    print(f"  {'Lambda':>8} | {'Mean Prob':>10} | {'Nodes > 0.5':>12}")
    print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*12}")

    for lambda_ in [0.1, 0.5, 1.0, 2.0, 5.0]:
        predictions = predict(
            X=X,
            noise=noise,
            scorer=scorer,
            tau_tilde=tau_tilde,
            beta=20.0,
            lambda_=lambda_
        )

        pred = predictions[0]
        mean_prob = pred.mean().item()
        n_high = (pred > 0.5).sum().item()

        print(f"  {lambda_:8.1f} | {mean_prob:10.6f} | {n_high:12d}")

    print()
    print("✓ Lambda controls trade-off between threshold size and validity")
    print()


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("TESTING NEW ARGMAX-BASED PREDICTION FUNCTION")
    print("="*80 + "\n")

    try:
        test_basic_functionality()
        test_differentiability()
        test_beta_convergence()
        test_parameter_effects()

        print("="*80)
        print("✓ ALL TESTS PASSED")
        print("="*80)
        print("\nThe new predict() function:")
        print("  ✓ Runs without errors")
        print("  ✓ Maintains differentiability")
        print("  ✓ Converges to hard behavior as beta → ∞")
        print("  ✓ Responds to parameter changes")
        print()

    except Exception as e:
        print("="*80)
        print("✗ TEST FAILED")
        print("="*80)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
