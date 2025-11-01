"""
Lambda Sweep for Low Alpha

Test if higher lambda values can prevent coverage collapse at alpha=0.01.
Lambda controls the violation penalty weight in the calibration objective.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import torch
import numpy as np
from src.differentiable_conformal_factuality import calibrate, predict
from src.training import get_data_batch
from src.models import ForwardScorer

def test_lambda_values(lambda_values, alpha=0.01):
    """Test different lambda values for a given alpha."""

    print("="*80)
    print(f"LAMBDA SWEEP FOR ALPHA = {alpha}")
    print("="*80)
    print()

    # Load data
    with open('data/NEW_finqa_open_subclaims_with_scores_&_graphs_computed_risk_scre.json', 'r') as f:
        dataset = json.load(f)

    data = dataset['data']

    # Create scorer (use same architecture as in training)
    # Check feature dimensionality from first example
    n_features = len(data[0]['x']['features'])
    scorer = ForwardScorer(n_features)

    # Use first 100 examples
    indices = list(range(min(100, len(data))))

    # Generate noise
    noise_dict = {i: np.random.uniform(-1, 1) for i in indices}

    # Split cal/test
    cal_idx = indices[:60]
    test_idx = indices[60:]

    X_cal, Y_cal, noise_cal = get_data_batch(data, cal_idx, noise_dict)
    X_test, Y_test, noise_test = get_data_batch(data, test_idx, noise_dict)

    print(f"Dataset: {len(cal_idx)} cal, {len(test_idx)} test")
    print(f"Target coverage: {1-alpha:.3f}")
    print()

    results = []

    for lambda_ in lambda_values:
        print(f"Testing λ = {lambda_}...")

        try:
            # Calibrate
            tau = calibrate(
                X_cal, Y_cal, noise_cal, scorer, alpha,
                C=6.0, beta_mix=0.0, temp=0.1, beta=1.0, gamma=1.0,
                lambda_=lambda_,
                violation_mode='exponential',
                squash_temp=0.8,
                margin=1000.0,  # Use large margin
                regularization_strength=1e-4
            )

            # Predict
            probs = predict(
                X_test, noise_test, scorer, tau,
                C=6.0, beta_mix=0.0, margin=1000.0, temp=0.1, beta=1.0, gamma=1.0
            )

            # Compute metrics
            all_probs = torch.cat([p for p in probs])
            all_labels = torch.cat([y for y in Y_test])

            # Coverage per graph
            per_graph_any_claim = torch.tensor([p.sum() > 0.5 for p in probs], dtype=torch.float)
            coverage = per_graph_any_claim.mean().item()

            # Average retention across all claims
            avg_retention = all_probs.mean().item()

            # True claim retention
            true_mask = all_labels == 1
            if true_mask.sum() > 0:
                true_retention = all_probs[true_mask].mean().item()
            else:
                true_retention = 0.0

            # Total true claims retained
            total_true_retained = (all_probs * all_labels).sum().item()

            result = {
                'lambda': lambda_,
                'tau': tau.item(),
                'coverage': coverage,
                'avg_retention': avg_retention,
                'true_retention': true_retention,
                'total_true_retained': total_true_retained,
                'n_true_claims': all_labels.sum().item(),
                'prob_min': all_probs.min().item(),
                'prob_max': all_probs.max().item(),
                'prob_mean': all_probs.mean().item()
            }

            results.append(result)

            print(f"  τ = {tau.item():.4f}")
            print(f"  Coverage = {coverage:.4f} (target: {1-alpha:.3f})")
            print(f"  Avg retention = {avg_retention:.4f}")
            print(f"  True retention = {true_retention:.4f}")
            print(f"  Total true retained = {total_true_retained:.2f} / {result['n_true_claims']:.0f}")
            print(f"  Prob range: [{result['prob_min']:.4f}, {result['prob_max']:.4f}]")

            if avg_retention > 0.01:
                print(f"  ✅ NON-ZERO retention!")
            else:
                print(f"  ❌ Collapsed to zero")
            print()

        except Exception as e:
            print(f"  ERROR: {e}")
            print()
            continue

    # Summary
    print("="*80)
    print("SUMMARY")
    print("="*80)
    print()
    print(f"{'Lambda':<10} {'Tau':<10} {'Coverage':<12} {'Retention':<12} {'True Ret':<12} {'Status'}")
    print("-"*80)

    for r in results:
        status = "✅ WORKS" if r['avg_retention'] > 0.01 else "❌ COLLAPSED"
        print(f"{r['lambda']:<10.2f} {r['tau']:<10.4f} {r['coverage']:<12.4f} {r['avg_retention']:<12.4f} {r['true_retention']:<12.4f} {status}")

    # Find best
    non_collapsed = [r for r in results if r['avg_retention'] > 0.01]
    if non_collapsed:
        best = max(non_collapsed, key=lambda x: x['true_retention'])
        print()
        print(f"Best λ = {best['lambda']:.2f} with true retention = {best['true_retention']:.4f}")
    else:
        print()
        print("❌ All lambda values resulted in collapse!")
        print("Recommendations:")
        print("  1. Try even higher lambda values (10, 20, 50)")
        print("  2. Test different violation_mode ('minmax' instead of 'exponential')")
        print("  3. Adjust squash_temp to change violation sensitivity")
        print("  4. Increase regularization_strength for smoother quantile")

if __name__ == "__main__":
    # Test progressively higher lambda values
    lambda_values = [0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0]

    test_lambda_values(lambda_values, alpha=0.01)
