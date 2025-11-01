"""
Diagnose Coverage Collapse at Low Alpha

This script investigates why the soft method collapses to 100% coverage (0 retention)
for alpha <= 0.03, while working fine for alpha >= 0.04.

Hypothesis:
The training objective is:
    minimize: -retention  (maximize retention of true claims)

But there's NO coverage constraint in the loss! The model learns to:
1. For low alpha (strict coverage): Set scores very low → reject all claims → 100% coverage
2. For higher alpha (relaxed coverage): Can afford some risk

The issue is fundamental: we're training WITHOUT a coverage penalty.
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

def analyze_alpha_behavior(dataset_path, alphas=[0.01, 0.03, 0.04, 0.10]):
    """
    Analyze what happens during calibration and prediction for different alphas.
    """
    print("="*80)
    print("DIAGNOSING COVERAGE COLLAPSE")
    print("="*80)
    print()

    # Load data
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)

    data = dataset['data']

    # Create simple scorer
    n_features = len(data[0]['features'])
    scorer = ForwardScorer(n_features)

    # Use first 50 examples
    examples = data[:50]

    # Generate noise
    noise_dict = {i: np.random.uniform(-1, 1) for i in range(len(examples))}

    # Split into cal/test
    indices = list(range(len(examples)))
    cal_idx, test_idx = indices[:30], indices[30:]

    X_cal, Y_cal, noise_cal = get_data_batch(examples, cal_idx, noise_dict)
    X_test, Y_test, noise_test = get_data_batch(examples, test_idx, noise_dict)

    print(f"Dataset: {len(examples)} examples ({len(cal_idx)} cal, {len(test_idx)} test)")
    print(f"Scorer: ForwardScorer with {n_features} features")
    print()

    results = {}

    for alpha in alphas:
        print(f"\n{'='*80}")
        print(f"ALPHA = {alpha} (target coverage = {1-alpha:.2f})")
        print(f"{'='*80}\n")

        # Calibrate
        tau = calibrate(
            X_cal, Y_cal, noise_cal, scorer, alpha,
            C=6.0, beta_mix=0.0, temp=0.1, beta=1.0, gamma=1.0,
            lambda_=0.8, violation_mode='exponential', squash_temp=0.8,
            regularization_strength=1e-4
        )

        print(f"Calibrated threshold: {tau.item():.4f}")

        # Predict
        probs = predict(
            X_test, noise_test, scorer, tau,
            C=6.0, beta_mix=0.0, margin=20.0, temp=0.1, beta=1.0, gamma=1.0
        )

        # Compute metrics
        all_probs = torch.cat([p for p in probs])
        all_labels = torch.cat([y for y in Y_test])

        # Coverage (what fraction of graphs are "covered" = have at least one claim)
        per_graph_coverage = torch.tensor([p.sum() > 0.5 for p in probs], dtype=torch.float)
        coverage = per_graph_coverage.mean().item()

        # Retention (average number of claims retained)
        retention = all_probs.mean().item()

        # True retention (claims with y=1)
        true_retention = (all_probs * all_labels).sum().item() / all_labels.sum().item() if all_labels.sum() > 0 else 0

        print(f"\nResults:")
        print(f"  Coverage: {coverage:.4f} (target: {1-alpha:.2f})")
        print(f"  Avg retention: {retention:.4f}")
        print(f"  True retention: {true_retention:.4f}")
        print(f"  Prob stats: min={all_probs.min():.4f}, max={all_probs.max():.4f}, mean={all_probs.mean():.4f}")

        # Check if collapsed
        is_collapsed = all_probs.max() < 0.1
        if is_collapsed:
            print(f"\n  ⚠️  COLLAPSED: All probabilities near 0!")

        results[alpha] = {
            'tau': tau.item(),
            'coverage': coverage,
            'retention': retention,
            'true_retention': true_retention,
            'collapsed': is_collapsed
        }

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}\n")

    collapse_alphas = [a for a, r in results.items() if r['collapsed']]
    working_alphas = [a for a, r in results.items() if not r['collapsed']]

    if collapse_alphas:
        print(f"❌ Collapsed at alpha: {collapse_alphas}")
        print(f"   Threshold range: {[results[a]['tau'] for a in collapse_alphas]}")

    if working_alphas:
        print(f"✅ Working at alpha: {working_alphas}")
        print(f"   Threshold range: {[results[a]['tau'] for a in working_alphas]}")

    print("\nKey Insight:")
    print("-" * 80)
    print("The issue is likely that:")
    print("1. For strict alpha (0.01-0.03), the soft quantile returns very high tau")
    print("2. High tau means 'risk must be low to pass threshold'")
    print("3. Model learns to output high scores → high risk → rejects everything")
    print("4. Coverage = 100% (no claims), but retention = 0%")
    print()
    print("Potential solutions:")
    print("  A. Add coverage penalty to training loss")
    print("  B. Tune lambda_ to balance violation vs. threshold selection")
    print("  C. Use different violation_mode for low alpha")
    print("  D. Increase regularization_strength for smoother quantile")

if __name__ == "__main__":
    dataset_path = "data/NEW_finqa_open_subclaims_with_scores_&_graphs_computed_risk_scre.json"

    print("\nRunning diagnosis...")
    analyze_alpha_behavior(dataset_path)
