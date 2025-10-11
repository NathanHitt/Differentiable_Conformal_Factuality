"""
Calibration Comparison: Hard vs Soft Conformal Factuality

This script compares the CALIBRATION step (computing the nonconformity score / tau cutoff)
between the hard (original) and soft (differentiable) implementations on the same example.

NOTE: This tests ONLY the calibration step, not the full prediction pipeline.

Usage:
    python test_calibration_hard_vs_soft.py                    # Uses example 0
    python test_calibration_hard_vs_soft.py --index 5          # Uses example 5
    python test_calibration_hard_vs_soft.py --debug            # Enable debug output
"""

import sys
import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.debugger import FactualityDebugger

# Soft (differentiable) implementation
from src.differentiable_conformal_factuality import (
    compute_nonconformity_score as soft_nonconformity_score
)

# Hard (original) implementation
from src.hard_conformal_factuality.non_conformity import r_score as hard_r_score


def parse_args():
    """Parse command line arguments."""
    import argparse
    parser = argparse.ArgumentParser(description='Compare hard vs soft conformal factuality')
    parser.add_argument('--index', type=int, default=0,
                        help='Which example index to use from the dataset (default: 0)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug output for both implementations')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='Miscoverage level (default: 0.1)')
    return parser.parse_args()


def prepare_data_for_hard(x_soft, y_soft, dataset_idx, dataset):
    """
    Convert soft (tensor) data format back to hard (dict) format.

    The hard implementation expects the original JSON structure,
    so we extract it from the dataset.
    """
    # Get the raw data from the dataset
    raw_question = dataset.raw_data['data'][dataset_idx]
    return raw_question


def main():
    args = parse_args()

    print("="*80)
    print("HARD vs SOFT CONFORMAL FACTUALITY COMPARISON")
    print("="*80)
    print(f"Example index: {args.index}")
    print(f"Alpha: {args.alpha}")
    print(f"Debug mode: {'ON' if args.debug else 'OFF'}")

    # Load dataset
    print("\n[1] Loading Reasoning_Graph_Dataset...")
    dataset_path = "/Users/nathanhittesdorf/Desktop/diff_conf_factuality/data/MATH_open_subclaims_with_scores.json"
    use_cols = ["frequency-score"]

    try:
        dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)
        print(f"    ✓ Loaded dataset with {len(dataset)} examples")
    except FileNotFoundError:
        print(f"    ✗ Cannot find the dataset at {dataset_path}! Aborting.")
        return

    # Get the specified example
    if args.index >= len(dataset):
        print(f"    ✗ Index {args.index} out of range (dataset has {len(dataset)} examples)")
        return

    x, y = dataset[args.index]
    print(f"\n[2] Using example {args.index}")
    print(f"    - Number of nodes: {x['features'].shape[0]}")
    print(f"    - Feature dimension: {x['features'].shape[1]}")
    print(f"    - Labels (ground truth): {y.tolist()}")
    print(f"    - Positive claims: {y.sum().item()}/{len(y)}")

    # Hyperparameters (matching between hard and soft)
    C = 6.0
    beta_mix = 0.5  # Descendant median mixing (STANDARD VALUE - hard uses this)
    noise_val = 0.0
    temp = 0.2
    beta = 8.0
    gamma = 1.0
    lambda_ = 1.0
    margin = 20  # Match hard's sentinel values (-1000, 1000)

    print(f"\n[3] Hyperparameters (shared):")
    print(f"    - C (risk constant): {C}")
    print(f"    - beta_mix (descendant mixing): {beta_mix}")
    print(f"    - noise: {noise_val}")
    print(f"    - margin (tau grid bounds): ±{margin}")
    print(f"\n    Note: Hard implementation uses sentinels at [-1000, 1000]")
    print(f"          Soft uses [-risk.min-{margin}, risk.max+{margin}]")
    print(f"          Using margin={margin} ensures comparable ranges.")

    # ===========================================
    # SOFT (DIFFERENTIABLE) IMPLEMENTATION
    # ===========================================
    print("\n" + "="*80)
    print("RUNNING SOFT (DIFFERENTIABLE) IMPLEMENTATION")
    print("="*80)

    scorer = ForwardScorer(feature_index=0)  # Use frequency-score
    debugger = FactualityDebugger(enabled=args.debug) if args.debug else None

    soft_tau = soft_nonconformity_score(
        x=x,
        y=y,
        noise_val=noise_val,
        scorer=scorer,
        C=C,
        beta_mix=beta_mix,
        margin=margin,
        temp=temp,
        beta=beta,
        gamma=gamma,
        lambda_=lambda_,
        debugger=debugger
    )

    print(f"\n[SOFT Result] Nonconformity score (tau): {soft_tau.item():.6f}")

    # ===========================================
    # HARD (ORIGINAL) IMPLEMENTATION
    # ===========================================
    print("\n" + "="*80)
    print("RUNNING HARD (ORIGINAL) IMPLEMENTATION")
    print("="*80)

    # Prepare data in hard format
    question_hard = prepare_data_for_hard(x, y, args.index, dataset)

    hard_tau = hard_r_score(
        question=question_hard,
        noise=noise_val,
        method="simult",
        anno_type="graph",
        score_type="frequency-score",
        combine_w_graph_features=False,
        beta=beta_mix,
        mix_val=0,
        debug=args.debug
    )

    print(f"\n[HARD Result] Nonconformity score (r_score): {hard_tau:.6f}")

    # ===========================================
    # COMPARISON
    # ===========================================
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)

    print(f"\nSoft (Differentiable) tau:  {soft_tau.item():.6f}")
    print(f"Hard (Original) r_score:    {hard_tau:.6f}")
    print(f"Absolute difference:        {abs(soft_tau.item() - hard_tau):.6f}")

    if hard_tau < 1000:  # Hard returns 1000 if all subgraphs are valid
        relative_diff = abs(soft_tau.item() - hard_tau) / hard_tau * 100
        print(f"Relative difference:        {relative_diff:.2f}%")

        # Interpretation
        print("\nInterpretation:")
        if relative_diff < 5:
            print("  ✓ EXCELLENT: Soft and hard implementations are very close (<5% difference)")
        elif relative_diff < 10:
            print("  ✓ GOOD: Soft and hard implementations are reasonably close (<10% difference)")
        elif relative_diff < 20:
            print("  ~ FAIR: Some difference exists, but within expected range for soft approximation")
        else:
            print("  ! SIGNIFICANT: Large difference detected - may need investigation")

        print(f"\nNote: The soft implementation uses differentiable approximations:")
        print(f"      - Sigmoid smoothing for soft_keep (temp={temp})")
        print(f"      - Softmax for soft supremum (beta={beta})")
        print(f"      - Geometric mean for ancestor coherence (gamma={gamma})")
        print(f"      As temp→0 and beta→∞, soft should converge to hard.")
        print(f"\nKey matching parameters:")
        print(f"      - beta_mix={beta_mix} (descendant median mixing - STANDARD)")
        print(f"      - margin={margin} (matches hard's ±1000 sentinels)")
        print(f"      - C={C} (risk transformation constant)")
    else:
        print("\nNote: Hard r_score returned 1000 (all subgraphs are valid)")
        print("      This means no false claims were found in the reasoning chain.")
        print("      The soft implementation may return a finite value due to smoothing.")

    # ===========================================
    # ADDITIONAL ANALYSIS
    # ===========================================
    print("\n" + "="*80)
    print("ADDITIONAL ANALYSIS")
    print("="*80)

    # Show which claims would be retained at each threshold
    print(f"\nClaim-level analysis:")
    print(f"  Total claims: {len(y)}")
    print(f"  True claims (y=1): {(y==1).sum().item()}")
    print(f"  False claims (y=0): {(y==0).sum().item()}")

    # Get scores for analysis
    with torch.no_grad():
        scores = scorer(x['features'])
        risks = C - scores

    print(f"\nRisk values per claim:")
    for i, (risk, label) in enumerate(zip(risks, y)):
        label_str = "TRUE" if label == 1 else "FALSE"
        status_soft = "✓" if risk < soft_tau else "✗"
        status_hard = "✓" if risk < hard_tau else "✗"
        print(f"  Claim {i}: risk={risk.item():.4f} [{label_str}]  "
              f"Soft:{status_soft}  Hard:{status_hard}")

    print("\n" + "="*80)
    print("Test complete!")
    print("="*80)


if __name__ == "__main__":
    main()
