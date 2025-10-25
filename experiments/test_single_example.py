"""
Test script for Differentiable Coherent Factuality with Debugger

This script demonstrates the full pipeline (calibration → prediction → loss)
using a single example from the Reasoning_Graph_Dataset with full debug output.

Usage:
    python test_debugger.py                    # Uses example 0, feature index 0
    python test_debugger.py --index 5          # Uses example 5
    python test_debugger.py --feature 1        # Uses feature index 1
"""

import sys
import os
# Add the project root directory to sys.path to enable imports from src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import (
    compute_nonconformity_score,
    calibrate,
    predict,
    compute_soft_retention_loss
)
from src.debugger import FactualityDebugger
import argparse


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Test differentiable conformal factuality with debugger')
    parser.add_argument('--index', type=int, default=0,
                        help='Which example index to use from the dataset (default: 0)')
    parser.add_argument('--feature', type=int, default=0,
                        help='Which feature index to use as score (default: 0 for frequency-score)')
    return parser.parse_args()


def main():
    args = parse_args()

    print("="*80)
    print("DIFFERENTIABLE COHERENT FACTUALITY - DEBUG TEST")
    print("="*80)
    print(f"Using example index: {args.index}")
    print(f"Using feature index: {args.feature}")

    # Load dataset
    print("\n[1] Loading Reasoning_Graph_Dataset...")
    dataset_path = "data/MATH_open_subclaims_with_scores_and_semantic_eval.json"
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
    print(f"\n[2] Using example {args.index} from dataset")
    print(f"    - Number of nodes: {x['features'].shape[0]}")
    print(f"    - Feature dimension: {x['features'].shape[1]}")
    print(f"    - Labels: {y}")

    # Create ForwardScorer (forwards the specified feature as score)
    print(f"\n[3] Creating ForwardScorer...")
    scorer = ForwardScorer(feature_index=args.feature)
    print(f"    ✓ Created ForwardScorer (feature_index={args.feature})")
    print(f"    → Will use feature column {args.feature} as scores")

    # Create debugger (ENABLED for full output)
    print(f"\n[4] Creating debugger (enabled=True)...")
    debugger = FactualityDebugger(enabled=True)
    print(f"    ✓ Debugger ready")

    # Hyperparameters
    alpha = 0.1
    noise_val = 0.0
    C = 6.0
    beta_mix = 0.5
    temp = 0.2
    beta = 8.0
    gamma = 1.0
    lambda_ = 1.0

    print(f"\n[5] Hyperparameters:")
    print(f"    - alpha (miscoverage): {alpha}")
    print(f"    - C (risk constant): {C}")
    print(f"    - temp (sigmoid temperature): {temp}")
    print(f"    - beta (softmax sharpness): {beta}")
    print(f"    - gamma (ancestor decay): {gamma}")
    print(f"    - lambda (violation penalty): {lambda_}")

    # ===========================================
    # TEST 1: Compute Nonconformity Score
    # ===========================================
    print("\n" + "="*80)
    print("TEST 1: COMPUTE NONCONFORMITY SCORE")
    print("="*80)

    tau = compute_nonconformity_score(
        x=x,
        y=y,
        noise_val=noise_val,
        scorer=scorer,
        C=C,
        beta_mix=beta_mix,
        temp=temp,
        beta=beta,
        gamma=gamma,
        lambda_=lambda_,
        debugger=debugger,
        debug_probs=True
    )

    print(f"\n[Result] Nonconformity score (tau): {tau.item():.4f}")

    # ===========================================
    # TEST 2: Calibration
    # ===========================================
    print("\n" + "="*80)
    print("TEST 2: CALIBRATION (using single example)")
    print("="*80)

    # For calibration, we need a list of examples
    X_cal = [x]
    Y_cal = [y]
    noise_cal = [noise_val]

    tau_calibrated = calibrate(
        X=X_cal,
        Y=Y_cal,
        noise=noise_cal,
        scorer=scorer,
        alpha=alpha,
        C=C,
        beta_mix=beta_mix,
        temp=temp,
        beta=beta,
        gamma=gamma,
        lambda_=lambda_,
        debugger=debugger
    )

    print(f"\n[Result] Calibrated threshold: {tau_calibrated.item():.4f}")

    # ===========================================
    # TEST 3: Prediction
    # ===========================================
    print("\n" + "="*80)
    print("TEST 3: PREDICTION")
    print("="*80)

    X_test = [x]
    noise_test = [noise_val]

    predictions = predict(
        X=X_test,
        noise=noise_test,
        scorer=scorer,
        tau_tilde=tau_calibrated,
        C=C,
        beta_mix=beta_mix,
        margin=20.0,
        temp=temp,
        beta=20.0,
        gamma=gamma,
        lambda_=1.0,
        debugger=debugger
    )

    print(f"\n[Result] Predictions:")
    for i, probs in enumerate(predictions):
        print(f"    Example {i}: {probs}")

    # ===========================================
    # TEST 4: Loss Computation
    # ===========================================
    print("\n" + "="*80)
    print("TEST 4: RETENTION LOSS")
    print("="*80)

    Y_test = [y]

    loss = compute_soft_retention_loss(
        soft_probs=predictions,
        labels=Y_test,
        reduction='mean',
        debugger=debugger
    )

    print(f"\n[Result] Retention loss: {loss.item():.4f}")

    # ===========================================
    # Summary
    # ===========================================
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"✓ Nonconformity score computed: {tau.item():.4f}")
    print(f"✓ Calibrated threshold: {tau_calibrated.item():.4f}")
    print(f"✓ Predictions generated: {len(predictions)} examples")
    print(f"✓ Loss computed: {loss.item():.4f}")
    print("\n[Note] All debug output was displayed above.")
    print("       To disable debug output, create debugger with enabled=False")
    print("       or omit the debugger parameter entirely.")
    print("="*80)


if __name__ == "__main__":
    main()
