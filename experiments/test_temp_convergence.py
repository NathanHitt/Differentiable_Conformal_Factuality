"""
Test temperature convergence on a single example with detailed debugging

This script runs the same example through calibration with different temperature values
to understand why the thresholds aren't changing with temperature.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import (
    compute_nonconformity_score,
    calibrate
)
from src.debugger import FactualityDebugger


def main():
    print("="*80)
    print("TEMPERATURE CONVERGENCE TEST - SINGLE EXAMPLE")
    print("="*80)

    # Load dataset
    print("\n[1] Loading dataset...")
    dataset_path = "data/synthetic_convergence_test.json"
    use_cols = ["frequency-score"]

    try:
        dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)
        print(f"    ✓ Loaded synthetic dataset with {len(dataset)} examples")
    except FileNotFoundError:
        print(f"    ✗ Cannot find dataset at {dataset_path}")
        return

    # Use first example (all synthetic examples have mixed labels and diverse scores)
    cal_idx = [0]
    X_cal = [dataset.x[i] for i in cal_idx]
    Y_cal = [dataset.y[i] for i in cal_idx]
    noise_cal = [0.0]

    x, y = X_cal[0], Y_cal[0]
    print(f"\n[2] Using example {cal_idx[0]} (MIXED LABELS)")
    print(f"    - Number of nodes: {x['features'].shape[0]}")
    print(f"    - Labels: {y}")
    print(f"    - Positive: {(y==1).sum().item()}, Negative: {(y==0).sum().item()}")

    # Create scorer
    scorer = ForwardScorer(feature_index=0)
    print(f"\n[3] Using ForwardScorer (frequency scores)")

    # Fixed hyperparameters
    alpha = 0.05
    C = 6.0
    beta_mix = 0.5
    beta = 1.0  # Low beta to allow temp to have effect
    gamma = 1.0
    lambda_ = 1.0
    squash_temp = 0.01

    print(f"\n[4] Fixed hyperparameters:")
    print(f"    - alpha: {alpha}")
    print(f"    - C: {C}")
    print(f"    - beta: {beta} (soft argmax)")
    print(f"    - gamma: {gamma}")
    print(f"    - lambda_: {lambda_}")
    print(f"    - squash_temp: {squash_temp}")

    # Temperature sweep
    temp_values = [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01]

    print(f"\n[5] Testing temperature values: {temp_values}")
    print("="*80)

    results = []

    for temp in temp_values:
        print(f"\n{'='*80}")
        print(f"TEMP = {temp}")
        print(f"{'='*80}")

        # Create debugger for this temperature
        debugger = FactualityDebugger(enabled=True)

        # Compute nonconformity score with debugging
        print(f"\n[Nonconformity Score Computation]")
        tau = compute_nonconformity_score(
            x=x,
            y=y,
            noise_val=noise_cal[0],
            scorer=scorer,
            C=C,
            beta_mix=beta_mix,
            temp=temp,
            beta=beta,
            gamma=gamma,
            lambda_=lambda_,
            violation_mode='exponential',
            squash_temp=squash_temp,
            debugger=debugger,
            debug_probs=True
        )

        print(f"\n>>> Nonconformity score (tau): {tau.item():.6f}")

        # Also run full calibration
        print(f"\n[Full Calibration with {len(X_cal)} example(s)]")
        debugger2 = FactualityDebugger(enabled=False)  # Disable for cleaner output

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
            violation_mode='exponential',
            squash_temp=squash_temp,
            debugger=debugger2
        )

        print(f">>> Calibrated threshold: {tau_calibrated.item():.6f}")

        results.append({
            'temp': temp,
            'tau_single': tau.item(),
            'tau_calibrated': tau_calibrated.item()
        })

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\n{'temp':<10} | {'tau_single':<12} | {'tau_calibrated':<12}")
    print("-" * 80)
    for r in results:
        print(f"{r['temp']:<10.2f} | {r['tau_single']:<12.6f} | {r['tau_calibrated']:<12.6f}")

    # Check if values are changing
    print("\n" + "="*80)
    print("ANALYSIS")
    print("="*80)

    tau_singles = [r['tau_single'] for r in results]
    tau_cals = [r['tau_calibrated'] for r in results]

    tau_single_range = max(tau_singles) - min(tau_singles)
    tau_cal_range = max(tau_cals) - min(tau_cals)

    print(f"\nNonconformity score range: {tau_single_range:.6f}")
    print(f"  Min: {min(tau_singles):.6f} (at temp={results[tau_singles.index(min(tau_singles))]['temp']})")
    print(f"  Max: {max(tau_singles):.6f} (at temp={results[tau_singles.index(max(tau_singles))]['temp']})")

    print(f"\nCalibrated threshold range: {tau_cal_range:.6f}")
    print(f"  Min: {min(tau_cals):.6f} (at temp={results[tau_cals.index(min(tau_cals))]['temp']})")
    print(f"  Max: {max(tau_cals):.6f} (at temp={results[tau_cals.index(max(tau_cals))]['temp']})")

    if tau_single_range < 1e-3:
        print("\n⚠ WARNING: Nonconformity scores barely change with temperature!")
        print("   This suggests the soft operations are not sensitive to temp.")
    else:
        print("\n✓ Nonconformity scores DO vary with temperature")

    if tau_cal_range < 1e-3:
        print("\n⚠ WARNING: Calibrated thresholds barely change with temperature!")
    else:
        print("\n✓ Calibrated thresholds DO vary with temperature")

    print("="*80)


if __name__ == "__main__":
    main()
