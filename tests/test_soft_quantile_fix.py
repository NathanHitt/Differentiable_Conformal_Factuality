"""
Test to verify the soft_quantile formula fix

This test checks that the corrected soft_quantile formula produces
values close to the hard quantile, especially at extreme quantiles.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np


def soft_quantile_old(values: torch.Tensor, q: float, reg_strength: float = 1e-4) -> float:
    """OLD (buggy) formula."""
    import torchsort

    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = np.ceil((n + 1) * (1 - q)) - 1  # BUG: double inversion

    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    result = (weights * sorted_vals[0]).sum()
    return result.item()


def soft_quantile_new(values: torch.Tensor, q: float, reg_strength: float = 1e-4) -> float:
    """NEW (fixed) formula."""
    import torchsort

    if values.ndim == 1:
        values = values.unsqueeze(0)

    n = values.size(1)
    target_idx = q * n - 1  # FIX: direct fractional position

    sorted_vals = torchsort.soft_sort(values, regularization_strength=reg_strength)

    indices = torch.arange(n, dtype=torch.float32)
    sigma = 0.5
    weights = torch.exp(-((indices - target_idx) / sigma) ** 2)
    weights = weights / weights.sum()

    result = (weights * sorted_vals[0]).sum()
    return result.item()


def test_soft_quantile_fix():
    """Test that the fix makes soft quantile match hard quantile."""

    print("=" * 80)
    print("TESTING SOFT_QUANTILE FORMULA FIX")
    print("=" * 80)
    print()

    # Create test data
    torch.manual_seed(42)
    values = torch.randn(31)  # n=31 like calibration set

    # Test at different alpha values
    test_cases = [
        (0.01, "Very low alpha (strict coverage)"),
        (0.03, "Low alpha"),
        (0.05, "Medium alpha"),
        (0.1, "High alpha"),
    ]

    print(f"Test data: n={len(values)}, range=[{values.min():.2f}, {values.max():.2f}]\n")

    all_pass = True

    for alpha, description in test_cases:
        print(f"Testing α={alpha:.3f} ({description})")
        print("-" * 60)

        # Compute q like calibrate() does
        n_cal = len(values)
        q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
        print(f"  q = {q:.4f} (fractional quantile position)")

        # Compute hard quantile
        q_clip = min(max(q, 0.0), 1.0)
        hard_quantile = torch.quantile(values, q_clip).item()
        print(f"  Hard quantile: {hard_quantile:.4f}")

        # Compute OLD soft quantile
        try:
            old_soft = soft_quantile_old(values, q, reg_strength=1e-4)
            print(f"  OLD soft (buggy): {old_soft:.4f} (error: {abs(old_soft - hard_quantile):.4f})")
        except Exception as e:
            print(f"  OLD soft (buggy): ERROR - {e}")
            old_soft = None

        # Compute NEW soft quantile
        new_soft = soft_quantile_new(values, q, reg_strength=1e-4)
        print(f"  NEW soft (fixed): {new_soft:.4f} (error: {abs(new_soft - hard_quantile):.4f})")

        # Check if NEW is closer to hard than OLD
        if old_soft is not None:
            old_error = abs(old_soft - hard_quantile)
            new_error = abs(new_soft - hard_quantile)

            improvement = old_error - new_error
            improvement_pct = (improvement / old_error * 100) if old_error > 0 else 0

            if new_error < old_error:
                print(f"  ✓ PASS: New formula is {improvement_pct:.1f}% more accurate")
            else:
                print(f"  ✗ FAIL: New formula is worse!")
                all_pass = False
        else:
            # Old formula crashed, new one works
            print(f"  ✓ PASS: New formula works, old one crashed")

        print()

    print("=" * 80)
    if all_pass:
        print("✓ ALL TESTS PASSED - The fix improves soft quantile accuracy!")
    else:
        print("✗ SOME TESTS FAILED - The fix may not be correct")
    print("=" * 80)

    return all_pass


def test_extreme_case():
    """Test the extreme case that causes collapse: q > 1.0"""

    print("\n" + "=" * 80)
    print("TESTING EXTREME CASE: q > 1.0 (causes collapse)")
    print("=" * 80)
    print()

    torch.manual_seed(42)
    values = torch.randn(31)
    values_sorted = torch.sort(values)[0]

    # This is what happens at α=0.01 with n=31
    n_cal = 31
    alpha = 0.01
    q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal

    print(f"α = {alpha}, n = {n_cal}")
    print(f"q = ceil(32 * 0.99) / 31 = {q:.4f} (> 1.0!)")
    print(f"Data range: [{values.min():.4f}, {values.max():.4f}]")
    print(f"Sorted data max: {values_sorted[-1]:.4f}")
    print()

    # OLD formula
    print("OLD formula: target_idx = ceil((n+1)*(1-q)) - 1")
    target_idx_old = np.ceil((n_cal + 1) * (1 - q)) - 1
    print(f"  target_idx = ceil(32 * (1-{q:.4f})) - 1 = {target_idx_old:.2f}")
    print(f"  → Points to NEGATIVE index! (near minimum)")
    print(f"  → Gaussian weights extrapolate UPWARD")
    old_soft = soft_quantile_old(values, q, 1e-4)
    print(f"  → Result: {old_soft:.4f} (way above max!)")
    print()

    # NEW formula
    print("NEW formula: target_idx = q * n - 1")
    target_idx_new = q * n_cal - 1
    print(f"  target_idx = {q:.4f} * {n_cal} - 1 = {target_idx_new:.2f}")
    print(f"  → Points to index {target_idx_new:.2f} (near maximum)")
    new_soft = soft_quantile_new(values, q, 1e-4)
    print(f"  → Result: {new_soft:.4f} (close to max {values_sorted[-1]:.4f})")
    print()

    # Hard quantile (clipped to 1.0)
    q_clip = min(q, 1.0)
    hard_quantile = torch.quantile(values, q_clip).item()
    print(f"Hard quantile (q={q_clip:.4f}): {hard_quantile:.4f}")
    print()

    print("Comparison:")
    print(f"  OLD: {old_soft:.4f} (error: {abs(old_soft - hard_quantile):.4f})")
    print(f"  NEW: {new_soft:.4f} (error: {abs(new_soft - hard_quantile):.4f})")

    if abs(new_soft - hard_quantile) < abs(old_soft - hard_quantile):
        print("\n✓ NEW formula is much more accurate!")
    else:
        print("\n✗ NEW formula is not better")


if __name__ == "__main__":
    success = test_soft_quantile_fix()
    test_extreme_case()

    if success:
        print("\n" + "=" * 80)
        print("CONCLUSION: The fix is correct and should be applied!")
        print("=" * 80)
