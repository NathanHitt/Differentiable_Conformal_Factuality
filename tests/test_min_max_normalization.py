"""
Test to verify min-max normalization behavior in violation_from_logQ
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.differentiable_conformal_factuality import violation_from_logQ

print("="*80)
print("MIN-MAX NORMALIZATION TEST")
print("="*80)

# Test 1: Range verification
print("\nTest 1: Verify output range [0, 1]")
print("-" * 80)

log_validity_cases = [
    torch.tensor([-10.0, -5.0, -1.0, -0.1, 0.0]),
    torch.tensor([-100.0, -50.0, 0.0]),
    torch.tensor([-1.0, -1.0, -1.0]),  # All same values
    torch.tensor([0.0]),  # Single value
]

for i, log_validity in enumerate(log_validity_cases):
    V = violation_from_logQ(log_validity, eps=1e-12)
    print(f"\nCase {i+1}:")
    print(f"  Input: {log_validity.tolist()}")
    print(f"  Output: {V.tolist()}")
    print(f"  Min: {V.min().item():.6f}, Max: {V.max().item():.6f}")

    # Verify range
    assert V.min() >= 0.0, f"Min violation {V.min().item()} < 0"
    assert V.max() <= 1.0, f"Max violation {V.max().item()} > 1"
    print(f"  ✓ Output in [0, 1]")

# Test 2: Min-max normalization property
print("\n" + "="*80)
print("Test 2: Verify min-max normalization properties")
print("-" * 80)

log_validity = torch.tensor([-13.8, -5.0, -1.0, -0.1])
V = violation_from_logQ(log_validity, eps=1e-12)

print(f"\nInput log_validity: {log_validity.tolist()}")
print(f"Output violation V: {V.tolist()}")

# Most negative log_validity should give highest violation
most_negative_idx = log_validity.argmin()
least_negative_idx = log_validity.argmax()

print(f"\nMost negative log_validity: {log_validity[most_negative_idx].item():.4f} → V={V[most_negative_idx].item():.4f}")
print(f"Least negative log_validity: {log_validity[least_negative_idx].item():.4f} → V={V[least_negative_idx].item():.4f}")

assert V[most_negative_idx] > V[least_negative_idx], "Most negative should have highest violation"
print("✓ Most negative log_validity gives highest violation")

# Test 3: Monotonicity
print("\n" + "="*80)
print("Test 3: Verify monotonicity (more negative → higher violation)")
print("-" * 80)

log_validity = torch.linspace(0, -10, 11)
V = violation_from_logQ(log_validity, eps=1e-12)

print(f"\nlog_validity: {log_validity.tolist()}")
print(f"Violation V:  {V.tolist()}")

# Check monotonicity: as log_validity decreases (becomes more negative), V should increase
for i in range(len(log_validity) - 1):
    assert V[i] <= V[i+1], f"Violation not monotone at index {i}: V[{i}]={V[i]:.4f} > V[{i+1}]={V[i+1]:.4f}"

print("✓ Monotonicity verified: more negative log_validity → higher violation")

# Test 4: Boundary values
print("\n" + "="*80)
print("Test 4: Verify boundary behavior")
print("-" * 80)

log_validity = torch.tensor([-100.0, -50.0, -10.0, 0.0])
V = violation_from_logQ(log_validity, eps=1e-12)

print(f"\nlog_validity: {log_validity.tolist()}")
print(f"Violation V:  {V.tolist()}")
print(f"\nNote: With min-max normalization:")
print(f"  - Minimum log_validity ({log_validity.min().item()}) maps to V ≈ 1.0")
print(f"  - Maximum log_validity ({log_validity.max().item()}) maps to V ≈ 0.0")
print(f"\nActual:")
print(f"  - V[argmin] = {V[log_validity.argmin()].item():.6f}")
print(f"  - V[argmax] = {V[log_validity.argmax()].item():.6f}")

assert abs(V[log_validity.argmin()].item() - 1.0) < 1e-6, "Min log_validity should map to V=1"
assert abs(V[log_validity.argmax()].item() - 0.0) < 1e-6, "Max log_validity should map to V=0"

print("✓ Boundary values correct")

# Test 5: Numerical stability with very small eps
print("\n" + "="*80)
print("Test 5: Numerical stability")
print("-" * 80)

log_validity = torch.tensor([-10.0, -10.0])  # Equal values (edge case)
V = violation_from_logQ(log_validity, eps=1e-12)

print(f"\nlog_validity (all equal): {log_validity.tolist()}")
print(f"Violation V: {V.tolist()}")
print(f"Note: When all log_validity values are equal, division by (max - min + eps) uses eps")

assert torch.all(torch.isfinite(V)), "Output contains NaN or Inf"
print("✓ No NaN or Inf values")

print("\n" + "="*80)
print("ALL TESTS PASSED ✓")
print("="*80)
print("\nSummary:")
print("  - violation_from_logQ uses min-max normalization")
print("  - Output is always in [0, 1]")
print("  - More negative log_validity → Higher violation")
print("  - Numerically stable with eps parameter")
print("="*80)
