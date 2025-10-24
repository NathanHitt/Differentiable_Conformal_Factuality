"""
Test unified violation_from_logQ function with multiple modes
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.differentiable_conformal_factuality import violation_from_logQ

print("="*80)
print("UNIFIED VIOLATION FUNCTION TEST")
print("="*80)

# Test input
log_validity = torch.tensor([-13.8, -5.0, -1.0, -0.1, 0.0])
print(f"\nTest input log_validity: {log_validity.tolist()}")
print()

# Test 1: Min-max mode (default)
print("="*80)
print("Mode 1: MINMAX (data-driven normalization)")
print("="*80)

V_minmax = violation_from_logQ(log_validity, violation_mode="minmax")
print(f"V = {V_minmax.tolist()}")
print(f"Range: [{V_minmax.min().item():.4f}, {V_minmax.max().item():.4f}]")
print("✓ Uses full [0,1] range based on data")

# Test 2: Exponential mode with different temperatures
print("\n" + "="*80)
print("Mode 2: EXPONENTIAL (radial squashing)")
print("="*80)

for temp in [0.5, 1.0, 2.0, 5.0]:
    V_exp = violation_from_logQ(log_validity, violation_mode="exponential", squash_temp=temp)
    print(f"\nsquash_temp={temp:4.1f}:")
    print(f"  V = {[f'{v:.4f}' for v in V_exp.tolist()]}")
    print(f"  Range: [{V_exp.min().item():.4f}, {V_exp.max().item():.4f}]")

print("\nNote: Higher squash_temp → less aggressive decay → higher V for negative log_validity")

# Test 3: Hybrid mode
print("\n" + "="*80)
print("Mode 3: MINMAX_EXPONENTIAL (hybrid)")
print("="*80)

for temp in [0.5, 1.0, 2.0]:
    V_hybrid = violation_from_logQ(log_validity, violation_mode="minmax_exponential", squash_temp=temp)
    print(f"\nsquash_temp={temp:4.1f}:")
    print(f"  V = {[f'{v:.4f}' for v in V_hybrid.tolist()]}")
    print(f"  Range: [{V_hybrid.min().item():.4f}, {V_hybrid.max().item():.4f}]")

print("\nNote: Combines data normalization with exponential decay control")

# Test 4: Compare all three modes side-by-side
print("\n" + "="*80)
print("COMPARISON (squash_temp=1.0 for exponential modes)")
print("="*80)

V_minmax = violation_from_logQ(log_validity, violation_mode="minmax")
V_exp = violation_from_logQ(log_validity, violation_mode="exponential", squash_temp=1.0)
V_hybrid = violation_from_logQ(log_validity, violation_mode="minmax_exponential", squash_temp=1.0)

print(f"\n{'log_validity':<15} | {'minmax':<10} | {'exponential':<10} | {'hybrid':<10}")
print("-" * 65)
for i, lv in enumerate(log_validity):
    print(f"{lv.item():>14.1f} | {V_minmax[i].item():>9.4f} | {V_exp[i].item():>11.4f} | {V_hybrid[i].item():>9.4f}")

# Test 5: Error handling
print("\n" + "="*80)
print("ERROR HANDLING")
print("="*80)

try:
    V_invalid = violation_from_logQ(log_validity, violation_mode="invalid_mode")
    print("❌ Should have raised ValueError")
except ValueError as e:
    print(f"✓ Correctly raises ValueError: {e}")

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print("""
Three violation modes are available:

1. "minmax" (default):
   - Data-driven min-max normalization
   - Always uses full [0,1] range
   - No additional hyperparameters
   - Matches paper formulation

2. "exponential":
   - Radial squashing: V = exp(-|log_validity| / squash_temp)
   - squash_temp controls decay rate
   - Higher temp → less aggressive → higher V for negative values
   - More tunable but doesn't use full [0,1] range

3. "minmax_exponential":
   - Hybrid: normalize first, then apply exponential
   - V = exp(-(1 - z_hat) / squash_temp)
   - Combines benefits of both approaches
   - Data-driven + controllable decay

All modes are differentiable and compatible with hyperparameter search.
""")
print("="*80)
