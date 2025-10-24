"""
Analyze why exponential and min-max violation modes behave so differently
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np

print("="*80)
print("ANALYZING VIOLATION MODE DIFFERENCES")
print("="*80)

# Simulate the log_validity values from the plot
log_validity = torch.tensor([-13.8, -0.15, -0.92, -0.00001])

print(f"\nInput log_validity: {log_validity.tolist()}")
print(f"  Min: {log_validity.min().item():.4f}")
print(f"  Max: {log_validity.max().item():.4f}")
print(f"  Range: {(log_validity.max() - log_validity.min()).item():.4f}")

print("\n" + "="*80)
print("MIN-MAX MODE")
print("="*80)

# Min-max implementation
z_min = torch.min(log_validity)
z_max = torch.max(log_validity)
eps = 1e-12
z_hat = (log_validity - z_min) / (z_max - z_min + eps)
V_minmax = 1.0 - z_hat

print(f"\nFormula: V = 1 - (log_validity - min) / (max - min + eps)")
print(f"\nStep by step:")
print(f"  1. z_min = {z_min.item():.4f}")
print(f"  2. z_max = {z_max.item():.4f}")
print(f"  3. Normalize to [0,1]: z_hat = (z - z_min) / (z_max - z_min)")
print(f"  4. Invert: V = 1 - z_hat")

print(f"\nResults:")
for i, (lv, zh, v) in enumerate(zip(log_validity, z_hat, V_minmax)):
    print(f"  log_validity[{i}] = {lv.item():7.4f} → z_hat = {zh.item():.4f} → V = {v.item():.4f}")

print(f"\nKey insight: MORE NEGATIVE log_validity → HIGHER violation")
print(f"  Most negative ({log_validity.min().item():.2f}) → V = {V_minmax[log_validity.argmin()].item():.4f}")
print(f"  Least negative ({log_validity.max().item():.2f}) → V = {V_minmax[log_validity.argmax()].item():.4f}")

print("\n" + "="*80)
print("EXPONENTIAL MODE (τ=1.0)")
print("="*80)

# Exponential implementation
squash_temp = 1.0
V_exp = torch.exp(-torch.abs(log_validity) / squash_temp)

print(f"\nFormula: V = exp(-|log_validity| / τ)")
print(f"  where τ = {squash_temp}")

print(f"\nStep by step:")
print(f"  1. Take absolute value: |log_validity|")
print(f"  2. Divide by τ: |log_validity| / {squash_temp}")
print(f"  3. Negate: -|log_validity| / {squash_temp}")
print(f"  4. Exponentiate: exp(-|log_validity| / {squash_temp})")

print(f"\nResults:")
for i, (lv, v) in enumerate(zip(log_validity, V_exp)):
    abs_lv = torch.abs(lv).item()
    print(f"  log_validity[{i}] = {lv.item():7.4f} → |{lv.item():7.4f}| = {abs_lv:7.4f} → exp(-{abs_lv:.4f}/{squash_temp}) = {v.item():.4f}")

print(f"\nKey insight: MORE NEGATIVE log_validity → LOWER violation")
print(f"  Most negative ({log_validity.min().item():.2f}) → V = {V_exp[log_validity.argmin()].item():.6f}")
print(f"  Least negative ({log_validity.max().item():.2f}) → V = {V_exp[log_validity.argmax()].item():.6f}")

print("\n" + "="*80)
print("THE FUNDAMENTAL DIFFERENCE")
print("="*80)

print("""
MIN-MAX MODE:
  - Normalizes log_validity to [0, 1] based on min/max in the batch
  - Then inverts: V = 1 - normalized_value
  - Result: More negative log_validity → Higher violation (1.0)
  - Interpretation: "This claim has high violation because it's very invalid"

EXPONENTIAL MODE:
  - Applies exponential decay to the MAGNITUDE: V = exp(-|log_validity| / τ)
  - Large negative values → Large magnitude → Large negative exponent → Small V
  - Result: More negative log_validity → Lower violation (near 0)
  - Interpretation: "This claim has low violation because... wait, that's backwards!"

THE PROBLEM:
  The exponential mode has the OPPOSITE interpretation from what we want!

  In conformal prediction:
    - Higher violation V should mean "more likely to be false"
    - More negative log_validity means "more invalid" (lower validity)
    - Therefore: More negative → HIGHER V (not lower!)

  Min-Max gets this right: More negative log_validity → V = 1.0
  Exponential gets this wrong: More negative log_validity → V ≈ 0.0
""")

print("\n" + "="*80)
print("IMPACT ON SOFT SUPREMUM")
print("="*80)

# Simulate the soft supremum logic
tau_list = torch.tensor([-18.0, 2.0, 2.5, 22.5])
beta = 8.0
lambda_ = 1.0

# Normalize tau
eps = 1e-12
tau_hat_minmax = (tau_list - tau_list.min()) / (tau_list.max() - tau_list.min() + eps)
V_hat_minmax = (V_minmax - V_minmax.min()) / (V_minmax.max() - V_minmax.min() + eps)

tau_hat_exp = (tau_list - tau_list.min()) / (tau_list.max() - tau_list.min() + eps)
V_hat_exp = (V_exp - V_exp.min()) / (V_exp.max() - V_exp.min() + eps)

# Compute scores
s_minmax = tau_hat_minmax - lambda_ * V_hat_minmax
s_exp = tau_hat_exp - lambda_ * V_hat_exp

# Softmax
pi_minmax = torch.softmax(beta * s_minmax, dim=0)
pi_exp = torch.softmax(beta * s_exp, dim=0)

print(f"\nSoft supremum formula: s = tau_hat - λ * V_hat")
print(f"  Higher s → More weight → This tau is selected")
print(f"  We want: High tau (lenient) when violations are low")
print(f"           Low tau (strict) when violations are high")

print(f"\nMIN-MAX mode:")
print(f"  Tau grid: {tau_list.tolist()}")
print(f"  V (raw): {V_minmax.tolist()}")
print(f"  V_hat (normalized): {V_hat_minmax.tolist()}")
print(f"  Score s: {s_minmax.tolist()}")
print(f"  Weights π: {pi_minmax.tolist()}")
print(f"  → Selects tau[{pi_minmax.argmax()}] = {tau_list[pi_minmax.argmax()].item():.2f}")

print(f"\nEXPONENTIAL mode:")
print(f"  Tau grid: {tau_list.tolist()}")
print(f"  V (raw): {V_exp.tolist()}")
print(f"  V_hat (normalized): {V_hat_exp.tolist()}")
print(f"  Score s: {s_exp.tolist()}")
print(f"  Weights π: {pi_exp.tolist()}")
print(f"  → Selects tau[{pi_exp.argmax()}] = {tau_list[pi_exp.argmax()].item():.2f}")

print("\n" + "="*80)
print("CONCLUSION")
print("="*80)

print(f"""
The exponential mode has the WRONG SIGN!

It treats "more negative log_validity" as "less violation", which means:
  - Claims with very negative log_validity (invalid) get V ≈ 0
  - These low violations make the algorithm think they're safe
  - Result: Selects very high threshold (tau = {tau_list[pi_exp.argmax()].item():.1f})
  - High threshold → Almost nothing passes → Low retention

To fix this, we need to FLIP the exponential:
  V = 1 - exp(-|log_validity| / τ)     ← Add the "1 -"

Or even better:
  V = exp(-log_validity / τ)            ← Remove the abs(), use raw log_validity

Since log_validity ≤ 0, we have:
  - log_validity = -13.8 → -log_validity = 13.8 → exp(-13.8/1) ≈ 0 ✗ Still wrong!

Actually, we need:
  V = 1 - exp(log_validity / τ)         ← This maps [-∞, 0] → [1, 0]

  When log_validity = -∞: exp(-∞/τ) = 0, so V = 1 ✓
  When log_validity = 0:   exp(0/τ) = 1, so V = 0 ✓
""")

print("="*80)
