"""
Diagnostic: Does beta in soft supremum actually converge to hard argmax?

Test the theoretical convergence directly without all the complexity.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np

def hard_supremum(tau_list, V):
    """Hard version: argmax over (tau - lambda*V)"""
    # For simplicity, use lambda=1.0
    lambda_ = 1.0
    utilities = tau_list - lambda_ * V
    best_idx = torch.argmax(utilities)
    return tau_list[best_idx]

def soft_supremum(tau_list, V, beta, lambda_=1.0):
    """Soft version: softmax-weighted average"""
    # Normalize V to [0,1]
    V_min, V_max = V.min(), V.max()
    if V_max > V_min:
        V_norm = (V - V_min) / (V_max - V_min)
    else:
        V_norm = torch.zeros_like(V)

    # Compute utilities
    utilities = tau_list - lambda_ * V_norm

    # Softmax
    pi = torch.softmax(beta * utilities, dim=0)

    # Weighted average
    tau_soft = (pi * tau_list).sum()

    return tau_soft, pi, utilities

# Create a simple test case
print("="*80)
print("BETA CONVERGENCE DIAGNOSTIC")
print("="*80)
print("\nTheoretical expectation: As beta → ∞, soft_supremum → hard_supremum\n")

# Simple tau grid
tau_list = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
V = torch.tensor([0.1, 0.3, 0.0, 0.5, 0.2])  # violations

print(f"Tau list: {tau_list.tolist()}")
print(f"Violations: {V.tolist()}")

# Hard supremum
hard_tau = hard_supremum(tau_list, V)
print(f"\nHard supremum (argmax): {hard_tau:.4f}")

# Which index was selected?
utilities_hard = tau_list - V
best_idx = torch.argmax(utilities_hard)
print(f"Selected index: {best_idx.item()} (tau={tau_list[best_idx]:.4f}, V={V[best_idx]:.4f}, utility={utilities_hard[best_idx]:.4f})")

# Test soft supremum at various beta values
print(f"\n{'Beta':<10} | {'Soft Tau':<10} | {'Distance':<10} | Top 3 Probabilities")
print("-"*80)

beta_values = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0]

for beta in beta_values:
    soft_tau, pi, utilities = soft_supremum(tau_list, V, beta)
    distance = abs(soft_tau - hard_tau)

    # Get top 3 probabilities
    top_probs = torch.topk(pi, min(3, len(pi)))
    prob_str = ", ".join([f"[{idx}]={prob:.4f}" for prob, idx in zip(top_probs.values, top_probs.indices)])

    print(f"{beta:<10.1f} | {soft_tau:<10.4f} | {distance:<10.4f} | {prob_str}")

print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

# Final beta
beta = 5000.0
soft_tau, pi, utilities = soft_supremum(tau_list, V, beta)
print(f"\nAt beta={beta}:")
print(f"  Utilities: {utilities.tolist()}")
print(f"  Probabilities: {pi.tolist()}")
print(f"  Soft tau: {soft_tau:.6f}")
print(f"  Hard tau: {hard_tau:.6f}")
print(f"  Distance: {abs(soft_tau - hard_tau):.6f}")
print(f"  Best index probability: {pi[best_idx]:.6f}")

if abs(soft_tau - hard_tau) < 0.01:
    print("\n✓ CONVERGENCE VERIFIED: Distance < 0.01")
else:
    print("\n✗ NO CONVERGENCE: Distance still significant")
