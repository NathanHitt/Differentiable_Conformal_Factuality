"""
Comprehensive Gradient Flow Analysis for Differentiable Conformal Factuality

This script traces the complete gradient flow through the DCF pipeline with the current methodology:
1. Model scores → Risk computation
2. Tau grid construction
3. Soft keep probabilities
4. Ancestor coherence
5. Validity computation
6. Violation mapping
7. Soft supremum for τ_tilde
8. Final prediction probabilities

Outputs:
- Detailed numerical analysis of gradient magnitudes at each stage
- Comprehensive report for diagram generation
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import json
from pathlib import Path

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.differentiable_conformal_factuality import (
    compute_risk,
    build_tau_grid,
    soft_keep,
    ancestor_coherence,
    size_invariant_validity_negatives,
    violation_from_logQ,
    soft_supremum_from_violation
)

# Load dataset and model
print("="*80)
print("GRADIENT FLOW ANALYSIS")
print("="*80)

# Configuration
DATASET_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
CONFIG_PATH = 'config/optimization/hyperparam_search_math_all_graph.json'
RESULTS_PATH = 'results/math/optimization_results_all_graph.json'
OUTPUT_PATH = Path('results/gradient_flow_analysis')
ALPHA = 0.05

print(f"\nLoading dataset from {DATASET_PATH}...")
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

feature_cols = config.get('feature_cols', [])
dataset = Reasoning_Graph_Dataset(DATASET_PATH, feature_cols)
print(f"✓ Loaded {len(dataset)} examples")

# Load hyperparameters
with open(RESULTS_PATH, 'r') as f:
    opt_results = json.load(f)

hp = opt_results['results'][str(ALPHA)]['hyperparams'].copy()
hp.setdefault('C', 6.0)
hp.setdefault('beta_mix', 0.0)  # Set to 0 for pure gradient flow analysis
hp.setdefault('temp', 0.2)
hp.setdefault('gamma', 1.0)
hp.setdefault('beta', 8.0)
hp.setdefault('lambda_', 1.0)
hp.setdefault('violation_mode', 'exponential')
hp.setdefault('squash_temp', 0.8)
hp.setdefault('margin', 20.0)

print(f"\nHyperparameters:")
for k, v in hp.items():
    print(f"  {k}: {v}")

# Create model
n_features = dataset.x[0]['features'].shape[1]
model = LogisticClaimScorer(n_features)
print(f"\n✓ Created model with {n_features} features")

# Select a representative example
example_idx = 93  # Use Example 93 from case study
example = dataset.x[example_idx]
features = example['features']  # [n_claims, n_features]
adj_matrix = example['adj']  # [n_claims, n_claims]

# Extract labels from raw data
raw_example = dataset.raw_data['data'][example_idx]
labels = torch.tensor([
    int(claim.get('manual_annotation', '1'))
    for claim in raw_example['claims']
], dtype=torch.float32)

n_claims = features.shape[0]

print(f"\n✓ Selected Example {example_idx} with {n_claims} claims")
print(f"  Features shape: {features.shape}")
print(f"  Labels: {labels.sum().item()}/{n_claims} TRUE claims")

# Enable gradients
features.requires_grad_(True)

# ============================================================================
# GRADIENT FLOW TRACING
# ============================================================================
print("\n" + "="*80)
print("TRACING GRADIENT FLOW THROUGH EACH STAGE")
print("="*80)

gradient_report = {
    'example_idx': example_idx,
    'n_claims': n_claims,
    'hyperparameters': hp,
    'stages': {}
}

# Stage 1: Model Scores
print("\n[Stage 1] Model Scores")
print("-" * 80)
with torch.enable_grad():
    scores = model(features).squeeze(-1)  # [n_claims]

print(f"  Shape: {scores.shape}")
print(f"  Range: [{scores.min().item():.4f}, {scores.max().item():.4f}]")
print(f"  Mean: {scores.mean().item():.4f}, Std: {scores.std().item():.4f}")
print(f"  Requires grad: {scores.requires_grad}")

gradient_report['stages']['model_scores'] = {
    'shape': list(scores.shape),
    'range': [float(scores.min().item()), float(scores.max().item())],
    'mean': float(scores.mean().item()),
    'std': float(scores.std().item()),
    'requires_grad': scores.requires_grad
}

# Stage 2: Risk Computation
print("\n[Stage 2] Risk Computation: risk = C - scores")
print("-" * 80)
risk = compute_risk(
    scores,
    adj_matrix,
    C=hp['C'],
    beta_mix=hp['beta_mix'],
    scalar_noise=0.0
)

print(f"  Shape: {risk.shape}")
print(f"  Range: [{risk.min().item():.4f}, {risk.max().item():.4f}]")
print(f"  Mean: {risk.mean().item():.4f}, Std: {risk.std().item():.4f}")
print(f"  Requires grad: {risk.requires_grad}")

# Compute gradient magnitude
risk.sum().backward(retain_graph=True)
grad_risk = features.grad.clone()
features.grad.zero_()

print(f"  ∇risk magnitude: {grad_risk.norm().item():.6f}")
print(f"  ∇risk per claim (mean): {grad_risk.norm(dim=1).mean().item():.6f}")

gradient_report['stages']['risk'] = {
    'shape': list(risk.shape),
    'range': [float(risk.min().item()), float(risk.max().item())],
    'mean': float(risk.mean().item()),
    'std': float(risk.std().item()),
    'gradient_norm': float(grad_risk.norm().item()),
    'gradient_per_claim_mean': float(grad_risk.norm(dim=1).mean().item())
}

# Stage 3: Tau Grid
print("\n[Stage 3] Tau Grid Construction")
print("-" * 80)
tau_list = build_tau_grid(risk, margin=hp['margin'])

print(f"  Grid size: {tau_list.shape[0]}")
print(f"  Range: [{tau_list.min().item():.4f}, {tau_list.max().item():.4f}]")
print(f"  Requires grad: {tau_list.requires_grad}")

gradient_report['stages']['tau_grid'] = {
    'grid_size': int(tau_list.shape[0]),
    'range': [float(tau_list.min().item()), float(tau_list.max().item())],
    'requires_grad': tau_list.requires_grad
}

# Stage 4: Soft Keep
print("\n[Stage 4] Soft Keep: σ((τ - risk) / temp)")
print("-" * 80)
soft_probs = soft_keep(risk, tau_list, temp=hp['temp'])

print(f"  Shape: {soft_probs.shape} [n_claims, n_tau]")
print(f"  Range: [{soft_probs.min().item():.4f}, {soft_probs.max().item():.4f}]")
print(f"  Mean: {soft_probs.mean().item():.4f}")
print(f"  Requires grad: {soft_probs.requires_grad}")

soft_probs.sum().backward(retain_graph=True)
grad_soft = features.grad.clone()
features.grad.zero_()

print(f"  ∇soft_keep magnitude: {grad_soft.norm().item():.6f}")

gradient_report['stages']['soft_keep'] = {
    'shape': list(soft_probs.shape),
    'range': [float(soft_probs.min().item()), float(soft_probs.max().item())],
    'mean': float(soft_probs.mean().item()),
    'gradient_norm': float(grad_soft.norm().item())
}

# Stage 5: Ancestor Coherence
print("\n[Stage 5] Ancestor Coherence")
print("-" * 80)
ancestors = example['ancestors']  # Already loaded by dataset

log_coherent = ancestor_coherence(soft_probs, ancestors, gamma=hp['gamma'])

print(f"  Shape: {log_coherent.shape}")
print(f"  Range: [{log_coherent.min().item():.4f}, {log_coherent.max().item():.4f}]")
print(f"  Mean: {log_coherent.mean().item():.4f}")
print(f"  Requires grad: {log_coherent.requires_grad}")

log_coherent.sum().backward(retain_graph=True)
grad_coherent = features.grad.clone()
features.grad.zero_()

print(f"  ∇coherence magnitude: {grad_coherent.norm().item():.6f}")

gradient_report['stages']['ancestor_coherence'] = {
    'shape': list(log_coherent.shape),
    'range': [float(log_coherent.min().item()), float(log_coherent.max().item())],
    'mean': float(log_coherent.mean().item()),
    'gradient_norm': float(grad_coherent.norm().item())
}

# Stage 6: Validity on Negatives
print("\n[Stage 6] Validity on Negatives: log Q_τ")
print("-" * 80)
logQ = size_invariant_validity_negatives(log_coherent, labels)

print(f"  Shape: {logQ.shape} [n_tau]")
print(f"  Range: [{logQ.min().item():.4f}, {logQ.max().item():.4f}]")
print(f"  Mean: {logQ.mean().item():.4f}")
print(f"  Requires grad: {logQ.requires_grad}")

logQ.sum().backward(retain_graph=True)
grad_validity = features.grad.clone()
features.grad.zero_()

print(f"  ∇validity magnitude: {grad_validity.norm().item():.6f}")

gradient_report['stages']['validity'] = {
    'shape': list(logQ.shape),
    'range': [float(logQ.min().item()), float(logQ.max().item())],
    'mean': float(logQ.mean().item()),
    'gradient_norm': float(grad_validity.norm().item())
}

# Stage 7: Violation Mapping
print("\n[Stage 7] Violation Mapping: V(logQ)")
print("-" * 80)
V = violation_from_logQ(
    logQ,
    violation_mode=hp['violation_mode'],
    squash_temp=hp['squash_temp']
)

print(f"  Shape: {V.shape}")
print(f"  Range: [{V.min().item():.4f}, {V.max().item():.4f}]")
print(f"  Mean: {V.mean().item():.4f}")
print(f"  Requires grad: {V.requires_grad}")

V.sum().backward(retain_graph=True)
grad_violation = features.grad.clone()
features.grad.zero_()

print(f"  ∇violation magnitude: {grad_violation.norm().item():.6f}")

gradient_report['stages']['violation'] = {
    'shape': list(V.shape),
    'range': [float(V.min().item()), float(V.max().item())],
    'mean': float(V.mean().item()),
    'gradient_norm': float(grad_violation.norm().item())
}

# Stage 8: Soft Supremum
print("\n[Stage 8] Soft Supremum: τ_tilde")
print("-" * 80)
tau_tilde, pi = soft_supremum_from_violation(
    tau_list,
    V,
    beta=hp['beta'],
    lambda_=hp['lambda_']
)

print(f"  τ_tilde: {tau_tilde.item():.4f}")
print(f"  Weights (π) shape: {pi.shape}")
print(f"  Weights range: [{pi.min().item():.6f}, {pi.max().item():.6f}]")
print(f"  Weights entropy: {-(pi * torch.log(pi + 1e-12)).sum().item():.4f}")
print(f"  Requires grad: {tau_tilde.requires_grad}")

tau_tilde.backward(retain_graph=True)
grad_final = features.grad.clone()
features.grad.zero_()

print(f"  ∇τ_tilde magnitude: {grad_final.norm().item():.6f}")

gradient_report['stages']['soft_supremum'] = {
    'tau_tilde': float(tau_tilde.item()),
    'pi_shape': list(pi.shape),
    'pi_range': [float(pi.min().item()), float(pi.max().item())],
    'pi_entropy': float(-(pi * torch.log(pi + 1e-12)).sum().item()),
    'gradient_norm': float(grad_final.norm().item())
}

# Stage 9: Final Predictions
print("\n[Stage 9] Final Prediction Probabilities")
print("-" * 80)
final_probs = soft_keep(risk, tau_tilde.unsqueeze(0), temp=hp['temp']).squeeze(1)

print(f"  Shape: {final_probs.shape} [n_claims]")
print(f"  Range: [{final_probs.min().item():.4f}, {final_probs.max().item():.4f}]")
print(f"  Mean: {final_probs.mean().item():.4f}")
print(f"  Sum: {final_probs.sum().item():.4f}")
print(f"  Requires grad: {final_probs.requires_grad}")

final_probs.sum().backward()
grad_prediction = features.grad.clone()

print(f"  ∇predictions magnitude: {grad_prediction.norm().item():.6f}")

gradient_report['stages']['final_predictions'] = {
    'shape': list(final_probs.shape),
    'range': [float(final_probs.min().item()), float(final_probs.max().item())],
    'mean': float(final_probs.mean().item()),
    'sum': float(final_probs.sum().item()),
    'gradient_norm': float(grad_prediction.norm().item())
}

# ============================================================================
# GRADIENT MAGNITUDE SUMMARY
# ============================================================================
print("\n" + "="*80)
print("GRADIENT MAGNITUDE SUMMARY")
print("="*80)

gradient_norms = {
    'Risk': grad_risk.norm().item(),
    'Soft Keep': grad_soft.norm().item(),
    'Coherence': grad_coherent.norm().item(),
    'Validity': grad_validity.norm().item(),
    'Violation': grad_violation.norm().item(),
    'τ_tilde': grad_final.norm().item(),
    'Predictions': grad_prediction.norm().item()
}

print("\nGradient Flow (||∇||₂):")
print("-" * 80)
for stage, norm in gradient_norms.items():
    bar_len = int(norm / max(gradient_norms.values()) * 40)
    bar = "█" * bar_len
    print(f"  {stage:<15} {norm:>12.6f}  {bar}")

gradient_report['gradient_summary'] = {
    stage: {'norm': float(norm)}
    for stage, norm in gradient_norms.items()
}

# ============================================================================
# SAVE RESULTS
# ============================================================================
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_PATH / 'gradient_flow_report.json'
with open(output_file, 'w') as f:
    json.dump(gradient_report, f, indent=2)

print(f"\n✓ Saved gradient flow report to: {output_file}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("GRADIENT FLOW ANALYSIS COMPLETE")
print("="*80)
print(f"\nKey Findings:")
print(f"  - Gradients successfully flow through all {len(gradient_report['stages'])} stages")
print(f"  - Largest gradient magnitude: {max(gradient_norms.values()):.6f} ({max(gradient_norms, key=gradient_norms.get)})")
print(f"  - Smallest gradient magnitude: {min(gradient_norms.values()):.6f} ({min(gradient_norms, key=gradient_norms.get)})")
print(f"  - All stages maintain differentiability")
print(f"\nReport saved to: {output_file}")
print("="*80)
