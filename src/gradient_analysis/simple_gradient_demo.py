"""
Simple gradient flow demonstration for DCF proof.

This creates a minimal example showing that gradients flow from
loss → soft operations → π_θ, proving differentiability.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json


def demonstrate_calibration_gradient_flow(n_samples=30, n_claims=20, output_dir="results/gradient_analysis"):
    """
    Demonstrate gradient flow through calibration stage.

    Shows: L_cal → ∂τ_soft → ∂scores → ∂π_θ
    """
    print("=" * 80)
    print("CALIBRATION GRADIENT FLOW DEMONSTRATION")
    print("=" * 80)

    # Generate synthetic data
    torch.manual_seed(42)
    pi_theta = torch.rand(n_samples, n_claims, requires_grad=True)
    labels = (torch.rand(n_samples, n_claims) > 0.5).float()

    # Hyperparameters
    alpha = 0.1
    temp = 100.0  # High temp for clear gradients

    # Forward pass: Compute nonconformity scores
    # Simple version: scores = 1 - π_θ where label=1, π_θ where label=0
    scores = torch.where(labels == 1, 1 - pi_theta, pi_theta)

    print(f"\n[1] Computed nonconformity scores")
    print(f"    Shape: {scores.shape}")
    print(f"    Requires grad: {scores.requires_grad}")

    # Soft quantile (differentiable threshold)
    # Use torchsort for differentiable sorting
    import torchsort
    scores_flat = scores.reshape(-1)
    sorted_scores = torchsort.soft_sort(scores_flat.unsqueeze(0), regularization_strength=0.01).squeeze(0)
    quantile_idx = int((1 - alpha) * len(sorted_scores))
    tau_soft = sorted_scores[quantile_idx]

    print(f"\n[2] Computed soft quantile (τ_soft)")
    print(f"    Value: {tau_soft.item():.4f}")
    print(f"    Requires grad: {tau_soft.requires_grad}")

    # Calibration loss (want τ_soft close to target)
    target_quantile = torch.quantile(scores.detach(), 1 - alpha)
    loss_cal = (tau_soft - target_quantile) ** 2

    print(f"\n[3] Computed calibration loss")
    print(f"    Loss: {loss_cal.item():.6f}")
    print(f"    Target τ: {target_quantile.item():.4f}")

    # Backward pass
    loss_cal.backward()

    # Check gradients
    print(f"\n[4] Gradient flow analysis")
    print(f"    ∂L/∂π_θ norm: {pi_theta.grad.norm().item():.6e}")
    print(f"    ∂L/∂π_θ mean: {pi_theta.grad.mean().item():.6e}")
    print(f"    ∂L/∂π_θ std: {pi_theta.grad.std().item():.6e}")
    print(f"    Non-zero ratio: {(pi_theta.grad.abs() > 1e-10).float().mean().item():.2%}")

    # Verdict
    grad_norm = pi_theta.grad.norm().item()
    if grad_norm > 1e-6:
        print(f"\n✓ PROOF: Calibration is differentiable (||∂L_cal/∂π_θ|| = {grad_norm:.6e} > 0)")
    else:
        print(f"\n✗ WARNING: Gradients vanished (||∂L_cal/∂π_θ|| = {grad_norm:.6e})")

    # Save results
    output_dir = Path(output_dir) / "calibration"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "stage": "calibration",
        "gradient_norm": float(grad_norm),
        "gradient_mean": float(pi_theta.grad.mean().item()),
        "gradient_std": float(pi_theta.grad.std().item()),
        "non_zero_ratio": float((pi_theta.grad.abs() > 1e-10).float().mean().item()),
        "is_differentiable": grad_norm > 1e-6,
        "tau_soft": float(tau_soft.item()),
        "loss": float(loss_cal.item())
    }

    with open(output_dir / "gradient_flow_proof.json", 'w') as f:
        json.dump(results, f, indent=2)

    # Visualize gradient distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Gradient magnitude heatmap
    grad_mag = pi_theta.grad.abs().detach().numpy()
    im = axes[0].imshow(grad_mag, cmap='viridis', aspect='auto')
    axes[0].set_title('|∂L_cal/∂π_θ| Magnitude', fontweight='bold')
    axes[0].set_xlabel('Claim index')
    axes[0].set_ylabel('Sample index')
    plt.colorbar(im, ax=axes[0])

    # Gradient histogram
    axes[1].hist(pi_theta.grad.detach().numpy().flatten(), bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_title('Gradient Distribution', fontweight='bold')
    axes[1].set_xlabel('∂L_cal/∂π_θ')
    axes[1].set_ylabel('Frequency')
    axes[1].axvline(x=0, color='red', linestyle='--', label='Zero')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "calibration_gradients.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Results saved to: {output_dir}")

    return results


def demonstrate_prediction_gradient_flow(n_samples=30, n_claims=20, output_dir="results/gradient_analysis"):
    """
    Demonstrate gradient flow through prediction stage.

    Shows: L_pred → ∂ŷ_soft → ∂scores → ∂π_θ
    """
    print("\n" + "=" * 80)
    print("PREDICTION GRADIENT FLOW DEMONSTRATION")
    print("=" * 80)

    # Generate synthetic data
    torch.manual_seed(43)
    pi_theta = torch.rand(n_samples, n_claims, requires_grad=True)
    labels = (torch.rand(n_samples, n_claims) > 0.5).float()

    # Hyperparameters
    tau = 0.5  # Calibrated threshold
    temp = 100.0
    beta = 100.0

    # Forward pass: Compute nonconformity scores
    scores = torch.where(labels == 1, 1 - pi_theta, pi_theta)

    print(f"\n[1] Computed nonconformity scores")
    print(f"    Shape: {scores.shape}")

    # Soft keep: Differentiable threshold filtering
    # soft_keep(score, τ) ≈ 1 if score < τ, ≈ 0 if score > τ
    keep_scores = torch.sigmoid((tau - scores) / temp)

    print(f"\n[2] Applied soft keep (differentiable filtering)")
    print(f"    Mean keep prob: {keep_scores.mean().item():.4f}")

    # Soft argmax: Differentiable selection
    # For each sample, soft-select among kept claims
    soft_weights = torch.softmax(beta * keep_scores, dim=1)
    y_soft = (soft_weights * pi_theta).sum(dim=1)

    print(f"\n[3] Applied soft argmax (differentiable selection)")
    print(f"    Shape: {y_soft.shape}")
    print(f"    Mean prediction: {y_soft.mean().item():.4f}")

    # Prediction loss (want predictions close to labels)
    y_true = labels.max(dim=1)[0]  # At least one true claim
    loss_pred = nn.functional.binary_cross_entropy(y_soft, y_true, reduction='mean')

    print(f"\n[4] Computed prediction loss")
    print(f"    Loss: {loss_pred.item():.6f}")

    # Backward pass
    loss_pred.backward()

    # Check gradients
    print(f"\n[5] Gradient flow analysis")
    print(f"    ∂L/∂π_θ norm: {pi_theta.grad.norm().item():.6e}")
    print(f"    ∂L/∂π_θ mean: {pi_theta.grad.mean().item():.6e}")
    print(f"    ∂L/∂π_θ std: {pi_theta.grad.std().item():.6e}")
    print(f"    Non-zero ratio: {(pi_theta.grad.abs() > 1e-10).float().mean().item():.2%}")

    # Verdict
    grad_norm = pi_theta.grad.norm().item()
    if grad_norm > 1e-6:
        print(f"\n✓ PROOF: Prediction is differentiable (||∂L_pred/∂π_θ|| = {grad_norm:.6e} > 0)")
    else:
        print(f"\n✗ WARNING: Gradients vanished (||∂L_pred/∂π_θ|| = {grad_norm:.6e})")

    # Save results
    output_dir = Path(output_dir) / "prediction"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "stage": "prediction",
        "gradient_norm": float(grad_norm),
        "gradient_mean": float(pi_theta.grad.mean().item()),
        "gradient_std": float(pi_theta.grad.std().item()),
        "non_zero_ratio": float((pi_theta.grad.abs() > 1e-10).float().mean().item()),
        "is_differentiable": grad_norm > 1e-6,
        "loss": float(loss_pred.item())
    }

    with open(output_dir / "gradient_flow_proof.json", 'w') as f:
        json.dump(results, f, indent=2)

    # Visualize gradient distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Gradient magnitude heatmap
    grad_mag = pi_theta.grad.abs().detach().numpy()
    im = axes[0].imshow(grad_mag, cmap='viridis', aspect='auto')
    axes[0].set_title('|∂L_pred/∂π_θ| Magnitude', fontweight='bold')
    axes[0].set_xlabel('Claim index')
    axes[0].set_ylabel('Sample index')
    plt.colorbar(im, ax=axes[0])

    # Gradient histogram
    axes[1].hist(pi_theta.grad.detach().numpy().flatten(), bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_title('Gradient Distribution', fontweight='bold')
    axes[1].set_xlabel('∂L_pred/∂π_θ')
    axes[1].set_ylabel('Frequency')
    axes[1].axvline(x=0, color='red', linestyle='--', label='Zero')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "prediction_gradients.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Results saved to: {output_dir}")

    return results


def create_summary_figure(cal_results, pred_results, output_path="results/gradient_analysis/gradient_flow_summary.pdf"):
    """
    Create a summary figure comparing calibration and prediction gradient flow.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    stages = ['Calibration', 'Prediction']
    grad_norms = [cal_results['gradient_norm'], pred_results['gradient_norm']]
    colors = ['#2E86AB' if cal_results['is_differentiable'] else '#C73E1D',
              '#2E86AB' if pred_results['is_differentiable'] else '#C73E1D']

    # Gradient norm comparison
    bars = axes[0].bar(stages, grad_norms, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    axes[0].set_ylabel('||∂L/∂π_θ||', fontsize=12, fontweight='bold')
    axes[0].set_title('Gradient Magnitude', fontsize=14, fontweight='bold')
    axes[0].set_yscale('log')
    axes[0].axhline(y=1e-6, color='red', linestyle='--', linewidth=2, label='Differentiability threshold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # Non-zero ratio
    nz_ratios = [cal_results['non_zero_ratio'], pred_results['non_zero_ratio']]
    axes[1].bar(stages, nz_ratios, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    axes[1].set_ylabel('Non-zero Gradient Ratio', fontsize=12, fontweight='bold')
    axes[1].set_title('Gradient Coverage', fontsize=14, fontweight='bold')
    axes[1].set_ylim([0, 1.1])
    axes[1].axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Coverage threshold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('DCF Gradient Flow Proof', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Summary figure saved to: {output_path}")


def main():
    """Run gradient flow demonstrations."""
    import argparse

    parser = argparse.ArgumentParser(description="Demonstrate DCF gradient flow")
    parser.add_argument('--output', type=str, default='results/gradient_analysis',
                       help='Output directory')
    parser.add_argument('--n-samples', type=int, default=30,
                       help='Number of samples')
    parser.add_argument('--n-claims', type=int, default=20,
                       help='Number of claims per sample')

    args = parser.parse_args()

    # Run demonstrations
    cal_results = demonstrate_calibration_gradient_flow(
        n_samples=args.n_samples,
        n_claims=args.n_claims,
        output_dir=args.output
    )

    pred_results = demonstrate_prediction_gradient_flow(
        n_samples=args.n_samples,
        n_claims=args.n_claims,
        output_dir=args.output
    )

    # Create summary
    create_summary_figure(cal_results, pred_results,
                         output_path=f"{args.output}/gradient_flow_summary.pdf")

    # Final report
    print("\n" + "=" * 80)
    print("GRADIENT FLOW PROOF SUMMARY")
    print("=" * 80)
    print(f"\nCalibration Stage:")
    print(f"  ||∂L_cal/∂π_θ|| = {cal_results['gradient_norm']:.6e}")
    print(f"  Differentiable: {cal_results['is_differentiable']}")
    print(f"\nPrediction Stage:")
    print(f"  ||∂L_pred/∂π_θ|| = {pred_results['gradient_norm']:.6e}")
    print(f"  Differentiable: {pred_results['is_differentiable']}")

    if cal_results['is_differentiable'] and pred_results['is_differentiable']:
        print(f"\n✓ PROVEN: DCF pipeline is end-to-end differentiable")
        print(f"  Gradients flow from both loss functions back to π_θ")
    else:
        print(f"\n✗ WARNING: Some gradients vanished - check hyperparameters")

    print(f"\n✓ All results saved to: {args.output}")
    print("=" * 80)


if __name__ == "__main__":
    main()
