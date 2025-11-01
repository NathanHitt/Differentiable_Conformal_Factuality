"""
Gradient flow tracer using PyTorch autograd hooks.

This module traces gradient flow from loss back to π_θ through:
- Calibration: L_cal → τ_soft → soft_quantile → scores → π_θ
- Prediction: L_pred → ŷ_soft → soft_select/argmax → scores → π_θ
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict


class GradientFlowTracer:
    """
    Traces gradient magnitudes through the computational graph.

    Usage:
        tracer = GradientFlowTracer()

        # Forward pass
        loss = model(x)

        # Backward pass with tracing
        tracer.register_hooks(model)
        loss.backward()

        # Analyze gradient flow
        flow_data = tracer.get_gradient_flow()
    """

    def __init__(self):
        self.gradient_data = defaultdict(list)
        self.hooks = []
        self.stage_names = []

    def register_hooks(self, tensors: Dict[str, torch.Tensor]):
        """
        Register backward hooks on tensors to capture gradients.

        Args:
            tensors: Dict mapping stage names to tensors
                    e.g., {'pi_theta': pi_theta, 'scores': scores,
                           'tau_soft': tau_soft, 'loss': loss}
        """
        self.clear_hooks()
        self.stage_names = list(tensors.keys())

        for name, tensor in tensors.items():
            if tensor.requires_grad:
                hook = tensor.register_hook(
                    lambda grad, n=name: self._capture_gradient(grad, n)
                )
                self.hooks.append(hook)

    def _capture_gradient(self, grad: torch.Tensor, name: str):
        """Capture gradient statistics."""
        if grad is not None:
            self.gradient_data[name].append({
                'norm': grad.norm().item(),
                'mean': grad.mean().item(),
                'std': grad.std().item(),
                'max': grad.max().item(),
                'min': grad.min().item(),
                'shape': tuple(grad.shape),
                'non_zero_ratio': (grad.abs() > 1e-10).float().mean().item()
            })
        else:
            self.gradient_data[name].append(None)

    def clear_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def get_gradient_flow(self) -> Dict[str, Dict]:
        """
        Get gradient flow data for all stages.

        Returns:
            Dict mapping stage names to gradient statistics
        """
        flow_data = {}
        for name in self.stage_names:
            grads = self.gradient_data[name]
            if grads and grads[0] is not None:
                # Aggregate across multiple backward passes
                flow_data[name] = {
                    'norm_mean': np.mean([g['norm'] for g in grads]),
                    'norm_std': np.std([g['norm'] for g in grads]),
                    'mean_mean': np.mean([g['mean'] for g in grads]),
                    'std_mean': np.mean([g['std'] for g in grads]),
                    'max_value': np.max([g['max'] for g in grads]),
                    'min_value': np.min([g['min'] for g in grads]),
                    'non_zero_ratio': np.mean([g['non_zero_ratio'] for g in grads]),
                    'shape': grads[0]['shape'],
                    'num_samples': len(grads)
                }
            else:
                flow_data[name] = None

        return flow_data

    def reset(self):
        """Reset all captured gradient data."""
        self.gradient_data = defaultdict(list)


class CalibrationGradientTracer:
    """
    Specialized tracer for calibration stage gradient flow.

    Traces: L_cal → ∂τ_soft → ∂soft_quantile → ∂scores → ∂π_θ
    """

    def __init__(self, model):
        self.model = model
        self.tracer = GradientFlowTracer()

    def trace_calibration(
        self,
        pi_theta: torch.Tensor,
        labels: torch.Tensor,
        alpha: float,
        num_trials: int = 10
    ) -> Dict[str, Dict]:
        """
        Trace gradient flow through calibration.

        Args:
            pi_theta: Model predictions [n_samples, n_claims]
            labels: Binary labels [n_samples, n_claims]
            alpha: Miscoverage level
            num_trials: Number of backward passes to average over

        Returns:
            Gradient flow data for each stage
        """
        from ..differentiable_conformal_factuality import (
            DifferentiableConformalFactuality
        )

        dcf = DifferentiableConformalFactuality(
            alpha=alpha,
            temp=100.0,  # High temp for gradient analysis
            beta=100.0,
            gamma=1.0,
            lambda_=0.5
        )

        for trial in range(num_trials):
            # Reset gradients
            if pi_theta.grad is not None:
                pi_theta.grad.zero_()

            # Forward pass with gradient tracking
            pi_theta_trial = pi_theta.detach().clone().requires_grad_(True)
            scores = dcf.compute_nonconformity_scores(pi_theta_trial, labels)
            tau_soft = dcf.soft_calibrate(scores, alpha)

            # Calibration loss (threshold distance to target quantile)
            target_quantile = torch.quantile(scores.detach(), 1 - alpha)
            loss_cal = (tau_soft - target_quantile) ** 2

            # Register hooks
            self.tracer.register_hooks({
                'pi_theta': pi_theta_trial,
                'scores': scores,
                'tau_soft': tau_soft,
                'loss_cal': loss_cal
            })

            # Backward pass
            loss_cal.backward()

        # Get aggregated gradient flow
        return self.tracer.get_gradient_flow()


class PredictionGradientTracer:
    """
    Specialized tracer for prediction stage gradient flow.

    Traces: L_pred → ∂ŷ_soft → ∂soft_select/argmax → ∂scores → ∂π_θ
    """

    def __init__(self, model):
        self.model = model
        self.tracer = GradientFlowTracer()

    def trace_prediction(
        self,
        pi_theta: torch.Tensor,
        labels: torch.Tensor,
        tau: float,
        num_trials: int = 10
    ) -> Dict[str, Dict]:
        """
        Trace gradient flow through prediction.

        Args:
            pi_theta: Model predictions [n_samples, n_claims]
            labels: Binary labels [n_samples, n_claims]
            tau: Calibrated threshold
            num_trials: Number of backward passes to average over

        Returns:
            Gradient flow data for each stage
        """
        from ..differentiable_conformal_factuality import (
            DifferentiableConformalFactuality
        )

        dcf = DifferentiableConformalFactuality(
            alpha=0.1,
            temp=100.0,  # High temp for gradient analysis
            beta=100.0,
            gamma=1.0,
            lambda_=0.5
        )

        for trial in range(num_trials):
            # Reset gradients
            if pi_theta.grad is not None:
                pi_theta.grad.zero_()

            # Forward pass with gradient tracking
            pi_theta_trial = pi_theta.detach().clone().requires_grad_(True)
            scores = dcf.compute_nonconformity_scores(pi_theta_trial, labels)
            y_soft = dcf.soft_predict(scores, tau)

            # Prediction loss (binary cross-entropy with true labels)
            loss_pred = nn.functional.binary_cross_entropy(
                y_soft,
                labels.float(),
                reduction='mean'
            )

            # Register hooks
            self.tracer.register_hooks({
                'pi_theta': pi_theta_trial,
                'scores': scores,
                'y_soft': y_soft,
                'loss_pred': loss_pred
            })

            # Backward pass
            loss_pred.backward()

        # Get aggregated gradient flow
        return self.tracer.get_gradient_flow()


def analyze_gradient_flow(
    flow_data: Dict[str, Dict],
    threshold: float = 1e-6
) -> Dict[str, bool]:
    """
    Analyze gradient flow data to prove differentiability.

    Args:
        flow_data: Gradient flow data from tracer
        threshold: Minimum gradient norm to consider non-zero

    Returns:
        Dict with differentiability proofs for each stage
    """
    proofs = {}

    for stage, data in flow_data.items():
        if data is None:
            proofs[stage] = False
        else:
            # Check if gradients are non-zero and well-behaved
            has_gradient = data['norm_mean'] > threshold
            is_finite = np.isfinite(data['norm_mean'])
            has_coverage = data['non_zero_ratio'] > 0.5

            proofs[stage] = has_gradient and is_finite and has_coverage

    return proofs


def print_gradient_flow_report(
    flow_data: Dict[str, Dict],
    stage: str = "Calibration"
):
    """
    Print a detailed report of gradient flow.

    Args:
        flow_data: Gradient flow data
        stage: Stage name (Calibration or Prediction)
    """
    print("=" * 80)
    print(f"GRADIENT FLOW ANALYSIS: {stage}")
    print("=" * 80)

    for name, data in flow_data.items():
        if data is None:
            print(f"\n{name}: NO GRADIENT")
            continue

        print(f"\n{name}:")
        print(f"  Shape: {data['shape']}")
        print(f"  Gradient norm: {data['norm_mean']:.6e} ± {data['norm_std']:.6e}")
        print(f"  Mean value: {data['mean_mean']:.6e}")
        print(f"  Std dev: {data['std_mean']:.6e}")
        print(f"  Range: [{data['min_value']:.6e}, {data['max_value']:.6e}]")
        print(f"  Non-zero ratio: {data['non_zero_ratio']:.2%}")
        print(f"  Samples: {data['num_samples']}")

        # Verdict
        if data['norm_mean'] > 1e-6:
            print(f"  ✓ DIFFERENTIABLE (||∂L/∂{name}|| > 0)")
        else:
            print(f"  ✗ GRADIENT VANISHED")

    print("\n" + "=" * 80)
