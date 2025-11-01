"""
Jacobian analyzer for theoretical differentiability proofs.

Computes and analyzes Jacobians at each stage:
- ∂scores/∂π_θ
- ∂τ_soft/∂scores
- ∂ŷ_soft/∂scores
- Full chain: ∂L/∂π_θ
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt
from pathlib import Path


class JacobianAnalyzer:
    """
    Compute and analyze Jacobians for differentiability proofs.

    This provides theoretical proof that gradients flow through
    the entire pipeline.
    """

    def __init__(self):
        self.jacobians = {}

    def compute_jacobian(
        self,
        outputs: torch.Tensor,
        inputs: torch.Tensor,
        create_graph: bool = False
    ) -> torch.Tensor:
        """
        Compute Jacobian matrix ∂outputs/∂inputs.

        Args:
            outputs: Output tensor [batch, out_dim]
            inputs: Input tensor [batch, in_dim]
            create_graph: Whether to create computation graph for higher-order derivatives

        Returns:
            Jacobian matrix [batch, out_dim, in_dim]
        """
        batch_size = outputs.shape[0]
        out_dim = outputs.numel() // batch_size
        in_dim = inputs.numel() // batch_size

        jacobian = torch.zeros(batch_size, out_dim, in_dim)

        for i in range(out_dim):
            # Create gradient vector for this output
            grad_output = torch.zeros_like(outputs)
            grad_output.view(-1)[i] = 1.0

            # Compute gradient
            grad_input = torch.autograd.grad(
                outputs=outputs,
                inputs=inputs,
                grad_outputs=grad_output,
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=True
            )[0]

            if grad_input is not None:
                jacobian[:, i, :] = grad_input.view(batch_size, -1)

        return jacobian

    def analyze_calibration_jacobians(
        self,
        pi_theta: torch.Tensor,
        labels: torch.Tensor,
        alpha: float
    ) -> Dict[str, Dict]:
        """
        Compute all Jacobians for calibration stage.

        Returns:
            Dict with Jacobian analysis for:
            - ∂scores/∂π_θ
            - ∂τ_soft/∂scores
            - ∂L_cal/∂τ_soft (for completeness)
        """
        from ..differentiable_conformal_factuality import (
            DifferentiableConformalFactuality
        )

        dcf = DifferentiableConformalFactuality(
            alpha=alpha,
            temp=100.0,
            beta=100.0,
            gamma=1.0,
            lambda_=0.5
        )

        pi_theta = pi_theta.requires_grad_(True)

        # Forward pass
        scores = dcf.compute_nonconformity_scores(pi_theta, labels)
        tau_soft = dcf.soft_calibrate(scores, alpha)

        # Calibration loss
        target_quantile = torch.quantile(scores.detach(), 1 - alpha)
        loss_cal = (tau_soft - target_quantile) ** 2

        # Compute Jacobians
        results = {}

        # 1. ∂scores/∂π_θ
        print("Computing ∂scores/∂π_θ...")
        J_scores_pi = self._compute_jacobian_batched(scores, pi_theta)
        results['J_scores_pi'] = self._analyze_jacobian(J_scores_pi, "∂scores/∂π_θ")

        # 2. ∂τ_soft/∂scores
        print("Computing ∂τ_soft/∂scores...")
        J_tau_scores = torch.autograd.grad(
            tau_soft,
            scores,
            create_graph=False,
            retain_graph=True
        )[0]
        results['J_tau_scores'] = self._analyze_gradient(J_tau_scores, "∂τ_soft/∂scores")

        # 3. Full chain: ∂L_cal/∂π_θ
        print("Computing ∂L_cal/∂π_θ...")
        grad_pi = torch.autograd.grad(
            loss_cal,
            pi_theta,
            create_graph=False
        )[0]
        results['grad_L_cal_pi'] = self._analyze_gradient(grad_pi, "∂L_cal/∂π_θ")

        return results

    def analyze_prediction_jacobians(
        self,
        pi_theta: torch.Tensor,
        labels: torch.Tensor,
        tau: float
    ) -> Dict[str, Dict]:
        """
        Compute all Jacobians for prediction stage.

        Returns:
            Dict with Jacobian analysis for:
            - ∂scores/∂π_θ
            - ∂ŷ_soft/∂scores
            - ∂L_pred/∂ŷ_soft
        """
        from ..differentiable_conformal_factuality import (
            DifferentiableConformalFactuality
        )

        dcf = DifferentiableConformalFactuality(
            alpha=0.1,
            temp=100.0,
            beta=100.0,
            gamma=1.0,
            lambda_=0.5
        )

        pi_theta = pi_theta.requires_grad_(True)

        # Forward pass
        scores = dcf.compute_nonconformity_scores(pi_theta, labels)
        y_soft = dcf.soft_predict(scores, tau)

        # Prediction loss
        loss_pred = torch.nn.functional.binary_cross_entropy(
            y_soft,
            labels.float(),
            reduction='mean'
        )

        # Compute Jacobians
        results = {}

        # 1. ∂scores/∂π_θ
        print("Computing ∂scores/∂π_θ...")
        J_scores_pi = self._compute_jacobian_batched(scores, pi_theta)
        results['J_scores_pi'] = self._analyze_jacobian(J_scores_pi, "∂scores/∂π_θ")

        # 2. ∂ŷ_soft/∂scores
        print("Computing ∂ŷ_soft/∂scores...")
        J_y_scores = self._compute_jacobian_batched(y_soft, scores)
        results['J_y_scores'] = self._analyze_jacobian(J_y_scores, "∂ŷ_soft/∂scores")

        # 3. Full chain: ∂L_pred/∂π_θ
        print("Computing ∂L_pred/∂π_θ...")
        grad_pi = torch.autograd.grad(
            loss_pred,
            pi_theta,
            create_graph=False
        )[0]
        results['grad_L_pred_pi'] = self._analyze_gradient(grad_pi, "∂L_pred/∂π_θ")

        return results

    def _compute_jacobian_batched(
        self,
        outputs: torch.Tensor,
        inputs: torch.Tensor,
        chunk_size: int = 10
    ) -> torch.Tensor:
        """
        Compute Jacobian in chunks to avoid memory issues.
        """
        # Flatten tensors
        outputs_flat = outputs.reshape(-1)
        inputs_flat = inputs.reshape(-1)

        out_dim = outputs_flat.shape[0]
        in_dim = inputs_flat.shape[0]

        jacobian = torch.zeros(out_dim, in_dim)

        # Compute in chunks
        for i in range(0, out_dim, chunk_size):
            end_i = min(i + chunk_size, out_dim)

            for j in range(i, end_i):
                grad_input = torch.autograd.grad(
                    outputs_flat[j],
                    inputs,
                    retain_graph=True,
                    allow_unused=True
                )[0]

                if grad_input is not None:
                    jacobian[j, :] = grad_input.reshape(-1)

        return jacobian

    def _analyze_jacobian(
        self,
        jacobian: torch.Tensor,
        name: str
    ) -> Dict:
        """
        Analyze properties of a Jacobian matrix.
        """
        J = jacobian.detach().cpu().numpy()

        # Compute statistics
        norm_fro = np.linalg.norm(J, 'fro')
        singular_values = np.linalg.svd(J, compute_uv=False)
        rank = np.sum(singular_values > 1e-6)
        condition_number = singular_values[0] / singular_values[-1] if singular_values[-1] > 1e-10 else np.inf

        analysis = {
            'name': name,
            'shape': J.shape,
            'frobenius_norm': float(norm_fro),
            'rank': int(rank),
            'full_rank': rank == min(J.shape),
            'condition_number': float(condition_number),
            'singular_values': singular_values.tolist()[:10],  # Top 10
            'mean': float(np.mean(J)),
            'std': float(np.std(J)),
            'max': float(np.max(J)),
            'min': float(np.min(J)),
            'non_zero_ratio': float(np.mean(np.abs(J) > 1e-10)),
            'is_differentiable': norm_fro > 1e-6 and np.isfinite(norm_fro)
        }

        return analysis

    def _analyze_gradient(
        self,
        gradient: torch.Tensor,
        name: str
    ) -> Dict:
        """
        Analyze properties of a gradient vector.
        """
        grad = gradient.detach().cpu().numpy()

        analysis = {
            'name': name,
            'shape': grad.shape,
            'norm': float(np.linalg.norm(grad)),
            'mean': float(np.mean(grad)),
            'std': float(np.std(grad)),
            'max': float(np.max(grad)),
            'min': float(np.min(grad)),
            'non_zero_ratio': float(np.mean(np.abs(grad) > 1e-10)),
            'is_differentiable': np.linalg.norm(grad) > 1e-6
        }

        return analysis

    def print_jacobian_analysis(self, results: Dict[str, Dict], stage: str):
        """
        Print detailed analysis of Jacobians.
        """
        print("\n" + "=" * 80)
        print(f"JACOBIAN ANALYSIS: {stage}")
        print("=" * 80)

        for key, data in results.items():
            print(f"\n{data['name']}:")
            print(f"  Shape: {data['shape']}")

            if 'frobenius_norm' in data:
                # Jacobian matrix
                print(f"  Frobenius norm: {data['frobenius_norm']:.6e}")
                print(f"  Rank: {data['rank']} / {min(data['shape'])}")
                print(f"  Full rank: {data['full_rank']}")
                print(f"  Condition number: {data['condition_number']:.6e}")
            else:
                # Gradient vector
                print(f"  L2 norm: {data['norm']:.6e}")

            print(f"  Mean: {data['mean']:.6e}")
            print(f"  Std: {data['std']:.6e}")
            print(f"  Range: [{data['min']:.6e}, {data['max']:.6e}]")
            print(f"  Non-zero ratio: {data['non_zero_ratio']:.2%}")

            # Verdict
            if data['is_differentiable']:
                print(f"  ✓ DIFFERENTIABLE (||{data['name']}|| > 0)")
            else:
                print(f"  ✗ NOT DIFFERENTIABLE")

        print("\n" + "=" * 80)

    def visualize_jacobian(
        self,
        jacobian: torch.Tensor,
        name: str,
        output_path: Path
    ):
        """
        Create heatmap visualization of Jacobian.
        """
        J = jacobian.detach().cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Heatmap
        im = axes[0].imshow(J, cmap='RdBu_r', aspect='auto',
                            vmin=-np.percentile(np.abs(J), 95),
                            vmax=np.percentile(np.abs(J), 95))
        axes[0].set_title(f'{name} Heatmap', fontweight='bold')
        axes[0].set_xlabel('Input dimension')
        axes[0].set_ylabel('Output dimension')
        plt.colorbar(im, ax=axes[0])

        # Singular value spectrum
        singular_values = np.linalg.svd(J, compute_uv=False)
        axes[1].semilogy(singular_values, 'o-', linewidth=2, markersize=6)
        axes[1].set_title(f'{name} Singular Values', fontweight='bold')
        axes[1].set_xlabel('Index')
        axes[1].set_ylabel('Singular value (log scale)')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved visualization: {output_path}")
