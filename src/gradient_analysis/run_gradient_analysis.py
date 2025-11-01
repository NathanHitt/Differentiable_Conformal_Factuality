"""
Run complete gradient flow analysis for DCF.

This script:
1. Traces gradient flow through calibration and prediction
2. Computes Jacobians to prove differentiability
3. Generates visualizations for publication

Usage:
    python run_gradient_analysis.py --data data/medical_qa.json --output results/gradient_analysis/
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.gradient_analysis.gradient_tracer import (
    CalibrationGradientTracer,
    PredictionGradientTracer,
    print_gradient_flow_report
)
from src.gradient_analysis.jacobian_analyzer import JacobianAnalyzer
from src.gradient_analysis.visualization import (
    visualize_computational_graph,
    plot_gradient_magnitude_flow,
    create_full_pipeline_diagram
)


def load_sample_data(data_path: Path, n_samples: int = 50):
    """
    Load sample data for gradient analysis.

    Args:
        data_path: Path to data file
        n_samples: Number of samples to use

    Returns:
        pi_theta, labels tensors
    """
    with open(data_path, 'r') as f:
        data = json.load(f)

    # Extract predictions and labels
    pi_theta_list = []
    labels_list = []

    for item in data[:n_samples]:
        if 'predictions' in item and 'labels' in item:
            pi_theta_list.append(item['predictions'])
            labels_list.append(item['labels'])

    pi_theta = torch.tensor(pi_theta_list, dtype=torch.float32)
    labels = torch.tensor(labels_list, dtype=torch.float32)

    return pi_theta, labels


def run_calibration_analysis(
    pi_theta: torch.Tensor,
    labels: torch.Tensor,
    output_dir: Path,
    alpha: float = 0.1
):
    """
    Run complete gradient flow analysis for calibration stage.
    """
    print("\n" + "=" * 80)
    print("CALIBRATION GRADIENT FLOW ANALYSIS")
    print("=" * 80)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Trace gradient flow
    print("\n[1/3] Tracing gradient flow...")
    tracer = CalibrationGradientTracer(model=None)
    flow_data = tracer.trace_calibration(
        pi_theta=pi_theta,
        labels=labels,
        alpha=alpha,
        num_trials=20
    )

    # Print report
    print_gradient_flow_report(flow_data, stage="Calibration")

    # Save results
    flow_results = {k: v for k, v in flow_data.items() if v is not None}
    with open(output_dir / "calibration_gradient_flow.json", 'w') as f:
        json.dump(flow_results, f, indent=2)

    # 2. Compute Jacobians
    print("\n[2/3] Computing Jacobians...")
    analyzer = JacobianAnalyzer()

    # Use smaller sample for Jacobian computation (memory intensive)
    pi_theta_small = pi_theta[:10].requires_grad_(True)
    labels_small = labels[:10]

    jacobian_results = analyzer.analyze_calibration_jacobians(
        pi_theta=pi_theta_small,
        labels=labels_small,
        alpha=alpha
    )

    # Print analysis
    analyzer.print_jacobian_analysis(jacobian_results, stage="Calibration")

    # Save results
    jacobian_serializable = {
        k: {kk: vv for kk, vv in v.items() if kk != 'singular_values'}
        for k, v in jacobian_results.items()
    }
    with open(output_dir / "calibration_jacobians.json", 'w') as f:
        json.dump(jacobian_serializable, f, indent=2)

    # 3. Create visualizations
    print("\n[3/3] Creating visualizations...")

    # Computational graph
    visualize_computational_graph(
        flow_data,
        output_dir / "calibration_computational_graph.pdf",
        stage="Calibration"
    )

    # Gradient magnitude flow
    plot_gradient_magnitude_flow(
        flow_data,
        output_dir / "calibration_gradient_magnitudes.pdf",
        stage="Calibration"
    )

    print("\n✓ Calibration analysis complete!")
    print(f"  Results saved to: {output_dir}")


def run_prediction_analysis(
    pi_theta: torch.Tensor,
    labels: torch.Tensor,
    output_dir: Path,
    tau: float = 0.5
):
    """
    Run complete gradient flow analysis for prediction stage.
    """
    print("\n" + "=" * 80)
    print("PREDICTION GRADIENT FLOW ANALYSIS")
    print("=" * 80)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Trace gradient flow
    print("\n[1/3] Tracing gradient flow...")
    tracer = PredictionGradientTracer(model=None)
    flow_data = tracer.trace_prediction(
        pi_theta=pi_theta,
        labels=labels,
        tau=tau,
        num_trials=20
    )

    # Print report
    print_gradient_flow_report(flow_data, stage="Prediction")

    # Save results
    flow_results = {k: v for k, v in flow_data.items() if v is not None}
    with open(output_dir / "prediction_gradient_flow.json", 'w') as f:
        json.dump(flow_results, f, indent=2)

    # 2. Compute Jacobians
    print("\n[2/3] Computing Jacobians...")
    analyzer = JacobianAnalyzer()

    # Use smaller sample for Jacobian computation
    pi_theta_small = pi_theta[:10].requires_grad_(True)
    labels_small = labels[:10]

    jacobian_results = analyzer.analyze_prediction_jacobians(
        pi_theta=pi_theta_small,
        labels=labels_small,
        tau=tau
    )

    # Print analysis
    analyzer.print_jacobian_analysis(jacobian_results, stage="Prediction")

    # Save results
    jacobian_serializable = {
        k: {kk: vv for kk, vv in v.items() if kk != 'singular_values'}
        for k, v in jacobian_results.items()
    }
    with open(output_dir / "prediction_jacobians.json", 'w') as f:
        json.dump(jacobian_serializable, f, indent=2)

    # 3. Create visualizations
    print("\n[3/3] Creating visualizations...")

    # Computational graph
    visualize_computational_graph(
        flow_data,
        output_dir / "prediction_computational_graph.pdf",
        stage="Prediction"
    )

    # Gradient magnitude flow
    plot_gradient_magnitude_flow(
        flow_data,
        output_dir / "prediction_gradient_magnitudes.pdf",
        stage="Prediction"
    )

    print("\n✓ Prediction analysis complete!")
    print(f"  Results saved to: {output_dir}")


def create_synthetic_test_data(n_samples: int = 50, n_claims: int = 20):
    """
    Create synthetic data for testing gradient flow.
    """
    torch.manual_seed(42)
    np.random.seed(42)

    # Random predictions and labels
    pi_theta = torch.rand(n_samples, n_claims, requires_grad=False)
    labels = (torch.rand(n_samples, n_claims) > 0.5).float()

    return pi_theta, labels


def main():
    parser = argparse.ArgumentParser(
        description="Gradient flow analysis for DCF"
    )
    parser.add_argument(
        '--data',
        type=str,
        default=None,
        help='Path to data file (optional, will use synthetic if not provided)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/gradient_analysis',
        help='Output directory'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.1,
        help='Miscoverage level for calibration'
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=50,
        help='Number of samples to use'
    )

    args = parser.parse_args()

    # Load or generate data
    if args.data and Path(args.data).exists():
        print(f"Loading data from {args.data}...")
        pi_theta, labels = load_sample_data(Path(args.data), args.n_samples)
    else:
        print("Generating synthetic test data...")
        pi_theta, labels = create_synthetic_test_data(args.n_samples)

    print(f"Data shape: π_θ={pi_theta.shape}, labels={labels.shape}")

    output_dir = Path(args.output)

    # Run calibration analysis
    run_calibration_analysis(
        pi_theta=pi_theta,
        labels=labels,
        output_dir=output_dir / "calibration",
        alpha=args.alpha
    )

    # Run prediction analysis
    # Use calibrated threshold (approximate from quantile)
    from src.differentiable_conformal_factuality import DifferentiableConformalFactuality
    dcf = DifferentiableConformalFactuality(alpha=args.alpha)
    scores = dcf.compute_nonconformity_scores(pi_theta, labels)
    tau = torch.quantile(scores.detach(), 1 - args.alpha).item()

    run_prediction_analysis(
        pi_theta=pi_theta,
        labels=labels,
        output_dir=output_dir / "prediction",
        tau=tau
    )

    # Create full pipeline diagram
    print("\n" + "=" * 80)
    print("CREATING FULL PIPELINE DIAGRAM")
    print("=" * 80)
    create_full_pipeline_diagram(output_dir / "full_pipeline_diagram.pdf")

    # Final summary
    print("\n" + "=" * 80)
    print("GRADIENT FLOW ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"✓ All results saved to: {output_dir}")
    print("\nGenerated files:")
    print("  calibration/")
    print("    - calibration_gradient_flow.json")
    print("    - calibration_jacobians.json")
    print("    - calibration_computational_graph.pdf")
    print("    - calibration_gradient_magnitudes.pdf")
    print("  prediction/")
    print("    - prediction_gradient_flow.json")
    print("    - prediction_jacobians.json")
    print("    - prediction_computational_graph.pdf")
    print("    - prediction_gradient_magnitudes.pdf")
    print("  full_pipeline_diagram.pdf")
    print("=" * 80)


if __name__ == "__main__":
    main()
