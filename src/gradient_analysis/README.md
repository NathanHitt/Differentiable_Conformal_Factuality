# Gradient Flow Analysis for Differentiable Conformal Factuality

This module provides tools to **prove and visualize differentiability** of the DCF pipeline, demonstrating that gradients flow from the loss functions back to the model predictions π_θ.

## Purpose

For the theoretical analysis in the paper, we need to prove that:

1. **Calibration**: ∂L_cal/∂π_θ ≠ 0 (gradients reach π_θ from calibration loss)
2. **Prediction**: ∂L_pred/∂π_θ ≠ 0 (gradients reach π_θ from prediction loss)
3. **Full differentiability**: All intermediate operations maintain gradient flow

## Tools Provided

### 1. Gradient Flow Tracer (`gradient_tracer.py`)

Uses PyTorch autograd hooks to capture gradient magnitudes at each stage:

- **CalibrationGradientTracer**: Traces L_cal → τ_soft → scores → π_θ
- **PredictionGradientTracer**: Traces L_pred → ŷ_soft → scores → π_θ

**Key features**:
- Captures gradient norm, mean, std, min, max at each stage
- Aggregates over multiple backward passes for robust statistics
- Proves non-zero gradients throughout the pipeline

### 2. Jacobian Analyzer (`jacobian_analyzer.py`)

Computes theoretical Jacobian matrices to prove differentiability:

- ∂scores/∂π_θ (nonconformity score gradient)
- ∂τ_soft/∂scores (soft quantile gradient)
- ∂ŷ_soft/∂scores (soft prediction gradient)
- Full chain: ∂L/∂π_θ

**Key features**:
- Computes Frobenius norm, rank, condition number
- Analyzes singular value spectrum
- Proves full-rank (differentiability)

### 3. Visualization (`visualization.py`)

Creates publication-ready figures:

- **Computational graphs**: Forward/backward flow diagrams
- **Gradient magnitude plots**: Bar charts showing ||∂L/∂|| at each stage
- **Full pipeline diagram**: Complete DCF architecture with gradient flow

## Usage

### Quick Start (Synthetic Data)

```bash
python src/gradient_analysis/run_gradient_analysis.py \
    --output results/gradient_analysis \
    --alpha 0.1 \
    --n-samples 50
```

### With Real Data

```bash
python src/gradient_analysis/run_gradient_analysis.py \
    --data data/medical_qa.json \
    --output results/gradient_analysis \
    --alpha 0.1 \
    --n-samples 100
```

### Custom Analysis

```python
from src.gradient_analysis import (
    CalibrationGradientTracer,
    JacobianAnalyzer,
    visualize_computational_graph
)

# Trace gradient flow
tracer = CalibrationGradientTracer(model=None)
flow_data = tracer.trace_calibration(pi_theta, labels, alpha=0.1)

# Analyze Jacobians
analyzer = JacobianAnalyzer()
jacobian_results = analyzer.analyze_calibration_jacobians(pi_theta, labels, alpha=0.1)

# Visualize
visualize_computational_graph(flow_data, "calibration_graph.pdf", stage="Calibration")
```

## Output Files

Running the full analysis generates:

```
results/gradient_analysis/
├── calibration/
│   ├── calibration_gradient_flow.json       # Gradient norms at each stage
│   ├── calibration_jacobians.json           # Jacobian analysis (rank, condition number, etc.)
│   ├── calibration_computational_graph.pdf  # Visual diagram with gradient flow
│   └── calibration_gradient_magnitudes.pdf  # Bar chart of gradient norms
├── prediction/
│   ├── prediction_gradient_flow.json
│   ├── prediction_jacobians.json
│   ├── prediction_computational_graph.pdf
│   └── prediction_gradient_magnitudes.pdf
└── full_pipeline_diagram.pdf                # Complete architecture diagram
```

## Interpreting Results

### Gradient Flow (gradient_flow.json)

```json
{
  "pi_theta": {
    "norm_mean": 1.234e-03,    // Average gradient norm
    "norm_std": 2.345e-04,     // Standard deviation
    "non_zero_ratio": 0.98,    // % of gradient components that are non-zero
    "shape": [50, 20]          // Tensor shape
  }
}
```

**Differentiability criterion**: `norm_mean > 1e-6` and `non_zero_ratio > 0.5`

### Jacobian Analysis (jacobians.json)

```json
{
  "J_scores_pi": {
    "frobenius_norm": 45.67,   // ||∂scores/∂π_θ||_F
    "rank": 1000,              // Rank of Jacobian
    "full_rank": true,         // Is full rank?
    "condition_number": 123.4, // Numerical stability
    "is_differentiable": true  // Overall verdict
  }
}
```

**Key properties**:
- `full_rank = true` → All parameters receive gradients
- `frobenius_norm > 0` → Non-degenerate gradient flow
- `condition_number < 1e6` → Numerically stable

## Theoretical Implications

### Calibration Stage

**Proposition**: The soft calibration operation τ_soft = soft_quantile(scores, α) is differentiable with respect to π_θ.

**Proof strategy**:
1. Show ∂scores/∂π_θ is full rank (from Jacobian analysis)
2. Show ∂τ_soft/∂scores ≠ 0 (from gradient tracing)
3. Chain rule: ∂L_cal/∂π_θ = ∂L_cal/∂τ_soft × ∂τ_soft/∂scores × ∂scores/∂π_θ ≠ 0

### Prediction Stage

**Proposition**: The soft prediction operation ŷ_soft = soft_predict(scores, τ) is differentiable with respect to π_θ.

**Proof strategy**:
1. Show ∂scores/∂π_θ is full rank
2. Show ∂ŷ_soft/∂scores has full column rank (soft keep + soft argmax are differentiable)
3. Chain rule: ∂L_pred/∂π_θ = ∂L_pred/∂ŷ_soft × ∂ŷ_soft/∂scores × ∂scores/∂π_θ ≠ 0

## Paper Integration

Use these results to:

1. **Methods section**: Include computational graph diagrams showing the differentiable pipeline
2. **Theoretical analysis**: Cite gradient flow measurements as empirical proof of differentiability
3. **Appendix**: Include full Jacobian analysis with rank, condition numbers, and singular value spectra
4. **Ablation**: Compare gradient magnitudes for soft vs hard operations (show hard has zero gradients)

## Advanced Usage

### Testing Different Hyperparameters

```python
# Test gradient flow at different temperatures
for temp in [1.0, 10.0, 100.0]:
    dcf = DifferentiableConformalFactuality(temp=temp, ...)
    # Run analysis...
```

### Comparing Soft vs Hard Operations

```python
# Soft operations (should have gradients)
flow_soft = tracer.trace_calibration(pi_theta, labels, alpha=0.1)

# Hard operations (should have zero/vanished gradients)
# Modify code to use hard quantile instead of soft_quantile
flow_hard = tracer.trace_calibration_hard(pi_theta, labels, alpha=0.1)

# Compare: flow_soft should show non-zero gradients, flow_hard should not
```

## Requirements

- PyTorch (with autograd)
- NumPy
- Matplotlib
- SciPy (for singular value decomposition)

## Notes

- **Memory usage**: Jacobian computation is memory-intensive. Use smaller samples (n=10-50) for Jacobian analysis.
- **Numerical stability**: If condition numbers are very high (>1e8), gradients may be numerically unstable.
- **Interpretation**: Non-zero gradient norm is necessary but not sufficient for good optimization. Also check gradient magnitude relative to parameter scale.

## Citation

If you use this gradient analysis framework, please cite the DCF paper:

```bibtex
@inproceedings{dcf2025,
  title={Differentiable Conformal Factuality for Gradient-Based Claim Selection},
  author={...},
  booktitle={ICML},
  year={2025}
}
```
