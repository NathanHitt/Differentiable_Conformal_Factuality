# Argmax-Based Soft Prediction

## Overview

This document describes the argmax-based prediction implementation that mirrors the hard Coherent Factuality algorithm's test-time optimization.

## Hard Algorithm (from Paper)

The hard Coherent Factuality algorithm performs the following optimization at test time:

```
U_filtered, τ_filtered = arg max_{(U,τ)∈U_{n+1} | τ < τ_calibrated} τ
```

This finds the **largest threshold** below the calibrated threshold that still yields a coherently factual subgraph.

## Soft Implementation

Our differentiable version mirrors this structure:

### 1. Build Threshold Grid

```python
tau_grid = build_tau_grid(risks, margin, debugger)
tau_grid_filtered = tau_grid[tau_grid < tau_tilde]
```

Creates candidate thresholds τ₁, τ₂, ..., τₖ where all τᵢ < τ_calibrated.

### 2. Evaluate Each Threshold

For each candidate threshold τᵢ:

```python
p_keep_τ = soft_keep(risks, τᵢ, temp)
coherent_probs_τ = ancestor_coherence(p_keep_τ, ancestors, gamma).exp()
validity_score = coherent_probs_τ.mean()
utility = λ * τᵢ + validity_score
```

- Apply soft keep at threshold τᵢ
- Apply ancestor coherence adjustment
- Compute utility: balance threshold size (τᵢ) with validity

### 3. Soft Argmax Selection

```python
weights = softmax(β * utilities)
final_probs = Σᵢ weights[i] * coherent_probs_τᵢ
```

Use softmax with sharpness β to select among thresholds, weighting toward larger thresholds that maintain coherence.

## Convergence to Hard Algorithm

As the soft parameters approach their limits:

1. **temp → 0**: `soft_keep` → hard thresholding
2. **β → ∞**: softmax → hard argmax (all weight on best threshold)
3. **γ → ∞**: ancestor coherence → hard ancestor closure

Together, these recover the exact hard algorithm behavior.

## Key Differences from Previous Implementation

**Before**: Directly applied τ_calibrated with ancestor coherence adjustment.

**Now**: Performs explicit argmax over threshold grid, mirroring hard algorithm structure.

This makes the theoretical proof trivial: "every operation in hard has a soft counterpart that converges to it."

## Function Signature

```python
def predict(
    X: List[Dict[str, Any]],
    noise: List[float],
    scorer: nn.Module,
    tau_tilde: torch.Tensor,
    C: float = 6.0,
    beta_mix: float = 0.0,
    margin: float = 20.0,      # for building grid below tau_tilde
    temp: float = 0.2,
    beta: float = 20.0,         # softmax sharpness for argmax
    gamma: float = 1.0,
    lambda_: float = 1.0,       # utility trade-off
    eps: float = 1e-8,
    debugger: Optional['FactualityDebugger'] = None
) -> List[torch.Tensor]
```

## Parameters

- **margin**: Controls grid spacing below τ_calibrated (default: 20.0)
- **beta**: Softmax sharpness for soft argmax; higher β → closer to hard argmax (default: 20.0)
- **lambda_**: Utility trade-off between threshold size and validity (default: 1.0)

## Gradient Flow

The implementation maintains gradient flow back to the **scorer parameters**, which is the key requirement for end-to-end training.

Gradient flow through τ_calibrated itself is not required, as it's a fixed value determined during calibration.

## Testing

Comprehensive tests verify:

1. ✅ Basic functionality - runs without errors
2. ✅ Differentiability - gradients flow through scorer
3. ✅ Beta convergence - as β → ∞, approaches hard behavior
4. ✅ Parameter effects - responds to margin, lambda changes

Run tests:
```bash
python3.10 tests/test_argmax_prediction.py
```

## Implementation Files

- **Core function**: [src/differentiable_conformal_factuality.py](../src/differentiable_conformal_factuality.py) - `predict()` function
- **Tests**: [tests/test_argmax_prediction.py](../tests/test_argmax_prediction.py)
- **Documentation**: This file

## Usage Example

```python
from src.differentiable_conformal_factuality import predict
from src.models import ForwardScorer

# After calibration, you have tau_tilde
tau_tilde = torch.tensor(2.5)

# Run prediction with argmax optimization
predictions = predict(
    X=test_examples,
    noise=test_noise,
    scorer=scorer,
    tau_tilde=tau_tilde,
    beta=20.0,        # High beta for near-hard argmax
    lambda_=1.0       # Equal weight to threshold size and validity
)
```

## Theoretical Justification

This implementation enables a clean proof that the soft version recovers the hard algorithm:

**Theorem**: As (temp, β⁻¹, γ⁻¹) → 0, the soft prediction converges to the hard prediction.

**Proof sketch**:
1. As temp → 0: soft_keep → indicator(risk < τ)
2. As β → ∞: softmax weights → one-hot on argmax
3. As γ → ∞: ancestor_coherence → hard closure
4. Combined: soft argmax over soft keep + soft coherence → hard argmax over hard filtering

This structural correspondence makes the proof straightforward, unlike the previous implementation which required showing equivalence between different algorithmic structures.
