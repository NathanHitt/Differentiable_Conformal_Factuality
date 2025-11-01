"""
Distance Metrics for Convergence Analysis

Implements various distance measures to quantify how close the soft
differentiable algorithm is to the hard baseline.
"""

import torch
import numpy as np
from typing import List, Dict
from scipy import stats


# ==============================================================================
# THRESHOLD-LEVEL METRICS (Calibration)
# ==============================================================================

def threshold_distance(tau_soft: float, tau_hard: float) -> float:
    """
    L1 distance between soft and hard thresholds.

    Args:
        tau_soft: Threshold from differentiable method
        tau_hard: Threshold from hard baseline

    Returns:
        Absolute difference |tau_soft - tau_hard|
    """
    return abs(tau_soft - tau_hard)


def threshold_relative_error(tau_soft: float, tau_hard: float, eps: float = 1e-8) -> float:
    """
    Relative error between thresholds.

    Args:
        tau_soft: Threshold from differentiable method
        tau_hard: Threshold from hard baseline
        eps: Small constant to avoid division by zero

    Returns:
        |tau_soft - tau_hard| / |tau_hard|
    """
    return abs(tau_soft - tau_hard) / (abs(tau_hard) + eps)


def threshold_rank_correlation(
    tau_soft_list: List[float],
    tau_hard_list: List[float]
) -> float:
    """
    Spearman rank correlation between ordered thresholds.

    Checks if soft and hard thresholds have the same relative ordering
    across different examples.

    Args:
        tau_soft_list: List of soft thresholds
        tau_hard_list: List of hard thresholds

    Returns:
        Spearman correlation coefficient in [-1, 1]
    """
    if len(tau_soft_list) != len(tau_hard_list):
        raise ValueError("Lists must have same length")

    if len(tau_soft_list) < 2:
        return 1.0  # Perfect correlation for single value

    corr, _ = stats.spearmanr(tau_soft_list, tau_hard_list)
    return float(corr)


# ==============================================================================
# PREDICTION-LEVEL METRICS
# ==============================================================================

def hamming_distance(
    pred_soft: torch.Tensor,
    pred_hard: torch.Tensor,
    threshold: float = 0.5
) -> float:
    """
    Hamming distance between binary predictions.

    Args:
        pred_soft: Soft predictions [n], probabilities in [0, 1]
        pred_hard: Hard predictions [n], binary {0, 1}
        threshold: Threshold for binarizing soft predictions

    Returns:
        Fraction of claims with different predictions in [0, 1]
    """
    binary_soft = (pred_soft > threshold).float()
    pred_hard_float = pred_hard.float()

    different = (binary_soft != pred_hard_float).sum().item()
    total = len(pred_soft)

    return different / total if total > 0 else 0.0


def jaccard_similarity(
    pred_soft: torch.Tensor,
    pred_hard: torch.Tensor,
    threshold: float = 0.5
) -> float:
    """
    Jaccard similarity between retained claim sets.

    Args:
        pred_soft: Soft predictions [n], probabilities in [0, 1]
        pred_hard: Hard predictions [n], binary {0, 1}
        threshold: Threshold for binarizing soft predictions

    Returns:
        Intersection over union in [0, 1]
    """
    binary_soft = (pred_soft > threshold).float()
    pred_hard_float = pred_hard.float()

    intersection = (binary_soft * pred_hard_float).sum().item()
    union = ((binary_soft + pred_hard_float) > 0).sum().item()

    return intersection / union if union > 0 else 1.0  # Perfect similarity if both empty


def L1_prediction_distance(
    pred_soft: torch.Tensor,
    pred_hard: torch.Tensor
) -> float:
    """
    L1 distance between soft and hard predictions.

    Args:
        pred_soft: Soft predictions [n], probabilities in [0, 1]
        pred_hard: Hard predictions [n], binary {0, 1}

    Returns:
        Sum of absolute differences
    """
    pred_hard_float = pred_hard.float()
    return (pred_soft - pred_hard_float).abs().sum().item()


def L2_prediction_distance(
    pred_soft: torch.Tensor,
    pred_hard: torch.Tensor
) -> float:
    """
    L2 distance between soft and hard predictions.

    Args:
        pred_soft: Soft predictions [n], probabilities in [0, 1]
        pred_hard: Hard predictions [n], binary {0, 1}

    Returns:
        Euclidean distance
    """
    pred_hard_float = pred_hard.float()
    return (pred_soft - pred_hard_float).pow(2).sum().sqrt().item()


# ==============================================================================
# VIOLATION-LEVEL METRICS (Intermediate)
# ==============================================================================

def violation_entropy(V: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Entropy of violation distribution.

    High entropy = smooth distribution (far from limit)
    Low entropy = concentrated at 0 or 1 (near limit)

    Args:
        V: Violation scores [T] in [0, 1]
        eps: Small constant for numerical stability

    Returns:
        Entropy value >= 0 (0 = binary, log(T) = uniform)
    """
    # Clip to avoid log(0)
    V_clipped = torch.clamp(V, eps, 1 - eps)

    # Binary entropy per violation score
    entropy_per_v = -(V_clipped * torch.log(V_clipped) +
                      (1 - V_clipped) * torch.log(1 - V_clipped))

    # Average entropy
    return entropy_per_v.mean().item()


def violation_binary_fraction(
    V: torch.Tensor,
    threshold: float = 0.1
) -> float:
    """
    Fraction of violations near 0 or 1 (binary).

    Args:
        V: Violation scores [T] in [0, 1]
        threshold: Distance from 0/1 to be considered "near"

    Returns:
        Fraction in [0, 1] (1.0 = all binary)
    """
    near_zero = (V < threshold).sum().item()
    near_one = (V > 1 - threshold).sum().item()
    total = len(V)

    return (near_zero + near_one) / total if total > 0 else 0.0


def violation_step_sharpness(V: torch.Tensor) -> float:
    """
    Measure of how "step-like" the violation function is.

    Uses the variance of the violation scores - lower variance indicates
    more concentration at extremes (more step-like).

    Args:
        V: Violation scores [T] in [0, 1]

    Returns:
        Inverse variance (higher = sharper step)
    """
    variance = V.var().item()
    return 1.0 / (variance + 1e-8)


# ==============================================================================
# SOFTMAX CONCENTRATION METRICS
# ==============================================================================

def softmax_concentration(weights: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Entropy of softmax weights (measures concentration).

    As beta → ∞, softmax concentrates on one value, entropy → 0.

    Args:
        weights: Softmax weights [T] that sum to 1
        eps: Small constant for numerical stability

    Returns:
        Entropy value in [0, log(T)]
        0 = fully concentrated (hard argmax)
        log(T) = uniform (no concentration)
    """
    # Clip to avoid log(0)
    weights_clipped = torch.clamp(weights, eps, 1.0)

    # Shannon entropy
    entropy = -(weights_clipped * torch.log(weights_clipped)).sum().item()

    return entropy


def effective_support_size(weights: torch.Tensor, threshold: float = 0.01) -> int:
    """
    Number of weights with non-negligible probability.

    Args:
        weights: Softmax weights [T] that sum to 1
        threshold: Minimum weight to be considered non-negligible

    Returns:
        Number of weights above threshold (1 = fully concentrated)
    """
    return (weights > threshold).sum().item()


def max_weight_fraction(weights: torch.Tensor) -> float:
    """
    Fraction of probability on the maximum weight.

    Args:
        weights: Softmax weights [T] that sum to 1

    Returns:
        Maximum weight value in [1/T, 1.0]
        1/T = uniform (no concentration)
        1.0 = fully concentrated
    """
    return weights.max().item()


# ==============================================================================
# END-TO-END METRICS
# ==============================================================================

def coverage_difference(
    coverage_soft: float,
    coverage_hard: float
) -> float:
    """
    Absolute difference in coverage.

    Args:
        coverage_soft: Coverage from soft method
        coverage_hard: Coverage from hard method

    Returns:
        |coverage_soft - coverage_hard|
    """
    return abs(coverage_soft - coverage_hard)


def retention_difference(
    retention_soft: float,
    retention_hard: float
) -> float:
    """
    Absolute difference in claim retention.

    Args:
        retention_soft: Avg claims retained (soft method)
        retention_hard: Avg claims retained (hard method)

    Returns:
        |retention_soft - retention_hard|
    """
    return abs(retention_soft - retention_hard)


# ==============================================================================
# AGGREGATE METRICS
# ==============================================================================

def compute_all_prediction_metrics(
    pred_soft: torch.Tensor,
    pred_hard: torch.Tensor
) -> Dict[str, float]:
    """
    Compute all prediction-level metrics at once.

    Args:
        pred_soft: Soft predictions [n]
        pred_hard: Hard predictions [n]

    Returns:
        Dict with all metric values
    """
    return {
        'hamming_distance': hamming_distance(pred_soft, pred_hard),
        'jaccard_similarity': jaccard_similarity(pred_soft, pred_hard),
        'L1_distance': L1_prediction_distance(pred_soft, pred_hard),
        'L2_distance': L2_prediction_distance(pred_soft, pred_hard)
    }


def compute_convergence_rate(
    distances: List[float],
    parameter_values: List[float],
    threshold: float = 0.01
) -> Dict[str, float]:
    """
    Analyze convergence rate from distance trajectory.

    Args:
        distances: List of distance values (one per parameter value)
        parameter_values: List of parameter values
        threshold: Distance threshold for "converged"

    Returns:
        Dict with:
            - converged_at: First parameter value where distance < threshold (or None)
            - final_distance: Distance at most extreme parameter
            - convergence_rate: Exponential decay rate (if applicable)
    """
    results = {
        'converged_at': None,
        'final_distance': distances[-1] if distances else None,
        'convergence_rate': None
    }

    # Find first convergence point
    for dist, param in zip(distances, parameter_values):
        if dist < threshold:
            results['converged_at'] = param
            break

    # Estimate convergence rate (assuming exponential decay)
    if len(distances) >= 2 and distances[0] > 0:
        # Fit: distance ≈ d0 * exp(-rate * param)
        # log(distance) ≈ log(d0) - rate * param
        try:
            log_distances = [np.log(max(d, 1e-10)) for d in distances]
            slope, _ = np.polyfit(parameter_values, log_distances, 1)
            results['convergence_rate'] = -slope  # Negative slope = decay rate
        except:
            pass

    return results
