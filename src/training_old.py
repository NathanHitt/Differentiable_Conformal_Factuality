"""Training pipeline for conformal coherent factuality scoring."""
import sys
import os
import json
import copy
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import traceback

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
from src.differentiable_conformal_factuality import (
    calibrate,
    predict,
    compute_soft_retention_loss
)
from src.utilities import *
from src.models import *
from src.hard_conformal_factuality.non_conformity import r_score, highest_risk_graph, graph_anno
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset


# ============================================================================
# CALIBRATION-PREDICTION PIPELINE
# ============================================================================

def run_cal_pred_pipeline(
    model: nn.Module,
    X_cal: List, Y_cal: List, noise_cal: List,
    X_pred: List, Y_pred: List, noise_pred: List,
    alpha: float,
    hyperparams: Dict
) -> Tuple[List, float]:
    """Run calibration-prediction pipeline and return predictions."""
    tau_tilde = calibrate(
        X_cal, Y_cal, noise_cal, model, alpha,
        C=hyperparams['C'],
        beta_mix=hyperparams['beta_mix'],
        beta=hyperparams['beta'],
        temp=hyperparams['temp'],
        gamma=hyperparams['gamma'],
        lambda_=hyperparams['lambda_']
    )

    soft_probs = predict(
        X_pred, noise_pred, model, tau_tilde,
        C=hyperparams['C'],
        beta_mix=hyperparams['beta_mix'],
        temp=hyperparams['temp'],
        gamma=hyperparams['gamma']
    )

    return soft_probs, tau_tilde


# ============================================================================
# METRICS COMPUTATION
# ============================================================================

def _extract_probs(soft_probs: List) -> List:
    """Extract tensors from soft_probs (handles set wrapping)."""
    return [list(p)[0] if isinstance(p, set) else p for p in soft_probs]


def _check_coherent_factuality(predicted_subgraph: List[int], graph_annotations_y: List) -> bool:
    """Check if predicted subgraph matches any ground truth annotation."""
    return predicted_subgraph in graph_annotations_y


def compute_metrics(
    soft_probs: List,
    Y_pred: List,
    dataset=None,
    indices: List[int] = None
) -> Dict[str, float]:
    """Compute retention, coverage, and set size metrics."""
    probs = _extract_probs(soft_probs)

    # Retention: expected number of claims retained
    retention = sum((p * y).sum().item() for p, y in zip(probs, Y_pred)) / len(Y_pred)

    # Coverage: coherent factuality (matches ground truth subgraphs)
    coverage_count = 0
    marginal_coverage_sum = 0.0
    valid_count = 0

    for i, (p, y) in enumerate(zip(probs, Y_pred)):
        predicted_subgraph = [(1 if prob > 0.5 else 0) for prob in p]

        # Check coherent factuality against graph annotations
        raw_data = dataset.raw_data['data'][indices[i]]
        graph_annotations_y = raw_data.get('graph_annotations', {}).get('y', [])
        if _check_coherent_factuality(predicted_subgraph, graph_annotations_y):
            coverage_count += 1

        # Marginal coverage: fraction of correct claims included
        n_correct = (y == 1).sum().item()
        if n_correct > 0:
            marginal_coverage_sum += ((p > 0.5) & (y == 1)).sum().item() / n_correct
            valid_count += 1

    return {
        'retention': retention,
        'coverage': coverage_count / len(probs) if probs else 0.0,
        'marginal_coverage': marginal_coverage_sum / valid_count if valid_count > 0 else 0.0,
        'avg_claims_retained': sum((p > 0.5).sum().item() for p in probs) / len(probs)
    }


# ============================================================================
# HARD CONFORMAL EVALUATION
# ============================================================================

def _add_learned_scores_to_claims(dataset, indices: List[int], model: nn.Module, device: torch.device) -> Dict[int, np.ndarray]:
    """Precompute and store learned scores in claim dictionaries."""
    all_scores = {}
    for idx in indices:
        features = dataset.x[idx]['features']
        scores = model(features).squeeze(-1)
        all_scores[idx] = scores.cpu().numpy()

        # Store in claims for hard pipeline compatibility
        question = dataset.raw_data['data'][idx]
        scores_list = np.atleast_1d(all_scores[idx]).tolist()
        for claim_idx, claim in enumerate(question['claims']):
            claim['learned_scores'] = scores_list[claim_idx]

    return all_scores


def _remove_learned_scores_from_claims(dataset, indices: List[int]):
    """Clean up temporary learned_scores from claims."""
    for idx in indices:
        question = dataset.raw_data['data'][idx]
        for claim in question['claims']:
            claim.pop('learned_scores', None)


def _evaluate_hard_trial(
    dataset,
    cal_indices: List[int],
    pred_indices: List[int],
    noise_dict: Dict[int, float],
    quantile: float,
    beta: float
) -> Tuple[float, List[int], List[float]]:
    """Run single hard conformal evaluation trial."""
    correct = 0
    sizes = []
    precisions = []

    for idx in pred_indices:
        question = dataset.raw_data['data'][idx]
        noise = noise_dict[idx]

        # Get filtered subgraph
        U_filt = highest_risk_graph(
            tau=quantile, noise=noise, question=question,
            method='simult', beta=beta, score_type='learned_scores',
            combine_w_graph_features=False, mix_val=0
        )

        # Check coherent factuality
        predicted_subgraph = [0] * len(question['claims'])
        for claim_idx in U_filt:
            predicted_subgraph[claim_idx] = 1

        graph_annotations_y = question.get('graph_annotations', {}).get('y', [])
        if _check_coherent_factuality(predicted_subgraph, graph_annotations_y):
            correct += 1

        sizes.append(len(U_filt))

        # Precision
        correct_claims = {i for i, c in enumerate(question['claims'])
                         if int(c['manual_annotation']) == 1}
        precision = len(correct_claims & set(U_filt)) / len(U_filt) if U_filt else 0.0
        precisions.append(precision)

    coverage = correct / len(pred_indices) if pred_indices else 0.0
    return coverage, sizes, precisions


def validate_hard(
    model: nn.Module,
    dataset,
    cal_indices: List[int],
    pred_indices: List[int],
    noise_dict: Dict[int, float],
    alpha: float,
    device: torch.device,
    beta: float = 0.5,
    n_trials: int = 1
) -> Dict[str, float]:
    """
    Validate using HARD conformal factuality pipeline.

    Provides apples-to-apples comparison with baseline by:
    1. Using trained model to score claims
    2. Running hard conformal calibration/prediction
    3. Evaluating against ground truth graph_annotations
    """
    model.eval()

    coverage_list, size_list, precision_list = [], [], []

    for trial in range(n_trials):
        with torch.no_grad():
            # Add learned scores to claims
            all_scores = _add_learned_scores_to_claims(
                dataset, cal_indices + pred_indices, model, device
            )

            # Calibration
            cal_r_scores = [
                r_score(
                    dataset.raw_data['data'][idx], noise_dict[idx],
                    'simult', 'graph', beta=beta, score_type='learned_scores',
                    combine_w_graph_features=False, mix_val=0
                )
                for idx in cal_indices
            ]
            quantile = compute_quantile(cal_r_scores, alpha)

            # Prediction
            coverage, sizes, precisions = _evaluate_hard_trial(
                dataset, cal_indices, pred_indices, noise_dict, quantile, beta
            )

            coverage_list.append(coverage)
            size_list.extend(sizes)
            precision_list.extend(precisions)

            # Cleanup
            _remove_learned_scores_from_claims(dataset, list(all_scores.keys()))

    return {
        'hard_coverage': np.mean(coverage_list),
        'hard_coverage_std': np.std(coverage_list),
        'hard_avg_claims_retained': np.mean(size_list),
        'hard_set_size_std': np.std(size_list),
        'hard_precision': np.mean(precision_list),
        'hard_precision_std': np.std(precision_list)
    }


def evaluate_hard_baseline(
    data_path: str,
    alpha: float = 0.03,
    score_type: str = "frequency-score",
    seed: int = 42,
    n_trials: int = 100,
    beta: float = 0.5
) -> Dict[str, float]:
    """Evaluate hard conformal baseline using frequency scores.

    Args:
        beta: descendant median mixing parameter (should match learned model for fair comparison)
    """
    with open(data_path, "r") as f:
        data = json.load(f)
        questions = data.get("data", data) if isinstance(data, dict) else data

    random.seed(seed)
    np.random.seed(seed)
    noise = np.random.normal(0, 1, len(questions))

    coverage_list, size_list, precision_list = [], [], []

    for trial in range(n_trials):
        partition = len(questions) // 2
        shuffled = copy.deepcopy(questions)
        random.shuffle(shuffled)
        cal_set, val_set = shuffled[:partition], shuffled[partition:]

        # Calibration
        cal_scores = [
            r_score(q, n, "simult", "graph", beta=beta, score_type=score_type)
            for q, n in zip(cal_set, noise[:partition])
        ]
        quantile = compute_quantile(cal_scores, alpha)

        # Validation
        correct, sizes, precisions = 0, [], []
        for q, n in zip(val_set, noise[partition:]):
            U_filt = highest_risk_graph(quantile, n, q, "simult", beta=beta, score_type=score_type)

            predicted_subgraph = [0] * len(q['claims'])
            for idx in U_filt:
                predicted_subgraph[idx] = 1

            graph_annotations_y = q.get('graph_annotations', {}).get('y', [])
            if _check_coherent_factuality(predicted_subgraph, graph_annotations_y):
                correct += 1

            sizes.append(len(U_filt))

            correct_claims = {i for i, c in enumerate(q['claims']) if int(c['manual_annotation']) == 1}
            precision = len(correct_claims & set(U_filt)) / len(U_filt) if U_filt else 0.0
            precisions.append(precision)

        coverage_list.append(correct / len(val_set))
        size_list.extend(sizes)
        precision_list.extend(precisions)

    return {
        'model_name': 'Hard Baseline',
        'alpha': alpha,
        'coverage': np.mean(coverage_list),
        'coverage_std': np.std(coverage_list),
        'avg_claims_retained': np.mean(size_list),
        'set_size_std': np.std(size_list),
        'precision': np.mean(precision_list),
        'precision_std': np.std(precision_list)
    }


# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(
    model: nn.Module,
    dataset,
    indices: List[int],
    noise_dict: Dict[int, float],
    optimizer: optim.Optimizer,
    alpha: float,
    hyperparams: Dict,
    device: torch.device,
    cal_ratio: float = 0.5
) -> Tuple[float, float]:
    """Train for one epoch."""
    model.train()

    cal_idx, pred_idx = split_indices(indices, cal_ratio=cal_ratio)
    X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
    X_pred, Y_pred, noise_pred = get_data_batch(dataset, pred_idx, noise_dict)

    soft_probs, _ = run_cal_pred_pipeline(
        model, X_cal, Y_cal, noise_cal, X_pred, Y_pred, noise_pred, alpha, hyperparams
    )

    loss = compute_soft_retention_loss(soft_probs, Y_pred, reduction='mean')

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    with torch.no_grad():
        metrics = compute_metrics(soft_probs, Y_pred, dataset, pred_idx)

    return loss.item(), metrics['retention']


def validate(
    model: nn.Module,
    dataset,
    indices: List[int],
    noise_dict: Dict[int, float],
    alpha: float,
    hyperparams: Dict,
    device: torch.device,
    cal_ratio: float = 0.5
) -> Dict[str, float]:
    """Validate model by splitting indices into cal/pred."""
    model.eval()

    with torch.no_grad():
        cal_idx, pred_idx = split_indices(indices, cal_ratio=cal_ratio)
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
        X_pred, Y_pred, noise_pred = get_data_batch(dataset, pred_idx, noise_dict)

        soft_probs, _ = run_cal_pred_pipeline(
            model, X_cal, Y_cal, noise_cal, X_pred, Y_pred, noise_pred, alpha, hyperparams
        )

        loss = compute_soft_retention_loss(soft_probs, Y_pred, reduction='mean')
        metrics = compute_metrics(soft_probs, Y_pred, dataset, pred_idx)
        metrics['loss'] = loss.item()

    return metrics


def _print_results(metrics: Dict, prefix: str, target_coverage: float = None):
    """Pretty print evaluation results."""
    print(f"\n{prefix} Results:")
    print(f"  Coverage: {metrics.get('coverage', metrics.get('hard_coverage', 0)):.3f}", end='')
    if target_coverage:
        print(f" (target: {target_coverage:.3f})")
    else:
        print()
    print(f"  Claims Retained: {metrics.get('avg_claims_retained', metrics.get('hard_avg_claims_retained', 0)):.3f}")
    if 'hard_precision' in metrics:
        print(f"  Precision: {metrics['hard_precision']:.3f}")
    if 'loss' in metrics:
        print(f"  Loss: {metrics['loss']:.4f}")


def train_conformal_scorer(
    data_path: str,
    hyperparams: Dict,
    n_epochs: int = 50,
    lr: float = 0.01,
    alpha: float = 0.1,
    seed: int = 42,
    device: str = 'cpu',
    use_cols: List[str] = None,
    model_class: nn.Module = None,
    cal_ratio: float = 0.5,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    verbose: bool = True
) -> Tuple[nn.Module, Dict[str, float]]:
    """Full training pipeline for conformal scorer.
    Safe version: uses in-memory checkpoints (no .pt files written).
    """

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    set_seed(seed)
    device = torch.device(device)
    use_cols = use_cols or ['frequency-score']

    dataset = Reasoning_Graph_Dataset(data_path, use_cols=use_cols)
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}
    train_idx, val_idx, test_idx = split_dataset(dataset, train_ratio, val_ratio, seed)

    if verbose:
        print(f"Splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # ------------------------------------------------------------------
    # Model, optimizer, scheduler
    # ------------------------------------------------------------------
    feature_dim = dataset.x[0]['features'].shape[1]
    model = (model_class or LogisticClaimScorer)(feature_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    if verbose:
        print(f"\nTraining: {n_epochs} epochs, α={alpha}, lr={lr}\n")

    # ------------------------------------------------------------------
    # Training loop with in-memory best checkpoint
    # ------------------------------------------------------------------
    best_val_loss = float('inf')
    best_state = None
    patience, max_patience = 0, 10

    for epoch in range(n_epochs):
        train_loss, _ = train_epoch(
            model, dataset, train_idx, noise_dict, optimizer, alpha, hyperparams, device, cal_ratio
        )

        val_metrics = validate(
            model, dataset, val_idx, noise_dict, alpha, hyperparams, device, cal_ratio
        )
        scheduler.step(val_metrics['loss'])

        if verbose and (epoch % 5 == 0 or epoch == n_epochs - 1):
            print(
                f"Epoch {epoch:3d} | "
                f"Loss: {train_loss:.4f}/{val_metrics['loss']:.4f} | "
                f"Cov: {val_metrics['coverage']:.3f} "
                f"(marg: {val_metrics['marginal_coverage']:.3f}) | "
                f"Size: {val_metrics['avg_claims_retained']:.2f}"
            )

        # Early stopping & best state tracking
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= max_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

    # Restore best weights in memory
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        print("⚠️ Warning: no best state recorded; returning last model.")

    model.eval()

    # ------------------------------------------------------------------
    # Hard validation (primary)
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n{'='*60}")
        print("HARD CONFORMAL VALIDATION (Apples-to-Apples Comparison)")
        print(f"{'='*60}")

    hard_metrics = validate_hard(
        model, dataset, val_idx, test_idx, noise_dict, alpha, device,
        beta=hyperparams.get('beta_mix', 0.5), n_trials=1
    )

    if verbose:
        _print_results(hard_metrics, "HARD Pipeline", target_coverage=1 - alpha)
        if hard_metrics['hard_coverage'] >= (1 - alpha):
            print(f"  ✓ Coverage guarantee MET ({hard_metrics['hard_coverage']:.3f} ≥ {1 - alpha:.3f})")
        else:
            print(f"  ✗ Coverage guarantee NOT MET ({hard_metrics['hard_coverage']:.3f} < {1 - alpha:.3f})")

    # ------------------------------------------------------------------
    # Soft validation (for reference)
    # ------------------------------------------------------------------
    with torch.no_grad():
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, val_idx, noise_dict)
        X_pred, Y_pred, noise_pred = get_data_batch(dataset, test_idx, noise_dict)

        soft_probs, _ = run_cal_pred_pipeline(
            model, X_cal, Y_cal, noise_cal, X_pred, Y_pred, noise_pred, alpha, hyperparams
        )

        loss = compute_soft_retention_loss(soft_probs, Y_pred, reduction='mean')
        soft_metrics = compute_metrics(soft_probs, Y_pred, dataset, test_idx)
        soft_metrics['loss'] = loss.item()

    if verbose:
        _print_results(soft_metrics, "SOFT Pipeline (for reference)")
        print(f"{'='*60}\n")

    return model, {**soft_metrics, **hard_metrics}
