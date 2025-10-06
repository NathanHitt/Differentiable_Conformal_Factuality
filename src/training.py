import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
from src.cal_pred_loss import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Tuple
import random
import numpy as np
from src.utilities import *
from src.models import *
# ============================================================================
# CAL-PRED PIPELINE
# ============================================================================

def run_cal_pred_pipeline(
    model: nn.Module,
    X_cal: List, Y_cal: List, noise_cal: List,
    X_pred: List, Y_pred: List, noise_pred: List,
    alpha: float,
    hyperparams: Dict
):
    """Run calibration-prediction pipeline and return predictions."""
    tau_tilde = smooth_cal(
        X_cal, Y_cal, noise_cal, model, alpha,
        beta_mix=hyperparams['beta_mix'],
        beta=hyperparams['beta'],
        temp=hyperparams['temp'],
        gamma=hyperparams['gamma'],
        lambda_=hyperparams['lambda_']
    )
    
    soft_probs = smooth_predict(
        X_pred, noise_pred, model, tau_tilde,
        C=hyperparams['C'],
        beta_mix=hyperparams['beta_mix'],
        temp=hyperparams['temp'],
        gamma=hyperparams['gamma']
    )
    
    return soft_probs, tau_tilde


def compute_metrics(soft_probs: List, Y_pred: List, dataset=None, indices: List[int]=None) -> Dict[str, float]:
    """Compute retention, coverage, and set size metrics.

    Coverage is computed by checking if the predicted subgraph (p > 0.5) matches
    any of the ground truth coherently factual subgraphs in graph_annotations["y"].

    This matches the baseline approach in validate.py which uses the annotate() function.
    """
    # soft_probs comes as a list of sets containing single tensors
    # Extract the tensor from each set
    probs = [list(p)[0] if isinstance(p, set) else p for p in soft_probs]

    retention = sum(
        (p * y).sum().item() for p, y in zip(probs, Y_pred)
    ) / len(Y_pred)

    # Coherent Factuality Coverage:
    # Check if the predicted subgraph (claims where p > 0.5) matches
    # any ground truth coherently factual subgraph in graph_annotations["y"]

    coverage_count = 0
    marginal_coverage_sum = 0.0
    valid_count = 0

    for i, (p, y) in enumerate(zip(probs, Y_pred)):
        # Convert soft probabilities to binary subgraph selection
        predicted_subgraph = [(1 if prob > 0.5 else 0) for prob in p]

        # Check against ground truth annotations if available
        if dataset is not None and indices is not None:
            idx = indices[i]
            raw_data = dataset.raw_data['data'][idx]
            graph_annotations_y = raw_data.get('graph_annotations', {}).get('y', [])

            # Check if predicted subgraph matches any coherently factual annotation
            if predicted_subgraph in graph_annotations_y:
                coverage_count += 1
        else:
            # Fallback to previous logic if ground truth not available
            n_correct = (y == 1).sum().item()
            n_incorrect = (y == 0).sum().item()

            all_correct_included = ((p > 0.5) & (y == 1)).sum().item() == n_correct
            no_incorrect_included = ((p > 0.5) & (y == 0)).sum().item() == 0

            if all_correct_included and no_incorrect_included:
                coverage_count += 1

        # Marginal coverage: fraction of correct claims included
        n_correct = (y == 1).sum().item()
        if n_correct > 0:
            marginal_coverage_sum += ((p > 0.5) & (y == 1)).sum().item() / n_correct
            valid_count += 1

    coverage = coverage_count / len(probs) if len(probs) > 0 else 0.0
    marginal_coverage = marginal_coverage_sum / valid_count if valid_count > 0 else 0.0

    avg_size = sum((p > 0.5).sum().item() for p in probs) / len(probs)

    return {
        'retention': retention,
        'coverage': coverage,  # Matches ground truth coherently factual subgraphs
        'marginal_coverage': marginal_coverage,  # Average fraction of correct claims
        'avg_claims_retained': avg_size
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
        model, X_cal, Y_cal, noise_cal,
        X_pred, Y_pred, noise_pred,
        alpha, hyperparams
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
    """
    Validate model by splitting given indices into cal/pred.

    NOTE: During training/validation, this splits the val_idx.
    For final testing, use the test pipeline (val for cal, test for pred).
    """
    model.eval()

    with torch.no_grad():
        cal_idx, pred_idx = split_indices(indices, cal_ratio=cal_ratio)
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
        X_pred, Y_pred, noise_pred = get_data_batch(dataset, pred_idx, noise_dict)

        soft_probs, _ = run_cal_pred_pipeline(
            model, X_cal, Y_cal, noise_cal,
            X_pred, Y_pred, noise_pred,
            alpha, hyperparams
        )

        loss = compute_soft_retention_loss(soft_probs, Y_pred, reduction='mean')
        metrics = compute_metrics(soft_probs, Y_pred, dataset, pred_idx)
        metrics['loss'] = loss.item()

    return metrics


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

    This function:
    1. Uses the trained model to score claims
    2. Runs hard conformal calibration to get threshold
    3. Runs hard conformal prediction on test set
    4. Evaluates coverage against ground truth graph_annotations

    This provides an apples-to-apples comparison with the baseline hard method.

    Args:
        model: Trained scorer model
        dataset: Reasoning_Graph_Dataset
        cal_indices: Indices for calibration set
        pred_indices: Indices for prediction/validation set
        noise_dict: Noise dictionary for conformal procedure
        alpha: Target error rate (1-alpha = target coverage)
        device: Torch device
        beta: Weight for descendant boosting in simult_search
        n_trials: Number of random trials (default 1 for deterministic split)

    Returns:
        Dictionary with hard validation metrics
    """
    import sys
    import os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.hard_conformal_factuality.non_conformity import r_score, highest_risk_graph
    from src.utilities import compute_quantile
    import copy
    import random

    model.eval()

    # Import graph_anno for checking coherent factuality
    from src.hard_conformal_factuality.non_conformity import graph_anno

    coverage_list = []
    size_list = []
    precision_list = []

    for trial in range(n_trials):
        with torch.no_grad():
            # Precompute scores for all questions using the trained model
            all_scores = {}
            for idx in cal_indices + pred_indices:
                x_dict = dataset.x[idx]
                features = x_dict['features']  # Shape: (n_claims, n_features)

                # Score each claim
                scores = model(features).squeeze(-1)  # Shape: (n_claims,)
                all_scores[idx] = scores.cpu().numpy()

            # Store scores in dataset temporarily for hard pipeline to access
            for idx, scores in all_scores.items():
                question = dataset.raw_data['data'][idx]
                # Store in each claim for compatibility with risk_score function
                # Handle both scalar (single claim) and array (multiple claims) cases
                scores_array = np.atleast_1d(scores)
                scores_list = scores_array.tolist()
                for claim_idx, claim in enumerate(question['claims']):
                    claim['learned_scores'] = scores_list[claim_idx]

            # Calibration: compute r_scores using learned scores
            cal_r_scores = []
            for idx in cal_indices:
                question = dataset.raw_data['data'][idx]
                noise = noise_dict[idx]

                # Use 'learned_scores' as the score_type
                r = r_score(
                    question=question,
                    noise=noise,
                    method='simult',
                    anno_type='graph',  # Use graph annotations for calibration
                    beta=beta,
                    score_type='learned_scores',
                    combine_w_graph_features=False,
                    mix_val=0
                )
                cal_r_scores.append(r)

            # Compute threshold
            quantile = compute_quantile(cal_r_scores, alpha)

            # Prediction: apply threshold to pred set
            correct = 0
            sizes = []
            precisions = []

            for idx in pred_indices:
                question = dataset.raw_data['data'][idx]
                noise = noise_dict[idx]

                # Get filtered subgraph using learned scores
                U_filt = highest_risk_graph(
                    tau=quantile,
                    noise=noise,
                    question=question,
                    method='simult',
                    beta=beta,
                    score_type='learned_scores',
                    combine_w_graph_features=False,
                    mix_val=0
                )

                # Check coherent factuality using graph_annotations
                predicted_subgraph = [0] * len(question['claims'])
                for claim_idx in U_filt:
                    predicted_subgraph[claim_idx] = 1

                # Check if predicted subgraph matches ANY coherently factual annotation
                graph_annotations_y = question.get('graph_annotations', {}).get('y', [])
                is_coherently_factual = predicted_subgraph in graph_annotations_y

                correct += int(is_coherently_factual)
                sizes.append(len(U_filt))

                # Precision: fraction of predicted claims that are actually correct
                correct_claims = {i for i, c in enumerate(question['claims'])
                                 if int(c['manual_annotation']) == 1}
                precision = len(correct_claims & set(U_filt)) / len(U_filt) if U_filt else 0.0
                precisions.append(precision)

            coverage_list.append(correct / len(pred_indices) if pred_indices else 0.0)
            size_list.extend(sizes)
            precision_list.extend(precisions)

            # Clean up temporary scores
            for idx in all_scores.keys():
                question = dataset.raw_data['data'][idx]
                for claim in question['claims']:
                    if 'learned_scores' in claim:
                        del claim['learned_scores']

    return {
        'hard_coverage': np.mean(coverage_list),
        'hard_coverage_std': np.std(coverage_list),
        'hard_avg_claims_retained': np.mean(size_list),
        'hard_set_size_std': np.std(size_list),
        'hard_precision': np.mean(precision_list),
        'hard_precision_std': np.std(precision_list)
    }

# ============================================================================
# MAIN TRAINING
# ============================================================================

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
):
    """Full training pipeline."""
    set_seed(seed)
    device = torch.device(device)
    
    if use_cols is None:
        use_cols = ['frequency-score']
    
    # Setup
    dataset = Reasoning_Graph_Dataset(data_path, use_cols=use_cols)
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}
    train_idx, val_idx, test_idx = split_dataset(dataset, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)
    
    if verbose:
        print(f"Splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    
    # Model and optimizer
    feature_dim = dataset.x[0]['features'].shape[1]
    model_class = model_class or LogisticClaimScorer
    model = model_class(feature_dim).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    best_val_loss = float('inf')
    patience, max_patience = 0, 10
    
    if verbose:
        print(f"\nTraining: {n_epochs} epochs, α={alpha}, lr={lr}\n")
    
    for epoch in range(n_epochs):
        train_loss, _ = train_epoch(
            model, dataset, train_idx, noise_dict,
            optimizer, alpha, hyperparams, device, cal_ratio
        )

        val_metrics = validate(
            model, dataset, val_idx, noise_dict,
            alpha, hyperparams, device, cal_ratio
        )
        
        scheduler.step(val_metrics['loss'])
        
        if verbose and (epoch % 5 == 0 or epoch == n_epochs - 1):
            print(f"Epoch {epoch:3d} | Loss: {train_loss:.4f}/{val_metrics['loss']:.4f} | "
                  f"Cov: {val_metrics['coverage']:.3f} (marg: {val_metrics['marginal_coverage']:.3f}) | "
                  f"Size: {val_metrics['avg_claims_retained']:.2f}")
        
        # Early stopping
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience = 0
            torch.save(model.state_dict(), 'best_scorer.pt')
        else:
            patience += 1
            if patience >= max_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break
    
    # Test: Use val_idx for calibration, test_idx for prediction (no leakage!)
    model.load_state_dict(torch.load('best_scorer.pt'))
    model.eval()

    # Run HARD validation for proper coverage evaluation
    if verbose:
        print(f"\n{'='*60}")
        print("HARD CONFORMAL VALIDATION (Apples-to-Apples Comparison)")
        print(f"{'='*60}")

    hard_metrics = validate_hard(
        model=model,
        dataset=dataset,
        cal_indices=val_idx,
        pred_indices=test_idx,
        noise_dict=noise_dict,
        alpha=alpha,
        device=device,
        beta=hyperparams.get('beta_mix', 0.5),
        n_trials=1
    )

    if verbose:
        print(f"\nHARD Pipeline Results:")
        print(f"  Coverage: {hard_metrics['hard_coverage']:.3f} (target: {1-alpha:.3f})")
        print(f"  Claims Retained: {hard_metrics['hard_avg_claims_retained']:.3f}")
        print(f"  Precision: {hard_metrics['hard_precision']:.3f}")

        # Check if coverage guarantee is met
        if hard_metrics['hard_coverage'] >= (1 - alpha):
            print(f"  ✓ Coverage guarantee MET ({hard_metrics['hard_coverage']:.3f} >= {1-alpha:.3f})")
        else:
            print(f"  ✗ Coverage guarantee NOT MET ({hard_metrics['hard_coverage']:.3f} < {1-alpha:.3f})")

    # Also compute soft metrics for comparison
    with torch.no_grad():
        # Calibrate on validation set
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, val_idx, noise_dict)

        # Predict on test set
        X_pred, Y_pred, noise_pred = get_data_batch(dataset, test_idx, noise_dict)

        soft_probs, _ = run_cal_pred_pipeline(
            model, X_cal, Y_cal, noise_cal,
            X_pred, Y_pred, noise_pred,
            alpha, hyperparams
        )

        loss = compute_soft_retention_loss(soft_probs, Y_pred, reduction='mean')
        soft_metrics = compute_metrics(soft_probs, Y_pred, dataset, test_idx)
        soft_metrics['loss'] = loss.item()

    if verbose:
        print(f"\nSOFT Pipeline Results (for reference):")
        print(f"  Loss: {soft_metrics['loss']:.4f}")
        print(f"  Coverage: {soft_metrics['coverage']:.3f}")
        print(f"  Claims Retained: {soft_metrics['avg_claims_retained']:.2f}")
        print(f"{'='*60}\n")

    # Combine metrics
    test_metrics = {**soft_metrics, **hard_metrics}

    return model, test_metrics