"""Refactored training pipeline for conformal coherent factuality scoring."""
import sys
import os
import json
import copy
import random
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
from src.differentiable_conformal_factuality import calibrate, predict, compute_soft_retention_loss, compute_soft_accuracy_loss
from src.utilities import set_seed, split_indices, split_dataset, get_data_batch, compute_quantile
from src.models import LogisticClaimScorer
from src.hard.non_conformity import r_score, highest_risk_graph
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.debugger import TrainingDebugger


# ============================================================================
# METRICS
# ============================================================================

@dataclass
class Metrics:
    """Evaluation metrics container."""
    coverage: float = 0.0
    marginal_coverage: float = 0.0
    retention: float = 0.0
    avg_claims: float = 0.0
    precision: float = 0.0
    loss: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @staticmethod
    def from_soft(probs: List, labels: List, dataset, indices: List[int]) -> 'Metrics':
        """Compute metrics from soft predictions."""
        probs = [list(p)[0] if isinstance(p, set) else p for p in probs]
        # Move probs to CPU if needed to match labels (which are on CPU from dataset)
        probs = [p.cpu() if hasattr(p, 'cpu') and p.device.type != 'cpu' else p for p in probs]
        retention = sum((p * y).sum().item() for p, y in zip(probs, labels)) / len(labels)

        coverage_count = marginal_sum = valid_count = 0
        for i, (p, y) in enumerate(zip(probs, labels)):
            pred_subgraph = [(1 if prob > 0.5 else 0) for prob in p]
            graph_annos = dataset.raw_data['data'][indices[i]].get('graph_annotations', {}).get('y', [])
            if pred_subgraph in graph_annos:
                coverage_count += 1

            n_correct = (y == 1).sum().item()
            if n_correct > 0:
                marginal_sum += ((p > 0.5) & (y == 1)).sum().item() / n_correct
                valid_count += 1

        return Metrics(
            coverage=coverage_count / len(probs) if probs else 0.0,
            marginal_coverage=marginal_sum / valid_count if valid_count > 0 else 0.0,
            retention=retention,
            avg_claims=sum((p > 0.5).sum().item() for p in probs) / len(probs)
        )


# ============================================================================
# HARD EVALUATION
# ============================================================================

class HardEvaluator:
    """Handles hard conformal evaluation."""

    def __init__(self, dataset, noise_dict: Dict[int, float], beta: float):
        self.dataset = dataset
        self.noise_dict = noise_dict
        self.beta = beta

    def _inject_scores(self, indices: List[int], model: Optional[nn.Module], score_type: str):
        """Inject learned scores into claims if model provided."""
        if model is None:
            return score_type

        model.eval()
        device = next(model.parameters()).device  # Get model's device
        with torch.no_grad():
            for idx in indices:
                features = torch.as_tensor(self.dataset.x[idx]['features'], device=device)
                scores = model(features).squeeze(-1).cpu().numpy()
                scores_list = np.atleast_1d(scores).tolist()
                for claim_idx, claim in enumerate(self.dataset.raw_data['data'][idx]['claims']):
                    claim['learned_scores'] = scores_list[claim_idx]
        return 'learned_scores'

    def _cleanup_scores(self, indices: List[int]):
        """Remove injected scores."""
        for idx in indices:
            for claim in self.dataset.raw_data['data'][idx]['claims']:
                claim.pop('learned_scores', None)

    def evaluate(
        self,
        cal_idx: List[int],
        pred_idx: List[int],
        alpha: float,
        model: Optional[nn.Module] = None,
        score_type: str = "frequency-score",
        n_trials: int = 1
    ) -> Dict[str, float]:
        """Evaluate using hard conformal factuality."""
        all_coverage, all_sizes, all_precision = [], [], []

        for _ in range(n_trials):
            # Inject scores
            st = self._inject_scores(cal_idx + pred_idx, model, score_type)

            # Calibration
            cal_scores = [r_score(self.dataset.raw_data['data'][i], self.noise_dict[i],
                                  'simult', 'graph', beta=self.beta, score_type=st)
                         for i in cal_idx]
            quantile = compute_quantile(cal_scores, alpha)

            # Prediction
            correct = 0
            for idx in pred_idx:
                question = self.dataset.raw_data['data'][idx]
                U_filt = highest_risk_graph(quantile, self.noise_dict[idx], question, 'simult',
                                           beta=self.beta, score_type=st)

                pred_subgraph = [0] * len(question['claims'])
                for i in U_filt:
                    pred_subgraph[i] = 1

                if pred_subgraph in question.get('graph_annotations', {}).get('y', []):
                    correct += 1

                all_sizes.append(len(U_filt))
                correct_claims = {i for i, c in enumerate(question['claims'])
                                if int(c['manual_annotation']) == 1}
                all_precision.append(len(correct_claims & set(U_filt)) / len(U_filt) if U_filt else 0.0)

            all_coverage.append(correct / len(pred_idx) if pred_idx else 0.0)

            # Cleanup
            if model is not None:
                self._cleanup_scores(cal_idx + pred_idx)

        return {
            'hard_coverage': np.mean(all_coverage),
            'hard_coverage_std': np.std(all_coverage),
            'hard_avg_claims_retained': np.mean(all_sizes),
            'hard_set_size_std': np.std(all_sizes),
            'hard_precision': np.mean(all_precision),
            'hard_precision_std': np.std(all_precision)
        }


# ============================================================================
# TRAINING
# ============================================================================

class Trainer:
    """Conformal model trainer."""

    def __init__(self, model: nn.Module, optimizer: optim.Optimizer, scheduler,
                 hparams: Dict, debugger: Optional[TrainingDebugger] = None,
                 loss_type: str = 'retention'):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.hp = hparams  # Shorter name
        self.debugger = debugger
        self.loss_type = loss_type  # 'retention' or 'accuracy'

    def _cal_pred(self, X_cal, Y_cal, noise_cal, X_pred, noise_pred, alpha):
        """Calibrate and predict (shared logic)."""
        tau_quantile = calibrate(X_cal, Y_cal, noise_cal, self.model, alpha,
                       C=self.hp['C'], beta_mix=self.hp['beta_mix'], beta=self.hp['beta'],
                       temp=self.hp['temp'], gamma=self.hp['gamma'], lambda_=self.hp['lambda_'],
                       violation_mode=self.hp.get('violation_mode', 'minmax'),
                       squash_temp=self.hp.get('squash_temp', 1.0))
        probs = predict(X_pred, noise_pred, self.model, tau_quantile,
                       C=self.hp['C'], beta_mix=self.hp['beta_mix'],
                       margin=self.hp.get('margin', 20.0),
                       temp=self.hp['temp'],
                       beta=self.hp['beta'],
                       gamma=self.hp['gamma'],
                       cutoff_temp=self.hp.get('cutoff_temp', 0.01))
        return probs, tau_quantile

    def _compute_loss(self, probs, labels):
        """Compute loss based on configured loss type."""
        if self.loss_type == 'accuracy':
            return compute_soft_accuracy_loss(probs, labels, reduction='mean')
        else:  # default: retention
            return compute_soft_retention_loss(probs, labels, reduction='mean')

    def train_epoch(self, dataset, indices, noise_dict, alpha, cal_ratio, device):
        """Train one epoch."""
        self.model.train()
        cal_idx, pred_idx = split_indices(indices, cal_ratio)
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
        X_pred, Y_pred, noise_pred = get_data_batch(dataset, pred_idx, noise_dict)

        probs, _ = self._cal_pred(X_cal, Y_cal, noise_cal, X_pred, noise_pred, alpha)
        loss = self._compute_loss(probs, Y_pred)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def validate(self, dataset, indices, noise_dict, alpha, cal_ratio, device):
        """Validate model."""
        self.model.eval()
        with torch.no_grad():
            cal_idx, pred_idx = split_indices(indices, cal_ratio)
            X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
            X_pred, Y_pred, noise_pred = get_data_batch(dataset, pred_idx, noise_dict)

            probs, _ = self._cal_pred(X_cal, Y_cal, noise_cal, X_pred, noise_pred, alpha)
            loss = self._compute_loss(probs, Y_pred)
            metrics = Metrics.from_soft(probs, Y_pred, dataset, pred_idx)
            metrics.loss = loss.item()

        return metrics

    def fit(self, dataset, train_idx, val_idx, noise_dict, n_epochs, alpha, cal_ratio,
            device, patience=10):
        """Train with early stopping."""
        best_loss, best_state, best_epoch, p = float('inf'), None, 0, 0

        for epoch in range(n_epochs):
            train_loss = self.train_epoch(dataset, train_idx, noise_dict, alpha, cal_ratio, device)
            val_metrics = self.validate(dataset, val_idx, noise_dict, alpha, cal_ratio, device)
            self.scheduler.step(val_metrics.loss)

            if self.debugger and (epoch % 5 == 0 or epoch == n_epochs - 1):
                self.debugger.epoch_progress(epoch, n_epochs, train_loss, val_metrics.loss,
                                            val_metrics.coverage, val_metrics.marginal_coverage,
                                            val_metrics.avg_claims)

            if val_metrics.loss < best_loss:
                best_loss, best_state, best_epoch, p = val_metrics.loss, {k: v.clone() for k, v in self.model.state_dict().items()}, epoch, 0
            else:
                p += 1
                if p >= patience:
                    if self.debugger:
                        self.debugger.early_stopping(epoch, p)
                    break

        if best_state:
            self.model.load_state_dict(best_state)
        return best_state, best_epoch


# ============================================================================
# API
# ============================================================================

def train_conformal_scorer(
    data_path: str = None,
    hyperparams: Dict = None,
    n_epochs: int = 50,
    lr: float = 0.01,
    alpha: float = 0.1,
    seed: int = 42,
    device: str = 'auto',
    use_cols: List[str] = None,
    model_class: nn.Module = None,
    cal_ratio: float = 0.5,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    verbose: bool = True,
    dataset: Reasoning_Graph_Dataset = None,
    fold_idx: int = None,
    n_folds: int = None
) -> Tuple[nn.Module, Dict[str, float]]:
    """
    Train a conformal scorer model.

    Args:
        data_path: Path to dataset JSON file (optional if dataset provided)
        dataset: Pre-loaded dataset object (optional, for performance)
        device: 'auto' (default, uses MPS/CUDA/CPU), 'mps', 'cuda', or 'cpu'
        fold_idx: Current fold index for K-fold CV (optional)
        n_folds: Total number of folds for K-fold CV (optional)
        ... (other args)

    Returns:
        (trained_model, metrics_dict)
    """
    # Setup
    set_seed(seed)

    # Auto-detect best available device
    # Check environment variable first (for parallel worker override)
    env_device = os.environ.get('PYTORCH_DEVICE', None)
    if env_device is not None:
        device = torch.device(env_device)
    elif device == 'auto':
        # Auto-detect: MPS (Apple Silicon) > CUDA > CPU
        if torch.cuda.is_available():
            device = torch.device('cuda')
            if verbose:
                print("Using CUDA GPU")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            if verbose:
                print("Using MPS (Apple Silicon GPU)")
        else:
            device = torch.device('cpu')
            if verbose:
                print("Using CPU")
    else:
        device = torch.device(device)

    debugger = TrainingDebugger(enabled=verbose)

    # Data - load only if not pre-loaded
    if dataset is None:
        dataset = Reasoning_Graph_Dataset(data_path, use_cols or ['frequency-score'])
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}
    train_idx, val_idx, test_idx = split_dataset(dataset, train_ratio, val_ratio, seed,
                                                   fold_idx=fold_idx, n_folds=n_folds)

    if verbose:
        print(f"Splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Model
    feature_dim = dataset.x[0]['features'].shape[1]

    # Support model configuration via hyperparams
    # hyperparams can contain:
    #   - model_class: string name of model class (e.g., "WarmStartLogisticClaimScorer")
    #   - model_kwargs: dict of kwargs to pass to model constructor
    if hyperparams and hyperparams.get('model_class'):
        model_class_name = hyperparams['model_class']
        model_kwargs = hyperparams.get('model_kwargs', {})

        # Get model class from models module
        from src import models as models_module
        ModelClass = getattr(models_module, model_class_name, None)
        if ModelClass is None:
            raise ValueError(f"Unknown model class: {model_class_name}")

        model = ModelClass(feature_dim, **model_kwargs).to(device)
        if verbose:
            print(f"Using {model_class_name}({model_kwargs})")
    elif model_class is not None:
        model = model_class(feature_dim).to(device)
    else:
        model = LogisticClaimScorer(feature_dim).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Train
    if debugger:
        debugger.training_start(n_epochs, alpha, lr, hyperparams)

    trainer = Trainer(model, optimizer, scheduler, hyperparams, debugger)
    best_state, best_epoch = trainer.fit(dataset, train_idx, val_idx, noise_dict,
                                         n_epochs, alpha, cal_ratio, device)

    if debugger:
        debugger.training_complete(best_epoch, n_epochs)

    # Hard evaluation
    if debugger:
        debugger.hard_validation_start(1, hyperparams.get('beta_mix', 0.5), 1 - alpha)

    evaluator = HardEvaluator(dataset, noise_dict, hyperparams.get('beta_mix', 0.5))
    hard_metrics = evaluator.evaluate(val_idx, test_idx, alpha, model=model, n_trials=1)

    if debugger:
        debugger.hard_validation_results(hard_metrics['hard_coverage'],
                                         hard_metrics['hard_avg_claims_retained'],
                                         hard_metrics['hard_precision'], 1 - alpha)

    # Soft evaluation (reference)
    soft_metrics = trainer.validate(dataset, test_idx, noise_dict, alpha, 0.5, device)

    if debugger:
        debugger.soft_validation_results(soft_metrics.coverage, soft_metrics.avg_claims,
                                         soft_metrics.loss)

    return model, {**soft_metrics.to_dict(), **hard_metrics}


def evaluate_hard_baseline(
    data_path: str,
    alpha: float = 0.03,
    score_type: str = "frequency-score",
    seed: int = 42,
    n_trials: int = 100,
    beta: float = 0.5
) -> Dict[str, float]:
    """Evaluate hard conformal baseline."""
    # Load data
    with open(data_path, "r") as f:
        data = json.load(f)
    questions = data.get("data", data) if isinstance(data, dict) else data

    # Create temporary dataset-like object
    class TempDataset:
        def __init__(self, questions):
            self.raw_data = {'data': questions}

    dataset = TempDataset(questions)

    # Random split and noise
    random.seed(seed)
    np.random.seed(seed)
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(questions))}

    # Run evaluation trials
    all_coverage, all_sizes, all_precision = [], [], []

    for _ in range(n_trials):
        indices = list(range(len(questions)))
        random.shuffle(indices)
        mid = len(indices) // 2
        cal_idx, pred_idx = indices[:mid], indices[mid:]

        evaluator = HardEvaluator(dataset, noise_dict, beta)
        metrics = evaluator.evaluate(cal_idx, pred_idx, alpha, model=None,
                                     score_type=score_type, n_trials=1)

        all_coverage.append(metrics['hard_coverage'])
        all_sizes.append(metrics['hard_avg_claims_retained'])
        all_precision.append(metrics['hard_precision'])

    return {
        'model_name': 'Hard Baseline',
        'alpha': alpha,
        'coverage': np.mean(all_coverage),
        'coverage_std': np.std(all_coverage),
        'avg_claims_retained': np.mean(all_sizes),
        'set_size_std': np.std(all_sizes),
        'precision': np.mean(all_precision),
        'precision_std': np.std(all_precision)
    }
