"""
Unified Evaluation Framework for Conformal Factuality

This module provides a unified framework for running all types of evaluations:
- Calibration comparison (hard vs soft tau thresholds)
- Prediction comparison (hard vs soft prediction sets)
- Training evaluation (learned vs baseline models)

Each evaluation can run in two modes:
- Single mode: Test on one example/trial for debugging
- Aggregate mode: Evaluate across full dataset with plots and metrics

Usage:
    from evaluation_framework import EvaluationRunner, ComparisonType, EvaluationMode

    runner = EvaluationRunner(ComparisonType.CALIBRATION, config)
    results = runner.run(EvaluationMode.SINGLE, dataset_idx=0, alpha=0.1)
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from enum import Enum
from pathlib import Path
from typing import Dict, List, Any, Callable, Optional

# Add parent directory for src imports
sys.path.append(str(Path(__file__).parent.parent))

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.debugger import EvaluationDebugger, FactualityDebugger
from src.models import ForwardScorer
from src.training import train_conformal_scorer, evaluate_hard_baseline

# Soft implementations
from src.differentiable_conformal_factuality import (
    compute_nonconformity_score as soft_nonconformity_score,
    predict as soft_predict
)

# Hard implementations
from src.hard_conformal_factuality.non_conformity import (
    r_score as hard_r_score,
    highest_risk_graph as hard_predict
)

# Add tests directory for evaluation imports
sys.path.append(str(Path(__file__).parent))
from evaluation_config import EvaluationConfig
from evaluation_metrics import (
    CalibrationMetrics, CalibrationResults,
    PredictionMetrics, PredictionResults,
    TrainingMetrics, TrainingResults
)


class ComparisonType(Enum):
    """Type of comparison to perform."""
    CALIBRATION = "calibration"
    PREDICTION = "prediction"
    TRAINING = "training"


class EvaluationMode(Enum):
    """Mode of evaluation."""
    SINGLE = "single"      # One example/trial
    AGGREGATE = "aggregate"  # Full dataset


# =============================================================================
# COMPARISON FUNCTIONS (moved from aggregate files)
# =============================================================================

def prepare_data_for_hard(x_soft, y_soft, dataset_idx, dataset):
    """Convert soft (tensor) data format back to hard (dict) format."""
    raw_question = dataset.raw_data['data'][dataset_idx]
    return raw_question


def compare_calibration_single(
    x: dict,
    y: torch.Tensor,
    dataset_idx: int,
    dataset: Reasoning_Graph_Dataset,
    alpha: float,
    hyperparams: dict,
    debugger: FactualityDebugger = None
) -> CalibrationMetrics:
    """Compare hard vs soft calibration for a single example."""
    C = hyperparams.get('C', 6.0)
    beta_mix = hyperparams.get('beta_mix', 0.5)
    temp = hyperparams.get('temp', 0.2)
    beta = hyperparams.get('beta', 8.0)
    gamma = hyperparams.get('gamma', 1.0)
    lambda_ = hyperparams.get('lambda_', 1.0)
    margin = hyperparams.get('margin', 20)
    noise_val = hyperparams.get('noise', 0.0)

    # Soft calibration
    scorer = ForwardScorer(feature_index=0)
    soft_tau = soft_nonconformity_score(
        x=x, y=y, noise_val=noise_val, scorer=scorer,
        C=C, beta_mix=beta_mix, margin=margin, temp=temp,
        beta=beta, gamma=gamma, lambda_=lambda_, debugger=debugger
    )

    # Hard calibration
    question_hard = prepare_data_for_hard(x, y, dataset_idx, dataset)
    hard_tau = hard_r_score(
        question=question_hard, noise=noise_val, method="simult",
        anno_type="graph", score_type="frequency-score",
        combine_w_graph_features=False, beta=beta_mix, mix_val=0, debug=False
    )

    return CalibrationMetrics(
        example_idx=dataset_idx, alpha=alpha,
        hard_tau=hard_tau,
        soft_tau=soft_tau.item() if torch.is_tensor(soft_tau) else soft_tau,
        n_claims=len(y), n_true=int(y.sum().item())
    )


def compare_prediction_single(
    x: dict,
    y: torch.Tensor,
    dataset_idx: int,
    dataset: Reasoning_Graph_Dataset,
    alpha: float,
    hyperparams: dict,
    prob_thresh: float = 0.5,
    debugger: FactualityDebugger = None
) -> PredictionMetrics:
    """Compare hard vs soft prediction for a single example."""
    C = hyperparams.get('C', 6.0)
    beta_mix = hyperparams.get('beta_mix', 0.5)
    temp = hyperparams.get('temp', 0.2)
    gamma = hyperparams.get('gamma', 1.0)
    noise_val = hyperparams.get('noise', 0.0)

    # Step 1: Hard calibration
    question_hard = prepare_data_for_hard(x, y, dataset_idx, dataset)
    hard_tau = hard_r_score(
        question=question_hard, noise=noise_val, method="simult",
        anno_type="graph", score_type="frequency-score",
        combine_w_graph_features=False, beta=beta_mix, mix_val=0, debug=False
    )

    # Step 2: Hard prediction
    hard_pred_indices = hard_predict(
        tau=hard_tau, noise=noise_val, question=question_hard,
        method="simult", beta=beta_mix, score_type="frequency-score",
        combine_w_graph_features=False, mix_val=0
    )
    n_claims = len(question_hard["claims"])
    hard_pred_set = [1 if i in hard_pred_indices else 0 for i in range(n_claims)]

    # Step 3: Soft prediction
    scorer = ForwardScorer(feature_index=0)
    soft_probs_list = soft_predict(
        X=[x], noise=[noise_val], scorer=scorer,
        tau_tilde=torch.tensor(hard_tau, dtype=torch.float32),
        C=C, beta_mix=beta_mix, temp=temp, gamma=gamma, debugger=debugger
    )
    soft_probs = soft_probs_list[0]
    soft_pred_set = (soft_probs >= prob_thresh).long()

    # Step 4: Compute metrics
    metrics = PredictionMetrics(example_idx=dataset_idx, alpha=alpha)
    soft_np = soft_pred_set.cpu().numpy() if torch.is_tensor(soft_pred_set) else np.array(soft_pred_set)
    hard_np = np.array(hard_pred_set)

    for soft_val, hard_val in zip(soft_np, hard_np):
        if soft_val == 1 and hard_val == 1:
            metrics.tp += 1
        elif soft_val == 1 and hard_val == 0:
            metrics.fp += 1
        elif soft_val == 0 and hard_val == 1:
            metrics.fn += 1
        else:
            metrics.tn += 1

    return metrics


def train_and_evaluate_single(
    data_path: str,
    alpha: float,
    hyperparams: dict,
    training_config: dict,
    seed: int = 42,
    verbose: bool = False,
    use_cols: list = None
) -> tuple[TrainingMetrics, TrainingMetrics]:
    """Train a conformal scorer and evaluate against baseline (single trial)."""
    # Train learned model
    model, train_metrics = train_conformal_scorer(
        data_path=data_path, hyperparams=hyperparams,
        n_epochs=training_config['n_epochs'],
        lr=training_config['learning_rate'], alpha=alpha, seed=seed,
        cal_ratio=training_config.get('cal_ratio', 0.5),
        train_ratio=training_config.get('train_ratio', 0.7),
        val_ratio=training_config.get('val_ratio', 0.15),
        verbose=verbose, use_cols=use_cols
    )

    # Evaluate baseline
    baseline_results = evaluate_hard_baseline(
        data_path=data_path, alpha=alpha, score_type='frequency-score',
        seed=seed, n_trials=100, beta=hyperparams['beta']
    )

    learned_metrics = TrainingMetrics(
        trial_idx=0, alpha=alpha, model_type='learned',
        coverage=train_metrics['hard_coverage'],
        claims_retained=train_metrics['hard_avg_claims_retained'],
        precision=train_metrics['hard_precision']
    )

    baseline_metrics = TrainingMetrics(
        trial_idx=0, alpha=alpha, model_type='baseline',
        coverage=baseline_results['coverage'],
        claims_retained=baseline_results['avg_claims_retained'],
        precision=baseline_results['precision']
    )

    return learned_metrics, baseline_metrics


FEATURE_COLS = [
    "frequency-score", "claim_index", "relevance_to_prompt",
    "supported_by_context", "coherence_with_ancestors",
    "arithmetic_validity", "unit_consistency", "table_grounding",
    "overall_risk", "numeral_grounding_ambiguity", "forbidden_op_flag",
    "div_by_zero_flag", "percent_format_mismatch", "unit_conversion_count",
    "contradiction_adjacent_count", "self_consistency_frequency",
    "question_is_ambiguous"
]


# =============================================================================
# EVALUATION RUNNER
# =============================================================================

class EvaluationRunner:
    """Unified framework for running conformal factuality evaluations."""

    def __init__(self, comparison_type: ComparisonType, config: EvaluationConfig):
        """
        Initialize the evaluation runner.

        Args:
            comparison_type: Type of comparison (calibration, prediction, training)
            config: Configuration object with dataset, hyperparams, etc.
        """
        self.type = comparison_type
        self.config = config
        self.comparison_fn = self._get_comparison_function()
        self.plots_dir = config.plots_dir / comparison_type.value

    def run(self, mode: EvaluationMode, **kwargs) -> Any:
        """
        Main entry point - delegates to single or aggregate mode.

        Args:
            mode: SINGLE or AGGREGATE
            **kwargs: Mode-specific arguments

        Returns:
            Metrics object (single mode) or results dict (aggregate mode)
        """
        if mode == EvaluationMode.SINGLE:
            return self.run_single(**kwargs)
        else:
            return self.run_aggregate(**kwargs)

    def run_single(
        self,
        dataset_path: str,
        dataset_idx: int,
        alpha: float,
        hyperparams: dict,
        debugger: Optional[FactualityDebugger] = None,
        **kwargs
    ) -> Any:
        """
        Run comparison on a single example/trial.

        Args:
            dataset_path: Path to dataset
            dataset_idx: Index of example (ignored for training)
            alpha: Miscoverage level
            hyperparams: Hyperparameters dict
            debugger: Optional debugger for soft implementation
            **kwargs: Type-specific arguments

        Returns:
            Metrics object for the single example/trial
        """
        if self.type == ComparisonType.TRAINING:
            # Training doesn't use dataset indexing
            return self._run_single_training(
                dataset_path, alpha, hyperparams, **kwargs
            )
        else:
            # Calibration and prediction use dataset examples
            return self._run_single_comparison(
                dataset_path, dataset_idx, alpha, hyperparams, debugger, **kwargs
            )

    def _run_single_comparison(
        self,
        dataset_path: str,
        dataset_idx: int,
        alpha: float,
        hyperparams: dict,
        debugger: Optional[FactualityDebugger],
        **kwargs
    ):
        """Run single comparison for calibration or prediction."""
        # Load dataset
        use_cols = ["frequency-score"]
        dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)

        if dataset_idx >= len(dataset):
            raise ValueError(f"Index {dataset_idx} out of range (dataset has {len(dataset)} examples)")

        x, y = dataset[dataset_idx]

        # Call appropriate comparison function
        if self.type == ComparisonType.CALIBRATION:
            return compare_calibration_single(
                x=x, y=y, dataset_idx=dataset_idx, dataset=dataset,
                alpha=alpha, hyperparams=hyperparams, debugger=debugger
            )
        else:  # PREDICTION
            prob_thresh = kwargs.get('prob_thresh', 0.5)
            return compare_prediction_single(
                x=x, y=y, dataset_idx=dataset_idx, dataset=dataset,
                alpha=alpha, hyperparams=hyperparams,
                prob_thresh=prob_thresh, debugger=debugger
            )

    def _run_single_training(
        self,
        dataset_path: str,
        alpha: float,
        hyperparams: dict,
        **kwargs
    ):
        """Run single training trial."""
        training_config = kwargs.get('training_config', {})
        seed = kwargs.get('seed', 42)
        verbose = kwargs.get('verbose', False)

        return train_and_evaluate_single(
            data_path=dataset_path, alpha=alpha,
            hyperparams=hyperparams, training_config=training_config,
            seed=seed, verbose=verbose, use_cols=FEATURE_COLS
        )

    def run_aggregate(
        self,
        dataset_path: str,
        alphas: List[float],
        hyperparams: dict = None,
        debugger: Optional[EvaluationDebugger] = None,
        **kwargs
    ) -> Dict[float, Any]:
        """
        Run comparison across full dataset for multiple alphas.

        Args:
            dataset_path: Path to dataset
            alphas: List of alpha values to evaluate
            hyperparams: Hyperparameters dict (if None, uses config per-alpha hyperparams)
            debugger: Optional debugger for progress tracking
            **kwargs: Type-specific arguments

        Returns:
            Dictionary mapping alpha -> Results object
        """
        if self.type == ComparisonType.TRAINING:
            return self._run_aggregate_training(
                dataset_path, alphas, hyperparams, debugger, **kwargs
            )
        else:
            return self._run_aggregate_comparison(
                dataset_path, alphas, hyperparams, debugger, **kwargs
            )

    def _run_aggregate_comparison(
        self,
        dataset_path: str,
        alphas: List[float],
        hyperparams: dict,
        debugger: Optional[EvaluationDebugger],
        **kwargs
    ):
        """Run aggregate comparison for calibration or prediction."""
        use_cols = ["frequency-score"]
        dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)

        if debugger:
            if self.type == ComparisonType.CALIBRATION:
                debugger.calibration_dataset_start(len(dataset), alphas)
            else:
                debugger.prediction_dataset_start(len(dataset), alphas)

        results_by_alpha = {}

        for alpha in alphas:
            # Get alpha-specific hyperparams if available
            if hyperparams is None:
                alpha_hyperparams = self.config.get_hyperparams(alpha=alpha)
            else:
                alpha_hyperparams = hyperparams

            if debugger:
                if self.type == ComparisonType.CALIBRATION:
                    debugger.calibration_alpha_start(alpha, len(dataset))
                else:
                    debugger.prediction_alpha_start(alpha, len(dataset))

            # Create appropriate results container
            if self.type == ComparisonType.CALIBRATION:
                alpha_results = CalibrationResults(alpha=alpha)
            else:
                alpha_results = PredictionResults(alpha=alpha)

            for idx in range(len(dataset)):
                x, y = dataset[idx]

                # Skip examples with all true or all false
                if y.sum() == 0 or y.sum() == len(y):
                    continue

                try:
                    if self.type == ComparisonType.CALIBRATION:
                        metrics = compare_calibration_single(
                            x=x, y=y, dataset_idx=idx, dataset=dataset,
                            alpha=alpha, hyperparams=alpha_hyperparams
                        )
                        alpha_results.metrics.append(metrics)

                        if debugger:
                            debugger.calibration_example_progress(
                                idx, len(dataset), metrics.hard_tau,
                                metrics.soft_tau, metrics.rel_diff
                            )
                    else:  # PREDICTION
                        prob_thresh = kwargs.get('prob_thresh', 0.5)
                        metrics = compare_prediction_single(
                            x=x, y=y, dataset_idx=idx, dataset=dataset,
                            alpha=alpha, hyperparams=alpha_hyperparams,
                            prob_thresh=prob_thresh
                        )
                        alpha_results.metrics.append(metrics)

                        if debugger:
                            debugger.prediction_example_progress(
                                idx, len(dataset), metrics.accuracy,
                                metrics.exact_match
                            )
                except Exception as e:
                    print(f"Warning: Failed to process example {idx}: {e}")
                    continue

            results_by_alpha[alpha] = alpha_results

            # Print alpha summary
            if debugger:
                if self.type == ComparisonType.CALIBRATION:
                    debugger.calibration_alpha_summary(
                        alpha, alpha_results.mean_rel_diff,
                        alpha_results.std_rel_diff, alpha_results.median_rel_diff,
                        len(alpha_results.metrics)
                    )
                else:
                    debugger.prediction_alpha_summary(
                        alpha, alpha_results.mean_accuracy,
                        alpha_results.mean_precision, alpha_results.mean_recall,
                        alpha_results.exact_match_rate, len(alpha_results.metrics)
                    )

        if debugger:
            if self.type == ComparisonType.CALIBRATION:
                debugger.calibration_evaluation_complete(len(alphas))
            else:
                debugger.prediction_evaluation_complete(len(alphas))

        return results_by_alpha

    def _run_aggregate_training(
        self,
        dataset_path: str,
        alphas: List[float],
        hyperparams: dict,
        debugger: Optional[EvaluationDebugger],
        **kwargs
    ):
        """Run aggregate training evaluation."""
        training_config = kwargs.get('training_config', {})
        n_trials = training_config.get('n_trials', 100)

        if debugger:
            debugger.training_dataset_start(n_trials, alphas)

        results_by_alpha = {}

        for alpha in alphas:
            # Get alpha-specific hyperparams if available
            if hyperparams is None:
                alpha_hyperparams = self.config.get_hyperparams(alpha=alpha)
            else:
                alpha_hyperparams = hyperparams

            # Merge per-alpha training params into training_config
            # Per-alpha lr, cal_ratio, train_ratio, val_ratio override training_config
            alpha_training_config = training_config.copy()
            if 'lr' in alpha_hyperparams:
                alpha_training_config['learning_rate'] = alpha_hyperparams['lr']
            if 'cal_ratio' in alpha_hyperparams:
                alpha_training_config['cal_ratio'] = alpha_hyperparams['cal_ratio']
            if 'train_ratio' in alpha_hyperparams:
                alpha_training_config['train_ratio'] = alpha_hyperparams['train_ratio']
            if 'val_ratio' in alpha_hyperparams:
                alpha_training_config['val_ratio'] = alpha_hyperparams['val_ratio']

            if debugger:
                debugger.training_alpha_start(alpha, n_trials)

            alpha_results = TrainingResults(alpha=alpha)

            # Use base_seed from training config if available, otherwise default to 42
            base_seed = alpha_training_config.get('base_seed', 42)

            for trial_idx in range(n_trials):
                seed = base_seed + trial_idx

                try:
                    learned_metrics, baseline_metrics = train_and_evaluate_single(
                        data_path=dataset_path, alpha=alpha,
                        hyperparams=alpha_hyperparams, training_config=alpha_training_config,
                        seed=seed, verbose=False, use_cols=FEATURE_COLS
                    )

                    learned_metrics.trial_idx = trial_idx
                    baseline_metrics.trial_idx = trial_idx

                    alpha_results.learned_metrics.append(learned_metrics)
                    alpha_results.baseline_metrics.append(baseline_metrics)

                    if debugger:
                        improvement = learned_metrics.claims_retained - baseline_metrics.claims_retained
                        debugger.training_trial_progress(
                            trial_idx, n_trials, learned_metrics.coverage,
                            learned_metrics.claims_retained,
                            baseline_metrics.claims_retained, improvement
                        )
                except Exception as e:
                    print(f"  WARNING: Trial {trial_idx} failed with error: {e}")
                    continue

            results_by_alpha[alpha] = alpha_results

            if debugger:
                debugger.training_alpha_summary(
                    alpha, len(alpha_results.learned_metrics),
                    alpha_results.avg_learned_coverage,
                    alpha_results.avg_learned_claims_retained,
                    alpha_results.avg_baseline_claims_retained,
                    alpha_results.avg_improvement
                )

        if debugger:
            debugger.training_evaluation_complete(len(alphas))

        return results_by_alpha

    def _get_comparison_function(self) -> Callable:
        """Get the appropriate comparison function for this evaluation type."""
        return {
            ComparisonType.CALIBRATION: compare_calibration_single,
            ComparisonType.PREDICTION: compare_prediction_single,
            ComparisonType.TRAINING: train_and_evaluate_single
        }[self.type]

    def generate_plots(self, results_by_alpha: Dict[float, Any]):
        """Generate plots for aggregate results."""
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        if self.type == ComparisonType.CALIBRATION:
            self._plot_calibration(results_by_alpha)
        elif self.type == ComparisonType.PREDICTION:
            self._plot_prediction(results_by_alpha)
        else:
            self._plot_training(results_by_alpha)

    def _plot_calibration(self, results_by_alpha: Dict[float, CalibrationResults]):
        """Generate calibration comparison plots."""
        alphas = sorted(results_by_alpha.keys())
        mean_errors = [results_by_alpha[a].mean_rel_diff for a in alphas]
        median_errors = [results_by_alpha[a].median_rel_diff for a in alphas]

        # Plot 1: Error vs Alpha
        plt.figure(figsize=(10, 6))
        plt.plot(alphas, mean_errors, 'o-', label='Mean Relative Error', linewidth=2, markersize=8)
        plt.plot(alphas, median_errors, 's--', label='Median Relative Error', linewidth=2, markersize=8)
        plt.xlabel('Alpha (Miscoverage Level)', fontsize=12)
        plt.ylabel('Relative Error', fontsize=12)
        plt.title('Calibration: Hard vs Soft Agreement', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'calibration_error_vs_alpha.png', dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\n✓ Generated calibration plots in {self.plots_dir}/")

    def _plot_prediction(self, results_by_alpha: Dict[float, PredictionResults]):
        """Generate prediction comparison plots."""
        alphas = sorted(results_by_alpha.keys())
        accuracies = [results_by_alpha[a].mean_accuracy for a in alphas]
        precisions = [results_by_alpha[a].mean_precision for a in alphas]
        recalls = [results_by_alpha[a].mean_recall for a in alphas]
        exact_match_rates = [results_by_alpha[a].exact_match_rate for a in alphas]

        # Plot 1: Agreement metrics vs Alpha
        plt.figure(figsize=(10, 6))
        plt.plot(alphas, accuracies, 'o-', label='Accuracy', linewidth=2, markersize=8)
        plt.plot(alphas, precisions, 's--', label='Precision', linewidth=2, markersize=8)
        plt.plot(alphas, recalls, '^:', label='Recall', linewidth=2, markersize=8)
        plt.xlabel('Alpha (Miscoverage Level)', fontsize=12)
        plt.ylabel('Agreement Metric', fontsize=12)
        plt.title('Prediction: Hard vs Soft Agreement', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'prediction_agreement_vs_alpha.png', dpi=150, bbox_inches='tight')
        plt.close()

        # Plot 2: Exact match rate
        plt.figure(figsize=(10, 6))
        plt.plot(alphas, exact_match_rates, 'o-', linewidth=2, markersize=8, color='green')
        plt.xlabel('Alpha (Miscoverage Level)', fontsize=12)
        plt.ylabel('Exact Match Rate', fontsize=12)
        plt.title('Prediction: Exact Match Rate', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'prediction_exact_match_vs_alpha.png', dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\n✓ Generated prediction plots in {self.plots_dir}/")

    def _plot_training(self, results_by_alpha: Dict[float, TrainingResults]):
        """Generate training evaluation plots."""
        alphas = sorted(results_by_alpha.keys())
        learned_claims = [results_by_alpha[a].avg_learned_claims_retained for a in alphas]
        baseline_claims = [results_by_alpha[a].avg_baseline_claims_retained for a in alphas]
        learned_coverage = [results_by_alpha[a].avg_learned_coverage for a in alphas]
        baseline_coverage = [results_by_alpha[a].avg_baseline_coverage for a in alphas]

        # Plot 1: Claims retained vs Alpha
        plt.figure(figsize=(10, 6))
        plt.plot(alphas, learned_claims, 'o-', label='Learned Model', linewidth=2, markersize=8)
        plt.plot(alphas, baseline_claims, 's--', label='Baseline', linewidth=2, markersize=8)
        plt.xlabel('Alpha (Miscoverage Level)', fontsize=12)
        plt.ylabel('Avg Claims Retained', fontsize=12)
        plt.title('Training: Learned vs Baseline', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'training_claims_retained_vs_alpha.png', dpi=150, bbox_inches='tight')
        plt.close()

        # Plot 2: Coverage validation
        plt.figure(figsize=(10, 6))
        target_coverage = [1 - a for a in alphas]
        plt.plot(alphas, learned_coverage, 'o-', label='Learned Coverage', linewidth=2, markersize=8, color='C0')
        plt.plot(alphas, baseline_coverage, 's--', label='Baseline Coverage', linewidth=2, markersize=8, color='C1')
        plt.plot(alphas, target_coverage, 'k--', label='Target Coverage (1-α)', linewidth=2)
        plt.xlabel('Alpha (Miscoverage Level)', fontsize=12)
        plt.ylabel('Coverage', fontsize=12)
        plt.title('Training: Coverage Validation', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'training_coverage_validation.png', dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\n✓ Generated training plots in {self.plots_dir}/")

    def export_metrics(self, results_by_alpha: Dict[float, Any]):
        """Export metrics to JSON file."""
        output_file = self.plots_dir / f'{self.type.value}_metrics.json'

        metrics_dict = {}
        for alpha, results in sorted(results_by_alpha.items()):
            metrics_dict[f"alpha_{alpha}"] = results.to_dict()

        with open(output_file, 'w') as f:
            json.dump(metrics_dict, f, indent=2)

        print(f"✓ Saved metrics to {output_file}")
