"""
Evaluation Metrics Dataclasses

Shared metric structures for calibration, prediction, and training evaluations.
These provide type-safe containers for aggregating results across datasets.
"""

from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class CalibrationMetrics:
    """Metrics for comparing hard vs soft calibration on a single example."""

    example_idx: int
    alpha: float
    hard_tau: float
    soft_tau: float
    n_claims: int
    n_true: int

    @property
    def abs_diff(self) -> float:
        """Absolute difference between hard and soft tau."""
        return abs(self.hard_tau - self.soft_tau)

    @property
    def rel_diff(self) -> float:
        """Relative difference (as fraction)."""
        if self.hard_tau == 0:
            return 0.0 if self.soft_tau == 0 else 1.0
        return abs(self.hard_tau - self.soft_tau) / abs(self.hard_tau)


@dataclass
class CalibrationResults:
    """Aggregated calibration results across dataset for one alpha."""

    alpha: float
    metrics: List[CalibrationMetrics] = field(default_factory=list)

    @property
    def mean_abs_diff(self) -> float:
        """Mean absolute difference."""
        return np.mean([m.abs_diff for m in self.metrics])

    @property
    def std_abs_diff(self) -> float:
        """Standard deviation of absolute difference."""
        return np.std([m.abs_diff for m in self.metrics])

    @property
    def mean_rel_diff(self) -> float:
        """Mean relative difference."""
        return np.mean([m.rel_diff for m in self.metrics])

    @property
    def std_rel_diff(self) -> float:
        """Standard deviation of relative difference."""
        return np.std([m.rel_diff for m in self.metrics])

    @property
    def median_rel_diff(self) -> float:
        """Median relative difference."""
        return np.median([m.rel_diff for m in self.metrics])

    @property
    def n_examples(self) -> int:
        """Number of examples."""
        return len(self.metrics)

    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            'alpha': self.alpha,
            'n_examples': self.n_examples,
            'mean_abs_diff': float(self.mean_abs_diff),
            'std_abs_diff': float(self.std_abs_diff),
            'mean_rel_diff': float(self.mean_rel_diff),
            'std_rel_diff': float(self.std_rel_diff),
            'median_rel_diff': float(self.median_rel_diff),
            'examples': [
                {
                    'idx': m.example_idx,
                    'hard_tau': m.hard_tau,
                    'soft_tau': m.soft_tau,
                    'abs_diff': m.abs_diff,
                    'rel_diff': m.rel_diff,
                    'n_claims': m.n_claims,
                    'n_true': m.n_true
                }
                for m in self.metrics
            ]
        }


@dataclass
class PredictionMetrics:
    """Metrics comparing soft vs hard prediction sets on a single example."""

    example_idx: int
    alpha: float
    tp: int = 0   # True positives: both include
    fp: int = 0   # False positives: soft includes, hard excludes
    fn: int = 0   # False negatives: hard includes, soft excludes
    tn: int = 0   # True negatives: both exclude

    @property
    def accuracy(self) -> float:
        """Overall agreement rate: (TP + TN) / total."""
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total > 0 else 0.0

    @property
    def precision(self) -> float:
        """Of soft's inclusions, how many match hard: TP / (TP + FP)."""
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        """Of hard's inclusions, how many soft matches: TP / (TP + FN)."""
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        """F1 score: harmonic mean of precision and recall."""
        p = self.precision
        r = self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def exact_match(self) -> bool:
        """Whether prediction sets match exactly."""
        return self.fp == 0 and self.fn == 0


@dataclass
class PredictionResults:
    """Aggregated prediction results across dataset for one alpha."""

    alpha: float
    metrics: List[PredictionMetrics] = field(default_factory=list)

    @property
    def mean_accuracy(self) -> float:
        """Mean accuracy across examples."""
        return np.mean([m.accuracy for m in self.metrics])

    @property
    def std_accuracy(self) -> float:
        """Standard deviation of accuracy."""
        return np.std([m.accuracy for m in self.metrics])

    @property
    def mean_precision(self) -> float:
        """Mean precision across examples."""
        return np.mean([m.precision for m in self.metrics])

    @property
    def mean_recall(self) -> float:
        """Mean recall across examples."""
        return np.mean([m.recall for m in self.metrics])

    @property
    def exact_match_rate(self) -> float:
        """Fraction of examples with exact match."""
        return sum(m.exact_match for m in self.metrics) / len(self.metrics)

    @property
    def total_tp(self) -> int:
        """Total true positives across all examples."""
        return sum(m.tp for m in self.metrics)

    @property
    def total_fp(self) -> int:
        """Total false positives across all examples."""
        return sum(m.fp for m in self.metrics)

    @property
    def total_fn(self) -> int:
        """Total false negatives across all examples."""
        return sum(m.fn for m in self.metrics)

    @property
    def total_tn(self) -> int:
        """Total true negatives across all examples."""
        return sum(m.tn for m in self.metrics)

    @property
    def n_examples(self) -> int:
        """Number of examples."""
        return len(self.metrics)

    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            'alpha': self.alpha,
            'n_examples': self.n_examples,
            'mean_accuracy': float(self.mean_accuracy),
            'std_accuracy': float(self.std_accuracy),
            'mean_precision': float(self.mean_precision),
            'mean_recall': float(self.mean_recall),
            'exact_match_rate': float(self.exact_match_rate),
            'total_tp': self.total_tp,
            'total_fp': self.total_fp,
            'total_fn': self.total_fn,
            'total_tn': self.total_tn,
            'examples': [
                {
                    'idx': m.example_idx,
                    'tp': m.tp,
                    'fp': m.fp,
                    'fn': m.fn,
                    'tn': m.tn,
                    'accuracy': m.accuracy,
                    'precision': m.precision,
                    'recall': m.recall,
                    'exact_match': m.exact_match
                }
                for m in self.metrics
            ]
        }


@dataclass
class TrainingMetrics:
    """Metrics for one training trial."""

    trial_idx: int
    alpha: float
    model_type: str  # 'learned' or 'baseline'
    coverage: float
    claims_retained: float
    precision: float


@dataclass
class TrainingResults:
    """Aggregated training results across trials for one alpha."""

    alpha: float
    learned_metrics: List[TrainingMetrics] = field(default_factory=list)
    baseline_metrics: List[TrainingMetrics] = field(default_factory=list)

    @property
    def learned_mean_claims(self) -> float:
        """Mean claims retained by learned model."""
        return np.mean([m.claims_retained for m in self.learned_metrics])

    @property
    def learned_std_claims(self) -> float:
        """Standard deviation of learned claims."""
        return np.std([m.claims_retained for m in self.learned_metrics])

    @property
    def learned_mean_coverage(self) -> float:
        """Mean coverage of learned model."""
        return np.mean([m.coverage for m in self.learned_metrics])

    @property
    def baseline_mean_claims(self) -> float:
        """Mean claims retained by baseline."""
        return np.mean([m.claims_retained for m in self.baseline_metrics])

    @property
    def baseline_std_claims(self) -> float:
        """Standard deviation of baseline claims."""
        return np.std([m.claims_retained for m in self.baseline_metrics])

    @property
    def baseline_mean_coverage(self) -> float:
        """Mean coverage of baseline."""
        return np.mean([m.coverage for m in self.baseline_metrics])

    @property
    def improvement_abs(self) -> float:
        """Absolute improvement in claims retained."""
        return self.learned_mean_claims - self.baseline_mean_claims

    @property
    def improvement_pct(self) -> float:
        """Percentage improvement over baseline."""
        if self.baseline_mean_claims == 0:
            return 0.0
        return (self.improvement_abs / self.baseline_mean_claims) * 100

    @property
    def n_trials(self) -> int:
        """Number of trials."""
        return len(self.learned_metrics)

    # Aliases for compatibility with aggregate scripts
    @property
    def avg_learned_coverage(self) -> float:
        """Alias for learned_mean_coverage."""
        return self.learned_mean_coverage

    @property
    def avg_learned_claims_retained(self) -> float:
        """Alias for learned_mean_claims."""
        return self.learned_mean_claims

    @property
    def avg_baseline_claims_retained(self) -> float:
        """Alias for baseline_mean_claims."""
        return self.baseline_mean_claims

    @property
    def avg_learned_precision(self) -> float:
        """Mean precision of learned model."""
        return np.mean([m.precision for m in self.learned_metrics])

    @property
    def avg_baseline_coverage(self) -> float:
        """Alias for baseline_mean_coverage."""
        return self.baseline_mean_coverage

    @property
    def avg_baseline_precision(self) -> float:
        """Mean precision of baseline."""
        return np.mean([m.precision for m in self.baseline_metrics])

    @property
    def avg_improvement(self) -> float:
        """Alias for improvement_abs."""
        return self.improvement_abs

    @property
    def avg_improvement_pct(self) -> float:
        """Alias for improvement_pct."""
        return self.improvement_pct

    @property
    def std_learned_claims_retained(self) -> float:
        """Alias for learned_std_claims."""
        return self.learned_std_claims

    @property
    def std_baseline_claims_retained(self) -> float:
        """Alias for baseline_std_claims."""
        return self.baseline_std_claims

    @property
    def std_improvement(self) -> float:
        """Standard deviation of improvement."""
        improvements = [
            l.claims_retained - b.claims_retained
            for l, b in zip(self.learned_metrics, self.baseline_metrics)
        ]
        return np.std(improvements)

    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            'alpha': self.alpha,
            'n_trials': self.n_trials,
            'learned': {
                'mean_claims': float(self.learned_mean_claims),
                'std_claims': float(self.learned_std_claims),
                'mean_coverage': float(self.learned_mean_coverage),
            },
            'baseline': {
                'mean_claims': float(self.baseline_mean_claims),
                'std_claims': float(self.baseline_std_claims),
                'mean_coverage': float(self.baseline_mean_coverage),
            },
            'improvement': {
                'absolute': float(self.improvement_abs),
                'percentage': float(self.improvement_pct)
            },
            'trials': {
                'learned': [
                    {
                        'trial': m.trial_idx,
                        'coverage': m.coverage,
                        'claims': m.claims_retained,
                        'precision': m.precision
                    }
                    for m in self.learned_metrics
                ],
                'baseline': [
                    {
                        'trial': m.trial_idx,
                        'coverage': m.coverage,
                        'claims': m.claims_retained,
                        'precision': m.precision
                    }
                    for m in self.baseline_metrics
                ]
            }
        }
