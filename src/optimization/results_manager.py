"""
Results Manager - Unified format for optimization and evaluation results.

This module provides a standard format for storing and loading evaluation metrics,
ensuring consistency between hyperparameter optimization and evaluation workflows.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class ModelMetrics:
    """Metrics for a single model (learned or baseline)."""
    coverage: float
    avg_claims_retained: float
    precision: float = 0.0
    marginal_coverage: float = 0.0
    method: str = "unknown"  # e.g., "fold_averaged_cv", "retrained", "single_trial"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelMetrics':
        return cls(**{k: v for k, v in data.items() if k in cls.__annotations__})


@dataclass
class AlphaResult:
    """Results for a single alpha level."""
    alpha: float
    target_coverage: float  # 1 - alpha
    learned: ModelMetrics
    baseline: ModelMetrics
    hyperparams: Dict[str, Any]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'alpha': self.alpha,
            'target_coverage': self.target_coverage,
            'learned': self.learned.to_dict(),
            'baseline': self.baseline.to_dict(),
            'hyperparams': self.hyperparams,
            'metadata': self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AlphaResult':
        return cls(
            alpha=data['alpha'],
            target_coverage=data['target_coverage'],
            learned=ModelMetrics.from_dict(data['learned']),
            baseline=ModelMetrics.from_dict(data['baseline']),
            hyperparams=data['hyperparams'],
            metadata=data['metadata']
        )


@dataclass
class StandardResults:
    """
    Standard format for evaluation results.

    Compatible with both optimization (fold-averaged CV) and evaluation (retrained).
    """
    results_by_alpha: Dict[float, AlphaResult]
    global_metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'results': {
                str(alpha): result.to_dict()
                for alpha, result in self.results_by_alpha.items()
            },
            'metadata': self.global_metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StandardResults':
        results_by_alpha = {
            float(alpha): AlphaResult.from_dict(result_data)
            for alpha, result_data in data['results'].items()
        }
        return cls(
            results_by_alpha=results_by_alpha,
            global_metadata=data['metadata']
        )


class ResultsManager:
    """Manager for saving and loading results in standard format."""

    @staticmethod
    def save(results: StandardResults, output_dir: Path, prefix: str = "results"):
        """
        Save results to output directory.

        Args:
            results: StandardResults object
            output_dir: Directory to save results
            prefix: Filename prefix (e.g., "results", "optimization")
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save main results
        results_path = output_dir / f"{prefix}.json"
        with open(results_path, 'w') as f:
            json.dump(results.to_dict(), f, indent=2)

        # Save hyperparams separately for easy reference
        hyperparams_path = output_dir / "hyperparams.json"
        hyperparams_by_alpha = {
            str(alpha): result.hyperparams
            for alpha, result in results.results_by_alpha.items()
        }
        with open(hyperparams_path, 'w') as f:
            json.dump(hyperparams_by_alpha, f, indent=2)

        # Save metadata
        metadata_path = output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(results.global_metadata, f, indent=2)

        print(f"✅ Results saved to {output_dir}/")
        print(f"   - {results_path.name}")
        print(f"   - {hyperparams_path.name}")
        print(f"   - {metadata_path.name}")

        return results_path

    @staticmethod
    def load(results_path: Path) -> StandardResults:
        """
        Load results from file.

        Args:
            results_path: Path to results.json file

        Returns:
            StandardResults object
        """
        results_path = Path(results_path)
        if not results_path.exists():
            raise FileNotFoundError(f"Results file not found: {results_path}")

        with open(results_path, 'r') as f:
            data = json.load(f)

        return StandardResults.from_dict(data)

    @staticmethod
    def create_from_optimization(
        optimization_results: Dict[float, Dict],
        dataset_path: str,
        config: Dict[str, Any]
    ) -> StandardResults:
        """
        Convert optimization results to StandardResults format.

        Args:
            optimization_results: Dict mapping alpha -> {best: {...}, baseline: {...}}
            dataset_path: Path to dataset used
            config: Optimization config dict

        Returns:
            StandardResults object
        """
        results_by_alpha = {}

        for alpha, alpha_data in optimization_results.items():
            best = alpha_data['best']
            baseline = alpha_data['baseline']

            # Extract hyperparams (remove metric fields)
            hyperparams = {
                k: v for k, v in best.items()
                if k not in ['hard_coverage', 'hard_avg_claims_retained', 'hard_precision',
                           'soft_coverage', 'soft_avg_claims_retained', 'n_folds', 'alpha']
            }

            learned_metrics = ModelMetrics(
                coverage=best.get('hard_coverage', 0.0),
                avg_claims_retained=best.get('hard_avg_claims_retained', 0.0),
                precision=best.get('hard_precision', 0.0),
                method='fold_averaged_cv'
            )

            baseline_metrics = ModelMetrics(
                coverage=baseline.get('coverage', 0.0),
                avg_claims_retained=baseline.get('avg_claims_retained', baseline.get('avg_claims', 0.0)),
                precision=baseline.get('precision', 0.0),
                method='fold_averaged_cv'
            )

            results_by_alpha[alpha] = AlphaResult(
                alpha=alpha,
                target_coverage=1.0 - alpha,
                learned=learned_metrics,
                baseline=baseline_metrics,
                hyperparams=hyperparams,
                metadata={
                    'n_folds': best.get('n_folds', config.get('n_folds', 1)),
                    'data_source': 'held_out_test_sets_per_fold'
                }
            )

        global_metadata = {
            'timestamp': datetime.now().isoformat(),
            'dataset': dataset_path,
            'source': 'hyperparameter_optimization',
            'n_folds': config.get('n_folds', 1),
            'alpha_margin': config.get('alpha_margin', 0.0),
            'alpha_margin_pct': config.get('alpha_margin_pct', 0.0),
            'evaluation_method': 'cross_validated_on_held_out_sets'
        }

        return StandardResults(
            results_by_alpha=results_by_alpha,
            global_metadata=global_metadata
        )

    @staticmethod
    def create_from_evaluation(
        evaluation_results: Dict[float, Any],
        dataset_path: str,
        config: Dict[str, Any]
    ) -> StandardResults:
        """
        Convert evaluation results to StandardResults format.

        Args:
            evaluation_results: Dict mapping alpha -> evaluation metrics
            dataset_path: Path to dataset used
            config: Evaluation config dict

        Returns:
            StandardResults object
        """
        results_by_alpha = {}

        for alpha, results in evaluation_results.items():
            # Extract learned and baseline metrics
            learned_metrics = ModelMetrics(
                coverage=results.learned_metrics.coverage,
                avg_claims_retained=results.learned_metrics.avg_claims,
                precision=results.learned_metrics.precision,
                method='retrained'
            )

            baseline_metrics = ModelMetrics(
                coverage=results.baseline_metrics.coverage,
                avg_claims_retained=results.baseline_metrics.avg_claims,
                precision=results.baseline_metrics.precision,
                method='retrained'
            )

            results_by_alpha[alpha] = AlphaResult(
                alpha=alpha,
                target_coverage=1.0 - alpha,
                learned=learned_metrics,
                baseline=baseline_metrics,
                hyperparams=config.get('hyperparams', {}).get(str(alpha), {}),
                metadata={
                    'n_trials': config.get('training', {}).get('n_trials', 1),
                    'data_source': 'full_dataset'
                }
            )

        global_metadata = {
            'timestamp': datetime.now().isoformat(),
            'dataset': dataset_path,
            'source': 'evaluation_retrained',
            'evaluation_method': 'retrained_on_full_dataset'
        }

        return StandardResults(
            results_by_alpha=results_by_alpha,
            global_metadata=global_metadata
        )
