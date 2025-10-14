"""
Ablation Study Runner

Supports three modes:
1. load_results: Load pre-computed optimization results (for learned models)
2. hard_baseline: Re-run hard conformal baseline with different features
3. standard_ml: Train standard ML models (XGBoost, Linear) with post-hoc conformal calibration
"""

import sys
import os
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.training import evaluate_hard_baseline
from src.results_manager import ResultsManager, ModelMetrics, StandardResults
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score


@dataclass
class AblationConfig:
    """Configuration for ablation study."""
    dataset_path: str
    alphas: List[float]
    n_folds: int
    base_seed: int
    baselines: Dict[str, Any]
    ablations: Dict[str, Any]
    output: Dict[str, Any]

    @classmethod
    def from_file(cls, config_path: str) -> "AblationConfig":
        """Load config from JSON file."""
        with open(config_path, 'r') as f:
            data = json.load(f)

        return cls(
            dataset_path=data["dataset_path"],
            alphas=data["alphas"],
            n_folds=data["n_folds"],
            base_seed=data["base_seed"],
            baselines=data["baselines"],
            ablations=data["ablations"],
            output=data["output"]
        )


class AblationRunner:
    """Runs ablation studies with three different modes."""

    def __init__(self, config: AblationConfig):
        self.config = config
        self.dataset = None
        self.results = {
            "baselines": {},
            "ablations": {}
        }

    def load_dataset(self):
        """Load dataset once for all variants."""
        print(f"\nLoading dataset: {self.config.dataset_path}")
        # Load with minimal features - we'll access raw data directly
        self.dataset = Reasoning_Graph_Dataset(
            path=self.config.dataset_path,
            use_cols=["frequency-score"]  # Placeholder, we'll use raw data
        )
        print(f"  Loaded {len(self.dataset)} examples")

    def load_results_variant(self, variant: Dict[str, Any]) -> Dict[float, ModelMetrics]:
        """Load pre-computed optimization results."""
        print(f"    Loading results from: {variant['results_path']}")

        with open(variant['results_path'], 'r') as f:
            data = json.load(f)

        # Check the format
        if 'results_by_alpha' in data:
            # StandardResults format
            results_by_alpha = data['results_by_alpha']
        elif 'results' in data:
            # Plot results format (from plot_results.py)
            results_by_alpha = data['results']
        else:
            # Try to parse as direct alpha keys
            results_by_alpha = {}
            for alpha_str, alpha_data in data.items():
                try:
                    alpha = float(alpha_str)
                    if alpha in self.config.alphas:
                        results_by_alpha[alpha_str] = alpha_data
                except (ValueError, KeyError):
                    continue

        variant_results = {}
        for alpha in self.config.alphas:
            alpha_str = str(alpha)
            if alpha_str in results_by_alpha:
                alpha_data = results_by_alpha[alpha_str]

                # Extract learned metrics
                if 'learned' in alpha_data:
                    learned = alpha_data['learned']
                elif 'best' in alpha_data:
                    learned = alpha_data['best']
                else:
                    print(f"      WARNING: No learned metrics found for alpha={alpha}")
                    continue

                variant_results[alpha] = ModelMetrics(
                    coverage=learned.get('coverage', 0.0),
                    avg_claims_retained=learned.get('avg_claims_retained', learned.get('avg_claims', 0.0)),
                    precision=learned.get('precision', 0.0),
                    marginal_coverage=learned.get('marginal_coverage', 0.0),
                    method="load_results"
                )

                print(f"      Alpha {alpha}: coverage={variant_results[alpha].coverage:.3f}, "
                      f"claims={variant_results[alpha].avg_claims_retained:.3f}")

        return variant_results

    def hard_baseline_variant(self, variant: Dict[str, Any]) -> Dict[float, ModelMetrics]:
        """Run hard conformal baseline."""
        print(f"    Running hard baseline with score_type={variant['score_type']}, "
              f"beta_mix={variant.get('beta_mix', 0.5)}")

        # Preprocess combined features if needed
        if variant['score_type'] == "frequency+risk":
            self._add_combined_scores_to_dataset(variant)
            score_type = "combined_score"
        else:
            score_type = variant['score_type']

        variant_results = {}

        for alpha in self.config.alphas:
            print(f"      Alpha {alpha}...")

            # Call evaluate_hard_baseline but it will reload from disk
            # So we need a different approach - just inline the evaluation
            results = self._evaluate_hard_baseline_from_memory(
                alpha=alpha,
                n_trials=100,
                score_type=score_type,
                beta=variant.get('beta_mix', 0.5)
            )

            variant_results[alpha] = ModelMetrics(
                coverage=results['coverage'],
                avg_claims_retained=results['avg_claims_retained'],
                precision=results.get('precision', 0.0),
                marginal_coverage=results.get('marginal_coverage', 0.0),
                method="hard_baseline"
            )

            print(f"        coverage={results['coverage']:.3f}, "
                  f"claims={results['avg_claims_retained']:.3f}")

        return variant_results

    def _add_combined_scores_to_dataset(self, variant: Dict[str, Any]):
        """Add combined score to in-memory dataset."""
        weights = variant.get('feature_weights', {})

        for idx in range(len(self.dataset)):
            for claim in self.dataset.raw_data['data'][idx]['claims']:
                combined = 0.0
                for feature, weight in weights.items():
                    # Handle both naming conventions
                    value = claim.get(feature, claim.get(feature.replace("-", "_"), 0.0))
                    combined += weight * float(value)
                claim['combined_score'] = combined

    def _evaluate_hard_baseline_from_memory(self, alpha: float, n_trials: int,
                                           score_type: str, beta: float) -> Dict[str, float]:
        """Evaluate hard baseline using in-memory dataset."""
        from src.hard_conformal_factuality.non_conformity import r_score, highest_risk_graph
        import random

        questions = self.dataset.raw_data['data']

        # Random noise
        random.seed(self.config.base_seed)
        np.random.seed(self.config.base_seed)
        noise_dict = {i: np.random.normal(0, 1) for i in range(len(questions))}

        # Run evaluation trials
        all_coverage, all_sizes, all_precision = [], [], []

        for _ in range(n_trials):
            indices = list(range(len(questions)))
            random.shuffle(indices)
            mid = len(indices) // 2
            cal_idx, pred_idx = indices[:mid], indices[mid:]

            # Create evaluator
            from src.training import HardEvaluator
            evaluator = HardEvaluator(self.dataset, noise_dict, beta)

            metrics = evaluator.evaluate(cal_idx, pred_idx, alpha, model=None,
                                        score_type=score_type, n_trials=1)

            all_coverage.append(metrics['hard_coverage'])
            all_sizes.append(metrics['hard_avg_claims_retained'])
            all_precision.append(metrics['hard_precision'])

        return {
            'coverage': np.mean(all_coverage),
            'avg_claims_retained': np.mean(all_sizes),
            'precision': np.mean(all_precision)
        }

    def standard_ml_variant(self, variant: Dict[str, Any]) -> Dict[float, ModelMetrics]:
        """Train standard ML model and apply post-hoc conformal calibration."""
        print(f"    Training {variant['model_type']} model...")
        print(f"      Features: {variant['feature_cols']}")
        print(f"      Objective: {variant['objective']}")

        variant_results = {}
        n_trials = variant.get('n_trials', 3)

        for alpha in self.config.alphas:
            print(f"      Alpha {alpha}...")

            all_coverage = []
            all_claims = []
            all_precision = []

            for trial in range(n_trials):
                # Random split
                np.random.seed(self.config.base_seed + trial)
                indices = np.random.permutation(len(self.dataset))

                n_train = int(0.4 * len(self.dataset))
                n_cal = int(0.3 * len(self.dataset))

                train_indices = indices[:n_train]
                cal_indices = indices[n_train:n_train+n_cal]
                test_indices = indices[n_train+n_cal:]

                # Train ML model
                X_train, y_train = self._extract_features_labels(train_indices, variant['feature_cols'])
                ml_model = self._train_ml_model(X_train, y_train, variant)

                # Apply conformal calibration
                self._inject_ml_scores(cal_indices, ml_model, variant['feature_cols'])
                self._inject_ml_scores(test_indices, ml_model, variant['feature_cols'])

                cal_data = [self.dataset.raw_data['data'][i] for i in cal_indices]
                test_data = [self.dataset.raw_data['data'][i] for i in test_indices]

                # Calibrate and evaluate (using hard conformal on ML scores)
                cal_scores = self._get_calibration_scores(cal_data)
                quantile = np.quantile(cal_scores, 1 - alpha)

                coverage, claims, precision = self._evaluate_conformal(test_data, quantile)

                all_coverage.append(coverage)
                all_claims.append(claims)
                all_precision.append(precision)

            variant_results[alpha] = ModelMetrics(
                coverage=np.mean(all_coverage),
                avg_claims_retained=np.mean(all_claims),
                precision=np.mean(all_precision),
                marginal_coverage=0.0,
                method="standard_ml"
            )

            print(f"        coverage={np.mean(all_coverage):.3f}, "
                  f"claims={np.mean(all_claims):.3f}")

        return variant_results

    def _extract_features_labels(self, indices: List[int], feature_cols: List[str]):
        """Extract features and labels from dataset."""
        X_list = []
        y_list = []

        for idx in indices:
            for claim in self.dataset.raw_data['data'][idx]['claims']:
                features = []
                for col in feature_cols:
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value))
                X_list.append(features)

                label = int(claim.get("manual_annotation", "0") == "1")
                y_list.append(label)

        return np.array(X_list), np.array(y_list)

    def _train_ml_model(self, X_train, y_train, variant):
        """Train ML model."""
        if variant['model_type'] == "xgboost":
            try:
                import xgboost as xgb
                model = xgb.XGBClassifier(
                    objective='binary:logistic',
                    max_depth=6,
                    learning_rate=0.1,
                    n_estimators=100,
                    random_state=42
                )
                model.fit(X_train, y_train)
                return model
            except ImportError:
                print("        WARNING: XGBoost not installed, falling back to logistic regression")

        # Linear/Logistic Regression
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        return model

    def _inject_ml_scores(self, indices: List[int], model, feature_cols: List[str]):
        """Inject ML scores into dataset."""
        for idx in indices:
            for claim in self.dataset.raw_data['data'][idx]['claims']:
                features = []
                for col in feature_cols:
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value))

                X = np.array([features])
                score = model.predict_proba(X)[0, 1]
                claim['ml_score'] = float(score)

    def _get_calibration_scores(self, cal_data: List[Dict]) -> np.ndarray:
        """Get non-conformity scores for calibration."""
        scores = []
        for example in cal_data:
            for claim in example['claims']:
                label = int(claim.get("manual_annotation", "0") == "1")
                ml_score = claim.get('ml_score', 0.5)
                # Non-conformity: higher score if incorrect
                nonconf = (1 - ml_score) if label == 1 else ml_score
                scores.append(nonconf)
        return np.array(scores)

    def _evaluate_conformal(self, test_data: List[Dict], quantile: float):
        """Evaluate conformal predictor."""
        coverage_list = []
        claims_list = []
        precision_list = []

        for example in test_data:
            prediction_set = []
            for i, claim in enumerate(example['claims']):
                ml_score = claim.get('ml_score', 0.5)
                label = int(claim.get("manual_annotation", "0") == "1")

                # Include in prediction set if conformity score <= quantile
                nonconf = 1 - ml_score  # Assume positive prediction
                if nonconf <= quantile:
                    prediction_set.append(i)

            # Coverage
            correct_claims = [i for i, claim in enumerate(example['claims'])
                            if claim.get("manual_annotation") == "1"]
            coverage = int(any(i in prediction_set for i in correct_claims))

            # Claims retained
            claims = len(prediction_set)

            # Precision
            if len(prediction_set) > 0:
                precision = sum(1 for i in prediction_set
                              if example['claims'][i].get("manual_annotation") == "1") / len(prediction_set)
            else:
                precision = 0.0

            coverage_list.append(coverage)
            claims_list.append(claims)
            precision_list.append(precision)

        return np.mean(coverage_list), np.mean(claims_list), np.mean(precision_list)

    def run_variant(self, variant: Dict[str, Any]) -> Dict[float, ModelMetrics]:
        """Run a single variant based on its mode."""
        mode = variant['mode']

        if mode == "load_results":
            return self.load_results_variant(variant)
        elif mode == "hard_baseline":
            return self.hard_baseline_variant(variant)
        elif mode == "standard_ml":
            return self.standard_ml_variant(variant)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def run_baselines(self):
        """Run baseline methods."""
        if not self.config.baselines.get("enabled", False):
            print("\nBaselines disabled, skipping...")
            return

        print("\n" + "="*80)
        print("BASELINES")
        print("="*80)
        print(f"Description: {self.config.baselines.get('description', '')}")

        variants = self.config.baselines["variants"]

        for variant in variants:
            print(f"\n--- {variant['name']} ---")
            print(f"  Description: {variant['description']}")
            print(f"  Mode: {variant['mode']}")

            variant_results = self.run_variant(variant)

            if variant_results:
                self.results["baselines"][variant["name"]] = variant_results

    def run_ablations(self):
        """Run ablation experiments."""
        if not self.config.ablations.get("enabled", False):
            print("\nAblations disabled, skipping...")
            return

        print("\n" + "="*80)
        print("ABLATIONS")
        print("="*80)
        print(f"Description: {self.config.ablations.get('description', '')}")

        variants = self.config.ablations["variants"]

        for variant in variants:
            print(f"\n--- {variant['name']} ---")
            print(f"  Description: {variant['description']}")
            print(f"  Mode: {variant['mode']}")

            variant_results = self.run_variant(variant)

            if variant_results:
                self.results["ablations"][variant["name"]] = variant_results

    def save_results(self):
        """Save ablation results to JSON."""
        output_dir = Path(self.config.output["results_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        # Convert ModelMetrics to dict for JSON serialization
        serializable_results = {}

        for result_type in ["baselines", "ablations"]:
            serializable_results[result_type] = {}
            for variant_name, variant_results in self.results[result_type].items():
                serializable_results[result_type][variant_name] = {
                    str(alpha): asdict(metrics)
                    for alpha, metrics in variant_results.items()
                }

        # Save results
        results_path = output_dir / "ablation_results.json"
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"\n✓ Saved ablation results to {results_path}")

        return results_path

    def run(self):
        """Run all ablation studies."""
        print("\n" + "="*80)
        print("ABLATION STUDY")
        print("="*80)
        print(f"Dataset: {self.config.dataset_path}")
        print(f"Alphas: {self.config.alphas}")
        print(f"N-folds: {self.config.n_folds}")

        # Load dataset
        self.load_dataset()

        # Run baselines and ablations
        self.run_baselines()
        self.run_ablations()

        # Save results
        results_path = self.save_results()

        print("\n" + "="*80)
        print("ABLATION STUDY COMPLETE")
        print("="*80)

        return results_path


def main():
    """Main entry point for ablation study."""
    import argparse

    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ablation_study.json",
        help="Path to ablation config file"
    )

    args = parser.parse_args()

    # Load config
    config = AblationConfig.from_file(args.config)

    # Run ablation study
    runner = AblationRunner(config)
    results_path = runner.run()

    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
