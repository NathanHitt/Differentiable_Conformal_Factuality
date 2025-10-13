"""
Unified Hyperparameter Optimization Framework

This module provides a clean, unified framework for hyperparameter search
that reuses existing training infrastructure and follows the same design
patterns as the evaluation framework.

Usage:
    from optimization_config import SearchConfig
    from optimization_framework import HyperparamSearch

    config = SearchConfig.from_json('configs/hyperparam_search.json')
    search = HyperparamSearch(config)
    results = search.run_alpha_sweep()
    search.save_results()
"""

import os
import sys
import json
import itertools
import traceback
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from joblib import Parallel, delayed

from .results_manager import ResultsManager

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
from src.optimization_config import SearchConfig
from src.training import train_conformal_scorer, evaluate_hard_baseline


class HyperparamSearch:
    """
    Unified hyperparameter search framework.

    This class manages the entire hyperparameter search process:
    - Generating hyperparameter combinations
    - Running trials (sequential or parallel)
    - Finding best models per alpha
    - Evaluating baselines
    - Saving results
    """

    def __init__(self, config: SearchConfig):
        """
        Initialize the hyperparameter search.

        Args:
            config: SearchConfig instance with all search parameters
        """
        self.config = config
        self.all_results = []
        self.best_models = []
        self.baseline_results = []
        self.trained_models = []

    def _generate_combinations(self) -> List[Dict[str, Any]]:
        """
        Generate all hyperparameter combinations from search space.

        Returns:
            List of parameter dictionaries to try
        """
        keys, values = zip(*self.config.search_space.items())
        combinations = []

        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            combinations.append(params)

        return combinations

    def _build_hyperparams(self, search_params: Dict) -> Dict:
        """
        Build full hyperparameters dict from search params.

        Args:
            search_params: Parameters from search space

        Returns:
            Full hyperparameters dict for training
        """
        hyperparams = self.config.base_hyperparams.copy()

        # Add model hyperparameters from search
        for key in ['temp', 'beta', 'gamma', 'lambda_']:
            if key in search_params:
                hyperparams[key] = search_params[key]

        return hyperparams

    def _build_training_config(self, search_params: Dict, alpha: float) -> Dict:
        """
        Build training configuration from search params.

        Args:
            search_params: Parameters from search space
            alpha: Current alpha level (nominal target)

        Returns:
            Training configuration dict
        """
        training_config = self.config.training_config.copy()

        # Add training hyperparameters from search
        for key in ['lr', 'cal_ratio', 'train_ratio', 'val_ratio']:
            if key in search_params:
                training_config[key] = search_params[key]

        # Set alpha with conservative margin
        # Train at a more conservative alpha to improve generalization
        if self.config.alpha_margin_pct > 0:
            # Percentage-based margin: alpha * (1 - pct)
            conservative_alpha = max(0.001, alpha * (1.0 - self.config.alpha_margin_pct))
        else:
            # Absolute margin: alpha - margin
            conservative_alpha = max(0.001, alpha - self.config.alpha_margin)
        training_config['alpha'] = conservative_alpha

        return training_config

    def run_single_trial(
        self,
        search_params: Dict,
        alpha: float,
        return_model: bool = False,
        seed: int = None
    ) -> Optional[Tuple[Dict, Optional[Any]]]:
        """
        Run a single training trial with given hyperparameters.

        This method REUSES the existing train_conformal_scorer() function,
        avoiding code duplication.

        Args:
            search_params: Parameters from search space
            alpha: Current alpha level
            return_model: Whether to return the trained model
            seed: Random seed (if None, uses config.base_seed)

        Returns:
            Tuple of (results_dict, model) or None if trial failed
        """
        try:
            # Build hyperparams and config from search params
            hyperparams = self._build_hyperparams(search_params)
            training_config = self._build_training_config(search_params, alpha)

            # Override seed if provided
            if seed is not None:
                training_config['seed'] = seed

            # REUSE existing training function
            model, metrics = train_conformal_scorer(
                data_path=self.config.dataset_path,
                hyperparams=hyperparams,
                use_cols=self.config.feature_cols,
                verbose=False,
                **training_config
            )

            # Combine search params with metrics
            results = {**search_params, **metrics, 'alpha': alpha}

            if return_model:
                return (results, model)
            else:
                return (results, None)

        except Exception as e:
            # Log error to stderr for debugging
            print("\n" + "=" * 70, file=sys.stderr, flush=True)
            print(f"[ERROR] Trial failed!", file=sys.stderr, flush=True)
            print(f"Alpha: {alpha}", file=sys.stderr, flush=True)
            print(f"Params: {search_params}", file=sys.stderr, flush=True)
            print(f"Exception: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            print("=" * 70 + "\n", file=sys.stderr, flush=True)
            sys.stderr.flush()
            return None

    def run_multifold_trial(
        self,
        search_params: Dict,
        alpha: float,
        return_model: bool = False
    ) -> Optional[Tuple[Dict, Optional[Any]]]:
        """
        Run a trial across multiple folds and average the results.

        For each fold, uses a different seed (base_seed + fold_idx) to create
        different train/cal/test splits. Results are averaged across folds.

        Args:
            search_params: Parameters from search space
            alpha: Current alpha level
            return_model: Whether to return the trained model (returns best fold's model)

        Returns:
            Tuple of (aggregated_results_dict, best_model) or None if all folds failed
        """
        fold_results = []
        fold_models = []

        for fold_idx in range(self.config.n_folds):
            seed = self.config.base_seed + fold_idx

            trial_result = self.run_single_trial(
                search_params, alpha,
                return_model=return_model,
                seed=seed
            )

            if trial_result is not None:
                result, model = trial_result
                fold_results.append(result)
                if model is not None:
                    fold_models.append((fold_idx, model))

        # If all folds failed, return None
        if not fold_results:
            return None

        # Aggregate metrics across folds
        metric_keys = ['hard_coverage', 'hard_avg_claims_retained',
                       'hard_precision', 'soft_coverage', 'soft_avg_claims_retained']

        aggregated = {**search_params, 'alpha': alpha, 'n_folds': len(fold_results)}

        for key in metric_keys:
            values = [r[key] for r in fold_results if key in r]
            if values:
                aggregated[f'{key}_mean'] = np.mean(values)
                aggregated[f'{key}_std'] = np.std(values)
                # Keep old key names for backward compatibility
                aggregated[key] = np.mean(values)

        # Select best model (from fold with highest claims_retained)
        best_model = None
        if fold_models and return_model:
            best_fold_idx = max(fold_models,
                               key=lambda x: fold_results[x[0]]['hard_avg_claims_retained'])[0]
            best_model = fold_models[best_fold_idx][1]

        return (aggregated, best_model)

    def _run_trials_sequential(
        self,
        combinations: List[Dict],
        alpha: float
    ) -> Tuple[List[Dict], Dict]:
        """
        Run trials sequentially (single worker).

        Args:
            combinations: List of hyperparameter combinations
            alpha: Current alpha level

        Returns:
            Tuple of (results_list, models_dict)
        """
        results = []
        models = {}

        # Choose trial method based on n_folds
        trial_fn = (self.run_multifold_trial if self.config.n_folds > 1
                    else self.run_single_trial)

        desc = f"α={alpha} ({'folds' if self.config.n_folds > 1 else '1x'})"

        for params in tqdm(combinations, desc=desc, ncols=100):
            trial_result = trial_fn(
                params, alpha, return_model=self.config.save_models
            )

            if trial_result is not None:
                result, model = trial_result
                results.append(result)

                if model is not None:
                    model_key = self._make_model_key(params)
                    models[model_key] = model

        return results, models

    def _run_trials_parallel(
        self,
        combinations: List[Dict],
        alpha: float
    ) -> List[Dict]:
        """
        Run trials in parallel (multiple workers).

        Args:
            combinations: List of hyperparameter combinations
            alpha: Current alpha level

        Returns:
            List of results dicts
        """
        # Choose trial method based on n_folds
        trial_fn = (self.run_multifold_trial if self.config.n_folds > 1
                    else self.run_single_trial)

        desc = f"α={alpha} ({self.config.n_folds}x)" if self.config.n_folds > 1 else f"α={alpha}"

        results = Parallel(n_jobs=self.config.n_workers, verbose=0)(
            delayed(trial_fn)(params, alpha, return_model=False)
            for params in tqdm(combinations, desc=desc, ncols=100)
        )

        # Filter out failed trials (None results)
        return [r for r, _ in results if r is not None]

    def _make_model_key(self, params: Dict) -> str:
        """Create unique key for model configuration."""
        return (f"temp{params.get('temp', 0)}_beta{params.get('beta', 0)}_"
                f"gamma{params.get('gamma', 0)}_lambda{params.get('lambda_', 0)}_"
                f"lr{params.get('lr', 0)}_cal{params.get('cal_ratio', 0)}_"
                f"train{params.get('train_ratio', 0)}_val{params.get('val_ratio', 0)}")

    def find_best_model(
        self,
        results: List[Dict],
        target_coverage: float
    ) -> Optional[Dict]:
        """
        Find best model from results, prioritizing coverage then claims retained.

        Models were trained with conservative alpha (alpha - alpha_margin), so we
        evaluate them against the nominal target coverage.

        Args:
            results: List of result dictionaries
            target_coverage: Target coverage level (1 - alpha, nominal)

        Returns:
            Best model dict or None if no results
        """
        if not results:
            return None

        df = pd.DataFrame(results)

        # Filter for models that meet nominal coverage requirement
        # (models were already trained conservatively with alpha - alpha_margin)
        valid = df[df['hard_coverage'] >= target_coverage].copy()

        if len(valid) == 0:
            # No models met target - use best available
            best = df.sort_values('hard_coverage', ascending=False).iloc[0].to_dict()
            print(f"  ⚠️  No models met HARD coverage ≥ {target_coverage:.3f}")
            print(f"      Using best available: coverage={best['hard_coverage']:.3f}, "
                  f"claims={best['hard_avg_claims_retained']:.3f}")
        else:
            # Sort by claims retained (descending)
            valid = valid.sort_values('hard_avg_claims_retained', ascending=False)
            best = valid.iloc[0].to_dict()
            print(f"  ✅ Best model (HARD metrics):")
            print(f"      Coverage: {best['hard_coverage']:.3f} (target: {target_coverage:.3f})")
            print(f"      Claims: {best['hard_avg_claims_retained']:.3f}")
            nominal_alpha = 1.0 - target_coverage
            if self.config.alpha_margin_pct > 0:
                trained_alpha = nominal_alpha * (1.0 - self.config.alpha_margin_pct)
                print(f"      (trained with α={trained_alpha:.3f}, {self.config.alpha_margin_pct*100:.1f}% margin)")
            elif self.config.alpha_margin > 0:
                trained_alpha = nominal_alpha - self.config.alpha_margin
                print(f"      (trained with α={trained_alpha:.3f}, absolute margin={self.config.alpha_margin:.3f})")

        return best

    def run_alpha_sweep(self) -> Dict:
        """
        Run hyperparameter sweep across all alpha levels.

        This is the main entry point for the search process.

        Returns:
            Dictionary with all results:
                - 'alpha_levels': List of alphas tested
                - 'best_models': List of best model configs per alpha
                - 'all_results': DataFrame with all trial results
                - 'summary': Summary DataFrame
                - 'baseline_results': Baseline results (if evaluated)
                - 'trained_models': Trained models (if save_models=True)
        """
        print("\n" + "=" * 80)
        print("HYPERPARAMETER SEARCH")
        print("=" * 80)
        print(f"Mode: {'PARALLEL' if self.config.n_workers > 1 else 'SEQUENTIAL'} "
              f"({self.config.n_workers} worker{'s' if self.config.n_workers > 1 else ''})")
        print("=" * 80)

        # Generate all combinations
        combinations = self._generate_combinations()
        print(f"\nHyperparameter combinations per alpha: {len(combinations)}")
        print(f"Total trials: {len(self.config.alphas) * len(combinations) * self.config.n_folds}\n")

        # Run sweep for each alpha
        for idx, alpha in enumerate(self.config.alphas, 1):
            print(f"\n[{idx}/{len(self.config.alphas)}] α={alpha} → "
                  f"target coverage={1 - alpha:.3f}")
            print("-" * 80)

            # Run trials
            if self.config.n_workers > 1:
                results = self._run_trials_parallel(combinations, alpha)
                models = {}
            else:
                results, models = self._run_trials_sequential(combinations, alpha)

            # Handle failed trials
            if not results:
                print(f"  ❌ All trials failed for α={alpha}")
                continue

            print(f"  Completed {len(results)}/{len(combinations)} trials successfully")

            # Store all results
            self.all_results.extend(results)

            # Find best model
            best = self.find_best_model(results, target_coverage=1 - alpha)
            if best:
                self.best_models.append(best)

            # Store models if requested
            if models:
                self.trained_models.append(models)

            # Evaluate baseline
            if self.config.evaluate_baseline:
                best_beta = best.get('beta_mix', 0.5) if best else 0.5
                print(f"  Evaluating baseline ({self.config.baseline_n_trials} trials, "
                      f"beta={best_beta})...", end=' ')

                try:
                    baseline = evaluate_hard_baseline(
                        data_path=self.config.dataset_path,
                        alpha=alpha,
                        score_type='frequency-score',
                        seed=self.config.training_config.get('seed', 42),
                        n_trials=self.config.baseline_n_trials,
                        beta=best_beta
                    )
                    baseline['alpha'] = alpha
                    self.baseline_results.append(baseline)
                    print(f"coverage={baseline['coverage']:.3f}, "
                          f"claims={baseline['avg_claims_retained']:.3f}")
                except Exception as e:
                    print(f"\n  [ERROR] Baseline evaluation failed: {e}")

        # Prepare results
        return self._prepare_results()

    def _prepare_results(self) -> Dict:
        """
        Prepare final results dictionary.

        Returns:
            Dictionary with all results and summaries
        """
        # Create summary DataFrame
        summary_data = {
            'alpha': [m['alpha'] for m in self.best_models],
            'target_coverage': [1 - m['alpha'] for m in self.best_models],
            'hard_coverage': [m['hard_coverage'] for m in self.best_models],
            'hard_claims': [m['hard_avg_claims_retained'] for m in self.best_models]
        }

        if self.baseline_results:
            summary_data['baseline_coverage'] = [b['coverage'] for b in self.baseline_results]
            summary_data['baseline_claims'] = [b['avg_claims_retained'] for b in self.baseline_results]
            summary_data['improvement'] = [
                l - b for l, b in zip(summary_data['hard_claims'], summary_data['baseline_claims'])
            ]

        summary_df = pd.DataFrame(summary_data)

        # Print summary
        print("\n" + "=" * 80)
        print("ALPHA SWEEP SUMMARY (HARD METRICS)")
        print("=" * 80)
        print(summary_df.to_string(index=False))
        print("=" * 80 + "\n")

        return {
            'alpha_levels': self.config.alphas,
            'best_models': self.best_models,
            'all_results': pd.DataFrame(self.all_results) if self.all_results else pd.DataFrame(),
            'summary': summary_df,
            'baseline_results': self.baseline_results if self.baseline_results else None,
            'trained_models': self.trained_models if self.trained_models else None
        }

    def save_results(self, results: Optional[Dict] = None):
        """
        Save all results to disk.

        Args:
            results: Results dictionary (if None, uses last run results)
        """
        if results is None:
            results = self._prepare_results()

        # Create output directory
        dataset_name = self.config.get_dataset_name()
        save_dir = Path(self.config.output_dir) / dataset_name
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 80}")
        print(f"SAVING RESULTS FOR {dataset_name.upper()}")
        print(f"{'=' * 80}\n")

        # Save summary
        summary_path = save_dir / 'alpha_sweep_summary.csv'
        results['summary'].to_csv(summary_path, index=False)
        print(f"  ✓ Summary: {summary_path}")

        # Save all results
        if not results['all_results'].empty:
            all_results_path = save_dir / 'alpha_sweep_all_results.csv'
            results['all_results'].to_csv(all_results_path, index=False)
            print(f"  ✓ All results: {all_results_path}")

        # Save baseline results
        if results.get('baseline_results'):
            baseline_path = save_dir / 'hard_baseline_results.json'
            with open(baseline_path, 'w') as f:
                json.dump(results['baseline_results'], f, indent=2)
            print(f"  ✓ Baseline: {baseline_path}")

        # Save models
        if self.config.save_models and results.get('trained_models'):
            models_dir = save_dir / 'models'
            models_dir.mkdir(exist_ok=True)

            for alpha, models_dict in zip(results['alpha_levels'], results['trained_models']):
                if models_dict:
                    # Save best model for this alpha
                    best_key = list(models_dict.keys())[0]
                    model = models_dict[best_key]
                    model_path = models_dir / f'best_model_alpha_{alpha:.3f}.pt'

                    # Find corresponding best model config
                    best_config = next(
                        (m for m in results['best_models'] if m['alpha'] == alpha),
                        None
                    )

                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'alpha': alpha,
                        'hyperparams': best_config
                    }, model_path)

            print(f"  ✓ Models: {models_dir}")

        # Save configuration
        config_path = save_dir / 'search_config.json'
        self.config.to_json(str(config_path))
        print(f"  ✓ Config: {config_path}")

        # Save in standard format for evaluation
        print(f"\n  Converting to standard results format...")
        optimization_results_dict = {}
        for best_model in results['best_models']:
            alpha = best_model['alpha']
            baseline = next((b for b in results['baseline_results'] if b['alpha'] == alpha), None)
            optimization_results_dict[alpha] = {
                'best': best_model,
                'baseline': baseline if baseline else {'coverage': 0.0, 'avg_claims_retained': 0.0}
            }

        standard_results = ResultsManager.create_from_optimization(
            optimization_results=optimization_results_dict,
            dataset_path=self.config.dataset_path,
            config={'n_folds': self.config.n_folds,
                   'alpha_margin': self.config.alpha_margin,
                   'alpha_margin_pct': self.config.alpha_margin_pct}
        )

        results_path = ResultsManager.save(standard_results, save_dir, prefix="optimization_results")

        print(f"\n{'=' * 80}")
        print(f"All results saved to: {save_dir}")
        print(f"{'=' * 80}\n")

        return save_dir
