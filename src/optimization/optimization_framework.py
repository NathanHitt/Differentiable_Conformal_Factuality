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
from src.optimization.optimization_config import SearchConfig
from src.training import train_conformal_scorer, evaluate_hard_baseline


# ---------------------------------------------------------------------------
# Worker-local dataset cache for parallel execution
# Each loky worker loads the dataset ONCE on first task, then reuses it.
# This avoids pickling the entire dataset with every joblib task dispatch.
# ---------------------------------------------------------------------------
_worker_dataset = None
_worker_dataset_key = None


def _ensure_worker_dataset(dataset_path: str, feature_cols: list):
    """Load dataset in worker process if not already cached."""
    global _worker_dataset, _worker_dataset_key
    key = (dataset_path, tuple(feature_cols))
    if _worker_dataset is None or _worker_dataset_key != key:
        from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
        _worker_dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
        _worker_dataset_key = key
    return _worker_dataset


def _build_hyperparams_standalone(search_params: Dict, base_hyperparams: Dict) -> Dict:
    """Build full hyperparameters dict from search params (standalone version)."""
    hyperparams = base_hyperparams.copy()
    for key in ['temp', 'beta', 'gamma', 'lambda_']:
        if key in search_params:
            hyperparams[key] = search_params[key]
    return hyperparams


def _build_training_config_standalone(search_params: Dict, alpha: float,
                                       training_config_template: Dict,
                                       alpha_margin: float,
                                       alpha_margin_pct: float) -> Dict:
    """Build training configuration from search params (standalone version)."""
    training_config = training_config_template.copy()
    for key in ['lr', 'cal_ratio', 'train_ratio', 'val_ratio']:
        if key in search_params:
            training_config[key] = search_params[key]
    if alpha_margin_pct > 0:
        conservative_alpha = max(0.001, alpha * (1.0 - alpha_margin_pct))
    else:
        conservative_alpha = max(0.001, alpha - alpha_margin)
    training_config['alpha'] = conservative_alpha
    return training_config


def _run_trial_in_worker(search_params: Dict, alpha: float,
                         dataset_path: str, feature_cols: list,
                         base_hyperparams: Dict, training_config_template: Dict,
                         alpha_margin: float, alpha_margin_pct: float,
                         return_model: bool = False, seed: int = None,
                         fold_idx: int = None, n_folds: int = None):
    """Run a single trial in a worker process without pickling self."""
    try:
        dataset = _ensure_worker_dataset(dataset_path, feature_cols)
        hyperparams = _build_hyperparams_standalone(search_params, base_hyperparams)
        training_config = _build_training_config_standalone(
            search_params, alpha, training_config_template,
            alpha_margin, alpha_margin_pct
        )
        if seed is not None:
            training_config['seed'] = seed
        if fold_idx is not None and n_folds is not None:
            training_config['fold_idx'] = fold_idx
            training_config['n_folds'] = n_folds

        model, metrics = train_conformal_scorer(
            dataset=dataset,
            hyperparams=hyperparams,
            verbose=False,
            **training_config
        )
        results = {**search_params, **metrics, 'alpha': alpha}
        if return_model:
            return (results, model)
        else:
            return (results, None)
    except Exception as e:
        print(f"\n[ERROR] Trial failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        return None


def _run_multifold_trial_in_worker(search_params: Dict, alpha: float,
                                    dataset_path: str, feature_cols: list,
                                    base_hyperparams: Dict, training_config_template: Dict,
                                    alpha_margin: float, alpha_margin_pct: float,
                                    n_folds: int, base_seed: int,
                                    return_model: bool = False):
    """Run a multi-fold trial in a worker process without pickling self."""
    import time as _time
    _t0 = _time.time()
    fold_results = []
    for fold_idx in range(n_folds):
        trial_result = _run_trial_in_worker(
            search_params, alpha, dataset_path, feature_cols,
            base_hyperparams, training_config_template,
            alpha_margin, alpha_margin_pct,
            return_model=False, seed=base_seed,
            fold_idx=fold_idx, n_folds=n_folds
        )
        if trial_result is not None:
            result, _ = trial_result
            fold_results.append(result)

    if not fold_results:
        return None

    metric_keys = ['hard_coverage', 'hard_avg_claims_retained',
                   'hard_precision', 'soft_coverage', 'soft_avg_claims_retained']
    aggregated = {**search_params, 'alpha': alpha, 'n_folds': len(fold_results)}
    for key in metric_keys:
        values = [r[key] for r in fold_results if key in r]
        if values:
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[key] = np.mean(values)

    _elapsed = _time.time() - _t0
    aggregated['_worker_elapsed_s'] = round(_elapsed, 1)
    import os as _os
    aggregated['_worker_pid'] = _os.getpid()

    return (aggregated, None)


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

        # Pre-load dataset ONCE to avoid redundant disk I/O (86k+ loads)
        # This dramatically speeds up hyperparameter search
        from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
        print(f"Pre-loading dataset: {config.dataset_path}")
        self._dataset = Reasoning_Graph_Dataset(config.dataset_path, config.feature_cols)
        print(f"✓ Dataset loaded: {len(self._dataset)} examples")

    def _generate_combinations(self, alpha: float = None) -> List[Dict[str, Any]]:
        """
        Generate all hyperparameter combinations from search space.

        Args:
            alpha: Optional alpha to use per-alpha search space overrides

        Returns:
            List of parameter dictionaries to try
        """
        # Get search space (with per-alpha overrides if available)
        if alpha is not None:
            search_space = self.config.get_search_space_for_alpha(alpha)
        else:
            search_space = self.config.search_space

        keys, values = zip(*search_space.items())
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
        seed: int = None,
        fold_idx: int = None,
        n_folds: int = None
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
            fold_idx: Current fold index for K-fold CV (optional)
            n_folds: Total number of folds for K-fold CV (optional)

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

            # Add fold parameters for K-fold CV
            if fold_idx is not None and n_folds is not None:
                training_config['fold_idx'] = fold_idx
                training_config['n_folds'] = n_folds

            # REUSE existing training function with pre-loaded dataset
            model, metrics = train_conformal_scorer(
                dataset=self._dataset,  # Use pre-loaded dataset instead of path
                hyperparams=hyperparams,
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

        Uses sequential K-fold partitioning (matching ablation study methodology).
        Each fold uses a different sequential portion of the data as test set.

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
            # Use same base seed for all folds (sequential partitioning handles variation)
            seed = self.config.base_seed

            trial_result = self.run_single_trial(
                search_params, alpha,
                return_model=return_model,
                seed=seed,
                fold_idx=fold_idx,
                n_folds=self.config.n_folds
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
        alpha: float,
        start_idx: int = 0,
        completed_alphas: List[float] = None
    ) -> Tuple[List[Dict], Dict]:
        """
        Run trials sequentially (single worker).

        Args:
            combinations: List of hyperparameter combinations
            alpha: Current alpha level
            start_idx: Index to start from (for resume)
            completed_alphas: List of completed alphas (for checkpointing)

        Returns:
            Tuple of (results_list, models_dict)
        """
        results = []
        models = {}
        completed_alphas = completed_alphas or []

        # Choose trial method based on n_folds
        trial_fn = (self.run_multifold_trial if self.config.n_folds > 1
                    else self.run_single_trial)

        desc = f"α={alpha} ({'folds' if self.config.n_folds > 1 else '1x'})"
        total_trials = len(combinations)

        # Skip already completed trials
        combinations_to_run = combinations[start_idx:]

        for idx, params in enumerate(tqdm(combinations_to_run, desc=desc, ncols=100, initial=start_idx, total=total_trials)):
            trial_result = trial_fn(
                params, alpha, return_model=self.config.save_models
            )

            if trial_result is not None:
                result, model = trial_result
                results.append(result)

                if model is not None:
                    model_key = self._make_model_key(params)
                    models[model_key] = model

            # Save checkpoint after each trial
            current_idx = start_idx + idx + 1
            self._save_checkpoint(
                current_alpha=alpha,
                trial_idx=current_idx,
                total_trials=total_trials,
                alpha_results=results,
                completed_alphas=completed_alphas
            )

        return results, models

    def _run_trials_parallel(
        self,
        combinations: List[Dict],
        alpha: float,
        start_idx: int = 0,
        completed_alphas: List[float] = None,
        checkpoint_interval: int = 10
    ) -> List[Dict]:
        """
        Run trials in parallel (multiple workers).

        Args:
            combinations: List of hyperparameter combinations
            alpha: Current alpha level
            start_idx: Index to start from (for resume)
            completed_alphas: List of completed alphas (for checkpointing)
            checkpoint_interval: Save checkpoint every N trials

        Returns:
            List of results dicts
        """
        completed_alphas = completed_alphas or []
        total_trials = len(combinations)

        # Choose standalone trial function based on n_folds
        # These are module-level functions that avoid pickling self._dataset
        if self.config.n_folds > 1:
            trial_fn = _run_multifold_trial_in_worker
        else:
            trial_fn = _run_trial_in_worker

        desc = f"α={alpha} ({self.config.n_folds}x)" if self.config.n_folds > 1 else f"α={alpha}"
        print(f"  [PARALLEL] Using standalone worker functions (no dataset pickling)")
        print(f"  [PARALLEL] trial_fn={trial_fn.__name__}, n_workers={self.config.n_workers}")

        # Use loky backend with thread management to avoid oversubscription
        # Each worker gets 1 thread to prevent: n_workers * n_threads > n_cpus
        # IMPORTANT: Force CPU in parallel mode (n_workers > 1) to avoid MPS conflicts
        # MPS doesn't support multi-process training, but works fine with n_workers=1
        from joblib import parallel_backend

        # Store original device setting and force CPU only for multi-worker mode
        original_device = os.environ.get('PYTORCH_DEVICE', None)
        if self.config.n_workers > 1:
            # Multi-worker: force CPU to avoid device conflicts
            os.environ['PYTORCH_DEVICE'] = 'cpu'

        # Skip already completed trials
        combinations_to_run = combinations[start_idx:]
        all_results = []

        # Common args passed to every worker (small dicts, no dataset)
        common_kwargs = dict(
            dataset_path=self.config.dataset_path,
            feature_cols=self.config.feature_cols,
            base_hyperparams=self.config.base_hyperparams,
            training_config_template=self.config.training_config,
            alpha_margin=self.config.alpha_margin,
            alpha_margin_pct=self.config.alpha_margin_pct,
        )
        if self.config.n_folds > 1:
            common_kwargs['n_folds'] = self.config.n_folds
            common_kwargs['base_seed'] = self.config.base_seed

        try:
            with parallel_backend('loky', inner_max_num_threads=1):
                # Process in batches for checkpointing while maintaining tqdm progress
                # Batch size should be at least n_workers to fully utilize all cores
                batch_size = max(checkpoint_interval, self.config.n_workers)
                n_batches = (len(combinations_to_run) + batch_size - 1) // batch_size

                import time as _time
                with tqdm(total=len(combinations_to_run), desc=desc, ncols=100) as pbar:
                    for batch_idx in range(n_batches):
                        batch_start = batch_idx * batch_size
                        batch_end = min(batch_start + batch_size, len(combinations_to_run))
                        batch = combinations_to_run[batch_start:batch_end]

                        # Run batch in parallel using standalone functions
                        _batch_t0 = _time.time()
                        batch_results = Parallel(n_jobs=self.config.n_workers, verbose=0)(
                            delayed(trial_fn)(params, alpha, return_model=False,
                                              **common_kwargs)
                            for params in batch
                        )
                        _batch_elapsed = _time.time() - _batch_t0

                        # Report batch timing and worker utilization
                        worker_times = []
                        worker_pids = set()
                        for r in batch_results:
                            if r is not None:
                                res, _ = r
                                if res and '_worker_elapsed_s' in res:
                                    worker_times.append(res['_worker_elapsed_s'])
                                if res and '_worker_pid' in res:
                                    worker_pids.add(res['_worker_pid'])
                        if worker_times:
                            print(f"\n  [BATCH {batch_idx+1}/{n_batches}] "
                                  f"{len(batch)} combos in {_batch_elapsed:.1f}s wall-clock | "
                                  f"worker times: min={min(worker_times):.1f}s avg={np.mean(worker_times):.1f}s max={max(worker_times):.1f}s | "
                                  f"{len(worker_pids)} unique PIDs", flush=True)

                        # Collect valid results (strip diagnostic fields)
                        for result in batch_results:
                            if result is not None:
                                r, _ = result
                                if r is not None:
                                    r.pop('_worker_elapsed_s', None)
                                    r.pop('_worker_pid', None)
                                    all_results.append(r)

                        # Update progress
                        pbar.update(len(batch))

                        # Checkpoint after each batch
                        current_idx = start_idx + batch_end
                        self._save_checkpoint(
                            current_alpha=alpha,
                            trial_idx=current_idx,
                            total_trials=total_trials,
                            alpha_results=all_results,
                            completed_alphas=completed_alphas
                        )

        finally:
            # Restore original device setting
            if self.config.n_workers > 1:
                if original_device is not None:
                    os.environ['PYTORCH_DEVICE'] = original_device
                else:
                    os.environ.pop('PYTORCH_DEVICE', None)

        return all_results

    def _make_model_key(self, params: Dict) -> str:
        """Create unique key for model configuration."""
        return (f"temp{params.get('temp', 0)}_beta{params.get('beta', 0)}_"
                f"gamma{params.get('gamma', 0)}_lambda{params.get('lambda_', 0)}_"
                f"lr{params.get('lr', 0)}_cal{params.get('cal_ratio', 0)}_"
                f"train{params.get('train_ratio', 0)}_val{params.get('val_ratio', 0)}")

    def _calculate_statistical_margin(
        self,
        target_coverage: float,
        n_total: int = 202,  # Default dataset size
        confidence_level: float = 1.0  # 1.0 SE = ~68% CI, 2.0 SE = ~95% CI
    ) -> float:
        """
        Calculate statistical margin for acceptance threshold based on n_folds averaging.

        When averaging coverage estimates across n_folds, the variance of the mean
        decreases by a factor of n_folds. This method calculates the standard error
        of the averaged coverage estimate to determine an appropriate acceptance margin.

        Args:
            target_coverage: Nominal coverage level (q = 1 - alpha)
            n_total: Total dataset size (default 202 for MATH)
            confidence_level: Number of standard errors for margin (1.0 = 68% CI, 2.0 = 95% CI)

        Returns:
            Statistical margin to subtract from target_coverage for acceptance threshold

        Example:
            For α=0.025 (target_coverage=0.975), n_folds=50, n_total=202:
            - n_train = 202 * 0.7 = 141
            - n_cal = 141 * 0.5 = 70 (per fold)
            - var_single = 0.975 * 0.025 / 70 = 0.000348
            - var_averaged = 0.000348 / 50 = 0.0000070
            - se = sqrt(0.0000070) = 0.0026
            - margin (1 SE) = 0.0026
            - adjusted_threshold = 0.975 - 0.0026 = 0.9724
        """
        # Estimate calibration set size per fold
        # Assume typical train_ratio=0.7 and cal_ratio=0.5
        train_ratio = 0.7
        cal_ratio = 0.5
        n_train = int(n_total * train_ratio)
        n_cal = int(n_train * cal_ratio)

        # Variance of single-fold coverage estimate
        # For conformal prediction, coverage ~ Binomial(n_cal, q) / n_cal
        q = target_coverage
        var_single = q * (1 - q) / n_cal

        # Variance reduces when averaging across n_folds
        var_averaged = var_single / self.config.n_folds

        # Standard error of the averaged coverage
        se = np.sqrt(var_averaged)

        # Statistical margin (default 1 SE for ~68% confidence)
        margin = confidence_level * se

        return margin

    def find_best_model(
        self,
        results: List[Dict],
        target_coverage: float
    ) -> Optional[Dict]:
        """
        Find best model from results, prioritizing coverage then claims retained.

        Models were trained with conservative alpha (alpha - alpha_margin), so we
        evaluate them against the nominal target coverage. Additionally, we adjust
        the acceptance threshold by a statistical margin based on n_folds averaging
        to avoid rejecting models that are statistically compatible with the target.

        Args:
            results: List of result dictionaries
            target_coverage: Target coverage level (1 - alpha, nominal)

        Returns:
            Best model dict or None if no results
        """
        if not results:
            return None

        df = pd.DataFrame(results)

        # Optionally exclude models with perfect coverage (reject all claims)
        if self.config.exclude_perfect_coverage:
            n_before = len(df)
            df = df[df['hard_coverage'] < 1.0].copy()
            n_excluded = n_before - len(df)
            if n_excluded > 0:
                print(f"  ℹ️  Excluded {n_excluded} model(s) with perfect coverage (reject all claims)")

            # Check if all models were excluded
            if len(df) == 0:
                print(f"  ❌ All models had perfect coverage (reject all claims)")
                print(f"      No valid models found for α={1.0 - target_coverage:.3f}")
                print(f"      Consider adjusting hyperparameters or disabling exclude_perfect_coverage")
                return None

        # Calculate statistical margin based on n_folds averaging
        statistical_margin = self._calculate_statistical_margin(target_coverage)
        adjusted_threshold = target_coverage - statistical_margin

        # Filter for models that meet adjusted coverage requirement
        # Adjusted threshold accounts for statistical uncertainty from finite samples
        valid = df[df['hard_coverage'] >= adjusted_threshold].copy()

        if len(valid) == 0:
            # No models met target - use best available
            best = df.sort_values('hard_coverage', ascending=False).iloc[0].to_dict()
            print(f"  ⚠️  No models met adjusted coverage threshold ≥ {adjusted_threshold:.4f}")
            print(f"      (nominal target: {target_coverage:.3f}, statistical margin: {statistical_margin:.4f}, n_folds: {self.config.n_folds})")
            print(f"      Using best available: coverage={best['hard_coverage']:.3f}, "
                  f"claims={best['hard_avg_claims_retained']:.3f}")
        else:
            # Sort by claims retained (descending)
            valid = valid.sort_values('hard_avg_claims_retained', ascending=False)
            best = valid.iloc[0].to_dict()
            print(f"  ✅ Best model (HARD metrics):")
            print(f"      Coverage: {best['hard_coverage']:.3f} (nominal target: {target_coverage:.3f})")
            print(f"      Adjusted threshold: {adjusted_threshold:.4f} (margin: ±{statistical_margin:.4f}, {self.config.n_folds} folds)")
            print(f"      Claims: {best['hard_avg_claims_retained']:.3f}")
            nominal_alpha = 1.0 - target_coverage
            if self.config.alpha_margin_pct > 0:
                trained_alpha = nominal_alpha * (1.0 - self.config.alpha_margin_pct)
                print(f"      (trained with α={trained_alpha:.3f}, {self.config.alpha_margin_pct*100:.1f}% margin)")
            elif self.config.alpha_margin > 0:
                trained_alpha = nominal_alpha - self.config.alpha_margin
                print(f"      (trained with α={trained_alpha:.3f}, absolute margin={self.config.alpha_margin:.3f})")

        return best

    def _debug_top_models(self, results: List[Dict], target_coverage: float, top_k: int = 3):
        """
        Print detailed debugging information for top K models.

        This includes:
        - Full hyperparameters for each model
        - Train, val, and test performance metrics
        - Overfitting analysis (train-val gap, val-test gap)
        - Model statistics (if available)

        Args:
            results: List of result dictionaries
            target_coverage: Target coverage level
            top_k: Number of top models to analyze
        """
        if not results or not self.config.debug_mode:
            return

        print("\n" + "=" * 80)
        print(f"DEBUG MODE: Detailed Analysis of Top {top_k} Models")
        print("=" * 80)

        df = pd.DataFrame(results)

        # Calculate statistical margin
        statistical_margin = self._calculate_statistical_margin(target_coverage)
        adjusted_threshold = target_coverage - statistical_margin

        # Get top K models that meet adjusted threshold, sorted by claims retained
        valid = df[df['hard_coverage'] >= adjusted_threshold].copy()

        if len(valid) == 0:
            print("\n⚠️  WARNING: No models met adjusted threshold. Showing top models anyway.\n")
            # Show top K by coverage
            top_models = df.nlargest(top_k, 'hard_coverage')
        else:
            # Show top K by claims retained (among valid models)
            top_models = valid.nlargest(min(top_k, len(valid)), 'hard_avg_claims_retained')

        for rank, (idx, model) in enumerate(top_models.iterrows(), 1):
            print(f"\n{'─' * 80}")
            print(f"RANK #{rank} MODEL")
            print(f"{'─' * 80}")

            # 1. HYPERPARAMETERS
            print("\n[1] HYPERPARAMETERS:")
            hyperparams = {
                'temp': model.get('temp'),
                'beta': model.get('beta'),
                'gamma': model.get('gamma'),
                'lambda_': model.get('lambda_'),
                'lr': model.get('lr'),
                'squash_temp': model.get('squash_temp'),
                'cutoff_temp': model.get('cutoff_temp'),
                'violation_mode': model.get('violation_mode'),
                'train_ratio': model.get('train_ratio'),
                'val_ratio': model.get('val_ratio'),
                'cal_ratio': model.get('cal_ratio')
            }
            for key, val in hyperparams.items():
                if val is not None:
                    print(f"  {key:20s} = {val}")

            # 2. PERFORMANCE METRICS (HARD)
            print("\n[2] HARD EVALUATION METRICS:")
            print(f"  {'Coverage':25s} = {model.get('hard_coverage', 0):.4f} (target: {target_coverage:.3f}, adjusted: {adjusted_threshold:.4f})")
            print(f"  {'Avg Claims Retained':25s} = {model.get('hard_avg_claims_retained', 0):.4f}")
            print(f"  {'Precision':25s} = {model.get('hard_precision', 0):.4f}")

            # 3. SOFT METRICS (from validation/test)
            print("\n[3] SOFT EVALUATION METRICS:")
            print(f"  {'Soft Coverage':25s} = {model.get('coverage', 0):.4f}")
            print(f"  {'Soft Marginal Coverage':25s} = {model.get('marginal_coverage', 0):.4f}")
            print(f"  {'Soft Avg Claims':25s} = {model.get('avg_claims', 0):.4f}")
            print(f"  {'Loss':25s} = {model.get('loss', 0):.4f}")

            # 4. OVERFITTING ANALYSIS
            print("\n[4] OVERFITTING ANALYSIS:")
            # Note: We don't have separate train metrics in current setup
            # The training function only returns val and test metrics
            # So we use soft (test) vs hard (test) as a proxy
            hard_cov = model.get('hard_coverage', 0)
            soft_cov = model.get('coverage', 0)
            hard_claims = model.get('hard_avg_claims_retained', 0)
            soft_claims = model.get('avg_claims', 0)

            print(f"  {'Coverage gap (hard-soft)':30s} = {hard_cov - soft_cov:+.4f}")
            print(f"  {'Claims gap (hard-soft)':30s} = {hard_claims - soft_claims:+.4f}")

            # Additional overfitting indicators
            loss = model.get('loss', 0)
            if loss > 0.5:
                print(f"  ⚠️  High validation loss ({loss:.4f}) may indicate poor fit")

            # Check if coverage is too high (might indicate overfitting to validation set)
            if hard_cov > target_coverage + 0.05:
                print(f"  ⚠️  Coverage exceeds target by {hard_cov - target_coverage:.3f} (potential overfit)")

            # 5. STATISTICAL ASSESSMENT
            print("\n[5] STATISTICAL ASSESSMENT:")
            meets_nominal = "✅ YES" if hard_cov >= target_coverage else "❌ NO"
            meets_adjusted = "✅ YES" if hard_cov >= adjusted_threshold else "❌ NO"
            print(f"  {'Meets nominal target':30s} = {meets_nominal}")
            print(f"  {'Meets adjusted threshold':30s} = {meets_adjusted}")
            print(f"  {'Statistical margin':30s} = ±{statistical_margin:.4f} ({self.config.n_folds} folds)")

            # Estimate confidence interval for this model's coverage
            # Using same formula as threshold calculation
            q = hard_cov
            n_total = 202  # Default for MATH
            n_train = int(n_total * 0.7)
            n_cal = int(n_train * 0.5)
            se = np.sqrt(q * (1 - q) / (n_cal * self.config.n_folds))
            ci_lower = max(0, q - 1.96 * se)
            ci_upper = min(1, q + 1.96 * se)
            print(f"  {'95% CI for coverage':30s} = [{ci_lower:.4f}, {ci_upper:.4f}]")

        print("\n" + "=" * 80 + "\n")

    def _save_checkpoint(self, current_alpha: float, trial_idx: int, total_trials: int,
                         alpha_results: List[Dict], completed_alphas: List[float], verbose: bool = False):
        """
        Save checkpoint after completing a hyperparameter trial.

        Args:
            current_alpha: Current alpha being processed
            trial_idx: Index of completed trial within current alpha
            total_trials: Total number of trials for current alpha
            alpha_results: Results from current alpha (may be partial)
            completed_alphas: List of fully completed alpha values
            verbose: Whether to print checkpoint message
        """
        # Create checkpoint directory
        dataset_name = self.config.get_dataset_name()
        checkpoint_dir = Path(self.config.output_dir) / dataset_name / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Build checkpoint data
        checkpoint = {
            'completed_alphas': completed_alphas,
            'current_alpha': current_alpha,
            'current_trial_idx': trial_idx,
            'total_trials': total_trials,
            'current_alpha_results': alpha_results,
            'all_results': self.all_results.copy(),
            'best_models': self.best_models.copy(),
            'baseline_results': self.baseline_results.copy(),
            'config': {
                'alphas': self.config.alphas,
                'dataset_path': self.config.dataset_path,
                'n_folds': self.config.n_folds,
                'alpha_margin': self.config.alpha_margin,
                'alpha_margin_pct': self.config.alpha_margin_pct
            }
        }

        # Save checkpoint
        checkpoint_path = checkpoint_dir / 'latest_checkpoint.json'
        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint, f, indent=2)

        if verbose:
            print(f"  💾 Checkpoint saved: α={current_alpha}, trial {trial_idx}/{total_trials}")

    def _load_checkpoint(self) -> Optional[Dict]:
        """
        Load checkpoint if it exists.

        Returns:
            Checkpoint dictionary or None if no checkpoint exists
        """
        dataset_name = self.config.get_dataset_name()
        checkpoint_path = Path(self.config.output_dir) / dataset_name / 'checkpoints' / 'latest_checkpoint.json'

        if checkpoint_path.exists():
            with open(checkpoint_path, 'r') as f:
                checkpoint = json.load(f)
            return checkpoint
        return None

    def run_alpha_sweep(self, resume: bool = True) -> Dict:
        """
        Run hyperparameter sweep across all alpha levels.

        This is the main entry point for the search process.

        Args:
            resume: If True, resume from checkpoint if available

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

        # Device detection
        if self.config.n_workers == 1:
            if torch.cuda.is_available():
                print("Device: CUDA GPU")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                print("Device: MPS (Apple Silicon GPU)")
            else:
                print("Device: CPU")
        else:
            print("Device: CPU (forced for multi-worker mode)")

        print("=" * 80)

        # Check for checkpoint and resume if available
        completed_alphas = []
        alphas_to_run = self.config.alphas.copy()
        resume_alpha = None
        resume_trial_idx = 0
        resume_alpha_results = []

        if resume:
            checkpoint = self._load_checkpoint()
            if checkpoint:
                completed_alphas = checkpoint.get('completed_alphas', [])
                current_alpha = checkpoint.get('current_alpha')
                current_trial_idx = checkpoint.get('current_trial_idx', 0)
                total_trials = checkpoint.get('total_trials', 0)

                # Restore state from checkpoint
                self.all_results = checkpoint.get('all_results', [])
                self.best_models = checkpoint.get('best_models', [])
                self.baseline_results = checkpoint.get('baseline_results', [])

                # Check if we were in the middle of an alpha
                if current_alpha is not None and current_trial_idx < total_trials:
                    # Resume from middle of current alpha
                    resume_alpha = current_alpha
                    resume_trial_idx = current_trial_idx
                    resume_alpha_results = checkpoint.get('current_alpha_results', [])

                    # Filter alphas: skip completed, include current (partial) and remaining
                    alphas_to_run = [a for a in self.config.alphas
                                     if a not in completed_alphas or a == current_alpha]

                    print(f"\n📂 Resuming from checkpoint!")
                    print(f"   Completed alphas: {completed_alphas}")
                    print(f"   Resuming α={current_alpha} at trial {current_trial_idx}/{total_trials}")
                    print(f"   Remaining alphas: {[a for a in alphas_to_run if a != current_alpha]}")
                else:
                    # Resume from next alpha
                    alphas_to_run = [a for a in self.config.alphas if a not in completed_alphas]

                    if alphas_to_run:
                        print(f"\n📂 Resuming from checkpoint!")
                        print(f"   Completed alphas: {completed_alphas}")
                        print(f"   Remaining alphas: {alphas_to_run}")
                    else:
                        print(f"\n✅ All alphas already completed in checkpoint!")
                        return self._prepare_results()

        # Calculate total remaining trials (accounting for per-alpha search spaces)
        remaining_trials = sum(
            self.config.get_n_combinations(a) - (resume_trial_idx if a == resume_alpha else 0)
            for a in alphas_to_run
        )
        print(f"\nTotal trials remaining: {remaining_trials * self.config.n_folds}\n")

        # Run sweep for each alpha
        total_alphas = len(self.config.alphas)
        for alpha in alphas_to_run:
            idx = self.config.alphas.index(alpha) + 1

            # Generate combinations for this specific alpha (supports per-alpha search spaces)
            combinations = self._generate_combinations(alpha)

            print(f"\n[{idx}/{total_alphas}] α={alpha} → "
                  f"target coverage={1 - alpha:.3f} ({len(combinations)} combos)")
            print("-" * 80)

            # Determine start index for this alpha
            start_idx = resume_trial_idx if alpha == resume_alpha else 0
            prior_results = resume_alpha_results if alpha == resume_alpha else []

            # Run trials
            if self.config.n_workers > 1:
                results = self._run_trials_parallel(
                    combinations, alpha,
                    start_idx=start_idx,
                    completed_alphas=completed_alphas
                )
                # Combine with prior results if resuming
                results = prior_results + results
                models = {}
            else:
                new_results, models = self._run_trials_sequential(
                    combinations, alpha,
                    start_idx=start_idx,
                    completed_alphas=completed_alphas
                )
                # Combine with prior results if resuming
                results = prior_results + new_results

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

            # Debug mode: print detailed analysis of top models
            self._debug_top_models(results, target_coverage=1 - alpha, top_k=3)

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

            # Mark alpha as completed
            if alpha not in completed_alphas:
                completed_alphas.append(alpha)

            # Final checkpoint for this alpha (all trials complete)
            self._save_checkpoint(
                current_alpha=alpha,
                trial_idx=len(combinations),
                total_trials=len(combinations),
                alpha_results=[],  # Clear since alpha is done
                completed_alphas=completed_alphas,
                verbose=True
            )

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

        # Save all results (CSV format)
        if not results['all_results'].empty:
            all_results_path = save_dir / 'alpha_sweep_all_results.csv'
            results['all_results'].to_csv(all_results_path, index=False)
            print(f"  ✓ All results CSV: {all_results_path}")

        # Save all results (JSON format) - comprehensive file with all hyperparameter combinations
        if not results['all_results'].empty:
            all_results_json_path = save_dir / 'alpha_sweep_all_results.json'

            # Organize results by alpha for easier analysis
            results_by_alpha = {}
            for _, row in results['all_results'].iterrows():
                alpha = row['alpha']
                alpha_key = str(alpha)

                if alpha_key not in results_by_alpha:
                    results_by_alpha[alpha_key] = {
                        'alpha': alpha,
                        'target_coverage': 1.0 - alpha,
                        'trials': []
                    }

                # Convert row to dict, handling NaN values
                trial_dict = row.to_dict()
                # Replace NaN with None for JSON serialization
                trial_dict = {k: (None if pd.isna(v) else v) for k, v in trial_dict.items()}
                results_by_alpha[alpha_key]['trials'].append(trial_dict)

            # Sort trials by coverage (desc), then claims retained (desc)
            for alpha_key in results_by_alpha:
                results_by_alpha[alpha_key]['trials'].sort(
                    key=lambda x: (
                        -x.get('hard_coverage', 0),
                        -x.get('hard_avg_claims_retained', 0)
                    )
                )

            with open(all_results_json_path, 'w') as f:
                json.dump(results_by_alpha, f, indent=2)

            print(f"  ✓ All results JSON: {all_results_json_path}")
            print(f"     (Contains all {len(results['all_results'])} hyperparameter trials organized by alpha)")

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
            # Handle case when baseline_results is None (--no-baseline flag)
            if results['baseline_results'] is not None:
                baseline = next((b for b in results['baseline_results'] if b['alpha'] == alpha), None)
            else:
                baseline = None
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

        results_path = ResultsManager.save(standard_results, save_dir, prefix=self.config.output_filename)

        print(f"\n{'=' * 80}")
        print(f"All results saved to: {save_dir}")
        print(f"{'=' * 80}\n")

        return save_dir
