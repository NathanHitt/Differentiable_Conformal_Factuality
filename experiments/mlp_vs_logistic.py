"""
Compare LogisticClaimScorer vs ShallowMLPClaimScorer on MATH 407.

Runs 20-fold CV with both models using the same hyperparams, collecting
per-fold metrics for paired statistical comparison.

Usage:
    python experiments/mlp_vs_logistic.py --alpha 0.06
    python experiments/mlp_vs_logistic.py --alpha 0.06 --n-workers 6
    python experiments/mlp_vs_logistic.py --alpha 0.06 --hidden-dims 8 16 32 --dropouts 0.1 0.2 0.3
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import traceback
import numpy as np
from scipy import stats
from itertools import product
from joblib import Parallel, delayed, parallel_backend
from tqdm import tqdm

from src.models import LogisticClaimScorer, ShallowMLPClaimScorer


# ---------------------------------------------------------------------------
# Worker-local dataset cache (same pattern as optimization_framework.py)
# Each loky worker loads the dataset ONCE, then reuses it.
# ---------------------------------------------------------------------------
_worker_dataset = None
_worker_dataset_key = None


def _ensure_worker_dataset(dataset_path, feature_cols):
    """Load dataset in worker process if not already cached."""
    global _worker_dataset, _worker_dataset_key
    key = (dataset_path, tuple(feature_cols))
    if _worker_dataset is None or _worker_dataset_key != key:
        from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
        _worker_dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
        _worker_dataset_key = key
    return _worker_dataset


def _run_fold_in_worker(fold_idx, n_folds, dataset_path, feature_cols,
                        hyperparams, training_config, alpha, beta_mix,
                        seed, model_class_name, model_kwargs):
    """Run a single fold in a worker process (standalone, no pickling issues)."""
    try:
        dataset = _ensure_worker_dataset(dataset_path, feature_cols)

        # Reconstruct model class from name
        from src.models import LogisticClaimScorer, ShallowMLPClaimScorer
        model_classes = {
            'LogisticClaimScorer': LogisticClaimScorer,
            'ShallowMLPClaimScorer': ShallowMLPClaimScorer,
        }
        model_class = model_classes[model_class_name]

        # Override model class in hyperparams
        hp = dict(hyperparams)
        hp['model_class'] = model_class_name
        hp['model_kwargs'] = model_kwargs

        from src.training import train_conformal_scorer, HardEvaluator
        from src.utilities import split_dataset

        # Learned model
        model, metrics = train_conformal_scorer(
            dataset=dataset,
            hyperparams=hp,
            verbose=False,
            fold_idx=fold_idx,
            n_folds=n_folds,
            **training_config
        )

        # CF baseline (same fold split)
        _, val_idx, test_idx = split_dataset(
            dataset,
            training_config.get('train_ratio', 0.7),
            training_config.get('val_ratio', 0.15),
            seed,
            fold_idx=fold_idx,
            n_folds=n_folds
        )

        # Fixed noise (same seed = same noise)
        np.random.seed(seed)
        noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

        evaluator = HardEvaluator(dataset, noise_dict, beta_mix)
        baseline_metrics = evaluator.evaluate(val_idx, test_idx, alpha, model=None,
                                              score_type='frequency-score', n_trials=1)

        return {
            'fold_idx': fold_idx,
            'learned': {
                'coverage': metrics.get('hard_coverage', 0.0),
                'avg_claims_retained': metrics.get('hard_avg_claims_retained', 0.0),
                'precision': metrics.get('hard_precision', 0.0),
            },
            'baseline': {
                'coverage': baseline_metrics.get('hard_coverage', 0.0),
                'avg_claims_retained': baseline_metrics.get('hard_avg_claims_retained', 0.0),
                'precision': baseline_metrics.get('hard_precision', 0.0),
            }
        }
    except Exception as e:
        print(f"\n[ERROR] Fold {fold_idx} failed: {type(e).__name__}: {e}",
              file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        return None


def run_model_config_parallel(dataset_path, feature_cols, hyperparams, training_config,
                              alpha, beta_mix, n_folds, seed, model_class, model_kwargs,
                              label, n_workers):
    """Run all folds for a single model configuration, optionally in parallel."""
    print(f"\n  {label} ({model_class.__name__}, kwargs={model_kwargs})")

    common_kwargs = dict(
        n_folds=n_folds,
        dataset_path=dataset_path,
        feature_cols=feature_cols,
        hyperparams=hyperparams,
        training_config=training_config,
        alpha=alpha,
        beta_mix=beta_mix,
        seed=seed,
        model_class_name=model_class.__name__,
        model_kwargs=model_kwargs,
    )

    if n_workers > 1:
        # Parallel execution using loky backend
        with parallel_backend('loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=n_workers, verbose=0)(
                delayed(_run_fold_in_worker)(fold_idx=fi, **common_kwargs)
                for fi in tqdm(range(n_folds), desc=f"  {label[:30]}", ncols=90)
            )
    else:
        # Sequential execution
        results = []
        for fi in tqdm(range(n_folds), desc=f"  {label[:30]}", ncols=90):
            results.append(_run_fold_in_worker(fold_idx=fi, **common_kwargs))

    # Filter out failed folds
    fold_results = [r for r in results if r is not None]

    if not fold_results:
        print(f"  ALL FOLDS FAILED for {label}")
        return None

    # Print per-fold results
    print(f"  {'Fold':<6} {'Coverage':>10} {'Retention':>10} {'Precision':>10}")
    print(f"  " + "-" * 38)
    for r in sorted(fold_results, key=lambda x: x['fold_idx']):
        lr = r['learned']
        print(f"  {r['fold_idx']+1:<6} {lr['coverage']:>10.4f} {lr['avg_claims_retained']:>10.3f} "
              f"{lr['precision']:>10.3f}")

    # Aggregate
    coverages = [r['learned']['coverage'] for r in fold_results]
    retentions = [r['learned']['avg_claims_retained'] for r in fold_results]
    precisions = [r['learned']['precision'] for r in fold_results]

    print(f"  {'Mean':<6} {np.mean(coverages):>10.4f} {np.mean(retentions):>10.3f} "
          f"{np.mean(precisions):>10.3f}")
    print(f"  {'Std':<6} {np.std(coverages):>10.4f} {np.std(retentions):>10.3f} "
          f"{np.std(precisions):>10.3f}")

    return {
        'label': label,
        'model_class': model_class.__name__,
        'model_kwargs': model_kwargs,
        'fold_results': fold_results,
        'coverage_per_fold': coverages,
        'retention_per_fold': retentions,
        'precision_per_fold': precisions,
        'coverage_mean': float(np.mean(coverages)),
        'coverage_std': float(np.std(coverages)),
        'retention_mean': float(np.mean(retentions)),
        'retention_std': float(np.std(retentions)),
        'precision_mean': float(np.mean(precisions)),
        'precision_std': float(np.std(precisions)),
    }


def paired_comparison(result_a, result_b):
    """Paired t-test and Wilcoxon test between two model configs."""
    ret_a = np.array(result_a['retention_per_fold'])
    ret_b = np.array(result_b['retention_per_fold'])
    diff = ret_a - ret_b

    t_stat, t_p = stats.ttest_rel(ret_a, ret_b)

    if np.all(diff == 0):
        w_stat, w_p = 0.0, 1.0
    else:
        try:
            w_stat, w_p = stats.wilcoxon(ret_a, ret_b, alternative='two-sided')
        except ValueError:
            w_stat, w_p = 0.0, 1.0

    cohens_d = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) > 0 else 0

    return {
        'mean_diff': float(np.mean(diff)),
        'std_diff': float(np.std(diff, ddof=1)),
        'paired_t': {'t': float(t_stat), 'p': float(t_p)},
        'wilcoxon': {'W': float(w_stat), 'p': float(w_p)},
        'cohens_d': float(cohens_d),
        'a_wins': int(np.sum(diff > 0)),
        'b_wins': int(np.sum(diff < 0)),
        'ties': int(np.sum(diff == 0)),
    }


def main():
    parser = argparse.ArgumentParser(description="MLP vs Logistic scorer comparison")
    parser.add_argument('--alpha', type=float, default=0.06,
                       help='Alpha level to test')
    parser.add_argument('--dataset', type=str,
                       default='data/MATH_annotated_final.json',
                       help='Path to dataset')
    parser.add_argument('--results', type=str,
                       default='results/math_best_optimization_results_407.json',
                       help='Path to optimization results (for hyperparams)')
    parser.add_argument('--hidden-dims', nargs='+', type=int, default=[8, 16, 32],
                       help='Hidden dimensions to sweep')
    parser.add_argument('--dropouts', nargs='+', type=float, default=[0.1, 0.2, 0.3],
                       help='Dropout rates to sweep')
    parser.add_argument('--n-folds', type=int, default=20)
    parser.add_argument('--n-workers', type=int, default=1,
                       help='Number of parallel workers (default: 1 = sequential)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default=None,
                       help='Output path (default: results/mlp_vs_logistic_a{alpha}.json)')

    args = parser.parse_args()

    if args.output is None:
        args.output = f'results/mlp_vs_logistic_a{args.alpha:.2f}.json'

    print("=" * 70)
    print(f"MLP vs LOGISTIC COMPARISON — alpha={args.alpha}")
    print(f"Mode: {'PARALLEL' if args.n_workers > 1 else 'SEQUENTIAL'} "
          f"({args.n_workers} worker{'s' if args.n_workers > 1 else ''})")
    print("=" * 70)

    # Force CPU in multi-worker mode (MPS doesn't support multi-process)
    original_device = os.environ.get('PYTORCH_DEVICE', None)
    if args.n_workers > 1:
        os.environ['PYTORCH_DEVICE'] = 'cpu'
        print("Device: CPU (forced for multi-worker mode)")

    try:
        _run_experiment(args)
    finally:
        # Restore original device setting
        if args.n_workers > 1:
            if original_device is not None:
                os.environ['PYTORCH_DEVICE'] = original_device
            else:
                os.environ.pop('PYTORCH_DEVICE', None)


def _run_experiment(args):
    """Main experiment logic (separated for device cleanup in finally block)."""

    # Load hyperparams from optimization results
    with open(args.results) as f:
        opt_results = json.load(f)

    alpha_str = str(args.alpha)
    if alpha_str not in opt_results['results']:
        alpha_str = f"{args.alpha:.2f}"
    if alpha_str not in opt_results['results']:
        print(f"ERROR: alpha={args.alpha} not found in results")
        return

    alpha_data = opt_results['results'][alpha_str]
    hp = alpha_data['hyperparams']

    hyperparams = {
        'C': 6.0,
        'beta_mix': 0.0,
        'gamma': hp.get('gamma', 4.0),
        'lambda_': hp.get('lambda_', 1.5),
        'beta': hp.get('beta', 1),
        'temp': hp.get('temp', 0.1),
        'violation_mode': hp.get('violation_mode', 'exponential'),
        'squash_temp': hp.get('squash_temp', 1.0),
        'cutoff_temp': hp.get('cutoff_temp', 0.1),
    }

    training_config = {
        'n_epochs': 100,
        'seed': args.seed,
        'train_ratio': 0.7,
        'val_ratio': 0.15,
        'cal_ratio': 0.5,
        'lr': hp.get('lr', 0.015),
        'alpha': args.alpha,
    }

    baseline = alpha_data.get('baseline', {})
    beta_mix = baseline.get('beta_mix', 0.0)

    feature_cols = [
        'frequency-score', 'claim_index', 'coherent_to_ancestors',
        'inference_gap_size', 'has_missing_dependencies',
        'has_unnecessary_dependencies', 'problem_relevance', 'uses_problem_data',
        'linear_equations', 'quadratic_equations', 'polynomial_algebra',
        'rational_expressions', 'exponents_logarithms', 'inequalities',
        'sequences_series', 'functions', 'word_problems', 'coordinate_geometry',
        'abstract_algebra', 'complex_numbers',
        'nx_in_degree', 'nx_out_degree', 'nx_pagerank', 'nx_betweenness',
        'nx_closeness', 'nx_clustering', 'nx_is_source', 'nx_is_sink',
        'nx_reachability', 'nx_depth_from_sources'
    ]

    print(f"\nHyperparams: gamma={hyperparams['gamma']}, lambda={hyperparams['lambda_']}, "
          f"temp={hyperparams['temp']}, squash_temp={hyperparams['squash_temp']}")
    print(f"Training: lr={training_config['lr']}, epochs={training_config['n_epochs']}, "
          f"n_folds={args.n_folds}")
    print(f"Baseline beta_mix={beta_mix}")

    # Pre-load dataset for display (workers cache their own copy)
    from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
    print(f"\nLoading dataset: {args.dataset}")
    dataset = Reasoning_Graph_Dataset(args.dataset, feature_cols)
    print(f"Loaded {len(dataset)} examples, {len(feature_cols)} features")

    all_results = {}

    # 1. Logistic baseline
    print(f"\n{'='*70}")
    print(f"MODEL 1: LogisticClaimScorer (31 params)")
    print(f"{'='*70}")

    logistic_result = run_model_config_parallel(
        args.dataset, feature_cols, hyperparams, training_config,
        args.alpha, beta_mix, args.n_folds, args.seed,
        LogisticClaimScorer, {},
        "Logistic (30->1)", args.n_workers
    )
    if logistic_result:
        all_results['logistic'] = logistic_result

    # 2. Shallow MLP sweep
    configs = list(product(args.hidden_dims, args.dropouts))
    print(f"\n{'='*70}")
    print(f"MODEL 2: ShallowMLPClaimScorer sweep ({len(configs)} configs)")
    print(f"{'='*70}")

    best_mlp = None
    best_mlp_ret = -float('inf')

    for hidden_dim, dropout in configs:
        n_params = (30 * hidden_dim + hidden_dim) + (hidden_dim * 1 + 1)
        label = f"MLP h={hidden_dim} d={dropout} ({n_params} params)"

        mlp_result = run_model_config_parallel(
            args.dataset, feature_cols, hyperparams, training_config,
            args.alpha, beta_mix, args.n_folds, args.seed,
            ShallowMLPClaimScorer, {'hidden_dim': hidden_dim, 'dropout': dropout},
            label, args.n_workers
        )

        if mlp_result is None:
            continue

        key = f"mlp_h{hidden_dim}_d{dropout}"
        all_results[key] = mlp_result

        # Track best MLP config (by retention, must meet coverage)
        target = 1 - args.alpha
        if mlp_result['coverage_mean'] >= target - 0.01 and mlp_result['retention_mean'] > best_mlp_ret:
            best_mlp_ret = mlp_result['retention_mean']
            best_mlp = key

    # Paired comparisons
    if 'logistic' not in all_results:
        print("ERROR: Logistic baseline failed, cannot compare.")
        return

    print(f"\n{'='*70}")
    print(f"PAIRED COMPARISONS")
    print(f"{'='*70}")

    comparisons = {}
    logistic_r = all_results['logistic']

    print(f"\n{'Config':<30} {'Ret Mean':>10} {'vs Logistic':>12} {'p-val':>10} {'Sig?':>6} "
          f"{'Wins':>6}")
    print("-" * 76)

    # Print logistic first
    print(f"{'Logistic':<30} {logistic_r['retention_mean']:>10.3f} {'--':>12} {'--':>10} {'--':>6} {'--':>6}")

    for key, result in all_results.items():
        if key == 'logistic':
            continue

        comp = paired_comparison(result, logistic_r)
        comparisons[f"{key}_vs_logistic"] = comp

        sig = "***" if comp['paired_t']['p'] < 0.001 else \
              "**" if comp['paired_t']['p'] < 0.01 else \
              "*" if comp['paired_t']['p'] < 0.05 else "ns"

        print(f"{result['label'][:30]:<30} {result['retention_mean']:>10.3f} "
              f"{comp['mean_diff']:>+12.3f} {comp['paired_t']['p']:>10.4f} {sig:>6} "
              f"{comp['a_wins']}/{comp['b_wins']}/{comp['ties']}")

    if best_mlp:
        print(f"\nBest MLP config: {all_results[best_mlp]['label']}")
        comp = comparisons.get(f"{best_mlp}_vs_logistic", {})
        print(f"  Retention: {all_results[best_mlp]['retention_mean']:.3f} vs "
              f"{logistic_r['retention_mean']:.3f} (diff: {comp.get('mean_diff', 0):+.3f})")
        print(f"  Coverage:  {all_results[best_mlp]['coverage_mean']:.4f} vs "
              f"{logistic_r['coverage_mean']:.4f}")
        print(f"  Paired t p-value: {comp.get('paired_t', {}).get('p', 1):.4f}")
        print(f"  Cohen's d: {comp.get('cohens_d', 0):.3f}")

    # Save
    output = {
        'config': {
            'alpha': args.alpha,
            'dataset': args.dataset,
            'n_folds': args.n_folds,
            'n_workers': args.n_workers,
            'seed': args.seed,
            'hyperparams': hyperparams,
            'training_config': training_config,
            'beta_mix': beta_mix,
        },
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'fold_results'}
                    for k, v in all_results.items()},
        'comparisons': comparisons,
        'best_mlp': best_mlp,
    }

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()
