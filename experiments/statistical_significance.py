"""
Statistical significance tests for DCF vs CF baseline.

Re-evaluates optimal hyperparams across 20-fold CV, saving per-fold results,
then computes paired t-test and Wilcoxon signed-rank test.

Works with any results file (MATH 202, MATH 407, FELM) that has the standard format.

Usage:
    # MATH 407
    python experiments/statistical_significance.py \
        --results results/math_best_optimization_results_407.json \
        --dataset data/MATH_annotated_final.json \
        --output results/statistical_significance_math_407.json

    # MATH 202 (paper results)
    python experiments/statistical_significance.py \
        --results results/math_best_results.json \
        --dataset data/MATH_generated_annotations_with_nx_features.json \
        --output results/statistical_significance_math_202.json

    # FELM
    python experiments/statistical_significance.py \
        --results results/felm_warm_start/dataset/optimization_results_felm_warm_start.json \
        --dataset data/FELM_annotated.json \
        --output results/statistical_significance_felm.json
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
from collections import defaultdict
from joblib import Parallel, delayed, parallel_backend

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.training import train_conformal_scorer, HardEvaluator
from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile, split_dataset


def evaluate_dcf_single_fold(
    dataset: Reasoning_Graph_Dataset,
    hyperparams: Dict,
    training_config: Dict,
    alpha: float,
    fold_idx: int,
    n_folds: int
) -> Dict[str, float]:
    """Train and evaluate DCF on a single fold. Returns per-fold metrics."""
    model, metrics = train_conformal_scorer(
        dataset=dataset,
        hyperparams=hyperparams,
        verbose=False,
        fold_idx=fold_idx,
        n_folds=n_folds,
        **training_config
    )
    return {
        'coverage': metrics.get('hard_coverage', 0.0),
        'avg_claims_retained': metrics.get('hard_avg_claims_retained', 0.0),
        'precision': metrics.get('hard_precision', 0.0),
    }


def evaluate_baseline_single_fold(
    dataset: Reasoning_Graph_Dataset,
    noise_dict: Dict,
    alpha: float,
    beta_mix: float,
    val_indices: List[int],
    test_indices: List[int]
) -> Dict[str, float]:
    """Evaluate CF baseline on a single fold. Returns per-fold metrics."""
    evaluator = HardEvaluator(dataset, noise_dict, beta_mix)
    metrics = evaluator.evaluate(val_indices, test_indices, alpha, model=None,
                                 score_type='frequency-score', n_trials=1)
    return {
        'coverage': metrics.get('hard_coverage', 0.0),
        'avg_claims_retained': metrics.get('hard_avg_claims_retained', 0.0),
        'precision': metrics.get('hard_precision', 0.0),
    }


def _run_single_fold(
    dataset: Reasoning_Graph_Dataset,
    hyperparams: Dict,
    training_config: Dict,
    alpha: float,
    beta_mix: float,
    noise_dict: Dict,
    fold_idx: int,
    n_folds: int,
    seed: int
) -> Dict:
    """Run both DCF and CF baseline for a single fold. Used by joblib workers."""
    # DCF (learned model)
    dcf_result = evaluate_dcf_single_fold(
        dataset, hyperparams, training_config,
        alpha, fold_idx, n_folds
    )

    # CF baseline - same fold split
    _, val_idx, test_idx = split_dataset(
        dataset,
        training_config.get('train_ratio', 0.7),
        training_config.get('val_ratio', 0.15),
        seed,
        fold_idx=fold_idx,
        n_folds=n_folds
    )
    cf_result = evaluate_baseline_single_fold(
        dataset, noise_dict, alpha, beta_mix,
        val_idx, test_idx
    )

    return {
        'fold_idx': fold_idx,
        'dcf': dcf_result,
        'cf': cf_result,
    }


def run_significance_for_alpha(
    dataset: Reasoning_Graph_Dataset,
    alpha: float,
    hyperparams: Dict,
    training_config: Dict,
    beta_mix: float,
    n_folds: int = 20,
    seed: int = 42,
    n_workers: int = 1
) -> Dict:
    """
    Run 20-fold CV for both DCF and CF baseline, collect per-fold results,
    and compute statistical significance tests.
    """
    print(f"\n{'='*70}")
    print(f"ALPHA = {alpha} (target coverage = {1-alpha:.0%})")
    print(f"{'='*70}")

    # Fixed noise for baseline (same as optimization framework)
    np.random.seed(seed)
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

    # Force CPU in multi-worker mode to avoid MPS/CUDA conflicts
    original_device = os.environ.get('PYTORCH_DEVICE', None)
    if n_workers > 1:
        os.environ['PYTORCH_DEVICE'] = 'cpu'

    try:
        if n_workers > 1:
            print(f"  Running {n_folds} folds in parallel ({n_workers} workers)...")
            with parallel_backend('loky', inner_max_num_threads=1):
                fold_results = Parallel(n_jobs=n_workers, verbose=0)(
                    delayed(_run_single_fold)(
                        dataset, hyperparams, training_config,
                        alpha, beta_mix, noise_dict,
                        fold_idx, n_folds, seed
                    )
                    for fold_idx in range(n_folds)
                )
        else:
            fold_results = []
            for fold_idx in range(n_folds):
                print(f"  Fold {fold_idx+1}/{n_folds}...", end=" ", flush=True)
                result = _run_single_fold(
                    dataset, hyperparams, training_config,
                    alpha, beta_mix, noise_dict,
                    fold_idx, n_folds, seed
                )
                fold_results.append(result)
                print(f"DCF ret={result['dcf']['avg_claims_retained']:.3f}, "
                      f"CF ret={result['cf']['avg_claims_retained']:.3f}, "
                      f"diff={result['dcf']['avg_claims_retained'] - result['cf']['avg_claims_retained']:+.3f}")
    finally:
        # Restore original device setting
        if n_workers > 1:
            if original_device is not None:
                os.environ['PYTORCH_DEVICE'] = original_device
            else:
                os.environ.pop('PYTORCH_DEVICE', None)

    # Sort by fold_idx to ensure deterministic ordering
    fold_results.sort(key=lambda x: x['fold_idx'])

    dcf_retention = [r['dcf']['avg_claims_retained'] for r in fold_results]
    dcf_coverage = [r['dcf']['coverage'] for r in fold_results]
    cf_retention = [r['cf']['avg_claims_retained'] for r in fold_results]
    cf_coverage = [r['cf']['coverage'] for r in fold_results]

    # Print per-fold results (for parallel mode, print after completion)
    if n_workers > 1:
        for r in fold_results:
            print(f"  Fold {r['fold_idx']+1}/{n_folds}: "
                  f"DCF ret={r['dcf']['avg_claims_retained']:.3f}, "
                  f"CF ret={r['cf']['avg_claims_retained']:.3f}, "
                  f"diff={r['dcf']['avg_claims_retained'] - r['cf']['avg_claims_retained']:+.3f}")

    # Convert to arrays
    dcf_ret = np.array(dcf_retention)
    cf_ret = np.array(cf_retention)
    differences = dcf_ret - cf_ret

    # Statistical tests on retention differences
    # 1. Paired t-test
    t_stat, t_pvalue = stats.ttest_rel(dcf_ret, cf_ret)

    # 2. Wilcoxon signed-rank test (non-parametric)
    # Handle case where all differences are 0
    if np.all(differences == 0):
        w_stat, w_pvalue = 0.0, 1.0
    else:
        w_stat, w_pvalue = stats.wilcoxon(dcf_ret, cf_ret, alternative='two-sided')

    # Summary stats
    mean_diff = np.mean(differences)
    std_diff = np.std(differences, ddof=1)
    se_diff = std_diff / np.sqrt(n_folds)

    # 95% CI for mean difference
    ci_low = mean_diff - 1.96 * se_diff
    ci_high = mean_diff + 1.96 * se_diff

    # Effect size (Cohen's d for paired samples)
    cohens_d = mean_diff / std_diff if std_diff > 0 else 0.0

    print(f"\n  Results:")
    print(f"    DCF retention: {np.mean(dcf_ret):.3f} ± {np.std(dcf_ret):.3f}")
    print(f"    CF  retention: {np.mean(cf_ret):.3f} ± {np.std(cf_ret):.3f}")
    print(f"    Mean diff:     {mean_diff:+.3f} ± {std_diff:.3f}")
    print(f"    95% CI:        [{ci_low:+.3f}, {ci_high:+.3f}]")
    print(f"    Paired t-test: t={t_stat:.3f}, p={t_pvalue:.4f} {'***' if t_pvalue < 0.001 else '**' if t_pvalue < 0.01 else '*' if t_pvalue < 0.05 else 'ns'}")
    print(f"    Wilcoxon:      W={w_stat:.1f}, p={w_pvalue:.4f} {'***' if w_pvalue < 0.001 else '**' if w_pvalue < 0.01 else '*' if w_pvalue < 0.05 else 'ns'}")
    print(f"    Cohen's d:     {cohens_d:.3f} ({'large' if abs(cohens_d) > 0.8 else 'medium' if abs(cohens_d) > 0.5 else 'small' if abs(cohens_d) > 0.2 else 'negligible'})")

    return {
        'alpha': alpha,
        'n_folds': n_folds,
        'dcf_retention_per_fold': dcf_ret.tolist(),
        'cf_retention_per_fold': cf_ret.tolist(),
        'dcf_coverage_per_fold': dcf_coverage,
        'cf_coverage_per_fold': cf_coverage,
        'dcf_retention_mean': float(np.mean(dcf_ret)),
        'dcf_retention_std': float(np.std(dcf_ret)),
        'cf_retention_mean': float(np.mean(cf_ret)),
        'cf_retention_std': float(np.std(cf_ret)),
        'mean_difference': float(mean_diff),
        'std_difference': float(std_diff),
        'ci_95_low': float(ci_low),
        'ci_95_high': float(ci_high),
        'paired_t_test': {
            't_statistic': float(t_stat),
            'p_value': float(t_pvalue),
            'significant_005': bool(t_pvalue < 0.05),
            'significant_001': bool(t_pvalue < 0.01)
        },
        'wilcoxon_test': {
            'W_statistic': float(w_stat),
            'p_value': float(w_pvalue),
            'significant_005': bool(w_pvalue < 0.05),
            'significant_001': bool(w_pvalue < 0.01)
        },
        'cohens_d': float(cohens_d),
        'beta_mix': beta_mix,
        'hyperparams': hyperparams
    }


def load_results(results_path: str) -> Dict:
    """Load results file and extract per-alpha hyperparams.

    Supports multiple formats:
    - 407 format: {"results": {"0.05": {"hyperparams": {...}, "baseline": {...}}}}
    - 202 format: {"best_results": {"0.05": {"gamma": ..., "baseline_coverage": ...}}}
    """
    with open(results_path) as f:
        data = json.load(f)

    results = data.get('results', data.get('results_by_alpha', data.get('best_results', data)))
    return results


def main():
    parser = argparse.ArgumentParser(description="Statistical significance tests for DCF vs CF")
    parser.add_argument('--results', required=True, help='Path to optimization results JSON')
    parser.add_argument('--dataset', required=True, help='Path to dataset JSON')
    parser.add_argument('--output', default='results/statistical_significance.json',
                       help='Output path for significance results')
    parser.add_argument('--alphas', nargs='+', type=float, default=None,
                       help='Specific alphas to test (default: all in results)')
    parser.add_argument('--n-folds', type=int, default=20)
    parser.add_argument('--n-workers', type=int, default=-1,
                       help='Number of parallel workers (-1 = all CPUs, 1 = sequential)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--feature-cols', nargs='+', default=None,
                       help='Feature columns (default: auto-detect from dataset)')

    args = parser.parse_args()

    print("=" * 70)
    print("STATISTICAL SIGNIFICANCE TESTS: DCF vs CF Baseline")
    print("=" * 70)
    print(f"Results:  {args.results}")
    print(f"Dataset:  {args.dataset}")
    print(f"Output:   {args.output}")
    print(f"Workers:  {args.n_workers} (-1 = all CPUs)")

    # Load results to get hyperparams
    results = load_results(args.results)

    # Determine alphas
    if args.alphas:
        alphas = args.alphas
    else:
        alphas = sorted([float(k) for k in results.keys()])
    print(f"Alphas:  {alphas}")

    # Load dataset
    print("\nLoading dataset...")
    # Auto-detect feature columns from the first result's hyperparams or use defaults
    feature_cols = args.feature_cols
    if feature_cols is None:
        # Use standard feature set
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
    dataset = Reasoning_Graph_Dataset(args.dataset, feature_cols)
    print(f"Loaded {len(dataset)} examples")

    # Run significance tests for each alpha
    all_results = {}

    for alpha in alphas:
        # Try multiple key formats: "0.1", "0.10", etc.
        alpha_str = str(alpha)
        if alpha_str not in results:
            alpha_str = f"{alpha:.2f}"
        if alpha_str not in results:
            print(f"\nSkipping alpha={alpha} (not in results)")
            continue

        alpha_data = results[alpha_str]

        # Extract hyperparams — support both 407 format (nested) and 202 format (flat)
        hp = alpha_data.get('hyperparams', alpha_data)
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

        # Training config
        training_config = {
            'n_epochs': 100,
            'seed': args.seed,
            'train_ratio': 0.7,
            'val_ratio': 0.15,
            'cal_ratio': 0.5,
            'lr': hp.get('lr', 0.015),
            'alpha': alpha,
        }

        # Get baseline beta_mix — support both formats
        baseline = alpha_data.get('baseline', {})
        beta_mix = baseline.get('beta_mix', alpha_data.get('beta_mix', 0.0))

        result = run_significance_for_alpha(
            dataset, alpha, hyperparams, training_config,
            beta_mix, n_folds=args.n_folds, seed=args.seed,
            n_workers=args.n_workers
        )
        all_results[alpha_str] = result

    # Save results
    output = {
        'config': {
            'results_file': args.results,
            'dataset': args.dataset,
            'n_folds': args.n_folds,
            'seed': args.seed,
        },
        'results_by_alpha': all_results,
        'summary': {}
    }

    # Create summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Alpha':<8} {'DCF Ret':<12} {'CF Ret':<12} {'Diff':<12} {'t p-val':<12} {'W p-val':<12} {'Cohen d':<10} {'Sig?'}")
    print("-" * 90)

    for alpha_str in sorted(all_results.keys(), key=float):
        r = all_results[alpha_str]
        sig = "***" if r['paired_t_test']['p_value'] < 0.001 else \
              "**" if r['paired_t_test']['p_value'] < 0.01 else \
              "*" if r['paired_t_test']['p_value'] < 0.05 else "ns"
        print(f"{float(alpha_str):<8.2f} "
              f"{r['dcf_retention_mean']:<12.3f} "
              f"{r['cf_retention_mean']:<12.3f} "
              f"{r['mean_difference']:<+12.3f} "
              f"{r['paired_t_test']['p_value']:<12.4f} "
              f"{r['wilcoxon_test']['p_value']:<12.4f} "
              f"{r['cohens_d']:<10.3f} "
              f"{sig}")

    output['summary'] = {
        alpha_str: {
            'dcf_retention': r['dcf_retention_mean'],
            'cf_retention': r['cf_retention_mean'],
            'difference': r['mean_difference'],
            'paired_t_pvalue': r['paired_t_test']['p_value'],
            'wilcoxon_pvalue': r['wilcoxon_test']['p_value'],
            'cohens_d': r['cohens_d'],
            'significant_005': bool(r['paired_t_test']['significant_005'])
        }
        for alpha_str, r in all_results.items()
    }

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()
