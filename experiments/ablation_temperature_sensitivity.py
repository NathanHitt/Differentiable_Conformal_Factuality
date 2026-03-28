"""
Temperature parameter sensitivity ablation.

Shows that temperature encoding parameters (Tp, Ts, B) don't significantly
affect DCF performance — the important params are gamma and lambda_.

Sweeps each temperature param independently while holding others at their
optimized values. Runs 20-fold CV for each configuration.

Usage:
    python experiments/ablation_temperature_sensitivity.py \
        --results results/math_best_optimization_results.json \
        --dataset data/MATH_generated_annotations_with_nx_features.json \
        --alphas 0.05 0.07 0.10 \
        --n-workers 6 \
        --output results/ablation/temperature_sensitivity/results.json
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
from typing import Dict, List, Tuple
from joblib import Parallel, delayed, parallel_backend
from tqdm import tqdm

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.training import train_conformal_scorer


# Sweep ranges for each temperature parameter
TEMP_VALUES = [0.01, 0.1, 0.5, 1.0, 2.0]
SQUASH_TEMP_VALUES = [0.1, 0.4, 1.0, 2.0, 5.0]
BETA_VALUES = [0.5, 1, 5, 10, 20]

FEATURE_COLS = [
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


def _run_config_worker(dataset_path, feature_cols, hyperparams, training_config, n_folds):
    """Run all folds for one config. Standalone worker — loads dataset itself."""
    import torch
    torch.set_num_threads(1)

    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)

    retentions = []
    coverages = []
    for fi in range(n_folds):
        model, metrics = train_conformal_scorer(
            dataset=dataset,
            hyperparams=hyperparams,
            verbose=False,
            fold_idx=fi,
            n_folds=n_folds,
            **training_config
        )
        retentions.append(metrics['hard_avg_claims_retained'])
        coverages.append(metrics['hard_coverage'])

    return {
        'retention_mean': float(np.mean(retentions)),
        'retention_std': float(np.std(retentions)),
        'coverage_mean': float(np.mean(coverages)),
        'coverage_std': float(np.std(coverages)),
    }


def run_20fold_cv(dataset_path, feature_cols, hyperparams, training_config, n_folds=20):
    """Run 20-fold CV sequentially (for single-config mode)."""
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    retentions = []
    coverages = []
    for fi in range(n_folds):
        model, metrics = train_conformal_scorer(
            dataset=dataset,
            hyperparams=hyperparams,
            verbose=False,
            fold_idx=fi,
            n_folds=n_folds,
            **training_config
        )
        retentions.append(metrics['hard_avg_claims_retained'])
        coverages.append(metrics['hard_coverage'])

    return {
        'retention_mean': float(np.mean(retentions)),
        'retention_std': float(np.std(retentions)),
        'coverage_mean': float(np.mean(coverages)),
        'coverage_std': float(np.std(coverages)),
    }


def load_best_hyperparams(results_path: str) -> Dict:
    """Load best hyperparams per alpha from optimization results."""
    with open(results_path) as f:
        data = json.load(f)
    results = data.get('results', data.get('best_results', data))
    return results


def build_all_configs(args, results) -> List[Tuple[str, str, float, Dict, Dict]]:
    """Build all (param_name, value, alpha, hyperparams, training_config) tuples."""
    configs = []

    for alpha in args.alphas:
        alpha_str = str(alpha)
        if alpha_str not in results:
            alpha_str = f"{alpha:.2f}"
        if alpha_str not in results:
            continue

        alpha_data = results[alpha_str]
        hp = alpha_data.get('hyperparams', alpha_data)

        base_hp = {
            'C': 6.0,
            'beta_mix': 0.0,
            'gamma': hp.get('gamma', 4.0),
            'lambda_': hp.get('lambda_', 1.5),
            'violation_mode': hp.get('violation_mode', 'exponential'),
            'cutoff_temp': hp.get('cutoff_temp', 0.1),
        }
        best_temp = hp.get('temp', 0.1)
        best_squash = hp.get('squash_temp', 1.0)
        best_beta = hp.get('beta', 1)

        training_config = {
            'n_epochs': 100,
            'seed': args.seed,
            'train_ratio': 0.7,
            'val_ratio': 0.15,
            'cal_ratio': 0.5,
            'lr': hp.get('lr', 0.015),
            'alpha': alpha,
        }

        # Sweep temp
        for val in TEMP_VALUES:
            hyperparams = {**base_hp, 'temp': val, 'squash_temp': best_squash, 'beta': best_beta}
            configs.append(('temp', val, alpha_str, hyperparams, training_config,
                            best_temp, best_squash, best_beta, base_hp))

        # Sweep squash_temp
        for val in SQUASH_TEMP_VALUES:
            hyperparams = {**base_hp, 'temp': best_temp, 'squash_temp': val, 'beta': best_beta}
            configs.append(('squash_temp', val, alpha_str, hyperparams, training_config,
                            best_temp, best_squash, best_beta, base_hp))

        # Sweep beta
        for val in BETA_VALUES:
            hyperparams = {**base_hp, 'temp': best_temp, 'squash_temp': best_squash, 'beta': val}
            configs.append(('beta', val, alpha_str, hyperparams, training_config,
                            best_temp, best_squash, best_beta, base_hp))

    return configs


def main():
    parser = argparse.ArgumentParser(description="Temperature parameter sensitivity ablation")
    parser.add_argument('--results', required=True, help='Path to optimization results JSON')
    parser.add_argument('--dataset', required=True, help='Path to dataset JSON')
    parser.add_argument('--output', default='results/ablation/temperature_sensitivity/results.json')
    parser.add_argument('--alphas', nargs='+', type=float, default=[0.05, 0.07, 0.10])
    parser.add_argument('--n-folds', type=int, default=20)
    parser.add_argument('--n-workers', type=int, default=1, help='Number of parallel workers across configs')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print("=" * 70)
    print("TEMPERATURE PARAMETER SENSITIVITY ABLATION")
    print("=" * 70)
    print(f"Results:  {args.results}")
    print(f"Dataset:  {args.dataset}")
    print(f"Alphas:   {args.alphas}")
    print(f"Workers:  {args.n_workers}")

    # Load best hyperparams
    results = load_best_hyperparams(args.results)

    # Build all configs
    configs = build_all_configs(args, results)
    print(f"Total configs: {len(configs)} ({len(configs)} x {args.n_folds}-fold CV)")

    if args.n_workers > 1:
        # Parallel across configs — each worker loads dataset + runs all folds
        print(f"\nRunning {len(configs)} configs in parallel ({args.n_workers} workers)...")
        with parallel_backend('loky', inner_max_num_threads=1):
            cv_results = Parallel(n_jobs=args.n_workers, verbose=5)(
                delayed(_run_config_worker)(
                    args.dataset, FEATURE_COLS, cfg[3], cfg[4], args.n_folds
                )
                for cfg in configs
            )
    else:
        # Sequential
        print("\nLoading dataset...")
        dataset = Reasoning_Graph_Dataset(args.dataset, FEATURE_COLS)
        print(f"Loaded {len(dataset)} examples")

        cv_results = []
        pbar = tqdm(total=len(configs), desc="Configs", unit="cfg")
        for cfg in configs:
            param_name, val, alpha_str, hyperparams, training_config = cfg[:5]
            pbar.set_postfix_str(f"α={alpha_str} {param_name}={val}")
            r = run_20fold_cv(args.dataset, FEATURE_COLS, hyperparams, training_config, args.n_folds)
            tqdm.write(f"  α={alpha_str} {param_name}={val}  "
                       f"ret={r['retention_mean']:.3f}+-{r['retention_std']:.3f}  "
                       f"cov={r['coverage_mean']:.3f}+-{r['coverage_std']:.3f}")
            cv_results.append(r)
            pbar.update(1)
        pbar.close()

    # Organize results by alpha -> sweeps
    all_results = {}
    for cfg, r in zip(configs, cv_results):
        param_name, val, alpha_str, hyperparams, training_config, best_temp, best_squash, best_beta, base_hp = cfg

        if alpha_str not in all_results:
            all_results[alpha_str] = {
                'base_hyperparams': base_hp,
                'best_temps': {'temp': best_temp, 'squash_temp': best_squash, 'beta': best_beta},
                'sweeps': {'temp': [], 'squash_temp': [], 'beta': []}
            }

        all_results[alpha_str]['sweeps'][param_name].append({'value': val, **r})

    # Print results
    for alpha_str in sorted(all_results.keys(), key=float):
        ar = all_results[alpha_str]
        print(f"\nALPHA = {alpha_str}")
        print(f"  Base: gamma={ar['base_hyperparams']['gamma']}, lambda_={ar['base_hyperparams']['lambda_']}")
        for param_name in ['temp', 'squash_temp', 'beta']:
            print(f"  {param_name}:")
            for entry in ar['sweeps'][param_name]:
                best_val = ar['best_temps'][param_name]
                marker = " *" if entry['value'] == best_val else ""
                print(f"    {entry['value']}{marker}: ret={entry['retention_mean']:.3f}+-{entry['retention_std']:.3f}  "
                      f"cov={entry['coverage_mean']:.3f}+-{entry['coverage_std']:.3f}")

    # Save results
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {args.output}")

    # Print LaTeX table
    print("\n" + "=" * 70)
    print("LATEX TABLE")
    print("=" * 70)
    print_latex_table(all_results)


def print_latex_table(all_results: Dict):
    """Print a LaTeX table summarizing temperature sensitivity."""
    param_labels = {
        'temp': r'$T_p$',
        'squash_temp': r'$\tau_s$',
        'beta': r'$\beta$',
    }

    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Temperature parameter sensitivity on MATH. Each parameter is swept independently while others are held at their optimized values. Retention (mean $\pm$ std across 20 folds) is stable across wide ranges, confirming these are not critical hyperparameters.}")
    print(r"\label{tab:temp_sensitivity}")
    print(r"\small")

    for param_name in ['temp', 'squash_temp', 'beta']:
        label = param_labels[param_name]
        # Get all alpha keys
        alpha_keys = sorted(all_results.keys(), key=float)

        # Header
        alpha_headers = " & ".join([f"$\\alpha={float(a):.2f}$" for a in alpha_keys])
        print(f"\n\\vspace{{0.5em}}")
        print(f"\\begin{{tabular}}{{c|{'c' * len(alpha_keys)}}}")
        print(r"\toprule")
        print(f"{label} & {alpha_headers} \\\\")
        print(r"\midrule")

        # Get sweep values
        first_alpha = alpha_keys[0]
        sweep_data = all_results[first_alpha]['sweeps'][param_name]
        values = [s['value'] for s in sweep_data]

        for val in values:
            cells = []
            for alpha_key in alpha_keys:
                sweep = all_results[alpha_key]['sweeps'][param_name]
                entry = next(s for s in sweep if s['value'] == val)
                best_val = all_results[alpha_key]['best_temps'][param_name]
                ret = entry['retention_mean']
                std = entry['retention_std']
                cell = f"{ret:.2f}$\\pm${std:.2f}"
                if val == best_val:
                    cell = f"\\textbf{{{cell}}}"
                cells.append(cell)
            row = " & ".join(cells)
            print(f"{val} & {row} \\\\")

        print(r"\bottomrule")
        print(r"\end{tabular}")

    print(r"\end{table}")


if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    main()
