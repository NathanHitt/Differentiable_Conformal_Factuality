#!/usr/bin/env python3
"""
Ablation study comparing different conformal factuality methods on MATH dataset.

Compares:
1. Differentiable conformal factuality (learned model) - from existing results
2. Hard conformal with NX reachability features only
3. Hard conformal with claim index only
4. Hard conformal with frequency-score only
5. XGBoost classifier trained for accuracy + post-hoc conformal calibration

For each baseline, we find the optimal beta_mix parameter using proper K-fold CV.

Methodology (FAIR COMPARISON):
- Uses K-fold cross-validation with random fold assignment (sklearn KFold, seed=42)
- Fixed noise across all folds and beta values (matching learned model)
- EXCLUDES validation set from calibration to match learned model's data usage:
  * Learned model: train (optimize) + val (early stopping) + test (eval)
  * Hard baseline: train (calibrate) + [EXCLUDE val] + test (eval)
- This ensures both methods use EXACTLY the same amount of data
- Graph-level coverage: checks if predicted subgraph is coherently factual
- Selects beta_mix that maximizes claims retained while meeting coverage target

Default: 20-fold CV for consistency with optimization
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, List, Tuple
import copy
import random

from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile, generate_kfold_splits

# XGBoost feature columns (same features available to DCF learned model)
XGBOOST_FEATURE_COLS = [
    'frequency-score',
    'claim_index',
    'coherent_to_ancestors',
    'inference_gap_size',
    'has_missing_dependencies',
    'has_unnecessary_dependencies',
    'problem_relevance',
    'uses_problem_data',
    'nx_in_degree',
    'nx_out_degree',
    'nx_pagerank',
    'nx_betweenness',
    'nx_closeness',
    'nx_clustering',
    'nx_is_source',
    'nx_is_sink',
    'nx_reachability',
    'nx_depth_from_sources',
]


def evaluate_baseline_with_beta_sweep(
    data_path: str,
    alpha: float,
    score_type: str,
    beta_values: List[float],
    n_folds: int = 20,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    exclude_val_set: bool = True
) -> Tuple[float, Dict]:
    """
    Sweep over beta_mix values to find optimal one for a given baseline using proper K-fold CV.

    FAIR COMPARISON with learned model:
    - Fixed noise across all folds and beta values (matching learned model)
    - Proper K-fold CV with random fold assignment using sklearn KFold (matching learned model)
    - EXCLUDES validation set from calibration (matching learned model's data usage)
      * Learned model uses: train (optimize) + val (early stopping) + test (eval)
      * Hard baseline uses: train (calibrate) + [EXCLUDE val] + test (eval)
    - This ensures both methods use EXACTLY the same amount of data for their core operations
    - Selects beta_mix that maximizes claims retained while meeting coverage target
    - Default: 20-fold CV for consistency with optimization

    Args:
        exclude_val_set: If True, exclude validation portion from calibration for fair comparison

    Returns:
        optimal_beta: best beta_mix value
        results: dict with metrics for optimal beta
    """
    with open(data_path, "r") as f:
        data = json.load(f)
    questions = data.get("data", data) if isinstance(data, dict) else data

    random.seed(seed)
    np.random.seed(seed)

    # Generate fixed noise ONCE for all folds and all beta values
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(questions))}

    # Storage for aggregated results per beta
    results_by_beta = {}

    print(f"\n  Sweeping beta_mix for {score_type}:")
    if exclude_val_set:
        print(f"     (Fair comparison mode: excluding {val_ratio*100:.0f}% validation set from calibration)")

    # Generate random K-fold splits once (same as optimization)
    fold_assignments = generate_kfold_splits(len(questions), n_folds=n_folds, seed=seed)

    for beta in tqdm(beta_values, desc=f"  Beta sweep"):
        all_coverage, all_total_retained = [], []

        # Proper K-fold cross-validation using random splits
        for fold in range(n_folds):
            # Test set for this fold (1/K of data, randomly assigned)
            test_idx = fold_assignments[fold]

            # For fair comparison with learned model:
            # Exclude validation portion from calibration (matches learned model's data split)
            if exclude_val_set:
                # Split non-test data same way as learned model (train.py:split_dataset)
                remaining = [i for i in range(len(questions)) if i not in test_idx]
                train_end = int(len(remaining) * train_ratio / (train_ratio + val_ratio))
                cal_idx = remaining[:train_end]  # Use ONLY training portion for calibration
                # val_idx = remaining[train_end:]  # This portion is excluded (not used)
            else:
                # Original unfair comparison: use all non-test data
                cal_idx = [i for i in range(len(questions)) if i not in test_idx]

            # Calibration
            cal_scores = [
                r_score(questions[i], noise_dict[i], 'simult', 'graph',
                       beta=beta, score_type=score_type)
                for i in cal_idx
            ]
            quantile = compute_quantile(cal_scores, alpha)

            # Prediction on test fold
            for pred_i in test_idx:
                question = questions[pred_i]
                U_filt = highest_risk_graph(
                    quantile, noise_dict[pred_i], question, 'simult',
                    beta=beta, score_type=score_type
                )

                # Check coverage (graph-level: is predicted subgraph coherently factual?)
                pred_subgraph = [0] * len(question['claims'])
                for i in U_filt:
                    pred_subgraph[i] = 1

                covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
                all_coverage.append(1.0 if covered else 0.0)

                # Track total claims retained
                all_total_retained.append(len(U_filt))

        coverage = np.mean(all_coverage)
        avg_total_retained = np.mean(all_total_retained)

        results_by_beta[beta] = {
            'coverage': coverage,
            'coverage_std': np.std(all_coverage),
            'avg_claims_retained': avg_total_retained,
            'set_size_std': np.std(all_total_retained),
            'beta_mix': beta
        }

    # Select best beta_mix:
    # 1. Find beta values that meet conformal guarantee (coverage >= 1-alpha)
    # 2. Among those, select the one with most claims retained
    # 3. If none meet guarantee, select the one with highest coverage
    target_coverage = 1 - alpha

    valid_candidates = [
        (beta, res['avg_claims_retained'])
        for beta, res in results_by_beta.items()
        if res['coverage'] >= target_coverage
    ]

    if not valid_candidates:
        # No beta_mix meets the guarantee - select the one with highest coverage
        print(f"    Warning: No beta achieved target coverage {target_coverage:.2f}")
        best_beta = max(results_by_beta.items(), key=lambda x: x[1]['coverage'])[0]
    else:
        # Among valid candidates, maximize claims retained
        best_beta = max(valid_candidates, key=lambda x: x[1])[0]

    best_results = results_by_beta[best_beta]

    print(f"    Optimal beta_mix={best_beta:.2f}, coverage={best_results['coverage']:.3f}, claims_retained={best_results['avg_claims_retained']:.2f}")
    return best_beta, best_results


def evaluate_xgboost_baseline(
    data_path: str,
    alpha: float,
    feature_cols: List[str],
    n_folds: int = 20,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15
) -> Dict:
    """
    Evaluate XGBoost classifier with post-hoc conformal calibration.

    This answers the question: "Why not just train XGBoost to predict claim correctness?"

    Approach:
    1. Train XGBoost on same features as DCF to predict manual_annotation (binary classification)
    2. Use predicted probabilities P(correct) as conformity scores
    3. Apply standard conformal prediction: include claim if 1-P(correct) <= quantile
    4. Use graph-level coverage: check if predicted subgraph is in valid annotations

    Args:
        data_path: Path to dataset JSON
        alpha: Target miscoverage rate
        feature_cols: List of feature column names to use
        n_folds: Number of CV folds
        seed: Random seed
        train_ratio: Ratio of data for training (of non-test data)
        val_ratio: Ratio of data for validation (excluded from cal)

    Returns:
        Dict with coverage, avg_claims_retained, and std metrics
    """
    try:
        import xgboost as xgb
    except ImportError:
        print("    WARNING: XGBoost not installed, skipping XGBoost baseline")
        return None

    with open(data_path, "r") as f:
        data = json.load(f)
    questions = data.get("data", data) if isinstance(data, dict) else data

    random.seed(seed)
    np.random.seed(seed)

    # Generate K-fold splits
    fold_assignments = generate_kfold_splits(len(questions), n_folds=n_folds, seed=seed)

    all_coverage = []
    all_total_retained = []

    print(f"\n  Evaluating XGBoost baseline:")

    for fold in tqdm(range(n_folds), desc=f"  XGBoost folds"):
        # Test set for this fold
        test_idx = fold_assignments[fold]

        # Split remaining data into train and calibration
        remaining = [i for i in range(len(questions)) if i not in test_idx]
        train_end = int(len(remaining) * train_ratio / (train_ratio + val_ratio))
        train_idx = remaining[:train_end]
        cal_idx = remaining[train_end:]  # Use val portion for calibration

        # Extract features and labels for training
        X_train, y_train = [], []
        for idx in train_idx:
            for claim in questions[idx]['claims']:
                features = []
                for col in feature_cols:
                    # Handle both naming conventions (dash vs underscore)
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value) if value is not None else 0.0)
                X_train.append(features)
                y_train.append(int(claim.get("manual_annotation", "0") == "1"))

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        # Train XGBoost classifier
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            max_depth=6,
            learning_rate=0.1,
            n_estimators=100,
            random_state=seed + fold,
            verbosity=0
        )
        model.fit(X_train, y_train)

        # Calibration: compute non-conformity scores on calibration set
        # For conformal prediction: non-conformity = 1 - P(correct | true label)
        cal_scores = []
        for idx in cal_idx:
            for claim in questions[idx]['claims']:
                features = []
                for col in feature_cols:
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value) if value is not None else 0.0)

                X = np.array([features])
                prob_correct = model.predict_proba(X)[0, 1]
                label = int(claim.get("manual_annotation", "0") == "1")

                # Non-conformity: if true label is 1 (correct), use 1-prob
                # if true label is 0 (incorrect), use prob (should be excluded)
                if label == 1:
                    nonconf = 1 - prob_correct
                else:
                    nonconf = prob_correct
                cal_scores.append(nonconf)

        # Compute quantile threshold
        quantile = compute_quantile(cal_scores, alpha)

        # Predict on test set using graph-level coverage
        for test_i in test_idx:
            question = questions[test_i]
            prediction_set = []

            for claim_i, claim in enumerate(question['claims']):
                features = []
                for col in feature_cols:
                    value = claim.get(col, claim.get(col.replace("-", "_"), 0.0))
                    features.append(float(value) if value is not None else 0.0)

                X = np.array([features])
                prob_correct = model.predict_proba(X)[0, 1]

                # Include claim if non-conformity score <= quantile
                # Non-conformity for prediction: assume we're predicting label=1 (include claim)
                nonconf = 1 - prob_correct
                if nonconf <= quantile:
                    prediction_set.append(claim_i)

            # Build prediction subgraph
            pred_subgraph = [0] * len(question['claims'])
            for i in prediction_set:
                pred_subgraph[i] = 1

            # Check graph-level coverage: is predicted subgraph in valid annotations?
            covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
            all_coverage.append(1.0 if covered else 0.0)

            # Track claims retained
            all_total_retained.append(len(prediction_set))

    results = {
        'coverage': np.mean(all_coverage),
        'coverage_std': np.std(all_coverage),
        'avg_claims_retained': np.mean(all_total_retained),
        'set_size_std': np.std(all_total_retained),
        'beta_mix': 'N/A (XGBoost)'
    }

    print(f"    XGBoost: coverage={results['coverage']:.3f}, claims_retained={results['avg_claims_retained']:.2f}")
    return results


def run_ablation_study(
    data_path: str,
    alphas: List[float],
    learned_results_path: str,
    output_dir: str = "results/ablation/math_baselines",
    seed: int = 42,
    exclude_val_set: bool = True
):
    """Run complete ablation study comparing all methods."""

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load learned model results
    with open(learned_results_path, 'r') as f:
        learned_data = json.load(f)

    # Beta values to sweep
    beta_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Methods to compare
    baseline_methods = {
        'NX Reachability': 'nx_reachability',
        'Claim Index': 'claim_index',
        'Frequency Score': 'frequency-score',
        'Inference Gap Size': 'inference_gap_size'
    }

    all_results = {}

    for alpha in alphas:
        print(f"\n{'='*80}")
        print(f"Alpha = {alpha}")
        print(f"{'='*80}")

        alpha_key = str(alpha)
        all_results[alpha_key] = {
            'alpha': alpha,
            'methods': {}
        }

        # Get learned model results
        if alpha_key in learned_data.get('results', {}):
            learned = learned_data['results'][alpha_key]['learned']

            all_results[alpha_key]['methods']['Learned Model'] = {
                'coverage': learned['coverage'],
                'coverage_std': 0.0,  # Not available in results
                'avg_claims_retained': learned['avg_claims_retained'],
                'set_size_std': 0.0,  # Not available in results
                'beta_mix': learned_data['results'][alpha_key]['hyperparams'].get('beta_mix', 0.0)
            }
            print(f"\nLearned Model: coverage={learned['coverage']:.3f}, claims_retained={learned['avg_claims_retained']:.2f}")

        # Evaluate each baseline method with beta sweep
        for method_name, score_type in baseline_methods.items():
            print(f"\nEvaluating {method_name}...")
            optimal_beta, results = evaluate_baseline_with_beta_sweep(
                data_path, alpha, score_type, beta_values, n_folds=20, seed=seed,
                train_ratio=0.7, val_ratio=0.15, exclude_val_set=exclude_val_set
            )
            all_results[alpha_key]['methods'][method_name] = results

        # Evaluate XGBoost baseline (trained for accuracy, post-hoc conformal)
        print(f"\nEvaluating XGBoost (accuracy-trained)...")
        xgb_results = evaluate_xgboost_baseline(
            data_path, alpha, XGBOOST_FEATURE_COLS, n_folds=20, seed=seed,
            train_ratio=0.7, val_ratio=0.15
        )
        if xgb_results is not None:
            all_results[alpha_key]['methods']['XGBoost (Accuracy)'] = xgb_results

    # Save results
    results_file = Path(output_dir) / "ablation_results.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nResults saved to: {results_file}")

    return all_results


def plot_ablation_results(results: Dict, output_dir: str):
    """Generate comparison plots.

    Uses the same style as the optimization output plots (ICML 2-column format).
    """
    import matplotlib.pyplot as plt

    alphas = sorted([float(k) for k in results.keys()])
    # Collect all unique methods across all alphas (since some methods may not exist for all alphas)
    all_methods = set()
    for alpha_key in results:
        all_methods.update(results[alpha_key]['methods'].keys())
    # Order methods with Learned Model first (exclude XGBoost - it belongs in method comparison, not single-feature ablation)
    method_order = ['Learned Model', 'Frequency Score', 'Claim Index', 'NX Reachability', 'Inference Gap Size']
    methods = [m for m in method_order if m in all_methods] + [m for m in all_methods if m not in method_order and m != 'XGBoost (Accuracy)']

    # Define styles (matching optimization output)
    styles = {
        'Learned Model': {
            'color': '#1f77b4', 'marker': 'o', 'linestyle': '-', 'linewidth': 3,
            'label': 'DCF (Ours)', 'zorder': 5, 'markersize': 8
        },
        'XGBoost (Accuracy)': {
            'color': '#e377c2', 'marker': 'P', 'linestyle': '-', 'linewidth': 2.5,
            'label': 'XGBoost (Accuracy)', 'zorder': 4, 'markersize': 8
        },
        'Frequency Score': {
            'color': '#ff7f0e', 'marker': 's', 'linestyle': '--', 'linewidth': 2.5,
            'label': 'Frequency Score', 'zorder': 3, 'markersize': 8
        },
        'NX Reachability': {
            'color': '#2ca02c', 'marker': 'D', 'linestyle': '--', 'linewidth': 2.5,
            'label': 'NX Reachability', 'zorder': 3, 'markersize': 7
        },
        'Claim Index': {
            'color': '#d62728', 'marker': '^', 'linestyle': ':', 'linewidth': 2,
            'label': 'Claim Index', 'zorder': 2, 'markersize': 8
        },
        'Inference Gap Size': {
            'color': '#9467bd', 'marker': 'v', 'linestyle': '-.', 'linewidth': 2,
            'label': 'Inference Gap Size', 'zorder': 2, 'markersize': 7
        },
    }
    default_style = {'color': '#7f7f7f', 'marker': '*', 'linestyle': ':', 'linewidth': 1.5, 'zorder': 1, 'markersize': 6}

    # ========================================
    # 1. Coverage plot (PDF for LaTeX/ICML)
    # ========================================
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))

    for method in methods:
        # Only plot alphas where this method exists
        method_alphas = [alpha for alpha in alphas if method in results[str(alpha)]['methods']]
        coverages = [results[str(alpha)]['methods'][method]['coverage'] for alpha in method_alphas]
        style = styles.get(method, {**default_style, 'label': method})
        ax.plot(method_alphas, coverages, **style)

    # Target coverage line
    target_coverages = [1 - alpha for alpha in alphas]
    ax.plot(alphas, target_coverages, 'k--', label='Target Coverage (1-α)', linewidth=2, zorder=1)

    # Configure (NO TITLE for LaTeX) - ICML 2-column format
    ax.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Coverage", fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.set_xticks(np.arange(min(alphas), max(alphas) + 0.005, 0.02))
    ax.legend(fontsize=10, loc='lower left', framealpha=0.95, edgecolor='black')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([0.7, 1.0])

    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'ablation_coverage_vs_alpha.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {Path(output_dir) / 'ablation_coverage_vs_alpha.pdf'}")

    plt.savefig(Path(output_dir) / 'ablation_coverage_vs_alpha.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {Path(output_dir) / 'ablation_coverage_vs_alpha.png'}")
    plt.close()

    # ========================================
    # 2. Retention plot (PDF for LaTeX/ICML)
    # ========================================
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))

    for method in methods:
        # Only plot alphas where this method exists
        method_alphas = [alpha for alpha in alphas if method in results[str(alpha)]['methods']]
        avg_claims = [results[str(alpha)]['methods'][method]['avg_claims_retained'] for alpha in method_alphas]
        style = styles.get(method, {**default_style, 'label': method})
        ax.plot(method_alphas, avg_claims, **style)

    # Configure (NO TITLE for LaTeX) - ICML 2-column format
    ax.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Average Claims Retained", fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.set_xticks(np.arange(min(alphas), max(alphas) + 0.005, 0.02))
    ax.legend(fontsize=10, loc='upper left', framealpha=0.95, edgecolor='black')
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'ablation_retention_vs_alpha.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {Path(output_dir) / 'ablation_retention_vs_alpha.pdf'}")

    plt.savefig(Path(output_dir) / 'ablation_retention_vs_alpha.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {Path(output_dir) / 'ablation_retention_vs_alpha.png'}")
    plt.close()

    # ========================================
    # 3. Combined side-by-side plot (PDF for LaTeX/ICML)
    # ========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Track lines for shared legend
    lines = []
    labels = []

    # Left subplot: Retention
    for method in methods:
        # Only plot alphas where this method exists
        method_alphas = [alpha for alpha in alphas if method in results[str(alpha)]['methods']]
        avg_claims = [results[str(alpha)]['methods'][method]['avg_claims_retained'] for alpha in method_alphas]
        style = styles.get(method, {**default_style, 'label': method})
        line, = ax1.plot(method_alphas, avg_claims,
                        color=style['color'], marker=style['marker'],
                        linestyle=style['linestyle'], linewidth=style['linewidth'],
                        markersize=style.get('markersize', 6), zorder=style['zorder'])
        lines.append(line)
        labels.append(style['label'])

    ax1.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Average Claims Retained", fontsize=14, fontweight='bold')
    ax1.tick_params(axis='both', which='major', labelsize=12)
    ax1.set_xticks(np.arange(min(alphas), max(alphas) + 0.005, 0.02))
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Right subplot: Coverage
    for method in methods:
        # Only plot alphas where this method exists
        method_alphas = [alpha for alpha in alphas if method in results[str(alpha)]['methods']]
        coverages = [results[str(alpha)]['methods'][method]['coverage'] for alpha in method_alphas]
        style = styles.get(method, {**default_style, 'label': method})
        ax2.plot(method_alphas, coverages,
                color=style['color'], marker=style['marker'],
                linestyle=style['linestyle'], linewidth=style['linewidth'],
                markersize=style.get('markersize', 6), zorder=style['zorder'])

    # Target coverage line
    target_coverages = [1 - alpha for alpha in alphas]
    target_line, = ax2.plot(alphas, target_coverages, 'k--', linewidth=2, zorder=1)
    lines.append(target_line)
    labels.append('Target Coverage (1-α)')

    ax2.set_xlabel("Miscoverage Level (α)", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Coverage", fontsize=14, fontweight='bold')
    ax2.tick_params(axis='both', which='major', labelsize=12)
    ax2.set_xticks(np.arange(min(alphas), max(alphas) + 0.005, 0.02))
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_ylim([0.7, 1.0])

    # Legend in coverage subplot (bottom left)
    ax2.legend(lines, labels, loc='lower left', fontsize=10,
               framealpha=0.95, edgecolor='black')

    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'ablation_combined.pdf', bbox_inches='tight', pad_inches=0.05)
    print(f"✓ Saved: {Path(output_dir) / 'ablation_combined.pdf'}")

    plt.savefig(Path(output_dir) / 'ablation_combined.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {Path(output_dir) / 'ablation_combined.png'}")
    plt.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Ablation study comparing conformal factuality methods')
    parser.add_argument('--replot', action='store_true',
                        help='Only regenerate plots from existing ablation_results.json')
    parser.add_argument('--data', type=str, default='data/MATH_generated_annotations_with_nx_features.json',
                        help='Path to dataset JSON')
    parser.add_argument('--results', type=str, default='results/math_best_optimization_results.json',
                        help='Path to learned model optimization results')
    parser.add_argument('--output', type=str, default='results/ablation/math_baselines',
                        help='Output directory for results and plots')
    parser.add_argument('--alphas', type=float, nargs='+',
                        default=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
                        help='Alpha levels to test')
    parser.add_argument('--no-exclude-val', action='store_true',
                        help='Do not exclude validation set from calibration (use all non-test data)')
    args = parser.parse_args()

    # Configuration
    data_path = args.data
    learned_results_path = args.results
    output_dir = args.output

    # Alpha levels to test
    alphas = args.alphas

    if args.replot:
        # Just regenerate plots from existing results
        results_file = Path(output_dir) / "ablation_results.json"
        if not results_file.exists():
            print(f"Error: {results_file} not found. Run without --replot first.")
            sys.exit(1)

        print("="*80)
        print("REPLOTTING from existing ablation_results.json")
        print("="*80)

        with open(results_file, 'r') as f:
            results = json.load(f)

        print(f"\nLoaded results for alphas: {sorted([float(k) for k in results.keys()])}")
        print(f"\nGenerating plots...")
        plot_ablation_results(results, output_dir)

        print(f"\n{'='*80}")
        print("DONE!")
        print(f"{'='*80}")
    else:
        print("="*80)
        print("ABLATION STUDY: MATH Dataset Baseline Comparison")
        print("="*80)
        print(f"\nDataset: {data_path}")
        print(f"Learned results: {learned_results_path}")
        print(f"Alpha values: {alphas}")
        print(f"\nMethods:")
        print("  1. Learned Model (differentiable conformal factuality)")
        print("  2. XGBoost (accuracy-trained classifier + post-hoc conformal)")
        print("  3. NX Reachability (hard conformal, nx_reachability only)")
        print("  4. Claim Index (hard conformal, claim_index only)")
        print("  5. Frequency Score (hard conformal, frequency-score only)")
        exclude_val = not args.no_exclude_val
        print("\nMethodology:")
        print("  - 20-fold cross-validation with random fold assignment (sklearn KFold, seed=42)")
        if exclude_val:
            print("  - FAIR COMPARISON: Excludes validation set from calibration (matching learned model)")
        else:
            print("  - Using ALL non-test data for calibration (no val exclusion)")
        print("  - For each baseline, sweep beta_mix ∈ [0.0, 0.1, 0.2, ..., 0.9, 1.0] (11 values)")
        print("  - Select beta_mix that maximizes claims retained while meeting coverage target")
        print("  - Graph-level coverage: checks if predicted subgraph is coherently factual")

        # Run ablation
        results = run_ablation_study(data_path, alphas, learned_results_path, output_dir,
                                     exclude_val_set=exclude_val)

        # Generate plots
        print(f"\n{'='*80}")
        print("Generating plots...")
        print(f"{'='*80}")
        plot_ablation_results(results, output_dir)

        print(f"\n{'='*80}")
        print("DONE!")
        print(f"{'='*80}")
