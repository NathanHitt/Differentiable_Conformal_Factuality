"""
Diagnostic: Sweep lambda values to find optimal beta convergence.

Tests lambda from 0.0 to 1.0 and measures how well beta converges
(i.e., how close soft argmax gets to hard argmax as beta increases).

Usage:
    python3.10 experiments/lambda_sweep_beta_convergence.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.differentiable_conformal_factuality import calibrate as soft_calibrate
from src.hard.non_conformity import r_score
from src.utilities import compute_quantile


class FrequencyScorer(torch.nn.Module):
    """Dummy scorer that returns frequency scores."""
    def forward(self, features):
        if not torch.is_tensor(features):
            features = torch.tensor(features, dtype=torch.float32)
        return features[:, 0]


def compute_beta_convergence_metrics(
    dataset: Reasoning_Graph_Dataset,
    lambda_val: float,
    alpha: float = 0.05,
    n_trials: int = 20,
    beta_values: List[float] = None,
    seed: int = 42
) -> Dict[str, float]:
    """
    Measure beta convergence for a given lambda value.

    Returns convergence quality metrics:
    - threshold_distance_improvement: How much closer to hard as beta increases
    - final_threshold_distance: Distance at highest beta
    - convergence_rate: Rate of convergence (lower is better - faster convergence)
    - convergence_consistency: Std dev of convergence rate across trials
    """
    if beta_values is None:
        beta_values = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]

    # Fixed params
    fixed_params = {
        'C': 6.0,
        'beta_mix': 0.0,
        'margin': 1000.0,
        'temp': 0.001,  # Very low temp (near hard)
        'squash_temp': 0.001,  # Very low squash_temp (near hard)
        'gamma': 1.0,
        'lambda_': lambda_val,  # SWEEP THIS
        'violation_mode': 'exponential',
        'regularization_strength': 0.0001
    }

    # Storage for all trials
    all_distances = []  # [n_trials, len(beta_values)]

    # Create scorer
    scorer = FrequencyScorer()

    for trial in range(n_trials):
        trial_seed = seed + trial
        rng = np.random.default_rng(seed=trial_seed)

        # Split dataset
        indices = np.arange(len(dataset))
        rng.shuffle(indices)

        n_train = int(len(dataset) * 0.7)
        n_cal_full = len(dataset) - n_train
        n_test = int(len(dataset) * 0.15)
        n_cal = n_cal_full - n_test

        cal_idx = indices[n_train:n_train + n_cal]

        # Prepare calibration data
        X_cal = []
        Y_cal = []
        noise_cal = np.random.normal(0, 1, len(cal_idx))

        for idx in cal_idx:
            example, labels = dataset[idx]
            X_cal.append(example)
            Y_cal.append(labels)

        noise_cal = noise_cal.tolist()

        # Compute HARD threshold (ground truth)
        q = 1.0 - alpha
        taus_hard = []
        for n, idx in zip(noise_cal, cal_idx):
            # r_score expects full question object, use anno_type="graph"
            question = dataset.raw_data['data'][idx]
            tau_est = r_score(question, n, method="simult", anno_type="graph", score_type="frequency-score")
            taus_hard.append(tau_est)
        taus_hard = np.array(taus_hard)
        hard_threshold = compute_quantile(taus_hard, q)

        # Compute SOFT thresholds for each beta
        trial_distances = []
        for beta in beta_values:
            params = fixed_params.copy()
            params['beta'] = beta

            soft_threshold = soft_calibrate(
                X_cal, Y_cal, noise_cal, scorer, alpha,
                **params,
                debugger=None
            )

            distance = abs(soft_threshold.item() - hard_threshold)
            trial_distances.append(distance)

        all_distances.append(trial_distances)

    # Convert to numpy array [n_trials, len(beta_values)]
    all_distances = np.array(all_distances)

    # Compute metrics
    mean_distances = all_distances.mean(axis=0)  # Average across trials

    # 1. Improvement: (distance at beta=1) - (distance at beta=max)
    improvement = mean_distances[0] - mean_distances[-1]

    # 2. Final distance at highest beta
    final_distance = mean_distances[-1]

    # 3. Convergence rate: fit exponential decay and get decay constant
    # Model: distance(beta) = a * exp(-k * beta) + c
    # We'll use log-linear fit on the tail (last 5 betas) to estimate k
    log_betas = np.log(beta_values[-5:])
    log_distances = np.log(np.maximum(mean_distances[-5:], 1e-10))  # Avoid log(0)

    # Linear fit: log(distance) = log(a) - k * log(beta) + log(c)
    # Simplified: just measure slope
    if len(log_betas) > 1:
        slope, _ = np.polyfit(log_betas, log_distances, 1)
        convergence_rate = -slope  # More negative slope = faster convergence
    else:
        convergence_rate = 0.0

    # 4. Consistency: std dev of final distances across trials
    final_distances_all_trials = all_distances[:, -1]
    consistency = final_distances_all_trials.std()

    # 5. Additional: AUC (area under curve) - lower is better
    auc = np.trapz(mean_distances, beta_values)

    return {
        'lambda': lambda_val,
        'threshold_distance_improvement': float(improvement),
        'final_threshold_distance': float(final_distance),
        'convergence_rate': float(convergence_rate),
        'convergence_consistency': float(consistency),
        'auc': float(auc),
        'mean_distances_by_beta': mean_distances.tolist(),
        'beta_values': beta_values
    }


def run_lambda_sweep():
    """Run lambda sweep and find optimal value for beta convergence."""

    print("="*80)
    print("LAMBDA SWEEP FOR BETA CONVERGENCE DIAGNOSTICS")
    print("="*80)
    print()

    # Configuration
    dataset_path = "data/MATH_generated_annotations_with_nx_features.json"
    feature_cols = [
        "frequency-score",
        "claim_index",
        "coherent_to_ancestors",
        "inference_gap_size",
        "has_missing_dependencies",
        "has_unnecessary_dependencies",
        "problem_relevance",
        "uses_problem_data",
        "linear_equations",
        "quadratic_equations",
        "polynomial_algebra",
        "rational_expressions",
        "exponents_logarithms",
        "inequalities",
        "sequences_series",
        "functions",
        "word_problems",
        "coordinate_geometry",
        "abstract_algebra",
        "complex_numbers",
        "nx_in_degree",
        "nx_out_degree",
        "nx_pagerank",
        "nx_betweenness",
        "nx_closeness",
        "nx_clustering",
        "nx_is_source",
        "nx_is_sink",
        "nx_reachability",
        "nx_depth_from_sources"
    ]

    # Lambda values to test (0.0 to 1.0)
    lambda_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Beta values for convergence testing
    beta_values = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]

    alpha = 0.05
    n_trials = 20
    seed = 42

    # Load dataset
    print(f"Loading dataset: {dataset_path}")
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    print(f"✓ Loaded {len(dataset)} examples\n")

    # Run sweep
    results = []

    print(f"Testing {len(lambda_values)} lambda values with {n_trials} trials each")
    print(f"Beta values tested: {beta_values}\n")

    for lambda_val in tqdm(lambda_values, desc="Lambda sweep"):
        metrics = compute_beta_convergence_metrics(
            dataset=dataset,
            lambda_val=lambda_val,
            alpha=alpha,
            n_trials=n_trials,
            beta_values=beta_values,
            seed=seed
        )
        results.append(metrics)

        # Print intermediate result
        print(f"\nλ = {lambda_val:.1f}:")
        print(f"  Final distance:    {metrics['final_threshold_distance']:.6f}")
        print(f"  Improvement:       {metrics['threshold_distance_improvement']:.6f}")
        print(f"  Convergence rate:  {metrics['convergence_rate']:.4f}")
        print(f"  Consistency (std): {metrics['convergence_consistency']:.6f}")
        print(f"  AUC:               {metrics['auc']:.2f}")

    # Save results
    output_dir = Path("results/lambda_sweep")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "beta_convergence_by_lambda.json"
    with open(output_file, 'w') as f:
        json.dump({
            'description': 'Lambda sweep to find optimal beta convergence',
            'config': {
                'dataset': dataset_path,
                'alpha': alpha,
                'n_trials': n_trials,
                'beta_values': beta_values,
                'lambda_values': lambda_values
            },
            'results': results
        }, f, indent=2)

    print(f"\n✓ Saved results: {output_file}")

    # Analysis: Find best lambda
    print("\n" + "="*80)
    print("ANALYSIS: RANKING BY CONVERGENCE QUALITY")
    print("="*80)

    # Rank by different metrics
    metrics_to_rank = [
        ('final_threshold_distance', False),  # Lower is better
        ('threshold_distance_improvement', True),  # Higher is better
        ('convergence_rate', True),  # Higher is better (more negative slope)
        ('convergence_consistency', False),  # Lower is better
        ('auc', False)  # Lower is better
    ]

    for metric_name, higher_is_better in metrics_to_rank:
        sorted_results = sorted(
            results,
            key=lambda x: x[metric_name],
            reverse=higher_is_better
        )

        print(f"\n{metric_name.upper().replace('_', ' ')}:")
        print(f"  {'Higher' if higher_is_better else 'Lower'} is better")
        print(f"  Rank  λ      Value")
        print(f"  " + "-"*30)
        for i, r in enumerate(sorted_results[:5]):  # Top 5
            print(f"  {i+1:2d}.   {r['lambda']:.1f}    {r[metric_name]:.6f}")

    # Overall recommendation: lowest final distance
    best_by_final = min(results, key=lambda x: x['final_threshold_distance'])

    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    print(f"\nBest λ for beta convergence: {best_by_final['lambda']:.1f}")
    print(f"  Final threshold distance:    {best_by_final['final_threshold_distance']:.6f}")
    print(f"  Improvement from β=1 to 1000: {best_by_final['threshold_distance_improvement']:.6f}")
    print(f"  Convergence rate:            {best_by_final['convergence_rate']:.4f}")
    print(f"  Consistency (std):           {best_by_final['convergence_consistency']:.6f}")
    print(f"  AUC:                         {best_by_final['auc']:.2f}")

    print("\n" + "="*80)
    print("✓ LAMBDA SWEEP COMPLETE")
    print("="*80)

    return results


if __name__ == "__main__":
    results = run_lambda_sweep()
