"""
Simple Convergence Test
=======================

Tests convergence of differentiable conformal operations to hard baseline
using ONLY forward scorer (frequency scores) - NO MODEL TRAINING.

This isolates the convergence of soft operations (sigmoid, softmax) independent
of model training variance.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict
import json
from pathlib import Path

# Import differentiable and hard conformal functions
from src.differentiable_conformal_factuality import calibrate as soft_calibrate, predict as soft_predict
from src.hard.non_conformity import r_score, highest_risk_graph
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.utilities import compute_quantile, get_data_batch


class FrequencyScorer(nn.Module):
    """Dummy scorer that just returns frequency scores."""
    def forward(self, features):
        # Ensure features is a tensor
        if not torch.is_tensor(features):
            features = torch.tensor(features, dtype=torch.float32)

        # Return frequency score only (first column, shape [n])
        return features[:, 0]


def run_simple_convergence_test(
    dataset_path: str,
    alpha: float = 0.05,
    n_trials: int = 20,
    temp_values: List[float] = [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
    beta: float = 100.0,
    squash_temp: float = 0.01,
    C: float = 6.0,
    beta_mix: float = 0.5,
    seed: int = 42
):
    """
    Run simple convergence test.

    For each trial:
    1. Split data into train/cal/test
    2. Run HARD baseline (no soft operations)
    3. For each temp value:
       - Run SOFT calibrate() with that temp
       - Run SOFT predict() with that temp
       - Compare to hard baseline
    """

    # Load dataset
    dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])
    print(f"Loaded dataset with {len(dataset)} examples")

    results = {
        'config': {
            'alpha': alpha,
            'n_trials': n_trials,
            'temp_values': temp_values,
            'fixed_beta': beta,
            'fixed_squash_temp': squash_temp,
            'C': C,
            'beta_mix': beta_mix
        },
        'trials': []
    }

    for trial in range(n_trials):
        trial_seed = seed + trial
        torch.manual_seed(trial_seed)
        np.random.seed(trial_seed)

        # Split data
        n = len(dataset)
        indices = torch.randperm(n).tolist()

        cal_size = max(1, int(0.5 * n))  # Use 50% for calibration
        test_size = n - cal_size

        cal_idx = indices[:cal_size]
        test_idx = indices[cal_size:cal_size + test_size]

        # Generate noise for this trial (same as convergence_runner.py)
        noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

        # Prepare data using get_data_batch
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
        X_test, Y_test, noise_test = get_data_batch(dataset, test_idx, noise_dict)

        # Create dummy scorer (just returns frequency score)
        scorer = FrequencyScorer()

        # === HARD BASELINE ===
        # Compute hard conformal threshold
        hard_cal_scores = []
        for idx in cal_idx:
            question = dataset.raw_data['data'][idx]
            score = r_score(question, noise_dict[idx], 'simult', 'graph',
                          beta=beta_mix, score_type='frequency-score')
            hard_cal_scores.append(score)

        hard_threshold = compute_quantile(hard_cal_scores, alpha)

        # Hard predictions
        hard_predictions = []
        for idx in test_idx:
            question = dataset.raw_data['data'][idx]
            pred_indices = highest_risk_graph(hard_threshold, noise_dict[idx], question,
                                             'simult', beta=beta_mix, score_type='frequency-score')
            # Convert indices to binary vector
            n_claims = len(question['claims'])
            binary_pred = torch.zeros(n_claims, dtype=torch.float32)
            for pred_idx in pred_indices:
                binary_pred[pred_idx] = 1.0
            hard_predictions.append(binary_pred)

        # === SOFT SWEEPS ===
        trial_results = {
            'trial': trial,
            'hard_threshold': float(hard_threshold),
            'temp_sweep': []
        }

        for temp in temp_values:
            # Soft calibrate
            soft_threshold = soft_calibrate(
                X_cal, Y_cal, noise_cal, scorer, alpha,
                C=C, beta_mix=beta_mix, temp=temp, beta=beta,
                squash_temp=squash_temp, gamma=1.0, lambda_=1.0,
                violation_mode='exponential'
            )

            # Soft predict
            soft_predictions = soft_predict(
                X_test, noise_test, scorer, soft_threshold,
                C=C, beta_mix=beta_mix, temp=temp, beta=beta
            )

            # Compute metrics
            threshold_distance = abs(float(soft_threshold) - hard_threshold)

            hamming_dists = []
            jaccard_sims = []
            for soft_pred, hard_pred in zip(soft_predictions, hard_predictions):
                binary_soft = (soft_pred > 0.5).float()
                hamming = (binary_soft != hard_pred).sum().item() / len(binary_soft)
                hamming_dists.append(hamming)

                intersection = (binary_soft * hard_pred).sum().item()
                union = ((binary_soft + hard_pred) > 0).sum().item()
                jaccard = intersection / union if union > 0 else 0.0
                jaccard_sims.append(jaccard)

            trial_results['temp_sweep'].append({
                'temp': temp,
                'soft_threshold': float(soft_threshold),
                'threshold_distance': threshold_distance,
                'hamming_distance': float(np.mean(hamming_dists)),
                'jaccard_similarity': float(np.mean(jaccard_sims))
            })

        results['trials'].append(trial_results)
        print(f"Trial {trial+1}/{n_trials} complete")

    return results


def aggregate_results(results):
    """Aggregate results across trials."""
    temp_values = results['config']['temp_values']
    n_temps = len(temp_values)
    n_trials = len(results['trials'])

    # Initialize aggregated metrics
    agg = {
        'temp': temp_values,
        'threshold_distance_mean': [0.0] * n_temps,
        'threshold_distance_std': [0.0] * n_temps,
        'hamming_distance_mean': [0.0] * n_temps,
        'hamming_distance_std': [0.0] * n_temps,
        'jaccard_similarity_mean': [0.0] * n_temps,
        'jaccard_similarity_std': [0.0] * n_temps
    }

    # Collect values per temp
    for metric in ['threshold_distance', 'hamming_distance', 'jaccard_similarity']:
        values_per_temp = [[] for _ in range(n_temps)]

        for trial_result in results['trials']:
            for i, temp_result in enumerate(trial_result['temp_sweep']):
                values_per_temp[i].append(temp_result[metric])

        # Compute mean and std
        for i in range(n_temps):
            agg[f'{metric}_mean'][i] = float(np.mean(values_per_temp[i]))
            agg[f'{metric}_std'][i] = float(np.std(values_per_temp[i]))

    return agg


if __name__ == "__main__":
    print("="*80)
    print("SIMPLE CONVERGENCE TEST")
    print("Testing: soft calibrate() and predict() → hard baseline")
    print("="*80)
    print()

    # Run test with beta=1.0 (softer argmax for better convergence visibility)
    # Using synthetic data with mixed labels and diverse scores
    results = run_simple_convergence_test(
        dataset_path="data/synthetic_convergence_test.json",
        alpha=0.05,
        n_trials=20,
        temp_values=[10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
        beta=1.0,  # Changed from 100.0 to allow temp to have effect
        squash_temp=0.01,
        C=6.0,
        beta_mix=0.5,
        seed=42
    )

    # Aggregate
    agg = aggregate_results(results)

    # Print results
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    print()
    print("temp    | threshold_dist (mean ± std) | hamming_dist (mean ± std)")
    print("-"*80)
    for i, temp in enumerate(agg['temp']):
        print(f"{temp:6.2f}  | {agg['threshold_distance_mean'][i]:10.4f} ± {agg['threshold_distance_std'][i]:6.4f} | "
              f"{agg['hamming_distance_mean'][i]:10.4f} ± {agg['hamming_distance_std'][i]:6.4f}")

    # Compute correlation
    from scipy.stats import spearmanr
    corr, pval = spearmanr(agg['temp'], agg['threshold_distance_mean'])
    print()
    print(f"Spearman correlation: ρ = {corr:+.3f}, p = {pval:.4f}")
    print(f"{'CONVERGING!' if (corr < 0 and pval < 0.05) else 'Not converging'}")

    # Save results
    output_dir = Path("results/convergence/simple_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "results.json", 'w') as f:
        json.dump({'raw': results, 'aggregated': agg}, f, indent=2)

    print(f"\n✓ Results saved to: {output_dir}/results.json")
