"""
Convergence Testing for Differentiable Conformal Factuality

Tests calibration and prediction convergence SEPARATELY:
- Calibration: How close do soft thresholds get to hard thresholds?
- Prediction: How close do soft predictions get to hard predictions (with fixed threshold)?

Usage:
    python run_convergence_tests.py config.json
"""

import sys
import os
import json
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Any
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import calibrate as soft_calibrate, predict as soft_predict
from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile, get_data_batch


class FrequencyScorer(torch.nn.Module):
    """Dummy scorer that returns frequency scores (for forward scoring only)."""
    def forward(self, features):
        if not torch.is_tensor(features):
            features = torch.tensor(features, dtype=torch.float32)
        return features[:, 0]


def run_calibration_convergence_test(
    dataset_path: str,
    param_name: str,
    param_values: List[float],
    fixed_params: Dict[str, float],
    alpha: float = 0.05,
    n_trials: int = 20,
    seed: int = 42,
    output_dir: str = "results/convergence"
) -> Dict[str, Any]:
    """
    Test CALIBRATION convergence: How close do soft thresholds get to hard thresholds?

    Varies param in calibration only, measures threshold distance.
    """
    print(f"\n{'='*80}")
    print(f"CALIBRATION CONVERGENCE TEST: {param_name}")
    print(f"{'='*80}")
    print(f"Testing values: {param_values}")
    print(f"Metric: Threshold distance |τ_soft - τ_hard|")
    print()

    dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])
    print(f"Loaded dataset with {len(dataset)} examples\n")

    scorer = FrequencyScorer()

    results = {
        'config': {
            'test_type': 'calibration',
            'param_name': param_name,
            'param_values': param_values,
            'fixed_params': fixed_params,
            'alpha': alpha,
            'n_trials': n_trials,
            'seed': seed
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
        cal_size = max(1, int(0.5 * n))
        cal_idx = indices[:cal_size]

        # Generate noise
        noise_dict = {i: np.random.normal(0, 1) for i in range(n)}

        # Prepare data
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)

        # === HARD BASELINE (calibration only) ===
        hard_cal_scores = []
        for idx in cal_idx:
            question = dataset.raw_data['data'][idx]
            score = r_score(question, noise_dict[idx], 'simult', 'graph',
                          beta=fixed_params.get('beta_mix', 0.0),
                          score_type='frequency-score')
            hard_cal_scores.append(score)

        hard_threshold = compute_quantile(hard_cal_scores, alpha)

        # === SOFT CALIBRATION SWEEP ===
        trial_results = {
            'trial': trial,
            'hard_threshold': float(hard_threshold),
            'param_sweep': []
        }

        for param_value in param_values:
            current_params = fixed_params.copy()
            current_params[param_name] = param_value

            # Soft calibrate with varying parameter
            soft_threshold = soft_calibrate(
                X_cal, Y_cal, noise_cal, scorer, alpha,
                C=current_params.get('C', 6.0),
                beta_mix=current_params.get('beta_mix', 0.5),
                margin=current_params.get('margin', 20.0),
                temp=current_params.get('temp', 0.2),
                beta=current_params.get('beta', 1.0),
                squash_temp=current_params.get('squash_temp', 0.01),
                gamma=current_params.get('gamma', 1.0),
                lambda_=current_params.get('lambda_', 1.0),
                violation_mode=current_params.get('violation_mode', 'exponential'),
                regularization_strength=current_params.get('regularization_strength', 1e-4)
            )

            threshold_distance = abs(float(soft_threshold) - hard_threshold)

            trial_results['param_sweep'].append({
                param_name: param_value,
                'soft_threshold': float(soft_threshold),
                'threshold_distance': threshold_distance
            })

        results['trials'].append(trial_results)
        print(f"Trial {trial+1}/{n_trials} complete")

    # Aggregate
    aggregated = aggregate_calibration_results(results, param_name)
    results['aggregated'] = aggregated

    # Print summary
    print(f"\n{'='*80}")
    print("RESULTS")
    print(f"{'='*80}\n")
    print(f"{param_name:<10} | threshold_dist (mean ± std)")
    print("-" * 50)

    for i, val in enumerate(param_values):
        td_mean = aggregated['threshold_distance_mean'][i]
        td_std = aggregated['threshold_distance_std'][i]
        print(f"{val:<10.2f} | {td_mean:8.4f} ± {td_std:6.4f}")

    print(f"\nSpearman correlation: ρ = {aggregated['spearman_rho']:+.3f}, p = {aggregated['spearman_p']:.4f}")

    # Save
    output_path = Path(output_dir) / f"calibration_{param_name}_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to: {output_path}")
    print(f"{'='*80}\n")

    return results


def run_prediction_convergence_test(
    dataset_path: str,
    param_name: str,
    param_values: List[float],
    fixed_params: Dict[str, float],
    alpha: float = 0.05,
    n_trials: int = 20,
    seed: int = 42,
    output_dir: str = "results/convergence"
) -> Dict[str, Any]:
    """
    Test PREDICTION convergence: How close do soft predictions get to hard predictions?

    Uses HARD calibration (fixed threshold), varies param in prediction only.
    """
    # Map parameter names to readable descriptions
    param_descriptions = {
        'temp': 'Sigmoid temperature T_p (soft keep sharpness)',
        'beta': 'Softmax sharpness β (soft argmax concentration)',
        'gamma': 'Ancestor weight γ',
        'squash_temp': 'Violation temperature τ_s (exponential decay rate)'
    }
    param_desc = param_descriptions.get(param_name, param_name)

    print(f"\n{'='*80}")
    print(f"PREDICTION CONVERGENCE TEST: {param_desc}")
    print(f"{'='*80}")
    print(f"Testing values: {param_values}")
    print(f"Metrics: Accuracy, Precision, Recall, F1")
    print()

    dataset = Reasoning_Graph_Dataset(dataset_path, use_cols=['frequency-score'])
    print(f"Loaded dataset with {len(dataset)} examples\n")

    scorer = FrequencyScorer()

    results = {
        'config': {
            'test_type': 'prediction',
            'param_name': param_name,
            'param_values': param_values,
            'fixed_params': fixed_params,
            'alpha': alpha,
            'n_trials': n_trials,
            'seed': seed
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
        cal_size = max(1, int(0.5 * n))
        cal_idx = indices[:cal_size]
        test_idx = indices[cal_size:cal_size*2]

        # Generate noise
        noise_dict = {i: np.random.normal(0, 1) for i in range(n)}

        # Prepare data
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
        X_test, Y_test, noise_test = get_data_batch(dataset, test_idx, noise_dict)

        # === HARD CALIBRATION (same for all parameter values) ===
        hard_cal_scores = []
        for idx in cal_idx:
            question = dataset.raw_data['data'][idx]
            score = r_score(question, noise_dict[idx], 'simult', 'graph',
                          beta=fixed_params.get('beta_mix', 0.0),
                          score_type='frequency-score')
            hard_cal_scores.append(score)

        hard_threshold = compute_quantile(hard_cal_scores, alpha)

        # Hard predictions (using hard threshold)
        hard_predictions = []
        for idx in test_idx:
            question = dataset.raw_data['data'][idx]
            pred_indices = highest_risk_graph(hard_threshold, noise_dict[idx], question,
                                             'simult', beta=fixed_params.get('beta_mix', 0.0),
                                             score_type='frequency-score')
            n_claims = len(question['claims'])
            binary_pred = torch.zeros(n_claims, dtype=torch.float32)
            for pred_idx in pred_indices:
                binary_pred[pred_idx] = 1.0
            hard_predictions.append(binary_pred)

        # === SOFT PREDICTION SWEEP (with varying parameter) ===
        trial_results = {
            'trial': trial,
            'hard_threshold': float(hard_threshold),
            'param_sweep': []
        }

        for param_value in param_values:
            current_params = fixed_params.copy()
            current_params[param_name] = param_value

            # Soft predict with varying parameter (using HARD threshold!)
            # New vectorized predict() function signature:
            # predict(X, noise, scorer, tau_tilde, C, beta_mix, margin, temp, beta, gamma, eps, debugger)
            soft_predictions = soft_predict(
                X_test, noise_test, scorer, hard_threshold,  # Use hard threshold!
                C=current_params.get('C', 6.0),
                beta_mix=current_params.get('beta_mix', 0.0),
                margin=current_params.get('margin', 20.0),
                temp=current_params.get('temp', 0.2),
                beta=current_params.get('beta', 20.0),
                gamma=current_params.get('gamma', 1.0),
                eps=1e-8,
                debugger=None
            )

            # Compute convergence metrics: Accuracy, Precision, Recall, F1
            accuracies = []
            precisions = []
            recalls = []
            f1_scores = []

            for soft_pred, hard_pred in zip(soft_predictions, hard_predictions):
                soft_binary = (soft_pred >= 0.5).float()

                # Accuracy (correct predictions / total)
                n_total = len(soft_binary)
                n_correct = (soft_binary == hard_pred).sum().item()
                accuracy = n_correct / n_total if n_total > 0 else 1.0
                accuracies.append(accuracy)

                # Precision, Recall, F1 (treating hard_pred as ground truth)
                tp = (soft_binary * hard_pred).sum().item()  # True positives
                fp = (soft_binary * (1 - hard_pred)).sum().item()  # False positives
                fn = ((1 - soft_binary) * hard_pred).sum().item()  # False negatives

                precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

                precisions.append(precision)
                recalls.append(recall)
                f1_scores.append(f1)

            trial_results['param_sweep'].append({
                param_name: param_value,
                'accuracy': np.mean(accuracies),
                'precision': np.mean(precisions),
                'recall': np.mean(recalls),
                'f1_score': np.mean(f1_scores)
            })

        results['trials'].append(trial_results)
        print(f"Trial {trial+1}/{n_trials} complete")

    # Aggregate
    aggregated = aggregate_prediction_results(results, param_name)
    results['aggregated'] = aggregated

    # Map parameter names to readable descriptions
    param_descriptions = {
        'temp': 'Sigmoid temperature T_p',
        'beta': 'Softmax sharpness β',
        'gamma': 'Ancestor weight γ',
        'squash_temp': 'Violation temperature τ_s'
    }
    param_desc = param_descriptions.get(param_name, param_name)

    # Print summary
    print(f"\n{'='*80}")
    print("RESULTS")
    print(f"{'='*80}\n")
    print(f"{param_desc:<20} | Accuracy | Precision | Recall | F1")
    print("-" * 70)

    for i, val in enumerate(param_values):
        acc_mean = aggregated['accuracy_mean'][i]
        prec_mean = aggregated['precision_mean'][i]
        rec_mean = aggregated['recall_mean'][i]
        f1_mean = aggregated['f1_score_mean'][i]
        print(f"{val:<20.4f} | {acc_mean:7.4f} | {prec_mean:8.4f} | {rec_mean:6.4f} | {f1_mean:6.4f}")

    print(f"\nSpearman correlation (Accuracy vs {param_desc}): ρ = {aggregated['spearman_rho']:+.3f}, p = {aggregated['spearman_p']:.4f}")

    # Save
    output_path = Path(output_dir) / f"prediction_{param_name}_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to: {output_path}")
    print(f"{'='*80}\n")

    return results


def aggregate_calibration_results(results: Dict, param_name: str) -> Dict:
    """Aggregate calibration results across trials."""
    trials = results['trials']
    param_values = results['config']['param_values']
    n_params = len(param_values)

    threshold_dists = [[] for _ in range(n_params)]

    for trial in trials:
        for i, sweep_result in enumerate(trial['param_sweep']):
            threshold_dists[i].append(sweep_result['threshold_distance'])

    aggregated = {
        param_name: param_values,
        'threshold_distance_mean': [float(np.mean(dists)) for dists in threshold_dists],
        'threshold_distance_std': [float(np.std(dists)) for dists in threshold_dists]
    }

    means = aggregated['threshold_distance_mean']
    rho, p_value = stats.spearmanr(param_values, means)
    aggregated['spearman_rho'] = float(rho)
    aggregated['spearman_p'] = float(p_value)

    return aggregated


def aggregate_prediction_results(results: Dict, param_name: str) -> Dict:
    """Aggregate prediction results across trials."""
    trials = results['trials']
    param_values = results['config']['param_values']
    n_params = len(param_values)

    # Collect metrics across trials
    accuracies = [[] for _ in range(n_params)]
    precisions = [[] for _ in range(n_params)]
    recalls = [[] for _ in range(n_params)]
    f1_scores = [[] for _ in range(n_params)]

    for trial in trials:
        for i, sweep_result in enumerate(trial['param_sweep']):
            accuracies[i].append(sweep_result['accuracy'])
            precisions[i].append(sweep_result['precision'])
            recalls[i].append(sweep_result['recall'])
            f1_scores[i].append(sweep_result['f1_score'])

    aggregated = {
        param_name: param_values,
        'accuracy_mean': [float(np.mean(acc)) for acc in accuracies],
        'accuracy_std': [float(np.std(acc)) for acc in accuracies],
        'precision_mean': [float(np.mean(prec)) for prec in precisions],
        'precision_std': [float(np.std(prec)) for prec in precisions],
        'recall_mean': [float(np.mean(rec)) for rec in recalls],
        'recall_std': [float(np.std(rec)) for rec in recalls],
        'f1_score_mean': [float(np.mean(f1)) for f1 in f1_scores],
        'f1_score_std': [float(np.std(f1)) for f1 in f1_scores]
    }

    # Spearman correlation for accuracy (primary metric)
    means = aggregated['accuracy_mean']
    rho, p_value = stats.spearmanr(param_values, means)
    aggregated['spearman_rho'] = float(rho)
    aggregated['spearman_p'] = float(p_value)

    return aggregated


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_convergence_tests.py <config.json>")
        sys.exit(1)

    config_path = sys.argv[1]

    with open(config_path, 'r') as f:
        config = json.load(f)

    print("="*80)
    print("CONVERGENCE TESTS - CALIBRATION & PREDICTION SEPARATE")
    print("="*80)
    print(f"Config: {config_path}")
    print(f"Description: {config.get('description', 'No description')}")
    print("="*80)

    experiments = config['experiments']
    base_output_dir = config.get('output_dir', 'results/convergence')

    # Create separate directories for calibration and prediction
    calibration_dir = Path(base_output_dir) / "calibration"
    prediction_dir = Path(base_output_dir) / "prediction"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    all_results = {
        'calibration': {},
        'prediction': {}
    }

    # Separate experiments by type
    calibration_exps = [exp for exp in experiments if exp.get('test_type', 'calibration') == 'calibration']
    prediction_exps = [exp for exp in experiments if exp.get('test_type', 'calibration') == 'prediction']

    # Run CALIBRATION tests
    if calibration_exps:
        print("\n" + "="*80)
        print("CALIBRATION CONVERGENCE TESTS")
        print("="*80)
        print(f"Running {len(calibration_exps)} calibration test(s)\n")

        for exp in calibration_exps:
            result = run_calibration_convergence_test(
                dataset_path=exp['dataset_path'],
                param_name=exp['param_name'],
                param_values=exp['param_values'],
                fixed_params=exp['fixed_params'],
                alpha=exp.get('alpha', 0.05),
                n_trials=exp.get('n_trials', 20),
                seed=exp.get('seed', 42),
                output_dir=str(calibration_dir)
            )
            all_results['calibration'][exp['param_name']] = result

    # Run PREDICTION tests
    if prediction_exps:
        print("\n" + "="*80)
        print("PREDICTION CONVERGENCE TESTS")
        print("="*80)
        print(f"Running {len(prediction_exps)} prediction test(s)\n")

        for exp in prediction_exps:
            result = run_prediction_convergence_test(
                dataset_path=exp['dataset_path'],
                param_name=exp['param_name'],
                param_values=exp['param_values'],
                fixed_params=exp['fixed_params'],
                alpha=exp.get('alpha', 0.05),
                n_trials=exp.get('n_trials', 20),
                seed=exp.get('seed', 42),
                output_dir=str(prediction_dir)
            )
            all_results['prediction'][exp['param_name']] = result

    # Save combined results
    combined_path = Path(base_output_dir) / "all_results.json"
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    with open(combined_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "="*80)
    print("ALL TESTS COMPLETE")
    print("="*80)
    print(f"✓ Completed {len(experiments)} experiment(s)")
    print(f"  - Calibration: {len(calibration_exps)} test(s) → {calibration_dir}")
    print(f"  - Prediction:  {len(prediction_exps)} test(s) → {prediction_dir}")
    print(f"✓ Combined results: {combined_path}")

    # Create plots for calibration
    if calibration_exps:
        print("\nGenerating calibration plots...")
        try:
            import subprocess
            plot_script = Path(__file__).parent / "create_convergence_plots.py"
            subprocess.run([sys.executable, str(plot_script), str(calibration_dir)], check=True)
        except Exception as e:
            print(f"⚠ Warning: Could not create calibration plots: {e}")

    # Create plots for prediction
    if prediction_exps:
        print("\nGenerating prediction plots...")
        try:
            import subprocess
            plot_script = Path(__file__).parent / "create_convergence_plots.py"
            subprocess.run([sys.executable, str(plot_script), str(prediction_dir)], check=True)
        except Exception as e:
            print(f"⚠ Warning: Could not create prediction plots: {e}")

    print("="*80)


if __name__ == "__main__":
    main()
