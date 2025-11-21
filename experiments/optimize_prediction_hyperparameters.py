"""
Optimize Prediction Hyperparameters for Confusion Matrix Alignment

This script searches for optimal hyperparameters that maximize agreement between
soft and hard prediction confusion matrices.

Goal: Find temperature settings (cutoff_temp, temp, beta) that make the soft
prediction function produce similar TP/FP/FN/TN values as the hard prediction.

Metrics:
- L1 distance between confusion matrices
- Coverage difference
- Precision difference
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
from pathlib import Path
from itertools import product
from tqdm import tqdm

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.hard.non_conformity import r_score as hard_r_score
from src.differentiable_conformal_factuality import compute_nonconformity_score, predict as soft_predict, soft_quantile
from src.hard.simult import simult_search
from src.utilities import compute_quantile

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
OUTPUT_DIR = Path('results/prediction_hyperparam_optimization')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Test on a single alpha to speed up search
TEST_ALPHA = 0.05

# Use a subset for faster iteration (first 2 folds)
N_FOLDS = 2
N_SPLITS = 20

# Feature configuration
FEATURE_COLS = ['frequency-score']

# Fixed hyperparameters
FIXED_PARAMS = {
    'C': 6.0,
    'beta_mix': 0.5,  # Fixed at 0.5 as requested
    'gamma': 1.0,
    'violation_mode': 'exponential',
    'lr': 0.015,
    'cal_ratio': 0.5
}

# Hyperparameter grid to search
PARAM_GRID = {
    'temp': [0.01, 0.1, 0.2, 0.5, 1],           # Soft keep temperature (t_z) - reduced from 6 to 3
    'beta': [1.0, 2.0, 10.0, 100.0],  # Quantile temperature (argmax sharpness) - reduced from 8 to 4
    'cutoff_temp': [0.001, 0.01, 0.1],  # Prediction cutoff temperature (t_p) - reduced from 6 to 3
    'squash_temp': [0.001, 0.01, 0.8, 1],          # Violation squashing temperature (t_s) - reduced from 3 to 2
    'margin': [1000.0],                           # Tau grid margin - kept at 2
    'lambda_': [0.4, 0.8, 1.0],           # Violation penalty weight (0-1) - reduced from 5 to 3
    'soft_quantile_strength': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]  # Regularization strength for soft quantile - reduced from 6 to 5
}

print("="*80)
print("PREDICTION HYPERPARAMETER OPTIMIZATION")
print("="*80)
print(f"\nSearching for optimal hyperparameters to align soft and hard predictions")
print(f"Test alpha: {TEST_ALPHA}")
print(f"Number of CV folds: {N_FOLDS}/{N_SPLITS}")
print(f"\nParameter grid:")
for param, values in PARAM_GRID.items():
    print(f"  {param}: {values}")
print(f"\nTotal combinations: {np.prod([len(v) for v in PARAM_GRID.values()])}")

# ============================================================================
# LOAD DATA
# ============================================================================

print("\nLoading dataset...")
dataset = Reasoning_Graph_Dataset(DATASET_PATH, FEATURE_COLS)
print(f"✓ Loaded {len(dataset)} examples")

# Use zero noise (matching clean_confusion_matrix_cv.py)
noise_dict = {i: 0.0 for i in range(len(dataset))}

# Create scorer
scorer = ForwardScorer(feature_index=0)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def compute_confusion_matrix_distance(soft_cm, hard_cm):
    """Compute L1 distance between confusion matrices"""
    distance = 0
    for key in ['TP', 'FP', 'FN', 'TN']:
        distance += abs(soft_cm[key] - hard_cm[key])
    return distance

def compute_metrics(cm):
    """Compute coverage, precision, specificity, accuracy"""
    TP, FP, FN, TN = cm['TP'], cm['FP'], cm['FN'], cm['TN']

    # Coverage (recall)
    coverage = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    # Precision
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0

    # Specificity
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0

    # Accuracy
    accuracy = (TP + TN) / (TP + FP + FN + TN) if (TP + FP + FN + TN) > 0 else 0.0

    return {
        'coverage': coverage,
        'precision': precision,
        'specificity': specificity,
        'accuracy': accuracy
    }

def evaluate_hyperparameters(hyperparams):
    """Evaluate a specific hyperparameter configuration"""

    # Initialize confusion matrices
    soft_cm = {'TP': 0, 'FP': 0, 'FN': 0, 'TN': 0}
    hard_cm = {'TP': 0, 'FP': 0, 'FN': 0, 'TN': 0}

    # Run N_FOLDS for evaluation
    for fold in range(N_FOLDS):
        # Create train/cal/test split
        indices = list(range(len(dataset)))
        np.random.seed(42 + fold)
        np.random.shuffle(indices)

        fold_size = len(dataset) // N_SPLITS
        test_idx = indices[fold * fold_size:(fold + 1) * fold_size]
        train_val_idx = [i for i in indices if i not in test_idx]

        split_point = int(len(train_val_idx) * hyperparams['cal_ratio'])
        cal_idx = train_val_idx[:split_point]
        train_idx = train_val_idx[split_point:]

        # ====================================================================
        # CALIBRATION
        # ====================================================================

        # Soft calibration
        soft_cal_scores = []
        for idx in cal_idx:
            x, y = dataset[idx]
            with torch.no_grad():
                soft_score = compute_nonconformity_score(
                    x=x, y=y, noise_val=noise_dict[idx],
                    scorer=scorer,
                    C=hyperparams['C'],
                    beta_mix=hyperparams['beta_mix'],
                    margin=hyperparams['margin'],
                    temp=hyperparams['temp'],
                    beta=hyperparams['beta'],
                    gamma=hyperparams['gamma'],
                    lambda_=hyperparams['lambda_'],
                    violation_mode=hyperparams['violation_mode'],
                    squash_temp=hyperparams['squash_temp'],
                    debugger=None
                )
            soft_cal_scores.append(soft_score.item())

        # Use soft quantile for soft tau with regularization strength parameter
        soft_tau = soft_quantile(
            torch.tensor(soft_cal_scores, dtype=torch.float32),
            q=TEST_ALPHA,
            regularization_strength=hyperparams['soft_quantile_strength']
        ).item()

        # Hard calibration - inject scores
        with torch.no_grad():
            for idx in cal_idx:
                scores = scorer(dataset.x[idx]['features']).detach().cpu().numpy()
                scores_list = np.atleast_1d(scores).tolist()
                for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                    claim['frequency-score'] = scores_list[claim_idx]

        hard_cal_scores = []
        for idx in cal_idx:
            question = dataset.raw_data['data'][idx]
            score = hard_r_score(
                question, noise_dict[idx],
                method='simult', anno_type='graph',
                beta=hyperparams['beta_mix'],
                score_type='frequency-score'
            )
            hard_cal_scores.append(score)

        hard_tau = compute_quantile(hard_cal_scores, TEST_ALPHA)

        # Clean up
        for idx in cal_idx:
            for claim in dataset.raw_data['data'][idx]['claims']:
                claim.pop('frequency-score', None)

        # ====================================================================
        # PREDICTION
        # ====================================================================

        # Inject scores for test set
        with torch.no_grad():
            for idx in test_idx:
                scores = scorer(dataset.x[idx]['features']).detach().cpu().numpy()
                scores_list = np.atleast_1d(scores).tolist()
                for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                    claim['frequency-score'] = scores_list[claim_idx]

        # Evaluate predictions
        for idx in test_idx:
            question = dataset.raw_data['data'][idx]
            x = dataset.x[idx]
            labels = [int(c.get('manual_annotation', '1')) for c in question['claims']]

            # Soft prediction
            with torch.no_grad():
                soft_probs = soft_predict(
                    X=[x],
                    noise=[noise_dict[idx]],
                    scorer=scorer,
                    tau_tilde=torch.tensor(soft_tau),
                    C=hyperparams['C'],
                    beta_mix=hyperparams['beta_mix'],
                    margin=hyperparams['margin'],
                    temp=hyperparams['temp'],
                    beta=hyperparams['beta'],
                    gamma=hyperparams['gamma'],
                    cutoff_temp=hyperparams['cutoff_temp']
                )[0]
                soft_pred_set = set(np.where(soft_probs.cpu().numpy() >= 0.5)[0].tolist())

            # Hard prediction
            subgraphs = simult_search(
                question=question,
                noise=noise_dict[idx],
                ind=False,
                score_type='frequency-score',
                combine_w_graph_features=False,
                beta=hyperparams['beta_mix']
            )

            selected_nodes = []
            max_thresh = -float('inf')
            for k, (nodes, thresh) in subgraphs.items():
                if thresh <= hard_tau and thresh > max_thresh:
                    max_thresh = thresh
                    selected_nodes = nodes
            hard_pred_set = set(selected_nodes)

            # Accumulate confusion matrix
            for claim_idx, label in enumerate(labels):
                is_true = (label == 1)

                # Soft
                in_soft = (claim_idx in soft_pred_set)
                if is_true and in_soft:
                    soft_cm['TP'] += 1
                elif is_true and not in_soft:
                    soft_cm['FN'] += 1
                elif not is_true and in_soft:
                    soft_cm['FP'] += 1
                else:
                    soft_cm['TN'] += 1

                # Hard
                in_hard = (claim_idx in hard_pred_set)
                if is_true and in_hard:
                    hard_cm['TP'] += 1
                elif is_true and not in_hard:
                    hard_cm['FN'] += 1
                elif not is_true and in_hard:
                    hard_cm['FP'] += 1
                else:
                    hard_cm['TN'] += 1

        # Clean up
        for idx in test_idx:
            for claim in dataset.raw_data['data'][idx]['claims']:
                claim.pop('frequency-score', None)

    # Compute metrics
    soft_metrics = compute_metrics(soft_cm)
    hard_metrics = compute_metrics(hard_cm)

    # Compute distances
    cm_distance = compute_confusion_matrix_distance(soft_cm, hard_cm)
    coverage_diff = abs(soft_metrics['coverage'] - hard_metrics['coverage'])
    precision_diff = abs(soft_metrics['precision'] - hard_metrics['precision'])

    return {
        'soft_cm': soft_cm,
        'hard_cm': hard_cm,
        'soft_metrics': soft_metrics,
        'hard_metrics': hard_metrics,
        'cm_distance': cm_distance,
        'coverage_diff': coverage_diff,
        'precision_diff': precision_diff,
        'soft_tau': soft_tau,
        'hard_tau': hard_tau
    }

# ============================================================================
# GRID SEARCH
# ============================================================================

print("\n" + "="*80)
print("RUNNING GRID SEARCH")
print("="*80)

# Generate all parameter combinations
param_names = list(PARAM_GRID.keys())
param_values = [PARAM_GRID[name] for name in param_names]
all_combinations = list(product(*param_values))

results = []
best_result = None
best_distance = float('inf')

for combo in tqdm(all_combinations, desc="Testing hyperparameters"):
    # Build hyperparameter dict
    hyperparams = FIXED_PARAMS.copy()
    for i, param_name in enumerate(param_names):
        hyperparams[param_name] = combo[i]

    try:
        # Evaluate this configuration
        result = evaluate_hyperparameters(hyperparams)
        result['hyperparams'] = hyperparams
        results.append(result)

        # Track best
        if result['cm_distance'] < best_distance:
            best_distance = result['cm_distance']
            best_result = result

    except Exception as e:
        print(f"\nError with params {hyperparams}: {e}")
        continue

# ============================================================================
# ANALYZE RESULTS
# ============================================================================

print("\n" + "="*80)
print("OPTIMIZATION RESULTS")
print("="*80)

# Sort by distance
results.sort(key=lambda x: x['cm_distance'])

print("\n" + "="*80)
print("TOP 10 HYPERPARAMETER CONFIGURATIONS")
print("="*80)

for i, result in enumerate(results[:10]):
    print(f"\n{'='*80}")
    print(f"RANK #{i+1}")
    print(f"{'='*80}")
    print(f"CM Distance: {result['cm_distance']:.1f}")
    print(f"Coverage Diff: {result['coverage_diff']:.4f}")
    print(f"Precision Diff: {result['precision_diff']:.4f}")
    print(f"\nHyperparameters:")
    for param in ['temp', 'beta', 'cutoff_temp', 'margin']:
        print(f"  {param}: {result['hyperparams'][param]}")
    print(f"\nSoft CM: TP={result['soft_cm']['TP']}, FP={result['soft_cm']['FP']}, "
          f"FN={result['soft_cm']['FN']}, TN={result['soft_cm']['TN']}")
    print(f"Hard CM: TP={result['hard_cm']['TP']}, FP={result['hard_cm']['FP']}, "
          f"FN={result['hard_cm']['FN']}, TN={result['hard_cm']['TN']}")
    print(f"\nSoft: Coverage={result['soft_metrics']['coverage']:.4f}, "
          f"Precision={result['soft_metrics']['precision']:.4f}")
    print(f"Hard: Coverage={result['hard_metrics']['coverage']:.4f}, "
          f"Precision={result['hard_metrics']['precision']:.4f}")

# Save results
output_file = OUTPUT_DIR / 'optimization_results.json'
with open(output_file, 'w') as f:
    json.dump({
        'best_hyperparams': best_result['hyperparams'],
        'best_result': {
            'cm_distance': best_result['cm_distance'],
            'coverage_diff': best_result['coverage_diff'],
            'precision_diff': best_result['precision_diff'],
            'soft_cm': best_result['soft_cm'],
            'hard_cm': best_result['hard_cm'],
            'soft_metrics': best_result['soft_metrics'],
            'hard_metrics': best_result['hard_metrics']
        },
        'top_10': [
            {
                'hyperparams': r['hyperparams'],
                'cm_distance': r['cm_distance'],
                'coverage_diff': r['coverage_diff'],
                'precision_diff': r['precision_diff'],
                'soft_cm': r['soft_cm'],
                'hard_cm': r['hard_cm']
            }
            for r in results[:10]
        ]
    }, f, indent=2)

print(f"\n✓ Saved results to: {output_file}")

print("\n" + "="*80)
print("BEST HYPERPARAMETERS")
print("="*80)
print(f"\nCM Distance: {best_result['cm_distance']:.1f}")
print(f"\nOptimal hyperparameters:")
for param in ['temp', 'beta', 'cutoff_temp', 'margin']:
    print(f"  {param}: {best_result['hyperparams'][param]}")

print("\n" + "="*80)
print("OPTIMIZATION COMPLETE")
print("="*80)
