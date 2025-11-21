"""
Diagnostic script to understand the difference between the two fold generation methods.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import numpy as np
from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile

# Load data
with open('data/MATH_generated_annotations_with_nx_features.json', 'r') as f:
    data = json.load(f)
questions = data.get("data", data) if isinstance(data, dict) else data

print(f"Dataset size: {len(questions)}")
print()

# Configuration
alpha = 0.05
beta = 0.5
n_folds = 20
seed = 42

np.random.seed(seed)
noise_dict = {i: np.random.normal(0, 1) for i in range(len(questions))}

print("="*80)
print("METHOD 1: Sequential K-Fold (ablation_math_baselines.py)")
print("="*80)

all_coverage_m1, all_claims_m1 = [], []
fold_size = len(questions) // n_folds

for fold in range(n_folds):
    test_start = fold * fold_size
    test_end = test_start + fold_size if fold < n_folds - 1 else len(questions)
    test_idx = list(range(test_start, test_end))
    cal_idx = [i for i in range(len(questions)) if i not in test_idx]

    if fold == 0:
        print(f"Fold 0: test_idx={test_idx[:5]}...{test_idx[-5:]}")
        print(f"        cal_idx={cal_idx[:5]}...{cal_idx[-5:]}")
        print(f"        test_size={len(test_idx)}, cal_size={len(cal_idx)}")

    # Calibration
    cal_scores = [
        r_score(questions[i], noise_dict[i], 'simult', 'graph',
               beta=beta, score_type='frequency-score')
        for i in cal_idx
    ]
    quantile = compute_quantile(cal_scores, alpha)

    # Test
    for pred_i in test_idx:
        question = questions[pred_i]
        U_filt = highest_risk_graph(
            quantile, noise_dict[pred_i], question, 'simult',
            beta=beta, score_type='frequency-score'
        )

        pred_subgraph = [0] * len(question['claims'])
        for i in U_filt:
            pred_subgraph[i] = 1

        covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
        all_coverage_m1.append(1.0 if covered else 0.0)
        all_claims_m1.append(len(U_filt))

coverage_m1 = np.mean(all_coverage_m1)
claims_m1 = np.mean(all_claims_m1)

print(f"\nResults: coverage={coverage_m1:.4f}, avg_claims={claims_m1:.4f}")

print()
print("="*80)
print("METHOD 2: Random 50/50 Split per Fold (optimize_baseline_beta_mix.py)")
print("="*80)

all_coverage_m2, all_claims_m2 = [], []
all_indices = list(range(len(questions)))

for fold in range(n_folds):
    # This is what the script does - shuffle the SAME list each time
    np.random.shuffle(all_indices)
    mid = len(all_indices) // 2
    cal_indices = all_indices[:mid]
    test_indices = all_indices[mid:]

    if fold == 0:
        print(f"Fold 0: test_indices={test_indices[:5]}...{test_indices[-5:]}")
        print(f"        cal_indices={cal_indices[:5]}...{cal_indices[-5:]}")
        print(f"        test_size={len(test_indices)}, cal_size={len(cal_indices)}")

    # Calibration
    cal_scores = [
        r_score(questions[i], noise_dict[i], 'simult', 'graph',
               beta=beta, score_type='frequency-score')
        for i in cal_indices
    ]
    quantile = compute_quantile(cal_scores, alpha)

    # Test
    for pred_i in test_indices:
        question = questions[pred_i]
        U_filt = highest_risk_graph(
            quantile, noise_dict[pred_i], question, 'simult',
            beta=beta, score_type='frequency-score'
        )

        pred_subgraph = [0] * len(question['claims'])
        for i in U_filt:
            pred_subgraph[i] = 1

        covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
        all_coverage_m2.append(1.0 if covered else 0.0)
        all_claims_m2.append(len(U_filt))

coverage_m2 = np.mean(all_coverage_m2)
claims_m2 = np.mean(all_claims_m2)

print(f"\nResults: coverage={coverage_m2:.4f}, avg_claims={claims_m2:.4f}")

print()
print("="*80)
print("METHOD 3: Proper K-Fold with Fixed Splits")
print("="*80)

# Reset seed and create fixed folds
np.random.seed(seed)
indices_shuffled = list(range(len(questions)))
np.random.shuffle(indices_shuffled)  # Shuffle once at the beginning

all_coverage_m3, all_claims_m3 = [], []
fold_size = len(indices_shuffled) // n_folds

for fold in range(n_folds):
    # Use shuffled indices but with fixed fold boundaries
    test_start = fold * fold_size
    test_end = test_start + fold_size if fold < n_folds - 1 else len(indices_shuffled)
    test_idx = indices_shuffled[test_start:test_end]
    cal_idx = [indices_shuffled[i] for i in range(len(indices_shuffled)) if i < test_start or i >= test_end]

    if fold == 0:
        print(f"Fold 0: test_idx={test_idx[:5]}...{test_idx[-5:]}")
        print(f"        cal_idx={cal_idx[:5]}...{cal_idx[-5:]}")
        print(f"        test_size={len(test_idx)}, cal_size={len(cal_idx)}")

    # Calibration
    cal_scores = [
        r_score(questions[i], noise_dict[i], 'simult', 'graph',
               beta=beta, score_type='frequency-score')
        for i in cal_idx
    ]
    quantile = compute_quantile(cal_scores, alpha)

    # Test
    for pred_i in test_idx:
        question = questions[pred_i]
        U_filt = highest_risk_graph(
            quantile, noise_dict[pred_i], question, 'simult',
            beta=beta, score_type='frequency-score'
        )

        pred_subgraph = [0] * len(question['claims'])
        for i in U_filt:
            pred_subgraph[i] = 1

        covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
        all_coverage_m3.append(1.0 if covered else 0.0)
        all_claims_m3.append(len(U_filt))

coverage_m3 = np.mean(all_coverage_m3)
claims_m3 = np.mean(all_claims_m3)

print(f"\nResults: coverage={coverage_m3:.4f}, avg_claims={claims_m3:.4f}")

print()
print("="*80)
print("COMPARISON")
print("="*80)
print(f"Method 1 (Sequential K-Fold):      coverage={coverage_m1:.4f}, claims={claims_m1:.4f}")
print(f"Method 2 (Random 50/50 per fold):  coverage={coverage_m2:.4f}, claims={claims_m2:.4f}")
print(f"Method 3 (Proper K-Fold):          coverage={coverage_m3:.4f}, claims={claims_m3:.4f}")
print()
print(f"Difference M1 vs M2: claims={claims_m1 - claims_m2:.4f} ({((claims_m1/claims_m2)-1)*100:+.1f}%)")
print(f"Difference M1 vs M3: claims={claims_m1 - claims_m3:.4f} ({((claims_m1/claims_m3)-1)*100:+.1f}%)")
