"""
Test beta_mix sweep to understand why different values are found.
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
n_folds = 50  # Use 50 folds like ablation script
seed = 42
beta_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

np.random.seed(seed)
noise_dict = {i: np.random.normal(0, 1) for i in range(len(questions))}

print("="*80)
print(f"BETA_MIX SWEEP (α={alpha}, {n_folds}-fold CV)")
print("="*80)
print()

# Test NX Reachability score
score_type = 'nx_reachability'

results_by_beta = {}

for beta in beta_values:
    all_coverage, all_claims = [], []
    fold_size = len(questions) // n_folds

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < n_folds - 1 else len(questions)
        test_idx = list(range(test_start, test_end))
        cal_idx = [i for i in range(len(questions)) if i not in test_idx]

        # Calibration
        cal_scores = [
            r_score(questions[i], noise_dict[i], 'simult', 'graph',
                   beta=beta, score_type=score_type)
            for i in cal_idx
        ]
        quantile = compute_quantile(cal_scores, alpha)

        # Test
        for pred_i in test_idx:
            question = questions[pred_i]
            U_filt = highest_risk_graph(
                quantile, noise_dict[pred_i], question, 'simult',
                beta=beta, score_type=score_type
            )

            pred_subgraph = [0] * len(question['claims'])
            for i in U_filt:
                pred_subgraph[i] = 1

            covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
            all_coverage.append(1.0 if covered else 0.0)
            all_claims.append(len(U_filt))

    coverage = np.mean(all_coverage)
    claims = np.mean(all_claims)

    results_by_beta[beta] = {
        'coverage': coverage,
        'claims': claims
    }

    target_coverage = 1 - alpha
    meets_target = "✓" if coverage >= target_coverage * 0.95 else "✗"

    print(f"beta={beta:.1f}  coverage={coverage:.4f} {meets_target}  claims={claims:.4f}")

# Find best beta
print()
print("="*80)
target_coverage = 1 - alpha
valid_betas = [
    (beta, res['claims']) for beta, res in results_by_beta.items()
    if res['coverage'] >= target_coverage * 0.95
]

if valid_betas:
    best_beta, best_claims = max(valid_betas, key=lambda x: x[1])
    print(f"BEST: beta={best_beta:.1f} with {best_claims:.4f} claims")
    print(f"      coverage={results_by_beta[best_beta]['coverage']:.4f}")
else:
    print("WARNING: No beta achieved 95% of target coverage!")

# Compare to frequency-score baseline
print()
print("="*80)
print("COMPARISON: NX Reachability vs Frequency Score")
print("="*80)

for score_type_test in ['nx_reachability', 'frequency-score']:
    beta = 0.5  # Use default beta

    all_coverage, all_claims = [], []
    fold_size = len(questions) // n_folds

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < n_folds - 1 else len(questions)
        test_idx = list(range(test_start, test_end))
        cal_idx = [i for i in range(len(questions)) if i not in test_idx]

        cal_scores = [
            r_score(questions[i], noise_dict[i], 'simult', 'graph',
                   beta=beta, score_type=score_type_test)
            for i in cal_idx
        ]
        quantile = compute_quantile(cal_scores, alpha)

        for pred_i in test_idx:
            question = questions[pred_i]
            U_filt = highest_risk_graph(
                quantile, noise_dict[pred_i], question, 'simult',
                beta=beta, score_type=score_type_test
            )

            pred_subgraph = [0] * len(question['claims'])
            for i in U_filt:
                pred_subgraph[i] = 1

            covered = pred_subgraph in question.get('graph_annotations', {}).get('y', [])
            all_coverage.append(1.0 if covered else 0.0)
            all_claims.append(len(U_filt))

    coverage = np.mean(all_coverage)
    claims = np.mean(all_claims)

    print(f"{score_type_test:20s}: coverage={coverage:.4f}, claims={claims:.4f}")
