"""
Calibration Validation with 20-Iteration 50/50 CV Split

Uses the same methodology as clean_confusion_matrix_cv.py:
- 20 iterations with random 50/50 calibration/test splits
- ForwardScorer (no training needed)
- Computes coverage at different alpha levels
- Creates calibration plot showing empirical vs nominal coverage
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.hard.non_conformity import r_score as hard_r_score
from src.differentiable_conformal_factuality import compute_nonconformity_score, predict as soft_predict
from src.hard.simult import simult_search
from src.utilities import compute_quantile

# ============================================================================
# CONFIGURATION
# ============================================================================

# Dataset
DATASET_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
OUTPUT_DIR = Path('results/calibration_validation_cv')

# Alpha levels to test
ALPHAS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]

# CV parameters
N_ITERATIONS = 20
SEED = 42

# Feature columns
FEATURE_COLS = ['frequency-score']

# Hyperparameters - SAME as clean_confusion_matrix_cv.py
HYPERPARAMS = {
    # Core parameters
    'C': 6.0,
    'beta_mix': 0.5,

    # Temperature parameters (OPTIMIZED)
    'temp': 0.01,          # t_z: Temperature for soft keep (threshold filtering)
    'beta': 1.0,           # Quantile temperature (low beta for soft argmax)
    'cutoff_temp': 0.001,  # t_p: Temperature for prediction cutoff
    'squash_temp': 0.001,  # t_s: Temperature for violation squashing

    # Other soft supremum parameters
    'gamma': 1.0,          # Ancestor coherence weight
    'lambda_': 1.0,        # Violation penalty weight in soft supremum
    'violation_mode': 'exponential',
    'margin': 20.0,        # Tau grid margin

    # Training - not used since we use ForwardScorer
    'lr': 0.015,
    'cal_ratio': 0.5
}

print("="*80)
print("CALIBRATION VALIDATION (20-ITERATION 50/50 CV)")
print("="*80)
print(f"\nAlpha levels: {ALPHAS}")
print(f"Number of iterations: {N_ITERATIONS}")
print(f"\nHyperparameters:")
for k, v in HYPERPARAMS.items():
    print(f"  {k}: {v}")
print()

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading dataset...")
dataset = Reasoning_Graph_Dataset(DATASET_PATH, FEATURE_COLS)
print(f"✓ Loaded {len(dataset)} examples")
print(f"✓ Feature columns: {FEATURE_COLS}\n")

# Use zero noise (matching clean_confusion_matrix_cv.py)
noise_dict = {i: 0.0 for i in range(len(dataset))}

# ============================================================================
# RUN CV ITERATIONS
# ============================================================================

# Store coverage results for each alpha
coverage_results = {alpha: [] for alpha in ALPHAS}

print("="*80)
print("RUNNING 20-ITERATION CROSS-VALIDATION")
print("="*80)

for alpha in ALPHAS:
    print(f"\n{'='*80}")
    print(f"ALPHA = {alpha:.2f}")
    print(f"{'='*80}")

    # Prepare data indices
    all_indices = list(range(len(dataset)))
    np.random.seed(SEED)

    for iteration in range(N_ITERATIONS):
        if (iteration + 1) % 5 == 0:
            print(f"  Iteration {iteration+1}/{N_ITERATIONS}...")

        # Simple 50/50 split: calibration and test
        np.random.shuffle(all_indices)
        n = len(all_indices)
        split_point = n // 2

        cal_idx = all_indices[:split_point]
        test_idx = all_indices[split_point:]

        # ====================================================================
        # CREATE SCORER (no training - using frequency-score baseline)
        # ====================================================================
        scorer = ForwardScorer(feature_index=0)

        # ====================================================================
        # CALIBRATION: Compute tau thresholds
        # ====================================================================

        # Compute soft calibration scores
        soft_cal_scores = []
        for idx in cal_idx:
            x, y = dataset[idx]
            with torch.no_grad():
                soft_score = compute_nonconformity_score(
                    x=x, y=y, noise_val=noise_dict[idx],
                    scorer=scorer,
                    C=HYPERPARAMS['C'],
                    beta_mix=HYPERPARAMS['beta_mix'],
                    margin=HYPERPARAMS['margin'],
                    temp=HYPERPARAMS['temp'],
                    beta=HYPERPARAMS['beta'],
                    gamma=HYPERPARAMS['gamma'],
                    lambda_=HYPERPARAMS['lambda_'],
                    violation_mode=HYPERPARAMS['violation_mode'],
                    squash_temp=HYPERPARAMS['squash_temp'],
                    debugger=None
                )
            soft_cal_scores.append(soft_score.item())

        # Use hard quantile for soft tau (for fair baseline comparison)
        soft_tau = compute_quantile(soft_cal_scores, alpha)

        # Compute hard tau (discrete nonconformity scores with frequency-score)
        # Inject frequency scores into claims for hard scoring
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
                beta=HYPERPARAMS['beta_mix'],
                score_type='frequency-score'
            )
            hard_cal_scores.append(score)

        hard_tau = compute_quantile(hard_cal_scores, alpha)

        # Clean up injected scores from calibration set
        for idx in cal_idx:
            for claim in dataset.raw_data['data'][idx]['claims']:
                claim.pop('frequency-score', None)

        # ====================================================================
        # PREDICTION: Compute coverage on test set
        # ====================================================================

        # Inject frequency scores for test set (for hard prediction)
        with torch.no_grad():
            for idx in test_idx:
                scores = scorer(dataset.x[idx]['features']).detach().cpu().numpy()
                scores_list = np.atleast_1d(scores).tolist()
                for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                    claim['frequency-score'] = scores_list[claim_idx]

        # Count covered claims (claims with label=1 that are included in prediction set)
        soft_covered = 0
        soft_total_positives = 0
        hard_covered = 0
        hard_total_positives = 0

        for idx in test_idx:
            question = dataset.raw_data['data'][idx]
            x = dataset.x[idx]

            # Get ground truth labels
            labels = [int(c.get('manual_annotation', '1')) for c in question['claims']]

            # Soft prediction
            with torch.no_grad():
                soft_probs = soft_predict(
                    X=[x],
                    noise=[noise_dict[idx]],
                    scorer=scorer,
                    tau_tilde=torch.tensor(soft_tau),
                    C=HYPERPARAMS['C'],
                    beta_mix=HYPERPARAMS['beta_mix'],
                    margin=HYPERPARAMS['margin'],
                    temp=HYPERPARAMS['temp'],
                    beta=HYPERPARAMS['beta'],
                    gamma=HYPERPARAMS['gamma'],
                    cutoff_temp=HYPERPARAMS['cutoff_temp']
                )[0]
                soft_pred_set = set(np.where(soft_probs.cpu().numpy() >= 0.5)[0].tolist())

            # Hard prediction
            subgraphs = simult_search(
                question=question,
                noise=noise_dict[idx],
                ind=False,
                score_type='frequency-score',
                combine_w_graph_features=False,
                beta=HYPERPARAMS['beta_mix']
            )

            selected_nodes = []
            max_thresh = -float('inf')
            for k, (nodes, thresh) in subgraphs.items():
                if thresh <= hard_tau and thresh > max_thresh:
                    max_thresh = thresh
                    selected_nodes = nodes
            hard_pred_set = set(selected_nodes)

            # Count coverage
            for claim_idx, label in enumerate(labels):
                if label == 1:  # Only count positive labels
                    soft_total_positives += 1
                    hard_total_positives += 1

                    if claim_idx in soft_pred_set:
                        soft_covered += 1
                    if claim_idx in hard_pred_set:
                        hard_covered += 1

        # Clean up test set
        for idx in test_idx:
            for claim in dataset.raw_data['data'][idx]['claims']:
                claim.pop('frequency-score', None)

        # Compute empirical coverage for this iteration
        soft_coverage = soft_covered / soft_total_positives if soft_total_positives > 0 else 0.0
        hard_coverage = hard_covered / hard_total_positives if hard_total_positives > 0 else 0.0

        coverage_results[alpha].append({
            'soft_coverage': soft_coverage,
            'hard_coverage': hard_coverage,
            'soft_tau': soft_tau,
            'hard_tau': hard_tau
        })

# ============================================================================
# COMPUTE STATISTICS AND CREATE PLOTS
# ============================================================================

print("\n" + "="*80)
print("COMPUTING COVERAGE STATISTICS")
print("="*80)

# Aggregate results
coverage_summary = []
for alpha in ALPHAS:
    iterations = coverage_results[alpha]

    soft_coverages = [it['soft_coverage'] for it in iterations]
    hard_coverages = [it['hard_coverage'] for it in iterations]

    summary = {
        'alpha': alpha,
        'nominal_coverage': 1 - alpha,
        'soft_mean': np.mean(soft_coverages),
        'soft_std': np.std(soft_coverages),
        'hard_mean': np.mean(hard_coverages),
        'hard_std': np.std(hard_coverages)
    }
    coverage_summary.append(summary)

    print(f"\nα = {alpha:.2f} (nominal coverage = {1-alpha:.1%}):")
    print(f"  Soft: {summary['soft_mean']:.1%} ± {summary['soft_std']:.1%}")
    print(f"  Hard: {summary['hard_mean']:.1%} ± {summary['hard_std']:.1%}")

# ============================================================================
# SAVE RESULTS
# ============================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save JSON results
results_data = {
    'hyperparameters': HYPERPARAMS,
    'alphas': ALPHAS,
    'n_iterations': N_ITERATIONS,
    'coverage_summary': coverage_summary,
    'raw_results': {str(alpha): coverage_results[alpha] for alpha in ALPHAS}
}

results_path = OUTPUT_DIR / 'calibration_results.json'
with open(results_path, 'w') as f:
    json.dump(results_data, f, indent=2)
print(f"\n✓ Saved results to: {results_path}")

# ============================================================================
# CREATE CALIBRATION PLOT
# ============================================================================

print("\n" + "="*80)
print("CREATING CALIBRATION PLOT")
print("="*80)

fig, ax = plt.subplots(figsize=(10, 8))

# Extract data for plotting
alphas = [s['alpha'] for s in coverage_summary]
nominal = [s['nominal_coverage'] for s in coverage_summary]
soft_mean = [s['soft_mean'] for s in coverage_summary]
soft_std = [s['soft_std'] for s in coverage_summary]
hard_mean = [s['hard_mean'] for s in coverage_summary]
hard_std = [s['hard_std'] for s in coverage_summary]

# Plot diagonal (perfect calibration)
ax.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.5, label='Perfect calibration')

# Plot soft coverage
ax.errorbar(nominal, soft_mean, yerr=soft_std,
           fmt='o-', linewidth=2, markersize=8, capsize=5,
           label='Soft (differentiable)', color='steelblue')

# Plot hard coverage
ax.errorbar(nominal, hard_mean, yerr=hard_std,
           fmt='s-', linewidth=2, markersize=8, capsize=5,
           label='Hard (discrete)', color='darkgreen')

ax.set_xlabel('Nominal Coverage (1 - α)', fontsize=14)
ax.set_ylabel('Empirical Coverage', fontsize=14)
ax.set_title('Calibration: Empirical vs Nominal Coverage\n(20 iterations, 50/50 split)',
            fontsize=16, fontweight='bold')
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim([0.85, 1.0])
ax.set_ylim([0.85, 1.0])

plt.tight_layout()
plot_path = OUTPUT_DIR / 'calibration_plot.png'
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved plot to: {plot_path}")

# Also save as PDF
pdf_path = OUTPUT_DIR / 'calibration_plot.pdf'
plt.savefig(pdf_path, bbox_inches='tight')
print(f"✓ Saved PDF to: {pdf_path}")

plt.close()

print("\n" + "="*80)
print("CALIBRATION VALIDATION COMPLETE")
print("="*80)
print(f"\nResults saved to: {OUTPUT_DIR}/")
print(f"  - calibration_results.json (full results)")
print(f"  - calibration_plot.png (coverage plot)")
print(f"  - calibration_plot.pdf (coverage plot)")
