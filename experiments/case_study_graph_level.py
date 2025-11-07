"""
Case Study: Graph-Level Comparison of Learned vs Hard Baseline

Identifies examples where learned model leads to better prediction sets:
1) Learned retains MORE TRUE claims than hard baseline
2) Learned rejects MORE FALSE claims than hard baseline

Uses 20-fold cross-validation with proper conformal prediction.

Usage:
    python3.10 experiments/case_study_graph_level.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
from pathlib import Path
from collections import defaultdict

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer
from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile

# Configuration
ALPHA = 0.05
N_FOLDS = 20
DATASET_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
CONFIG_PATH = 'config/optimization/hyperparam_search_math_all_graph.json'
RESULTS_PATH = 'results/math/optimization_results_all_graph.json'
OUTPUT_DIR = Path('results/case_study_alpha_005')

print(f"{'='*80}")
print(f"CASE STUDY: Graph-Level Analysis at α = {ALPHA}")
print(f"{'='*80}\n")

# Load dataset
print("Loading dataset...")
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

feature_cols = config.get('feature_cols', [])
dataset = Reasoning_Graph_Dataset(DATASET_PATH, feature_cols)
print(f"✓ Loaded {len(dataset)} examples\n")

# Load hyperparameters
with open(RESULTS_PATH, 'r') as f:
    opt_results = json.load(f)

alpha_key = str(ALPHA)
if alpha_key in opt_results['results']:
    hp = opt_results['results'][alpha_key]['hyperparams'].copy()
else:
    hp = {}

# Add defaults
hp.setdefault('C', 6.0)
hp.setdefault('beta_mix', 0.5)  # Use 0.5 for hard baseline
hp.setdefault('margin', 20.0)
hp.setdefault('cal_ratio', 0.5)
hp.setdefault('temp', 0.2)
hp.setdefault('beta', 8.0)
hp.setdefault('gamma', 1.0)
hp.setdefault('lambda_', 1.0)
hp.setdefault('violation_mode', 'minmax')
hp.setdefault('squash_temp', 1.0)
hp.setdefault('lr', 0.01)

print(f"Hyperparameters: C={hp['C']}, beta_mix={hp['beta_mix']}, alpha={ALPHA}\n")

# Storage for example-level comparisons
# Key: example_idx -> {'learned_pred': set(), 'hard_pred': set(), 'labels': list(), ...}
example_comparisons = {}

# Storage for claim-level learned scores across folds
# Key: (example_idx, claim_idx) -> list of scores from each fold
claim_learned_scores = defaultdict(list)

# Storage for claim-level features (constant across folds, so just store once)
# Key: (example_idx, claim_idx) -> feature dict
claim_features = {}

# Storage for model weights across folds (for averaging)
model_weights_list = []

# Noise dict
noise_dict = {i: 0.0 for i in range(len(dataset))}

# ============================================================================
# 20-FOLD CROSS-VALIDATION WITH PREDICTION SET COMPUTATION
# ============================================================================
print(f"{'='*80}")
print(f"20-FOLD CV WITH PREDICTION SET COMPUTATION")
print(f"{'='*80}\n")

all_indices = list(range(len(dataset)))
np.random.seed(42)

for fold in range(N_FOLDS):
    print(f"Fold {fold+1}/{N_FOLDS}...")

    # Split into train/val/test
    np.random.shuffle(all_indices)
    n = len(all_indices)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)

    train_idx = all_indices[:n_train]
    val_idx = all_indices[n_train:n_train+n_val]
    test_idx = all_indices[n_train+n_val:]

    # Further split train into cal/train
    n_cal = int(len(train_idx) * hp['cal_ratio'])
    cal_idx = train_idx[:n_cal]
    train_proper_idx = train_idx[n_cal:]

    # Train model on train_proper, validate on val
    model = LogisticClaimScorer(dataset.x[0]['features'].shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    trainer = Trainer(model, optimizer, scheduler, hp, debugger=None)
    best_state, best_epoch = trainer.fit(dataset, train_proper_idx, val_idx, noise_dict,
                                         n_epochs=50, alpha=ALPHA, cal_ratio=0.5, device='cpu')

    model.load_state_dict(best_state)
    model.eval()

    # Store model weights for averaging (logistic regression has linear.weight and linear.bias)
    model_weights = model.linear.weight.detach().cpu().numpy().flatten()  # Shape: (n_features,)
    model_weights_list.append(model_weights)

    # ========================================================================
    # COMPUTE PREDICTION SETS FOR TEST EXAMPLES
    # ========================================================================

    # Inject learned scores for cal + test
    with torch.no_grad():
        for idx in cal_idx + test_idx:
            scores = model(dataset.x[idx]['features']).squeeze(-1).cpu().numpy()
            scores_list = np.atleast_1d(scores).tolist()
            features_array = dataset.x[idx]['features'].cpu().numpy()

            for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                claim['learned_scores'] = scores_list[claim_idx]

                # Store scores for test examples only (for averaging later)
                if idx in test_idx:
                    claim_learned_scores[(idx, claim_idx)].append(scores_list[claim_idx])

                    # Store features once (they're constant across folds)
                    key = (idx, claim_idx)
                    if key not in claim_features:
                        # Convert feature vector to dict mapping feature names to values
                        feature_dict = {
                            feature_cols[i]: float(features_array[claim_idx, i])
                            for i in range(len(feature_cols))
                        }
                        claim_features[key] = feature_dict

    # Compute learned calibration scores
    learned_cal_scores = []
    for idx in cal_idx:
        q = dataset.raw_data['data'][idx]
        score = r_score(q, noise_dict[idx], method='simult', anno_type='graph',
                       beta=hp['beta_mix'], score_type='learned_scores')
        learned_cal_scores.append(score)

    learned_quantile = compute_quantile(learned_cal_scores, ALPHA)

    # Compute hard calibration scores
    hard_cal_scores = []
    for idx in cal_idx:
        q = dataset.raw_data['data'][idx]
        score = r_score(q, noise_dict[idx], method='simult', anno_type='graph',
                       beta=hp['beta_mix'], score_type='frequency-score')
        hard_cal_scores.append(score)

    hard_quantile = compute_quantile(hard_cal_scores, ALPHA)

    # Get prediction sets for test examples
    for idx in test_idx:
        question = dataset.raw_data['data'][idx]

        # Learned prediction set
        learned_pred = highest_risk_graph(learned_quantile, noise_dict[idx],
                                         question, method='simult', beta=hp['beta_mix'],
                                         score_type='learned_scores')

        # Hard prediction set
        hard_pred = highest_risk_graph(hard_quantile, noise_dict[idx],
                                      question, method='simult', beta=hp['beta_mix'],
                                      score_type='frequency-score')

        # Store for this example
        if idx not in example_comparisons:
            labels = [int(c.get('manual_annotation', '1')) for c in question['claims']]
            example_comparisons[idx] = {
                'learned_preds': [],
                'hard_preds': [],
                'labels': labels,
                'question': question
            }

        example_comparisons[idx]['learned_preds'].append(set(learned_pred))
        example_comparisons[idx]['hard_preds'].append(set(hard_pred))

    # Clean up injected scores
    for idx in cal_idx + test_idx:
        for claim in dataset.raw_data['data'][idx]['claims']:
            claim.pop('learned_scores', None)

print(f"\n✓ Completed 20-fold CV")
print(f"  Evaluated {len(example_comparisons)} unique examples\n")

# Compute average model weights across folds
avg_model_weights = np.mean(np.array(model_weights_list), axis=0)  # Shape: (n_features,)
print(f"✓ Averaged model weights across {len(model_weights_list)} folds\n")

# ============================================================================
# ANALYZE EXAMPLES AND COMPUTE GRAPH-LEVEL METRICS
# ============================================================================
print(f"{'='*80}")
print(f"COMPUTING GRAPH-LEVEL IMPROVEMENTS")
print(f"{'='*80}\n")

example_metrics = []

for ex_idx, data in example_comparisons.items():
    # Average prediction sets across folds
    # Use majority voting: include claim if it appears in > 50% of folds
    n_folds_seen = len(data['learned_preds'])

    learned_counts = defaultdict(int)
    hard_counts = defaultdict(int)

    for pred_set in data['learned_preds']:
        for claim_idx in pred_set:
            learned_counts[claim_idx] += 1

    for pred_set in data['hard_preds']:
        for claim_idx in pred_set:
            hard_counts[claim_idx] += 1

    # Final prediction sets (majority vote)
    learned_final = {idx for idx, count in learned_counts.items() if count > n_folds_seen / 2}
    hard_final = {idx for idx, count in hard_counts.items() if count > n_folds_seen / 2}

    labels = data['labels']
    true_claims = {i for i, lbl in enumerate(labels) if lbl == 1}
    false_claims = {i for i, lbl in enumerate(labels) if lbl == 0}

    # Compute metrics
    learned_true_retained = len(learned_final & true_claims)
    hard_true_retained = len(hard_final & true_claims)
    delta_true = learned_true_retained - hard_true_retained  # Positive = learned better

    learned_false_rejected = len(false_claims - learned_final)
    hard_false_rejected = len(false_claims - hard_final)
    delta_false = learned_false_rejected - hard_false_rejected  # Positive = learned better

    example_metrics.append({
        'example_idx': ex_idx,
        'n_claims': len(labels),
        'n_true': len(true_claims),
        'n_false': len(false_claims),
        'learned_selected': sorted(list(learned_final)),
        'hard_selected': sorted(list(hard_final)),
        'learned_true_retained': learned_true_retained,
        'hard_true_retained': hard_true_retained,
        'delta_true_retained': delta_true,
        'learned_false_rejected': learned_false_rejected,
        'hard_false_rejected': hard_false_rejected,
        'delta_false_rejected': delta_false,
        'question': data['question']
    })

# ============================================================================
# IDENTIFY TOP EXAMPLES
# ============================================================================
print(f"{'='*80}")
print(f"TOP EXAMPLES")
print(f"{'='*80}\n")

# Type 1: Learned retains MORE TRUE claims
type1_examples = sorted([ex for ex in example_metrics if ex['delta_true_retained'] > 0],
                       key=lambda x: x['delta_true_retained'], reverse=True)[:5]

# Type 2: Learned rejects MORE FALSE claims
type2_examples = sorted([ex for ex in example_metrics if ex['delta_false_rejected'] > 0],
                       key=lambda x: x['delta_false_rejected'], reverse=True)[:5]

print(f"TYPE 1: Learned retains MORE TRUE claims (Top 5)")
print(f"-" * 80)
for i, ex in enumerate(type1_examples):
    print(f"\n{i+1}. Example {ex['example_idx']}")
    print(f"   Learned: {ex['learned_true_retained']}/{ex['n_true']} TRUE retained")
    print(f"   Hard: {ex['hard_true_retained']}/{ex['n_true']} TRUE retained")
    print(f"   Improvement: +{ex['delta_true_retained']} TRUE claims")
    print(f"   Learned selected: {len(ex['learned_selected'])}, Hard selected: {len(ex['hard_selected'])}")

print(f"\n\nTYPE 2: Learned rejects MORE FALSE claims (Top 5)")
print(f"-" * 80)
for i, ex in enumerate(type2_examples):
    print(f"\n{i+1}. Example {ex['example_idx']}")
    print(f"   Learned: {ex['learned_false_rejected']}/{ex['n_false']} FALSE rejected")
    print(f"   Hard: {ex['hard_false_rejected']}/{ex['n_false']} FALSE rejected")
    print(f"   Improvement: +{ex['delta_false_rejected']} FALSE claims rejected")
    print(f"   Learned selected: {len(ex['learned_selected'])}, Hard selected: {len(ex['hard_selected'])}")

# ============================================================================
# SAVE RESULTS
# ============================================================================
print(f"\n{'='*80}")
print(f"SAVING RESULTS")
print(f"{'='*80}\n")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results = {
    'alpha': ALPHA,
    'n_folds': N_FOLDS,
    'hyperparameters': hp,
    'feature_names': feature_cols,
    'avg_model_weights': {
        feature_cols[i]: float(avg_model_weights[i])
        for i in range(len(feature_cols))
    },
    'n_examples_evaluated': len(example_metrics),
    'type1_examples': [
        {
            'rank': i+1,
            'example_idx': ex['example_idx'],
            'n_claims': ex['n_claims'],
            'learned_selected_indices': ex['learned_selected'],
            'hard_selected_indices': ex['hard_selected'],
            'learned_true_retained': ex['learned_true_retained'],
            'hard_true_retained': ex['hard_true_retained'],
            'delta_true_retained': ex['delta_true_retained'],
            'problem': ex['question'].get('prompt', 'N/A'),
            'solution': ex['question'].get('original-output', 'N/A'),
            'all_claims': [c['subclaim'] for c in ex['question']['claims']],
            'all_labels': ex['question']['claims'] if 'manual_annotation' in ex['question']['claims'][0] else [],
            'claim_level_data': [
                {
                    'claim_idx': claim_idx,
                    'subclaim': ex['question']['claims'][claim_idx]['subclaim'],
                    'label': int(ex['question']['claims'][claim_idx].get('manual_annotation', '1')),
                    'frequency_score': ex['question']['claims'][claim_idx].get('frequency-score', None),
                    'learned_score_avg': float(np.mean(claim_learned_scores[(ex['example_idx'], claim_idx)])) if (ex['example_idx'], claim_idx) in claim_learned_scores else None,
                    'learned_score_std': float(np.std(claim_learned_scores[(ex['example_idx'], claim_idx)])) if (ex['example_idx'], claim_idx) in claim_learned_scores else None,
                    'n_folds': len(claim_learned_scores[(ex['example_idx'], claim_idx)]) if (ex['example_idx'], claim_idx) in claim_learned_scores else 0,
                    'features': claim_features.get((ex['example_idx'], claim_idx), {})
                }
                for claim_idx in range(len(ex['question']['claims']))
            ]
        }
        for i, ex in enumerate(type1_examples)
    ],
    'type2_examples': [
        {
            'rank': i+1,
            'example_idx': ex['example_idx'],
            'n_claims': ex['n_claims'],
            'learned_selected_indices': ex['learned_selected'],
            'hard_selected_indices': ex['hard_selected'],
            'learned_false_rejected': ex['learned_false_rejected'],
            'hard_false_rejected': ex['hard_false_rejected'],
            'delta_false_rejected': ex['delta_false_rejected'],
            'problem': ex['question'].get('prompt', 'N/A'),
            'solution': ex['question'].get('original-output', 'N/A'),
            'all_claims': [c['subclaim'] for c in ex['question']['claims']],
            'all_labels': ex['question']['claims'] if 'manual_annotation' in ex['question']['claims'][0] else [],
            'claim_level_data': [
                {
                    'claim_idx': claim_idx,
                    'subclaim': ex['question']['claims'][claim_idx]['subclaim'],
                    'label': int(ex['question']['claims'][claim_idx].get('manual_annotation', '1')),
                    'frequency_score': ex['question']['claims'][claim_idx].get('frequency-score', None),
                    'learned_score_avg': float(np.mean(claim_learned_scores[(ex['example_idx'], claim_idx)])) if (ex['example_idx'], claim_idx) in claim_learned_scores else None,
                    'learned_score_std': float(np.std(claim_learned_scores[(ex['example_idx'], claim_idx)])) if (ex['example_idx'], claim_idx) in claim_learned_scores else None,
                    'n_folds': len(claim_learned_scores[(ex['example_idx'], claim_idx)]) if (ex['example_idx'], claim_idx) in claim_learned_scores else 0,
                    'features': claim_features.get((ex['example_idx'], claim_idx), {})
                }
                for claim_idx in range(len(ex['question']['claims']))
            ]
        }
        for i, ex in enumerate(type2_examples)
    ]
}

with open(OUTPUT_DIR / 'case_study_graph_level.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Saved: {OUTPUT_DIR / 'case_study_graph_level.json'}")

print(f"\n{'='*80}")
print(f"CASE STUDY COMPLETE")
print(f"{'='*80}")
print(f"Results saved to: {OUTPUT_DIR}")
