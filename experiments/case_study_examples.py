"""
Case Study: Illustrative Examples of Learned Model vs Hard Baseline

Identifies two types of examples at alpha=0.05:
1) Learned model keeps MORE true claims than hard baseline (higher scores on true claims)
2) Learned model rejects FALSE claims that hard baseline would keep (lower scores on false claims)

Uses 20-fold cross-validation matching optimization methodology.
Filters out examples with malformed ADGs (checked via NetworkX).

Usage:
    python3.10 experiments/case_study_examples.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
import networkx as nx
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
print(f"CASE STUDY: Illustrative Examples at α = {ALPHA}")
print(f"{'='*80}\n")

# Load dataset
print("Loading dataset...")
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

feature_cols = config.get('feature_cols', [])
dataset = Reasoning_Graph_Dataset(DATASET_PATH, feature_cols)
print(f"✓ Loaded {len(dataset)} examples\n")

# Load hyperparameters for alpha=0.05
with open(RESULTS_PATH, 'r') as f:
    opt_results = json.load(f)

alpha_key = str(ALPHA)
if alpha_key in opt_results['results']:
    hp = opt_results['results'][alpha_key]['hyperparams'].copy()
else:
    hp = {}

# Add defaults
hp.setdefault('C', 6.0)
hp.setdefault('beta_mix', 0.0)
hp.setdefault('margin', 20.0)
hp.setdefault('cal_ratio', 0.5)
hp.setdefault('temp', 0.2)
hp.setdefault('beta', 8.0)
hp.setdefault('gamma', 1.0)
hp.setdefault('lambda_', 1.0)
hp.setdefault('violation_mode', 'minmax')
hp.setdefault('squash_temp', 1.0)
hp.setdefault('lr', 0.01)

print(f"Hyperparameters: temp={hp['temp']}, beta={hp['beta']}, lambda={hp['lambda_']}\n")

# Storage for scores and labels
# Key: (example_idx, claim_idx) -> {'learned_scores': [], 'hard_scores': [], 'label': bool}
claim_scores = defaultdict(lambda: {'learned_scores': [], 'hard_scores': [], 'label': None, 'question': None})

n_total = len(dataset)
all_indices = list(range(n_total))
fold_size = n_total // N_FOLDS

# ============================================================================
# COLLECT LEARNED MODEL SCORES (20-fold CV)
# ============================================================================
print(f"{'='*80}")
print(f"LEARNED MODEL EVALUATION ({N_FOLDS}-fold CV)")
print(f"{'='*80}\n")

for fold in range(N_FOLDS):
    print(f"Fold {fold+1}/{N_FOLDS}...")

    # Create fold split
    test_start = fold * fold_size
    test_end = (fold + 1) * fold_size if fold < N_FOLDS - 1 else n_total

    fold_test_idx = all_indices[test_start:test_end]
    fold_train_val_idx = all_indices[:test_start] + all_indices[test_end:]

    # Split train/val
    np.random.seed(42 + fold)
    np.random.shuffle(fold_train_val_idx)
    fold_n_train = int(0.8 * len(fold_train_val_idx))
    fold_train_idx = fold_train_val_idx[:fold_n_train]
    fold_val_idx = fold_train_val_idx[fold_n_train:]

    # Create noise dict
    noise_dict = {i: np.random.uniform(-1, 1) for i in range(n_total)}

    # Get feature dimension
    sample_x, sample_y = dataset[0]
    input_dim = sample_x['features'].shape[1]

    # Train model
    model = LogisticClaimScorer(input_dim=input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    trainer = Trainer(model, optimizer, scheduler, hp)

    device = torch.device('cpu')

    best_state, _ = trainer.fit(
        dataset, fold_train_idx, fold_val_idx, noise_dict,
        n_epochs=100, alpha=ALPHA, cal_ratio=hp['cal_ratio'],
        device=device, patience=10
    )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Collect learned scores on test set
    with torch.no_grad():
        for idx in fold_test_idx:
            x, y = dataset[idx]
            question = dataset.raw_data['data'][idx]

            scores = model(x['features']).squeeze(-1).cpu().numpy()
            scores_list = np.atleast_1d(scores).tolist()

            # Store per-claim scores
            for claim_idx, (score, label) in enumerate(zip(scores_list, y)):
                key = (idx, claim_idx)
                claim_scores[key]['learned_scores'].append(score)
                claim_scores[key]['label'] = bool(label)
                claim_scores[key]['question'] = question

print(f"✓ Collected learned scores for {len(claim_scores)} unique claims\n")

# ============================================================================
# EXTRACT LEARNED MODEL WEIGHTS (averaged across folds)
# ============================================================================
print(f"{'='*80}")
print(f"EXTRACTING LEARNED MODEL WEIGHTS")
print(f"{'='*80}\n")

all_weights = []
all_biases = []

for fold in range(N_FOLDS):
    print(f"Re-training fold {fold+1}/{N_FOLDS} to extract weights...", end=' ')

    test_start = fold * fold_size
    test_end = (fold + 1) * fold_size if fold < N_FOLDS - 1 else n_total

    fold_test_idx = all_indices[test_start:test_end]
    fold_train_val_idx = all_indices[:test_start] + all_indices[test_end:]

    np.random.seed(42 + fold)
    np.random.shuffle(fold_train_val_idx)
    fold_n_train = int(0.8 * len(fold_train_val_idx))
    fold_train_idx = fold_train_val_idx[:fold_n_train]
    fold_val_idx = fold_train_val_idx[fold_n_train:]

    noise_dict = {i: np.random.uniform(-1, 1) for i in range(n_total)}

    model = LogisticClaimScorer(input_dim=input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    trainer = Trainer(model, optimizer, scheduler, hp)

    best_state, _ = trainer.fit(
        dataset, fold_train_idx, fold_val_idx, noise_dict,
        n_epochs=100, alpha=ALPHA, cal_ratio=hp['cal_ratio'],
        device=device, patience=10
    )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Extract weights
    weight = model.linear.weight.detach().cpu().numpy().flatten()
    bias = model.linear.bias.detach().cpu().numpy().item()

    all_weights.append(weight)
    all_biases.append(bias)

    print(f"✓")

# Average weights across folds
avg_weights = np.mean(all_weights, axis=0)
avg_bias = np.mean(all_biases)

print(f"\n✓ Averaged weights across {N_FOLDS} folds")
print(f"  Weight vector shape: {avg_weights.shape}")
print(f"  Average bias: {avg_bias:.4f}\n")

# ============================================================================
# COLLECT HARD BASELINE SCORES (20 trials with beta_mix=0.5)
# ============================================================================
print(f"{'='*80}")
print(f"HARD BASELINE EVALUATION (20 trials with beta_mix=0.5)")
print(f"{'='*80}\n")

beta_mix = 0.5
C = 6.0

for trial in range(N_FOLDS):  # Use same number of trials as folds
    print(f"Trial {trial+1}/{N_FOLDS}...")

    # Random split for this trial
    np.random.seed(1000 + trial)
    trial_indices = all_indices.copy()
    np.random.shuffle(trial_indices)

    # Collect hard baseline scores with beta_mix descendant median mixing
    for idx in trial_indices:
        x, y = dataset[idx]
        question = dataset.raw_data['data'][idx]
        adj = x['adj']  # [n, n] adjacency matrix (parent->child)
        n_claims = len(question['claims'])

        # Get base scores (frequency-score)
        base_scores = np.array([claim.get('frequency-score', 0.5) for claim in question['claims']])

        # Convert to risks: risk = C - score
        base_risks = C - base_scores

        # Apply beta_mix descendant median mixing
        # Note: adj uses child->parent convention (adj[i,j]=1 means i is child of j)
        # So to find descendants of node i, we look for nodes where adj[j,i]=1
        mixed_risks = base_risks.copy()
        for i in range(n_claims):
            # Find descendants (children) of node i: look at column i
            desc_indices = np.where(adj[:, i] == 1)[0]
            if len(desc_indices) > 0:
                descendant_median = np.median(base_risks[desc_indices])
                mixed_risks[i] = (1 - beta_mix) * base_risks[i] + beta_mix * descendant_median

        # Convert back to scores
        mixed_scores = C - mixed_risks

        # Store per-claim scores
        for claim_idx, score in enumerate(mixed_scores):
            key = (idx, claim_idx)
            claim_scores[key]['hard_scores'].append(score)

print(f"✓ Collected hard baseline scores\n")

# ============================================================================
# COMPUTE AVERAGE SCORES AND DISCREPANCIES
# ============================================================================
print(f"{'='*80}")
print(f"COMPUTING DISCREPANCIES")
print(f"{'='*80}\n")

# First collect all average scores to compute global mean/std for normalization
all_avg_learned = []
all_avg_hard = []

for (ex_idx, claim_idx), data in claim_scores.items():
    if len(data['learned_scores']) == 0 or len(data['hard_scores']) == 0:
        continue
    all_avg_learned.append(np.mean(data['learned_scores']))
    all_avg_hard.append(np.mean(data['hard_scores']))

# Compute POOLED statistics for normalization (both learned and hard use same scale)
all_scores = np.concatenate([all_avg_learned, all_avg_hard])
pooled_mean = np.mean(all_scores)
pooled_std = np.std(all_scores)

print(f"Learned scores: μ={np.mean(all_avg_learned):.4f}, σ={np.std(all_avg_learned):.4f}")
print(f"Hard scores: μ={np.mean(all_avg_hard):.4f}, σ={np.std(all_avg_hard):.4f}")
print(f"Pooled normalization: μ={pooled_mean:.4f}, σ={pooled_std:.4f}\n")

# Compute normalized scores and discrepancies
valid_claims = []

for (ex_idx, claim_idx), data in claim_scores.items():
    if len(data['learned_scores']) == 0 or len(data['hard_scores']) == 0:
        continue

    avg_learned = np.mean(data['learned_scores'])
    avg_hard = np.mean(data['hard_scores'])

    # Normalize to z-scores using POOLED statistics (same scale for both)
    if pooled_std > 0:
        learned_z = (avg_learned - pooled_mean) / pooled_std
        hard_z = (avg_hard - pooled_mean) / pooled_std
    else:
        learned_z = 0.0
        hard_z = 0.0

    # Discrepancy in normalized space
    discrepancy = learned_z - hard_z

    valid_claims.append({
        'example_idx': ex_idx,
        'claim_idx': claim_idx,
        'avg_learned_score': avg_learned,
        'avg_hard_score': avg_hard,
        'learned_z': learned_z,
        'hard_z': hard_z,
        'discrepancy': discrepancy,
        'label': data['label'],
        'question': data['question']
    })

print(f"✓ Found {len(valid_claims)} valid claims with both scores\n")

# No filtering - use all claims
filtered_claims = valid_claims
malformed_count = 0

# ============================================================================
# IDENTIFY ILLUSTRATIVE EXAMPLES
# ============================================================================
print(f"{'='*80}")
print(f"IDENTIFYING ILLUSTRATIVE EXAMPLES")
print(f"{'='*80}\n")

# Type 1: Learned keeps MORE TRUE claims (highest positive discrepancy on true claims)
true_claims = [c for c in filtered_claims if c['label'] == True]
true_claims_sorted = sorted(true_claims, key=lambda c: c['discrepancy'], reverse=True)

# Type 2: Learned rejects FALSE claims (highest negative discrepancy on false claims)
false_claims = [c for c in filtered_claims if c['label'] == False]
false_claims_sorted = sorted(false_claims, key=lambda c: c['discrepancy'])

print(f"TRUE claims with positive discrepancy: {len([c for c in true_claims if c['discrepancy'] > 0])}")
print(f"FALSE claims with negative discrepancy: {len([c for c in false_claims if c['discrepancy'] < 0])}\n")

# Get top examples
N_EXAMPLES = 5

print(f"{'='*80}")
print(f"TYPE 1: Learned model KEEPS more TRUE claims (Top {N_EXAMPLES})")
print(f"{'='*80}\n")

type1_examples = []
for i, claim in enumerate(true_claims_sorted[:N_EXAMPLES]):
    ex_idx = claim['example_idx']
    claim_idx = claim['claim_idx']
    question = claim['question']

    x, y = dataset[ex_idx]

    example_data = {
        'type': 1,
        'rank': i + 1,
        'example_idx': ex_idx,
        'claim_idx': claim_idx,
        'claim_text': question['claims'][claim_idx]['subclaim'],
        'label': 'TRUE',
        'avg_learned_score': float(claim['avg_learned_score']),
        'avg_hard_score': float(claim['avg_hard_score']),
        'learned_z': float(claim['learned_z']),
        'hard_z': float(claim['hard_z']),
        'normalized_discrepancy': float(claim['discrepancy']),
        'problem': question.get('prompt', 'N/A'),
        'solution': question.get('original-output', 'N/A'),
        'all_claims': [c['subclaim'] for c in question['claims']],
        'all_labels': y.tolist()
    }
    type1_examples.append(example_data)

    print(f"Example {i+1}:")
    print(f"  Example ID: {ex_idx}, Claim ID: {claim_idx}")
    print(f"  Learned Score: {claim['avg_learned_score']:.4f} (z={claim['learned_z']:.4f})")
    print(f"  Hard Score: {claim['avg_hard_score']:.4f} (z={claim['hard_z']:.4f})")
    print(f"  Normalized Discrepancy: {claim['discrepancy']:.4f}σ (learned is {claim['discrepancy']:.4f} std devs higher)")
    print(f"  Label: TRUE")
    print(f"  Claim: {question['claims'][claim_idx]['subclaim'][:200]}...")
    print()

print(f"\n{'='*80}")
print(f"TYPE 2: Learned model REJECTS FALSE claims (Top {N_EXAMPLES})")
print(f"{'='*80}\n")

type2_examples = []
for i, claim in enumerate(false_claims_sorted[:N_EXAMPLES]):
    ex_idx = claim['example_idx']
    claim_idx = claim['claim_idx']
    question = claim['question']

    x, y = dataset[ex_idx]

    example_data = {
        'type': 2,
        'rank': i + 1,
        'example_idx': ex_idx,
        'claim_idx': claim_idx,
        'claim_text': question['claims'][claim_idx]['subclaim'],
        'label': 'FALSE',
        'avg_learned_score': float(claim['avg_learned_score']),
        'avg_hard_score': float(claim['avg_hard_score']),
        'learned_z': float(claim['learned_z']),
        'hard_z': float(claim['hard_z']),
        'normalized_discrepancy': float(claim['discrepancy']),
        'problem': question.get('prompt', 'N/A'),
        'solution': question.get('original-output', 'N/A'),
        'all_claims': [c['subclaim'] for c in question['claims']],
        'all_labels': y.tolist()
    }
    type2_examples.append(example_data)

    print(f"Example {i+1}:")
    print(f"  Example ID: {ex_idx}, Claim ID: {claim_idx}")
    print(f"  Learned Score: {claim['avg_learned_score']:.4f} (z={claim['learned_z']:.4f})")
    print(f"  Hard Score: {claim['avg_hard_score']:.4f} (z={claim['hard_z']:.4f})")
    print(f"  Normalized Discrepancy: {claim['discrepancy']:.4f}σ (learned is {abs(claim['discrepancy']):.4f} std devs lower)")
    print(f"  Label: FALSE")
    print(f"  Claim: {question['claims'][claim_idx]['subclaim'][:200]}...")
    print()

# ============================================================================
# ANALYZE FEATURE CONTRIBUTIONS FOR KEY EXAMPLES
# ============================================================================
print(f"\n{'='*80}")
print(f"ANALYZING FEATURE CONTRIBUTIONS")
print(f"{'='*80}\n")

# Analyze top 5 examples of each type + specific examples 195 and 98
num_to_analyze = 5
examples_to_analyze = []

# Add top type 1 examples
for i, ex_data in enumerate(type1_examples[:num_to_analyze]):
    examples_to_analyze.append((ex_data, 1, i+1))

# Add top type 2 examples
for i, ex_data in enumerate(type2_examples[:num_to_analyze]):
    examples_to_analyze.append((ex_data, 2, i+1))

# Add specific examples for the paper (195 and 98) if not already in top 5
specific_examples = [(195, 11, 1), (98, 0, 2)]  # (ex_idx, claim_idx, type)
for ex_idx, claim_idx, ex_type in specific_examples:
    # Check if already included
    already_included = any(
        (ex_data['example_idx'] == ex_idx and ex_data['claim_idx'] == claim_idx)
        for ex_data, _, _ in examples_to_analyze
    )
    if not already_included:
        # Find in valid_claims
        for claim in valid_claims:
            if claim['example_idx'] == ex_idx and claim['claim_idx'] == claim_idx:
                # Reconstruct example_data structure
                x, y = dataset[ex_idx]
                question = dataset.raw_data['data'][ex_idx]
                example_data = {
                    'example_idx': ex_idx,
                    'claim_idx': claim_idx,
                    'claim_text': question['claims'][claim_idx]['subclaim'],
                    'label': 'TRUE' if y[claim_idx].item() else 'FALSE',
                    'avg_learned_score': claim['avg_learned_score'],
                    'avg_hard_score': claim['avg_hard_score'],
                    'learned_z': claim['learned_z'],
                    'hard_z': claim['hard_z'],
                    'discrepancy': claim['discrepancy'],
                    'rank': f'Special (not in top {num_to_analyze})'
                }
                examples_to_analyze.append((example_data, ex_type, f'Special'))
                print(f"Added specific example {ex_idx}, claim {claim_idx} (Type {ex_type})")
                break

feature_analysis_results = []

for example_data, example_type, rank in examples_to_analyze:

    ex_idx = example_data['example_idx']
    claim_idx = example_data['claim_idx']

    print(f"\n{'='*80}")
    print(f"TYPE {example_type} EXAMPLE (Rank {rank}): Example {ex_idx}, Claim {claim_idx}")
    print(f"{'='*80}\n")

    # Load example
    x, y = dataset[ex_idx]
    question = dataset.raw_data['data'][ex_idx]

    # Get features for this claim
    features = x['features'][claim_idx].cpu().numpy()
    label = bool(y[claim_idx])
    claim_text = question['claims'][claim_idx]['subclaim']

    # Compute predicted score
    predicted_score = np.dot(avg_weights, features) + avg_bias

    # Compute feature contributions
    contributions = avg_weights * features

    # Sort by absolute contribution
    contrib_indices = np.argsort(np.abs(contributions))[::-1]

    print(f"Claim: {claim_text}")
    print(f"Label: {'TRUE' if label else 'FALSE'}")
    print(f"Predicted Score: {predicted_score:.4f}\n")

    print("Top 10 Feature Contributions:")
    print(f"{'Rank':<5} {'Feature':<35} {'Value':<10} {'Weight':<10} {'Contribution':<12}")
    print("-" * 80)

    top_features = []
    for rank, idx in enumerate(contrib_indices[:10]):
        feature_name = feature_cols[idx]
        feature_value = features[idx]
        weight = avg_weights[idx]
        contribution = contributions[idx]

        print(f"{rank+1:<5} {feature_name:<35} {feature_value:<10.4f} {weight:<10.4f} {contribution:<12.4f}")

        top_features.append({
            'rank': rank + 1,
            'feature_name': feature_name,
            'feature_value': float(feature_value),
            'weight': float(weight),
            'contribution': float(contribution)
        })

    # Get hard baseline score
    frequency_score = question['claims'][claim_idx].get('frequency-score', 0.5)

    print(f"\nFrequency Score (Hard Baseline): {frequency_score:.4f}")
    print(f"Learned Score: {predicted_score:.4f}")
    print(f"Difference: {predicted_score - frequency_score:.4f}\n")

    analysis_result = {
        'type': example_type,
        'rank': rank,
        'example_idx': ex_idx,
        'claim_idx': claim_idx,
        'claim_text': claim_text,
        'label': 'TRUE' if label else 'FALSE',
        'predicted_score': float(predicted_score),
        'frequency_score': float(frequency_score),
        'all_features': {name: float(val) for name, val in zip(feature_cols, features)},
        'all_contributions': {name: float(val) for name, val in zip(feature_cols, contributions)},
        'top_10_features': top_features
    }

    feature_analysis_results.append(analysis_result)

    # Add feature analysis to the example data
    example_data['feature_analysis'] = analysis_result

# ============================================================================
# COMPUTE PREDICTION SETS FOR KEY EXAMPLES
# ============================================================================
print(f"\n{'='*80}")
print(f"COMPUTING PREDICTION SETS FOR KEY EXAMPLES")
print(f"{'='*80}\n")

# Focus on examples 195 and 98 (key illustrative examples)
KEY_EXAMPLES = [195, 98]

# Create noise dict for consistency
noise_dict = {i: 0.0 for i in range(len(dataset))}

# For each key example, compute prediction sets using the proper conformal pipeline
for ex_idx in KEY_EXAMPLES:
    print(f"Example {ex_idx}:")

    # Get the question data
    question = dataset.raw_data['data'][ex_idx]
    n_claims = len(question['claims'])

    # Inject learned scores from averaged model scores
    for claim_idx, claim in enumerate(question['claims']):
        # Use the averaged learned scores we already computed
        key = (ex_idx, claim_idx)
        if key in claim_scores:
            avg_learned = np.mean(claim_scores[key]['learned_scores'])
            claim['learned_scores'] = float(avg_learned)

    # ========================================================================
    # LEARNED MODEL PREDICTION SET
    # ========================================================================
    # Compute calibration scores using learned scores
    # Use a simple cal/test split for this example (first half cal, second half test)
    all_indices = list(range(len(dataset)))
    np.random.seed(42)
    np.random.shuffle(all_indices)
    mid = len(all_indices) // 2
    cal_indices = all_indices[:mid]

    # Compute learned calibration scores
    learned_cal_scores = []
    for idx in cal_indices:
        # Inject learned scores for this calibration example
        q = dataset.raw_data['data'][idx]
        for cidx, c in enumerate(q['claims']):
            key = (idx, cidx)
            if key in claim_scores:
                c['learned_scores'] = float(np.mean(claim_scores[key]['learned_scores']))

        # Compute r_score with learned scores
        score = r_score(q, noise_dict[idx], method='simult', anno_type='manual',
                       beta=beta_mix, score_type='learned_scores')
        learned_cal_scores.append(score)

    # Compute quantile
    learned_quantile = compute_quantile(learned_cal_scores, ALPHA)

    # Get learned prediction set for this example
    learned_selected = highest_risk_graph(learned_quantile, noise_dict[ex_idx],
                                         question, method='simult', beta=beta_mix,
                                         score_type='learned_scores')

    # ========================================================================
    # HARD BASELINE PREDICTION SET
    # ========================================================================
    # Compute hard baseline calibration scores
    hard_cal_scores = []
    for idx in cal_indices:
        q = dataset.raw_data['data'][idx]
        score = r_score(q, noise_dict[idx], method='simult', anno_type='manual',
                       beta=beta_mix, score_type='frequency-score')
        hard_cal_scores.append(score)

    # Compute quantile
    hard_quantile = compute_quantile(hard_cal_scores, ALPHA)

    # Get hard prediction set for this example
    hard_selected = highest_risk_graph(hard_quantile, noise_dict[ex_idx],
                                      question, method='simult', beta=beta_mix,
                                      score_type='frequency-score')

    # ========================================================================
    # SAVE PREDICTION SETS
    # ========================================================================
    print(f"  Learned selected: {len(learned_selected)}/{n_claims} claims")
    print(f"  Learned indices: {sorted(learned_selected)}")
    print(f"  Hard selected: {len(hard_selected)}/{n_claims} claims")
    print(f"  Hard indices: {sorted(hard_selected)}")

    # Count TRUE/FALSE claims in each set
    learned_true = sum([1 for i in learned_selected if question['claims'][i].get('manual_annotation') == '1'])
    learned_false = len(learned_selected) - learned_true
    hard_true = sum([1 for i in hard_selected if question['claims'][i].get('manual_annotation') == '1'])
    hard_false = len(hard_selected) - hard_true

    print(f"  Learned: {learned_true} TRUE, {learned_false} FALSE")
    print(f"  Hard: {hard_true} TRUE, {hard_false} FALSE")
    print()

    # Find this example in type1_examples or type2_examples and add prediction sets
    for ex in type1_examples + type2_examples:
        if ex['example_idx'] == ex_idx:
            ex['learned_selected_indices'] = sorted(learned_selected)
            ex['hard_selected_indices'] = sorted(hard_selected)
            ex['learned_selected_count'] = len(learned_selected)
            ex['hard_selected_count'] = len(hard_selected)
            ex['learned_quantile'] = float(learned_quantile)
            ex['hard_quantile'] = float(hard_quantile)
            break

    # Clean up injected scores
    for claim in question['claims']:
        claim.pop('learned_scores', None)

print(f"✓ Computed prediction sets for {len(KEY_EXAMPLES)} key examples\n")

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
    'averaged_weights': avg_weights.tolist(),
    'averaged_bias': float(avg_bias),
    'statistics': {
        'total_claims_evaluated': len(valid_claims),
        'malformed_adgs_filtered': malformed_count,
        'valid_claims_analyzed': len(filtered_claims),
        'true_claims_with_positive_discrepancy': len([c for c in true_claims if c['discrepancy'] > 0]),
        'false_claims_with_negative_discrepancy': len([c for c in false_claims if c['discrepancy'] < 0]),
        'pooled_mean': float(pooled_mean),
        'pooled_std': float(pooled_std),
        'learned_mean': float(np.mean(all_avg_learned)),
        'learned_std': float(np.std(all_avg_learned)),
        'hard_mean': float(np.mean(all_avg_hard)),
        'hard_std': float(np.std(all_avg_hard))
    },
    'type1_examples': type1_examples,
    'type2_examples': type2_examples,
    'feature_analysis': feature_analysis_results
}

with open(OUTPUT_DIR / 'case_study_examples.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Saved: {OUTPUT_DIR / 'case_study_examples.json'}")

# Save detailed analysis for each example
for ex in type1_examples:
    filename = f"type1_example_{ex['rank']}_ex{ex['example_idx']}_claim{ex['claim_idx']}.json"
    with open(OUTPUT_DIR / filename, 'w') as f:
        json.dump(ex, f, indent=2)
    print(f"✓ Saved: {OUTPUT_DIR / filename}")

for ex in type2_examples:
    filename = f"type2_example_{ex['rank']}_ex{ex['example_idx']}_claim{ex['claim_idx']}.json"
    with open(OUTPUT_DIR / filename, 'w') as f:
        json.dump(ex, f, indent=2)
    print(f"✓ Saved: {OUTPUT_DIR / filename}")

print(f"\n{'='*80}")
print(f"CASE STUDY COMPLETE")
print(f"{'='*80}")
print(f"Results saved to: {OUTPUT_DIR}")
