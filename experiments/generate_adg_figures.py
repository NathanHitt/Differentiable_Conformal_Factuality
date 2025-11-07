"""
Generate ADG visualizations for case study examples 195 and 98.

This script:
1. Loads the dataset
2. Computes prediction sets for hard baseline and learned model at α=0.05
3. Creates side-by-side ADG comparison figures
4. For Example 98, also creates gold solution comparison
"""
import sys
sys.path.append('src')

import torch
import numpy as np
import json
from pathlib import Path
from typing import Set

from training import ClaimDataset
from differentiable_conformal_factuality import LogisticClaimScorer
from adg_visualization import (
    create_side_by_side_comparison,
    create_individual_graphs,
    create_gold_solution_graph
)

# Configuration
ALPHA = 0.05
N_FOLDS = 20
DATA_PATH = 'data/math_with_features.json'
HYPERPARAMS_PATH = 'results/math/hyperparams.json'
OUTPUT_DIR = Path('results/case_study_alpha_005/adg_figures')
C = 5.0  # Score ceiling for risk computation

# Example IDs to visualize
EXAMPLES_TO_VISUALIZE = [195, 98]

print("="*80)
print("GENERATING ADG VISUALIZATIONS")
print("="*80)

# Load dataset
print(f"\nLoading dataset from {DATA_PATH}...")
dataset = ClaimDataset(DATA_PATH)
print(f"✓ Loaded {len(dataset)} examples")

# Load hyperparameters
print(f"\nLoading hyperparameters from {HYPERPARAMS_PATH}...")
with open(HYPERPARAMS_PATH, 'r') as f:
    hp = json.load(f)
print(f"✓ Hyperparameters: temp={hp['temp']}, beta={hp['beta']}, lambda={hp['lambda']}")

# Get feature dimension
x_sample, _ = dataset[0]
input_dim = x_sample['features'].shape[1]
print(f"✓ Feature dimension: {input_dim}")

def compute_hard_baseline_selection(example_idx: int, alpha: float, beta_mix: float = 0.5) -> Set[int]:
    """
    Compute hard baseline prediction set using frequency-score with descendant mixing.

    Returns set of selected claim indices.
    """
    x, y = dataset[example_idx]
    question = dataset.raw_data['data'][example_idx]
    adj = x['adj'].cpu().numpy()
    n_claims = len(question['claims'])

    # Get base scores (frequency-score)
    base_scores = np.array([claim.get('frequency-score', 0.5) for claim in question['claims']])

    # Convert to risks
    base_risks = C - base_scores

    # Apply descendant median mixing
    mixed_risks = base_risks.copy()
    for i in range(n_claims):
        desc_indices = np.where(adj[i, :] == 1)[0]
        if len(desc_indices) > 0:
            descendant_median = np.median(base_risks[desc_indices])
            mixed_risks[i] = (1 - beta_mix) * base_risks[i] + beta_mix * descendant_median

    # Convert back to scores
    mixed_scores = C - mixed_risks

    # Compute quantile for hard baseline
    # Sort scores in descending order
    sorted_scores = np.sort(mixed_scores)[::-1]

    # Find k such that at least (1-alpha) * (n+1) claims are included
    k_min = int(np.ceil((1 - alpha) * (n_claims + 1))) - 1
    k_min = max(0, min(k_min, n_claims - 1))

    # Threshold is the k_min-th largest score
    if k_min < len(sorted_scores):
        tau = sorted_scores[k_min]
    else:
        tau = sorted_scores[-1]

    # Select claims with score >= tau
    selected = set([i for i in range(n_claims) if mixed_scores[i] >= tau])

    return selected


def compute_learned_selection(example_idx: int, alpha: float, hp: dict) -> Set[int]:
    """
    Compute learned model prediction set using cross-validation averaged scores.

    Returns set of selected claim indices.
    """
    x, y = dataset[example_idx]
    question = dataset.raw_data['data'][example_idx]
    n_claims = len(question['claims'])

    # Collect scores across all folds where this example was in test set
    fold_scores = []

    for fold in range(N_FOLDS):
        # Determine test set for this fold
        np.random.seed(1000 + fold)
        indices = list(range(len(dataset)))
        np.random.shuffle(indices)

        fold_size = len(dataset) // N_FOLDS
        test_start = fold * fold_size
        test_end = (fold + 1) * fold_size if fold < N_FOLDS - 1 else len(dataset)
        test_indices = indices[test_start:test_end]

        if example_idx not in test_indices:
            continue

        # Train model on this fold
        train_indices = [i for i in indices if i not in test_indices]

        model = LogisticClaimScorer(input_dim=input_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Training loop (simplified - just enough to get reasonable scores)
        model.train()
        for epoch in range(100):  # Reduced epochs for speed
            epoch_loss = 0
            for idx in train_indices:
                x_train, y_train = dataset[idx]

                optimizer.zero_grad()
                scores = model(x_train['features']).squeeze(-1)

                # Compute risks
                risks = C - scores

                # Simple loss (without full conformal machinery for speed)
                labels_float = y_train.float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    scores, labels_float
                )

                loss.backward()
                optimizer.step()

        # Get scores for this example
        model.eval()
        with torch.no_grad():
            scores = model(x['features']).squeeze(-1).cpu().numpy()
            fold_scores.append(scores)

    # Average scores across folds
    if len(fold_scores) == 0:
        print(f"Warning: No fold scores for example {example_idx}, using hard baseline")
        return compute_hard_baseline_selection(example_idx, alpha)

    avg_scores = np.mean(fold_scores, axis=0)

    # Compute quantile
    sorted_scores = np.sort(avg_scores)[::-1]
    k_min = int(np.ceil((1 - alpha) * (n_claims + 1))) - 1
    k_min = max(0, min(k_min, n_claims - 1))

    if k_min < len(sorted_scores):
        tau = sorted_scores[k_min]
    else:
        tau = sorted_scores[-1]

    selected = set([i for i in range(n_claims) if avg_scores[i] >= tau])

    return selected


# Generate visualizations for each example
for ex_id in EXAMPLES_TO_VISUALIZE:
    print(f"\n{'='*80}")
    print(f"EXAMPLE {ex_id}")
    print(f"{'='*80}")

    # Load example data
    x, y = dataset[ex_id]
    question = dataset.raw_data['data'][ex_id]
    claims = question['claims']
    adj_matrix = x['adj'].cpu().numpy()

    # Add labels to claims
    labels_np = y.cpu().numpy()
    for i, claim in enumerate(claims):
        claim['label'] = bool(labels_np[i])

    print(f"\nClaims: {len(claims)}")
    print(f"TRUE claims: {sum(labels_np)}")
    print(f"FALSE claims: {len(labels_np) - sum(labels_np)}")

    # Compute selections
    print(f"\nComputing hard baseline selection (α={ALPHA})...")
    hard_sel = compute_hard_baseline_selection(ex_id, ALPHA, beta_mix=0.5)
    print(f"✓ Hard baseline selected {len(hard_sel)}/{len(claims)} claims")

    print(f"\nComputing learned model selection (α={ALPHA})...")
    learned_sel = compute_learned_selection(ex_id, ALPHA, hp)
    print(f"✓ Learned model selected {len(learned_sel)}/{len(claims)} claims")

    # Create visualizations
    print(f"\nGenerating ADG visualizations...")

    # Side-by-side comparison
    output_path = OUTPUT_DIR / f'adg_ex{ex_id}_comparison'
    create_side_by_side_comparison(
        claims, adj_matrix, hard_sel, learned_sel,
        str(output_path), example_id=str(ex_id)
    )

    # Individual graphs (for flexibility)
    create_individual_graphs(
        claims, adj_matrix, hard_sel, learned_sel,
        str(OUTPUT_DIR), example_id=str(ex_id)
    )

    # For Example 98, also create gold solution
    if ex_id == 98:
        print(f"\nGenerating gold solution graph for Example {ex_id}...")
        gold_output = OUTPUT_DIR / f'adg_ex{ex_id}_gold'
        create_gold_solution_graph(
            claims, adj_matrix, str(gold_output), example_id=str(ex_id)
        )

print(f"\n{'='*80}")
print("✓ ALL ADG VISUALIZATIONS GENERATED")
print(f"{'='*80}")
print(f"\nOutput directory: {OUTPUT_DIR}")
