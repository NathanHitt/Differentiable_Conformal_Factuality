"""
Create feature contribution tables showing Feature | Value | Weight | Contribution
for illustrative claims from Examples 93 and 190.

This demonstrates how the learned model uses features beyond just frequency.
"""

import json
from pathlib import Path

# Load case study results with features and weights
CASE_STUDY_PATH = Path('results/case_study_alpha_005/case_study_graph_level.json')

print("="*80)
print("FEATURE CONTRIBUTION ANALYSIS")
print("="*80)

with open(CASE_STUDY_PATH, 'r') as f:
    case_study = json.load(f)

# Get averaged model weights
model_weights = case_study['avg_model_weights']

# Get Examples 93 and 190
ex_93 = case_study['type1_examples'][0]
ex_190 = case_study['type2_examples'][0]

print(f"\nModel weights averaged across {case_study['n_folds']} folds")
print(f"Examples: {ex_93['example_idx']} (Type 1) and {ex_190['example_idx']} (Type 2)\n")

# ============================================================================
# EXAMPLE 93: Find best illustrative claim
# ============================================================================
learned_sel_93 = set(ex_93['learned_selected_indices'])
hard_sel_93 = set(ex_93['hard_selected_indices'])

best_claim_93 = None
best_score_diff_93 = -float('inf')

for claim_data in ex_93['claim_level_data']:
    idx = claim_data['claim_idx']
    label = claim_data['label']
    freq_score = claim_data.get('frequency_score', 0)
    learned_score = claim_data.get('learned_score_avg')

    # Find TRUE claims retained by learned but rejected by hard
    if idx in learned_sel_93 and idx not in hard_sel_93 and label == 1:
        if freq_score is not None and learned_score is not None:
            score_diff = learned_score - freq_score
            if score_diff > best_score_diff_93:
                best_score_diff_93 = score_diff
                best_claim_93 = claim_data

# ============================================================================
# EXAMPLE 190: Find best illustrative claim
# ============================================================================
learned_sel_190 = set(ex_190['learned_selected_indices'])
hard_sel_190 = set(ex_190['hard_selected_indices'])

best_claim_190 = None
best_score_diff_190 = float('inf')

for claim_data in ex_190['claim_level_data']:
    idx = claim_data['claim_idx']
    label = claim_data['label']
    freq_score = claim_data.get('frequency_score', 0)
    learned_score = claim_data.get('learned_score_avg')

    # Find FALSE claims rejected by learned but included by hard
    if idx not in learned_sel_190 and idx in hard_sel_190 and label == 0:
        if freq_score is not None and learned_score is not None:
            score_diff = learned_score - freq_score
            if score_diff < best_score_diff_190:
                best_score_diff_190 = score_diff
                best_claim_190 = claim_data

# ============================================================================
# CREATE FEATURE CONTRIBUTION TABLES
# ============================================================================

def create_contribution_table(claim_data, example_id, claim_type):
    """Create a feature contribution table for a claim."""
    features = claim_data['features']

    # Compute contributions: feature_value * weight
    contributions = []
    for feat_name, feat_value in features.items():
        weight = model_weights.get(feat_name, 0.0)
        contribution = feat_value * weight
        contributions.append({
            'feature': feat_name,
            'value': feat_value,
            'weight': weight,
            'contribution': contribution
        })

    # Sort by absolute contribution (descending)
    contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)

    # Print table
    print(f"\n{'='*80}")
    print(f"EXAMPLE {example_id} - Claim {claim_data['claim_idx']} ({claim_type})")
    print(f"{'='*80}")
    print(f"\nClaim: {claim_data['subclaim'][:100]}...")
    print(f"Ground Truth: {'TRUE' if claim_data['label'] == 1 else 'FALSE'}")
    print(f"Frequency Score: {claim_data.get('frequency_score', 'N/A'):.4f}" if claim_data.get('frequency_score') is not None else "Frequency Score: N/A")
    print(f"Learned Score: {claim_data.get('learned_score_avg', 'N/A'):.4f}" if claim_data.get('learned_score_avg') is not None else "Learned Score: N/A")

    print(f"\n{'─'*80}")
    print(f"{'Feature':<25} {'Value':>8} {'Weight':>10} {'Contribution':>12}")
    print(f"{'─'*80}")

    # Show top 10 features by absolute contribution
    for contrib in contributions[:10]:
        feat_name = contrib['feature']
        # Shorten feature names for display
        if feat_name.startswith('nx_'):
            feat_short = feat_name[3:]  # Remove 'nx_' prefix
        else:
            feat_short = feat_name.replace('_', ' ')[:22]

        print(f"{feat_short:<25} {contrib['value']:>8.2f} {contrib['weight']:>10.4f} "
              f"{contrib['contribution']:>+12.4f}")

    print(f"{'─'*80}")

    # Sum of all contributions = learned score (approximately, due to bias term)
    total_contribution = sum(c['contribution'] for c in contributions)
    print(f"{'Total (approx.)':<25} {'':<8} {'':<10} {total_contribution:>+12.4f}")
    print(f"{'─'*80}\n")

    return contributions

if best_claim_93:
    contribs_93 = create_contribution_table(
        best_claim_93, ex_93['example_idx'], "TRUE, low freq, learned RETAINS"
    )

if best_claim_190:
    contribs_190 = create_contribution_table(
        best_claim_190, ex_190['example_idx'], "FALSE, high freq, learned REJECTS"
    )

# ============================================================================
# KEY INSIGHTS
# ============================================================================
print(f"\n{'='*80}")
print("KEY INSIGHTS")
print(f"{'='*80}\n")

if best_claim_93:
    print(f"1. Example {ex_93['example_idx']} (TRUE claim, freq={best_claim_93.get('frequency_score', 0):.2f}):")
    print(f"   - Hard baseline: REJECTS (low frequency)")
    print(f"   - Learned model: RETAINS (score={best_claim_93.get('learned_score_avg', 0):.2f})")

    # Find top positive contributors
    top_pos = [c for c in contribs_93 if c['contribution'] > 0][:3]
    print(f"   - Top positive features:")
    for c in top_pos:
        feat_name = c['feature'].replace('nx_', '').replace('_', ' ')
        print(f"     • {feat_name}: +{c['contribution']:.3f}")

if best_claim_190:
    print(f"\n2. Example {ex_190['example_idx']} (FALSE claim, freq={best_claim_190.get('frequency_score', 0):.2f}):")
    print(f"   - Hard baseline: INCLUDES (high frequency)")
    print(f"   - Learned model: REJECTS (score={best_claim_190.get('learned_score_avg', 0):.2f})")

    # Find top negative contributors (which lower the score)
    top_neg = sorted([c for c in contribs_190], key=lambda x: x['contribution'])[:3]
    print(f"   - Top negative features (lowering score):")
    for c in top_neg:
        feat_name = c['feature'].replace('nx_', '').replace('_', ' ')
        print(f"     • {feat_name}: {c['contribution']:.3f}")

print(f"\n3. Conclusion:")
print(f"   The learned model integrates frequency with graph structure features")
print(f"   (PageRank, degree centrality, depth) to make more nuanced predictions.")
print(f"   This allows it to retain rare but important claims and reject common")
print(f"   but superfluous claims that frequency alone would misclassify.\n")

print(f"{'='*80}")
print("ANALYSIS COMPLETE")
print(f"{'='*80}")
