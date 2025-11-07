"""
Create a claim-level feature comparison table/illustration showing how
learned scorer uses graph features beyond just frequency.

Identifies illustrative claims from Examples 93 and 190 showing:
- Example 93: TRUE claim with low frequency that learned retains (hard rejects)
- Example 190: FALSE claim with high frequency that learned rejects (hard includes)
"""

import json
from pathlib import Path

# Load case study results with claim-level data
CASE_STUDY_PATH = Path('results/case_study_alpha_005/case_study_graph_level.json')

print("="*80)
print("CLAIM-LEVEL FEATURE COMPARISON")
print("="*80)

with open(CASE_STUDY_PATH, 'r') as f:
    case_study = json.load(f)

# Get Examples 93 and 190 (should be first in each list)
ex_93 = case_study['type1_examples'][0]
ex_190 = case_study['type2_examples'][0]

print(f"\nExample 93 (idx={ex_93['example_idx']})")
print(f"  Learned retains: {ex_93['learned_true_retained']}/{len(ex_93['learned_selected_indices'])} TRUE")
print(f"  Hard retains: {ex_93['hard_true_retained']}/{len(ex_93['hard_selected_indices'])} TRUE")
print()

print(f"Example 190 (idx={ex_190['example_idx']})")
print(f"  Learned rejects: {ex_190['learned_false_rejected']} FALSE")
print(f"  Hard rejects: {ex_190['hard_false_rejected']} FALSE")
print()

# ============================================================================
# FIND ILLUSTRATIVE CLAIM FROM EXAMPLE 93
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 93: Illustrative Claim (TRUE, low frequency, learned retains)")
print("="*80)

learned_sel_93 = set(ex_93['learned_selected_indices'])
hard_sel_93 = set(ex_93['hard_selected_indices'])

# Find claims retained by learned but rejected by hard
# Prefer claims with low frequency score (or None) and TRUE label
best_claim_93 = None
best_score_diff = -float('inf')

for claim_data in ex_93['claim_level_data']:
    idx = claim_data['claim_idx']
    label = claim_data['label']
    freq_score = claim_data['frequency_score']
    learned_score = claim_data['learned_score_avg']

    # Check if retained by learned but rejected by hard
    if idx in learned_sel_93 and idx not in hard_sel_93 and label == 1:
        # Prioritize claims with low/zero frequency but high learned score
        if freq_score is not None and learned_score is not None:
            score_diff = learned_score - freq_score
            if score_diff > best_score_diff:
                best_score_diff = score_diff
                best_claim_93 = claim_data

if best_claim_93:
    freq_str = f"{best_claim_93['frequency_score']:.4f}" if best_claim_93['frequency_score'] is not None else 'N/A'
    learned_str = f"{best_claim_93['learned_score_avg']:.4f}" if best_claim_93['learned_score_avg'] is not None else 'N/A'
    learned_std_str = f"{best_claim_93['learned_score_std']:.4f}" if best_claim_93['learned_score_std'] is not None else 'N/A'

    print(f"\nClaim {best_claim_93['claim_idx']}:")
    print(f"  Text: {best_claim_93['subclaim'][:100]}...")
    print(f"  Ground Truth: TRUE")
    print(f"  Frequency Score: {freq_str}")
    print(f"  Learned Score (avg): {learned_str}")
    print(f"  Learned Score (std): {learned_std_str}")
    print(f"  Score Difference: {best_score_diff:.4f}")
    print(f"\n  Key Features:")
    feat = best_claim_93['features']
    print(f"    - Frequency Score: {feat.get('frequency-score', 'N/A')}")
    print(f"    - Claim Index: {feat.get('claim_index', 'N/A')}")
    print(f"    - In-degree: {feat.get('nx_in_degree', 'N/A')}")
    print(f"    - Out-degree: {feat.get('nx_out_degree', 'N/A')}")
    print(f"    - Depth: {feat.get('nx_depth_from_sources', 'N/A')}")
    print(f"    - PageRank: {feat.get('nx_pagerank', 'N/A'):.6f}" if feat.get('nx_pagerank') is not None else "    - PageRank: N/A")
    print(f"    - Is Source: {feat.get('nx_is_source', 'N/A')}")
    print(f"    - Is Sink: {feat.get('nx_is_sink', 'N/A')}")
    print(f"\n  Decision:")
    print(f"    - Hard Baseline: REJECT (frequency too low)")
    print(f"    - Learned Model: RETAIN (graph features indicate importance)")

# ============================================================================
# FIND ILLUSTRATIVE CLAIM FROM EXAMPLE 190
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 190: Illustrative Claim (FALSE, high frequency, learned rejects)")
print("="*80)

learned_sel_190 = set(ex_190['learned_selected_indices'])
hard_sel_190 = set(ex_190['hard_selected_indices'])

# Find claims rejected by learned but included by hard
# Prefer claims with high frequency score but FALSE label
best_claim_190 = None
best_score_diff = float('inf')

for claim_data in ex_190['claim_level_data']:
    idx = claim_data['claim_idx']
    label = claim_data['label']
    freq_score = claim_data['frequency_score']
    learned_score = claim_data['learned_score_avg']

    # Check if rejected by learned but included by hard
    if idx not in learned_sel_190 and idx in hard_sel_190 and label == 0:
        # Prioritize claims with high frequency but low learned score
        if freq_score is not None and learned_score is not None:
            score_diff = learned_score - freq_score
            if score_diff < best_score_diff:
                best_score_diff = score_diff
                best_claim_190 = claim_data

if best_claim_190:
    freq_str = f"{best_claim_190['frequency_score']:.4f}" if best_claim_190['frequency_score'] is not None else 'N/A'
    learned_str = f"{best_claim_190['learned_score_avg']:.4f}" if best_claim_190['learned_score_avg'] is not None else 'N/A'
    learned_std_str = f"{best_claim_190['learned_score_std']:.4f}" if best_claim_190['learned_score_std'] is not None else 'N/A'

    print(f"\nClaim {best_claim_190['claim_idx']}:")
    print(f"  Text: {best_claim_190['subclaim'][:100]}...")
    print(f"  Ground Truth: FALSE")
    print(f"  Frequency Score: {freq_str}")
    print(f"  Learned Score (avg): {learned_str}")
    print(f"  Learned Score (std): {learned_std_str}")
    print(f"  Score Difference: {best_score_diff:.4f}")
    print(f"\n  Graph Features:")
    gf = best_claim_190['graph_features']
    print(f"    - Depth: {gf.get('depth', 'N/A')}")
    print(f"    - In-degree: {gf.get('in_degree', 'N/A')}")
    print(f"    - Out-degree: {gf.get('out_degree', 'N/A')}")
    print(f"    - Descendants: {gf.get('num_descendants', 'N/A')}")
    print(f"    - Ancestors: {gf.get('num_ancestors', 'N/A')}")
    print(f"\n  Decision:")
    print(f"    - Hard Baseline: INCLUDE (frequency high)")
    print(f"    - Learned Model: REJECT (graph features indicate superfluousness)")

# ============================================================================
# CREATE COMPARISON TABLE
# ============================================================================
print("\n" + "="*80)
print("COMPARISON TABLE")
print("="*80)

print("\n" + "─"*120)
print(f"{'Example':<10} {'Claim':<8} {'Ground':<8} {'Freq':<8} {'Learned':<10} "
      f"{'Δ Score':<10} {'Depth':<7} {'In°':<5} {'Out°':<6} {'Desc':<6} {'Anc':<5} "
      f"{'Hard':<8} {'Learned':<8}")
print(f"{'ID':<10} {'Index':<8} {'Truth':<8} {'Score':<8} {'Score':<10} "
      f"{'(L-F)':<10} {'':<7} {'':<5} {'':<6} {'':<6} {'':<5} "
      f"{'Decision':<8} {'Decision':<8}")
print("─"*120)

if best_claim_93:
    c = best_claim_93
    gf = c['graph_features']
    print(f"{ex_93['example_idx']:<10} {c['claim_idx']:<8} {'TRUE':<8} "
          f"{c['frequency_score']:<8.4f} {c['learned_score_avg']:<10.4f} "
          f"{best_score_diff:<10.4f} {gf.get('depth', 'N/A'):<7} "
          f"{gf.get('in_degree', 'N/A'):<5} {gf.get('out_degree', 'N/A'):<6} "
          f"{gf.get('num_descendants', 'N/A'):<6} {gf.get('num_ancestors', 'N/A'):<5} "
          f"{'REJECT':<8} {'RETAIN':<8}")

if best_claim_190:
    c = best_claim_190
    gf = c['graph_features']
    print(f"{ex_190['example_idx']:<10} {c['claim_idx']:<8} {'FALSE':<8} "
          f"{c['frequency_score']:<8.4f} {c['learned_score_avg']:<10.4f} "
          f"{best_score_diff:<10.4f} {gf.get('depth', 'N/A'):<7} "
          f"{gf.get('in_degree', 'N/A'):<5} {gf.get('out_degree', 'N/A'):<6} "
          f"{gf.get('num_descendants', 'N/A'):<6} {gf.get('num_ancestors', 'N/A'):<5} "
          f"{'INCLUDE':<8} {'REJECT':<8}")

print("─"*120)

print("\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)

if best_claim_93 and best_claim_190:
    print("\n1. Example 93 (TRUE claim, low frequency):")
    print(f"   - Hard baseline REJECTS based on low frequency ({best_claim_93['frequency_score']:.4f})")
    print(f"   - Learned model RETAINS based on graph features (score: {best_claim_93['learned_score_avg']:.4f})")
    print(f"   - Graph features (depth={best_claim_93['graph_features'].get('depth', 'N/A')}, "
          f"descendants={best_claim_93['graph_features'].get('num_descendants', 'N/A')}) "
          f"indicate structural importance")

    print("\n2. Example 190 (FALSE claim, high frequency):")
    print(f"   - Hard baseline INCLUDES based on high frequency ({best_claim_190['frequency_score']:.4f})")
    print(f"   - Learned model REJECTS based on graph features (score: {best_claim_190['learned_score_avg']:.4f})")
    print(f"   - Graph features (depth={best_claim_190['graph_features'].get('depth', 'N/A')}, "
          f"ancestors={best_claim_190['graph_features'].get('num_ancestors', 'N/A')}) "
          f"indicate superfluousness despite high frequency")

    print("\n3. Key Takeaway:")
    print("   Learned model successfully incorporates graph structure features (depth, degree, ancestry)")
    print("   to make more nuanced predictions beyond simple frequency-based scoring.")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
