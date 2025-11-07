"""
Generate ADG visualizations using matplotlib for case study examples.
Uses prediction sets from the graph-level case study analysis.
"""
import json
import numpy as np
from pathlib import Path
import sys
sys.path.append('experiments')

from adg_matplotlib_viz import (
    create_side_by_side_comparison,
    create_individual_graphs
)

# Configuration
DATA_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
CASE_STUDY_PATH = 'results/case_study_alpha_005/case_study_graph_level.json'
OUTPUT_DIR = Path('results/case_study_alpha_005/adg_figures_matplotlib')
ALPHA = 0.05

print("="*80)
print("GENERATING ADG VISUALIZATIONS (Matplotlib)")
print("="*80)

# Load dataset
print(f"\nLoading dataset from {DATA_PATH}...")
with open(DATA_PATH, 'r') as f:
    data = json.load(f)
print(f"✓ Loaded {len(data['data'])} examples")

# Load case study results with prediction sets
print(f"\nLoading case study results from {CASE_STUDY_PATH}...")
with open(CASE_STUDY_PATH, 'r') as f:
    case_study = json.load(f)
print(f"✓ Loaded case study with {len(case_study['type1_examples'])} Type 1 and {len(case_study['type2_examples'])} Type 2 examples")

# Get examples to visualize
examples_to_viz = []

# Type 1: Example 93 (top example - learned retains 12/12 TRUE, hard retains 0/12)
if len(case_study['type1_examples']) > 0:
    examples_to_viz.append({
        'type': 'Type1',
        'data': case_study['type1_examples'][0],
        'description': 'Learned retains MORE TRUE claims'
    })

# Type 2: Example 190 (top example - learned rejects 7/7 FALSE, hard rejects 0/7)
if len(case_study['type2_examples']) > 0:
    examples_to_viz.append({
        'type': 'Type2',
        'data': case_study['type2_examples'][0],
        'description': 'Learned rejects MORE FALSE claims'
    })

print(f"\nVisualizing {len(examples_to_viz)} examples:")
for ex in examples_to_viz:
    print(f"  - Example {ex['data']['example_idx']} ({ex['type']}): {ex['description']}")
print()

# For each example, generate visualizations
for example_info in examples_to_viz:
    ex_data = example_info['data']
    ex_id = ex_data['example_idx']
    ex_type = example_info['type']
    print(f"\n{'='*80}")
    print(f"EXAMPLE {ex_id}")
    print(f"{'='*80}")

    # Load example data
    question = data['data'][ex_id]
    claims = question['claims']

    # Build adjacency matrix from deducibility graph
    n_claims = len(claims)

    # Parse deducibility graph - it's already an adjacency matrix
    if 'dep_graph' in question and question['dep_graph']:
        adj_matrix = np.array(question['dep_graph'], dtype=int)
    else:
        adj_matrix = np.zeros((n_claims, n_claims), dtype=int)

    # Add labels to claims
    for i, claim in enumerate(claims):
        # Use manual_annotation as the ground truth label (it's a string "0" or "1")
        annotation = claim.get('manual_annotation', '1')
        claim['label'] = str(annotation) == '1'  # Convert to boolean

    print(f"\nClaims: {len(claims)}")
    print(f"TRUE claims: {sum([claim['label'] for claim in claims])}")
    print(f"FALSE claims: {len(claims) - sum([claim['label'] for claim in claims])}")
    print(f"Edges: {np.sum(adj_matrix)}")

    # Get prediction sets from case study results
    learned_sel = set(ex_data['learned_selected_indices'])
    hard_sel = set(ex_data['hard_selected_indices'])

    print(f"\nPrediction sets from case study (20-fold CV, α={ALPHA}):")
    print(f"  Learned: {len(learned_sel)}/{len(claims)} claims")
    print(f"  Hard: {len(hard_sel)}/{len(claims)} claims")

    # Show some statistics
    hard_true = sum([claims[i]['label'] for i in hard_sel]) if hard_sel else 0
    hard_false = len(hard_sel) - hard_true
    learned_true = sum([claims[i]['label'] for i in learned_sel]) if learned_sel else 0
    learned_false = len(learned_sel) - learned_true

    print(f"  Hard: {hard_true} TRUE, {hard_false} FALSE")
    print(f"  Learned: {learned_true} TRUE, {learned_false} FALSE")

    # Create visualizations
    print(f"\nGenerating ADG visualizations...")

    # Side-by-side comparison with question and answer
    output_path = OUTPUT_DIR / f'adg_ex{ex_id}_comparison'
    question_text = question.get('prompt', '')
    gold_answer = question.get('original-output', '')
    create_side_by_side_comparison(
        claims, adj_matrix, hard_sel, learned_sel,
        str(output_path), example_id=str(ex_id), alpha=ALPHA,
        question=question_text, gold_answer=gold_answer
    )

    # Individual graphs (for flexibility)
    create_individual_graphs(
        claims, adj_matrix, hard_sel, learned_sel,
        str(OUTPUT_DIR), example_id=str(ex_id), alpha=ALPHA
    )

print(f"\n{'='*80}")
print("✓ ALL ADG VISUALIZATIONS GENERATED")
print(f"{'='*80}")
print(f"\nOutput directory: {OUTPUT_DIR}")
