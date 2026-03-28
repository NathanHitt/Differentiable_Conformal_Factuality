"""
Prepare the final annotated MATH dataset:
1. Filter to only fully-annotated problems (manual_annotation != "?")
2. Generate graph_annotations (valid/invalid subgraph enumeration)

Usage:
    python scripts/prepare_annotated_dataset.py
    python scripts/prepare_annotated_dataset.py --input data/MATH_generated_annotations_with_nx_features.json --output data/MATH_annotated_final.json
"""

import json
import argparse
from add_graph_annotations import (
    add_graph_annotations_to_question
)


def main():
    parser = argparse.ArgumentParser(description="Filter annotated problems and generate graph annotations")
    parser.add_argument('--input', type=str, default='data/MATH_generated_annotations_with_nx_features.json',
                        help='Input JSON file with all problems')
    parser.add_argument('--output', type=str, default='data/MATH_annotated_final.json',
                        help='Output JSON file with only annotated problems + graph annotations')
    args = parser.parse_args()

    print("=" * 80)
    print("PREPARING ANNOTATED MATH DATASET")
    print("=" * 80)

    # Load data
    print(f"\nLoading: {args.input}")
    with open(args.input, 'r') as f:
        data = json.load(f)

    all_questions = data['data']
    print(f"Total problems: {len(all_questions)}")

    # Filter to fully annotated (all claims have manual_annotation != "?")
    # Also normalize annotation types to int
    annotated = []
    for q in all_questions:
        annotations = [c.get('manual_annotation', '?') for c in q['claims']]
        if all(a != '?' for a in annotations):
            # Normalize string annotations to int
            for c in q['claims']:
                ann = c.get('manual_annotation')
                if isinstance(ann, str):
                    c['manual_annotation'] = int(ann)
                elif isinstance(ann, float):
                    c['manual_annotation'] = int(ann)
            annotated.append(q)

    print(f"Fully annotated: {len(annotated)}")
    print(f"Skipped (unannotated): {len(all_questions) - len(annotated)}")

    # Generate graph annotations
    print(f"\nGenerating graph annotations for {len(annotated)} problems...")
    broken_count = 0
    for q_idx, question in enumerate(annotated):
        add_graph_annotations_to_question(question, q_idx)
        if question.get('adj_matrix_broken', False):
            broken_count += 1
        if (q_idx + 1) % 50 == 0:
            print(f"  Processed {q_idx + 1}/{len(annotated)}...")

    # Stats
    total_valid = sum(len(q.get('graph_annotations', {}).get('y', [])) for q in annotated)
    total_invalid = sum(len(q.get('graph_annotations', {}).get('n', [])) for q in annotated)
    total_claims = sum(len(q['claims']) for q in annotated)
    correct_claims = sum(
        sum(1 for c in q['claims'] if c.get('manual_annotation') == 1)
        for q in annotated
    )

    print(f"\n{'=' * 80}")
    print(f"SUMMARY")
    print(f"{'=' * 80}")
    print(f"Problems: {len(annotated)}")
    print(f"Total claims: {total_claims} ({total_claims/len(annotated):.1f} avg)")
    print(f"Correct claims: {correct_claims} ({100*correct_claims/total_claims:.1f}%)")
    print(f"Broken adjacency matrices: {broken_count}")
    print(f"Valid subgraphs: {total_valid} ({total_valid/len(annotated):.1f} avg)")
    print(f"Invalid subgraphs: {total_invalid} ({total_invalid/len(annotated):.1f} avg)")

    # Save
    output_data = {"data": annotated}
    print(f"\nSaving to: {args.output}")
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    print("Done!")


if __name__ == "__main__":
    main()
