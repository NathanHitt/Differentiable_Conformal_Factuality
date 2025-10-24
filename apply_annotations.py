#!/usr/bin/env python3
"""
Apply manual annotations from Excel workbook to MATH_generated_annotations.json
Reads column H (Coherent) where 1 = coherent/correct, empty/0 = not coherent
"""

import json
import openpyxl
from typing import Dict, List

def load_excel_annotations(excel_path: str) -> Dict[int, List[int]]:
    """
    Load annotations from Excel file.
    Returns dict mapping question_index -> list of coherence values (1 or 0) for each subclaim
    """
    wb = openpyxl.load_workbook(excel_path)
    ws = wb['MATH Annotations']

    annotations = {}
    current_q_num = None
    current_q_annotations = []

    # Skip header row
    for row in ws.iter_rows(min_row=2, values_only=True):
        q_num = row[0]  # Column A: Q#
        claim_num = row[4]  # Column E: Claim#

        # Skip blank separator rows (both Q# and Claim# are None)
        if (q_num is None or q_num == '') and (claim_num is None or claim_num == ''):
            continue

        coherent_val = row[7]  # Column H: ✓ Coherent (0-indexed, so index 7)

        # Check if we're starting a new question (Q# is populated)
        if q_num is not None and q_num != '':
            # Save previous question's annotations
            if current_q_num is not None:
                annotations[current_q_num - 1] = current_q_annotations  # Convert to 0-indexed

            # Start new question
            current_q_num = q_num
            current_q_annotations = []

        # Add annotation for this subclaim (convert to 1 or 0)
        if coherent_val == 1:
            current_q_annotations.append(1)
        else:
            current_q_annotations.append(0)

    # Don't forget the last question
    if current_q_num is not None:
        annotations[current_q_num - 1] = current_q_annotations

    return annotations

def apply_annotations_to_json(json_path: str, annotations: Dict[int, List[int]], output_path: str):
    """
    Apply annotations to JSON file.
    Updates manual_annotation field with 1 or 0
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    questions = data['data']

    applied_count = 0
    total_count = 0

    for q_idx, question in enumerate(questions):
        if q_idx not in annotations:
            print(f"Warning: No annotations found for question {q_idx + 1}")
            continue

        annotation_list = annotations[q_idx]
        claims = question['claims']

        if len(annotation_list) != len(claims):
            print(f"Warning: Question {q_idx + 1} has {len(claims)} claims but {len(annotation_list)} annotations")
            # Use the minimum length to avoid index errors
            num_to_apply = min(len(annotation_list), len(claims))
        else:
            num_to_apply = len(claims)

        for claim_idx in range(num_to_apply):
            annotation_val = annotation_list[claim_idx]
            claims[claim_idx]['manual_annotation'] = annotation_val
            applied_count += 1
            total_count += 1

    # Save updated JSON
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    return applied_count, total_count

def main():
    excel_path = "MATH_annotation_workbook.xlsx"
    json_path = "data/MATH_generated_annotations.json"
    output_path = "data/MATH_generated_annotations.json"  # Overwrite original

    print("=" * 80)
    print("APPLYING MANUAL ANNOTATIONS FROM EXCEL TO JSON")
    print("=" * 80)
    print()

    print(f"Reading annotations from: {excel_path}")
    annotations = load_excel_annotations(excel_path)
    print(f"✓ Loaded annotations for {len(annotations)} questions")
    print()

    print(f"Applying to JSON: {json_path}")
    applied_count, total_count = apply_annotations_to_json(json_path, annotations, output_path)
    print(f"✓ Applied {applied_count} annotations")
    print()

    # Calculate statistics
    with open(output_path, 'r') as f:
        data = json.load(f)

    correct_count = 0
    incorrect_count = 0
    unannotated_count = 0

    for question in data['data']:
        for claim in question['claims']:
            annotation = claim['manual_annotation']
            if annotation == 1:
                correct_count += 1
            elif annotation == 0:
                incorrect_count += 1
            else:
                unannotated_count += 1

    print("=" * 80)
    print("ANNOTATION STATISTICS")
    print("=" * 80)
    print(f"Total subclaims:     {correct_count + incorrect_count + unannotated_count}")
    print(f"Correct (coherent):  {correct_count} ({100*correct_count/(correct_count+incorrect_count):.1f}%)")
    print(f"Incorrect:           {incorrect_count} ({100*incorrect_count/(correct_count+incorrect_count):.1f}%)")
    print(f"Unannotated:         {unannotated_count}")
    print("=" * 80)
    print()
    print(f"✓ Saved updated annotations to: {output_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
