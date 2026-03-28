"""
Import manual annotations from the Excel workbook back into the JSON data file.

Uses the "Coherent" column (H) as the source of truth for manual_annotation.
Matches questions by prompt text and claims by subclaim text + claim index.
Only updates claims that have a non-empty Coherent annotation in the workbook.

Usage:
    python scripts/import_annotations_from_workbook.py
    python scripts/import_annotations_from_workbook.py --workbook MATH_new_annotation_workbook.xlsx --data data/MATH_generated_annotations_with_nx_features.json
"""

import json
import argparse
import openpyxl


def main():
    parser = argparse.ArgumentParser(description="Import annotations from Excel workbook into JSON data")
    parser.add_argument('--workbook', type=str, default='MATH_new_annotation_workbook.xlsx',
                        help='Input Excel workbook')
    parser.add_argument('--data', type=str, default='data/MATH_generated_annotations_with_nx_features.json',
                        help='JSON data file to update')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be changed without writing')
    args = parser.parse_args()

    # Load workbook
    print(f"Loading workbook: {args.workbook}")
    wb = openpyxl.load_workbook(args.workbook)
    ws = wb['MATH Annotations']

    # Parse workbook into question groups
    # Each question group: {prompt, claims: [{claim_idx, subclaim_text, annotation}]}
    workbook_questions = []
    current_question = None

    for row in range(2, ws.max_row + 1):
        q_num = ws.cell(row=row, column=1).value        # A: Q#
        question_text = ws.cell(row=row, column=4).value  # D: Question
        claim_idx = ws.cell(row=row, column=5).value      # E: Claim#
        subclaim_text = ws.cell(row=row, column=6).value   # F: Subclaim Text
        coherent = ws.cell(row=row, column=8).value        # H: Coherent (source of truth)

        # New question starts when Q# is not None
        if q_num is not None and question_text is not None:
            current_question = {
                'q_num': int(q_num),
                'prompt': str(question_text).strip(),
                'claims': []
            }
            workbook_questions.append(current_question)

        # Skip blank separator rows
        if claim_idx is None:
            continue

        # Parse annotation value
        annotation = None
        if coherent is not None and str(coherent).strip() != '':
            val = str(coherent).strip()
            if val in ('1', '1.0'):
                annotation = 1
            elif val in ('0', '0.0'):
                annotation = 0
            else:
                print(f"  Warning: Unexpected annotation value '{val}' at row {row}, Q#{current_question['q_num'] if current_question else '?'}, Claim#{int(claim_idx)}")
                continue

        if current_question is not None and annotation is not None:
            current_question['claims'].append({
                'claim_idx': int(claim_idx),
                'subclaim_text': str(subclaim_text).strip() if subclaim_text else '',
                'annotation': annotation,
            })

    # Stats
    total_annotated_claims = sum(len(q['claims']) for q in workbook_questions)
    questions_with_annotations = [q for q in workbook_questions if len(q['claims']) > 0]
    print(f"  Parsed {len(workbook_questions)} questions from workbook")
    print(f"  {len(questions_with_annotations)} questions have annotations")
    print(f"  {total_annotated_claims} total annotated claims")

    # Load JSON data
    print(f"\nLoading data: {args.data}")
    with open(args.data, 'r') as f:
        data = json.load(f)

    # Build lookup by prompt text
    json_by_prompt = {}
    for idx, problem in enumerate(data['data']):
        prompt = problem['prompt'].strip()
        json_by_prompt[prompt] = (idx, problem)

    # Match and apply annotations
    matched_questions = 0
    matched_claims = 0
    unmatched_questions = []
    mismatched_claims = []
    skipped_partial = 0

    for wb_q in questions_with_annotations:
        prompt = wb_q['prompt']

        if prompt not in json_by_prompt:
            unmatched_questions.append(wb_q['q_num'])
            continue

        json_idx, json_problem = json_by_prompt[prompt]
        json_claims = json_problem['claims']

        # Check if ALL claims in this question are annotated
        # (to avoid partially annotated questions)
        total_claims_in_question = len(json_claims)
        annotated_in_workbook = {c['claim_idx']: c for c in wb_q['claims']}

        if len(annotated_in_workbook) < total_claims_in_question:
            # Partial annotation — skip this question
            skipped_partial += 1
            continue

        # Verify claim text matches before applying
        all_match = True
        for wb_claim in wb_q['claims']:
            cidx = wb_claim['claim_idx']
            if cidx >= len(json_claims):
                mismatched_claims.append((wb_q['q_num'], cidx, "index out of range"))
                all_match = False
                continue

            json_subclaim = json_claims[cidx].get('subclaim', '').strip()
            wb_subclaim = wb_claim['subclaim_text']

            # Compare first 80 chars (Excel may truncate)
            if json_subclaim[:80] != wb_subclaim[:80]:
                mismatched_claims.append((wb_q['q_num'], cidx,
                    f"text mismatch: JSON='{json_subclaim[:50]}' vs WB='{wb_subclaim[:50]}'"))
                all_match = False

        if not all_match:
            print(f"  Skipping Q#{wb_q['q_num']} due to claim mismatches")
            continue

        # Apply annotations
        matched_questions += 1
        for wb_claim in wb_q['claims']:
            cidx = wb_claim['claim_idx']
            data['data'][json_idx]['claims'][cidx]['manual_annotation'] = wb_claim['annotation']
            matched_claims += 1

    # Report
    print(f"\nResults:")
    print(f"  Questions matched and updated: {matched_questions}")
    print(f"  Claims updated: {matched_claims}")
    print(f"  Questions skipped (partial annotation): {skipped_partial}")
    if unmatched_questions:
        print(f"  Questions not found in JSON: {unmatched_questions}")
    if mismatched_claims:
        print(f"  Claim mismatches: {len(mismatched_claims)}")
        for q, c, reason in mismatched_claims[:5]:
            print(f"    Q#{q}, Claim#{c}: {reason}")

    # Count final state
    annotated = sum(1 for p in data['data']
                    if any(c.get('manual_annotation') not in ('?', None) for c in p['claims']))
    unannotated = len(data['data']) - annotated
    print(f"\nFinal state:")
    print(f"  Total problems: {len(data['data'])}")
    print(f"  Annotated: {annotated}")
    print(f"  Unannotated: {unannotated}")

    # Save
    if args.dry_run:
        print("\n[DRY RUN] No changes written.")
    else:
        print(f"\nSaving to {args.data}...")
        with open(args.data, 'w') as f:
            json.dump(data, f, indent=2)
        print("Done!")


if __name__ == "__main__":
    main()
