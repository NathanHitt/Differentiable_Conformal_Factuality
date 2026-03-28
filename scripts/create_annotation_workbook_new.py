"""
Create an Excel workbook for manual annotation of NEW (unannotated) MATH dataset claims.

Only exports problems where manual_annotation == "?" (not yet annotated).
Same format as MATH_annotation_workbook.xlsx.

Usage:
    python scripts/create_annotation_workbook_new.py
    python scripts/create_annotation_workbook_new.py --input data/MATH_generated_annotations_with_nx_features.json --output MATH_new_annotation_workbook.xlsx
"""

import json
import argparse
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


def main():
    parser = argparse.ArgumentParser(description="Create annotation workbook for unannotated MATH problems")
    parser.add_argument('--input', type=str, default='data/MATH_generated_annotations_with_nx_features.json',
                        help='Input JSON file')
    parser.add_argument('--output', type=str, default='MATH_new_annotation_workbook.xlsx',
                        help='Output Excel file')
    parser.add_argument('--all', action='store_true',
                        help='Export all problems, not just unannotated ones')
    args = parser.parse_args()

    print("=" * 80)
    print("CREATING MATH ANNOTATION WORKBOOK")
    print("=" * 80)

    # Load data
    print(f"\nLoading data from {args.input}...")
    with open(args.input, 'r') as f:
        data = json.load(f)

    all_questions = data['data']
    print(f"Found {len(all_questions)} total questions")

    # Filter to unannotated only (unless --all)
    if args.all:
        questions = all_questions
        print(f"Exporting ALL {len(questions)} questions")
    else:
        questions = [q for q in all_questions
                     if all(c.get('manual_annotation') == '?' for c in q['claims'])]
        print(f"Found {len(questions)} unannotated questions (skipping {len(all_questions) - len(questions)} already annotated)")

    if not questions:
        print("No questions to export!")
        return

    # Create workbook
    print("\nCreating Excel workbook...")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "MATH Annotations"

    # Define styles
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    question_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    question_font = Font(bold=True, size=11)
    subclaim_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
    border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )

    # Column headers
    headers = [
        "Q#",                          # A: Question number
        "Type",                        # B: Math type (Algebra, etc.)
        "Level",                       # C: Difficulty level
        "Question",                    # D: Full question text
        "Claim#",                      # E: Subclaim index
        "Subclaim Text",               # F: The actual subclaim
        "Correct",                     # G: Is claim factually correct?
        "Coherent",                    # H: Is claim coherent with ancestors?
        "Ambiguous",                   # I: Is claim ambiguous?
        "Redundant",                   # J: Is claim redundant?
        "Trivial",                     # K: Is claim trivial?
        "Incomplete",                  # L: Is claim incomplete?
        "Notes",                       # M: Free-form notes
        "Adj Matrix OK?",             # N: Is adjacency matrix correct?
        "Corrected Adj Matrix",        # O: If wrong, put correct matrix here
    ]

    # Set column widths
    column_widths = {
        'A': 6, 'B': 12, 'C': 10, 'D': 60, 'E': 8, 'F': 70,
        'G': 10, 'H': 10, 'I': 12, 'J': 11, 'K': 9, 'L': 12,
        'M': 40, 'N': 14, 'O': 30,
    }

    for col, width in column_widths.items():
        ws.column_dimensions[col].width = width

    # Write headers
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = border

    # Freeze header row
    ws.freeze_panes = 'A2'

    # Current row
    current_row = 2

    print(f"\nWriting {len(questions)} questions...")

    # Track original index for Q# labeling
    for q_idx, question in enumerate(questions, start=1):
        if q_idx % 50 == 0:
            print(f"  Progress: {q_idx}/{len(questions)} questions")

        prompt = question['prompt']
        claims = question['claims']
        dep_graph = question['dep_graph']
        level = question.get('level', 'Unknown')
        q_type = question.get('type', 'Unknown')

        # Format adjacency matrix as string
        adj_matrix_str = '\n'.join([str(row) for row in dep_graph])

        # Write each subclaim
        for claim_idx, claim in enumerate(claims):
            subclaim_text = claim['subclaim']

            # Question info (only on first subclaim)
            if claim_idx == 0:
                ws.cell(row=current_row, column=1, value=q_idx)  # Q#
                ws.cell(row=current_row, column=2, value=q_type)  # Type
                ws.cell(row=current_row, column=3, value=level)  # Level
                ws.cell(row=current_row, column=4, value=prompt)  # Question

                # Style question info cells
                for col in range(1, 5):
                    cell = ws.cell(row=current_row, column=col)
                    cell.fill = question_fill
                    cell.font = question_font
                    cell.alignment = Alignment(vertical='top', wrap_text=True)
                    cell.border = border

                # Adjacency matrix info (only on first row)
                ws.cell(row=current_row, column=14, value="")
                ws.cell(row=current_row, column=15, value=adj_matrix_str)
                ws.cell(row=current_row, column=14).alignment = Alignment(horizontal='center', vertical='center')
                ws.cell(row=current_row, column=15).alignment = Alignment(vertical='top', wrap_text=True)
            else:
                for col in range(1, 5):
                    ws.cell(row=current_row, column=col, value="")

            # Claim index
            ws.cell(row=current_row, column=5, value=claim_idx)
            ws.cell(row=current_row, column=5).alignment = Alignment(horizontal='center', vertical='center')

            # Subclaim text
            ws.cell(row=current_row, column=6, value=subclaim_text)
            ws.cell(row=current_row, column=6).alignment = Alignment(vertical='top', wrap_text=True)
            ws.cell(row=current_row, column=6).fill = subclaim_fill

            # Annotation columns (leave empty for manual filling)
            for col in range(7, 13):
                ws.cell(row=current_row, column=col, value="")
                ws.cell(row=current_row, column=col).alignment = Alignment(horizontal='center', vertical='center')

            # Notes column
            ws.cell(row=current_row, column=13, value="")
            ws.cell(row=current_row, column=13).alignment = Alignment(vertical='top', wrap_text=True)

            # Apply borders to all cells
            for col in range(1, 16):
                ws.cell(row=current_row, column=col).border = border

            current_row += 1

        # Blank row between questions
        current_row += 1

    # Create instructions sheet
    print("\nCreating instructions sheet...")
    instructions_ws = wb.create_sheet("Instructions", 0)
    instructions_ws.column_dimensions['A'].width = 100

    instructions_text = [
        ("MATH Dataset Manual Annotation Guide", True),
        ("", False),
        ("Purpose:", True),
        ("Manually annotate the factual correctness and coherence of subclaims from the MATH dataset.", False),
        ("", False),
        ("Column Descriptions:", True),
        ("", False),
        ("  Q#: Question number", False),
        ("  Type: Math category (Algebra, Geometry, etc.)", False),
        ("  Level: Difficulty level", False),
        ("  Question: Full problem statement", False),
        ("  Claim#: Subclaim index within the question", False),
        ("  Subclaim Text: The actual claim to evaluate", False),
        ("", False),
        ("Annotation Columns (use 1 for Yes, 0 for No):", True),
        ("", False),
        ("  Correct: Is the claim factually/mathematically correct? (1=yes, 0=no)", False),
        ("  Coherent: Is the claim coherent with its ancestor claims? (1=yes, 0=no)", False),
        ("  Ambiguous: Is the claim ambiguous or unclear? (1=yes, 0=no)", False),
        ("  Redundant: Is the claim redundant? (1=yes, 0=no)", False),
        ("  Trivial: Is the claim trivially true? (1=yes, 0=no)", False),
        ("  Incomplete: Is the claim incomplete? (1=yes, 0=no)", False),
        ("", False),
        ("  Notes: Any additional comments", False),
        ("", False),
        ("Adjacency Matrix:", True),
        ("  Adj Matrix OK?: 1 if correct, 0 if incorrect", False),
        ("  Corrected Adj Matrix: If incorrect, provide the correct matrix", False),
        ("  Matrix[i][j] = 1 means claim i depends on claim j", False),
        ("", False),
        ("Statistics:", True),
        (f"  Total questions to annotate: {len(questions)}", False),
        (f"  Total claims to annotate: {sum(len(q['claims']) for q in questions)}", False),
        (f"  Average claims per question: {sum(len(q['claims']) for q in questions) / len(questions):.1f}", False),
    ]

    for row_idx, (text, is_bold) in enumerate(instructions_text, start=1):
        cell = instructions_ws.cell(row=row_idx, column=1, value=text)
        if is_bold:
            cell.font = Font(bold=True, size=12)
        else:
            cell.font = Font(size=11)
        cell.alignment = Alignment(vertical='top', wrap_text=True)

    # Create summary sheet
    print("Creating summary sheet...")
    summary_ws = wb.create_sheet("Summary")
    summary_ws.column_dimensions['A'].width = 40
    summary_ws.column_dimensions['B'].width = 15

    summary_data = [
        ("Dataset Statistics", ""),
        ("", ""),
        ("Total Questions", len(questions)),
        ("Total Subclaims", sum(len(q['claims']) for q in questions)),
        ("Avg Claims per Question", f"{sum(len(q['claims']) for q in questions) / len(questions):.2f}"),
        ("", ""),
        ("Question Types", ""),
    ]

    type_counts = {}
    for q in questions:
        q_type = q.get('type', 'Unknown')
        type_counts[q_type] = type_counts.get(q_type, 0) + 1

    for q_type, count in sorted(type_counts.items()):
        summary_data.append((f"  {q_type}", count))

    summary_data.extend([("", ""), ("Difficulty Levels", "")])

    level_counts = {}
    for q in questions:
        level = q.get('level', 'Unknown')
        level_counts[level] = level_counts.get(level, 0) + 1

    for level, count in sorted(level_counts.items()):
        summary_data.append((f"  {level}", count))

    for row_idx, (label, value) in enumerate(summary_data, start=1):
        summary_ws.cell(row=row_idx, column=1, value=label)
        summary_ws.cell(row=row_idx, column=2, value=value)
        if label in ["Dataset Statistics", "Question Types", "Difficulty Levels"]:
            summary_ws.cell(row=row_idx, column=1).font = Font(bold=True, size=12)

    # Save workbook
    wb.save(args.output)

    print(f"\n{'=' * 80}")
    print(f"Created annotation workbook: {args.output}")
    print(f"  - {len(questions)} questions, {sum(len(q['claims']) for q in questions)} claims")
    print(f"  - Instructions sheet included")
    print(f"  - Summary sheet included")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
