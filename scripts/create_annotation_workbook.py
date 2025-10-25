"""
Create an Excel workbook for manual annotation of MATH dataset claims.

Structure:
- One row per subclaim with checkboxes for various properties
- Grouped by question with adjacency matrix validation
- Easy fill-in-the-blank format
"""

import json
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

print("="*80)
print("CREATING MATH ANNOTATION WORKBOOK")
print("="*80)

# Load data
print("\nLoading data...")
with open('data/MATH_generated_annotations.json', 'r') as f:
    data = json.load(f)

questions = data['data']
print(f"Found {len(questions)} questions")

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
    "✓ Correct",                   # G: Is claim factually correct?
    "✓ Coherent",                  # H: Is claim coherent with ancestors?
    "✗ Ambiguous",                 # I: Is claim ambiguous?
    "✗ Redundant",                 # J: Is claim redundant?
    "✗ Trivial",                   # K: Is claim trivial?
    "✗ Incomplete",                # L: Is claim incomplete?
    "Notes",                       # M: Free-form notes
    "Adj Matrix OK?",              # N: Is adjacency matrix correct?
    "Corrected Adj Matrix",        # O: If wrong, put correct matrix here
]

# Set column widths
column_widths = {
    'A': 6,   # Q#
    'B': 12,  # Type
    'C': 10,  # Level
    'D': 60,  # Question
    'E': 8,   # Claim#
    'F': 70,  # Subclaim Text
    'G': 10,  # Correct
    'H': 10,  # Coherent
    'I': 12,  # Ambiguous
    'J': 11,  # Redundant
    'K': 9,   # Trivial
    'L': 12,  # Incomplete
    'M': 40,  # Notes
    'N': 14,  # Adj Matrix OK
    'O': 30,  # Corrected Adj Matrix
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

# Process each question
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
            ws.cell(row=current_row, column=14, value="")  # Placeholder for checkbox
            ws.cell(row=current_row, column=15, value=adj_matrix_str)
            ws.cell(row=current_row, column=14).alignment = Alignment(horizontal='center', vertical='center')
            ws.cell(row=current_row, column=15).alignment = Alignment(vertical='top', wrap_text=True)
        else:
            # Empty cells for subsequent claims
            for col in range(1, 5):
                ws.cell(row=current_row, column=col, value="")

        # Claim index
        ws.cell(row=current_row, column=5, value=claim_idx)
        ws.cell(row=current_row, column=5).alignment = Alignment(horizontal='center', vertical='center')

        # Subclaim text
        ws.cell(row=current_row, column=6, value=subclaim_text)
        ws.cell(row=current_row, column=6).alignment = Alignment(vertical='top', wrap_text=True)
        ws.cell(row=current_row, column=6).fill = subclaim_fill

        # Annotation columns (checkboxes - leave empty for manual filling)
        for col in range(7, 13):  # Columns G-L
            ws.cell(row=current_row, column=col, value="")
            ws.cell(row=current_row, column=col).alignment = Alignment(horizontal='center', vertical='center')

        # Notes column
        ws.cell(row=current_row, column=13, value="")
        ws.cell(row=current_row, column=13).alignment = Alignment(vertical='top', wrap_text=True)

        # Apply borders to all cells
        for col in range(1, 16):
            ws.cell(row=current_row, column=col).border = border

        current_row += 1

    # Add a blank row between questions for readability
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
    ("• Q#: Question number (1-202)", False),
    ("• Type: Math category (Algebra, Geometry, etc.)", False),
    ("• Level: Difficulty level", False),
    ("• Question: Full problem statement", False),
    ("• Claim#: Subclaim index within the question", False),
    ("• Subclaim Text: The actual claim to evaluate", False),
    ("", False),
    ("Annotation Columns (use ✓ or X):", True),
    ("", False),
    ("• ✓ Correct: Is the claim factually/mathematically correct?", False),
    ("  - Put ✓ if the claim is TRUE", False),
    ("  - Put X if the claim is FALSE", False),
    ("  - Leave blank if unsure", False),
    ("", False),
    ("• ✓ Coherent: Is the claim coherent with its ancestor claims?", False),
    ("  - Put ✓ if the claim logically follows from dependencies", False),
    ("  - Put X if there's a logical inconsistency", False),
    ("  - Check the adjacency matrix to see dependencies", False),
    ("", False),
    ("• ✗ Ambiguous: Is the claim ambiguous or unclear?", False),
    ("  - Put ✓ if the claim is vague or could be interpreted multiple ways", False),
    ("", False),
    ("• ✗ Redundant: Is the claim redundant with another claim?", False),
    ("  - Put ✓ if this claim essentially repeats another claim", False),
    ("", False),
    ("• ✗ Trivial: Is the claim trivially true or obvious?", False),
    ("  - Put ✓ if the claim adds no real information", False),
    ("", False),
    ("• ✗ Incomplete: Is the claim incomplete or missing context?", False),
    ("  - Put ✓ if the claim is cut off or needs more information", False),
    ("", False),
    ("• Notes: Any additional comments or observations", False),
    ("", False),
    ("Adjacency Matrix:", True),
    ("", False),
    ("• Adj Matrix OK?: Put ✓ if the dependency graph is correct, X if incorrect", False),
    ("• Corrected Adj Matrix: If incorrect, provide the correct matrix here", False),
    ("  - Format: Each row on a new line, e.g.:", False),
    ("    [0, 0, 0]", False),
    ("    [1, 0, 0]", False),
    ("    [1, 1, 0]", False),
    ("  - Matrix[i][j] = 1 means claim i depends on claim j", False),
    ("", False),
    ("Tips:", True),
    ("", False),
    ("• Work through questions sequentially", False),
    ("• Consider mathematical correctness AND logical flow", False),
    ("• When checking coherence, look at which claims this one depends on", False),
    ("• Use the Notes column for anything that doesn't fit other categories", False),
    ("• Save frequently!", False),
    ("", False),
    ("Statistics:", True),
    (f"• Total questions: {len(questions)}", False),
    (f"• Total claims: {sum(len(q['claims']) for q in questions)}", False),
    (f"• Average claims per question: {sum(len(q['claims']) for q in questions) / len(questions):.1f}", False),
]

for row_idx, (text, is_bold) in enumerate(instructions_text, start=1):
    cell = instructions_ws.cell(row=row_idx, column=1, value=text)
    if is_bold:
        cell.font = Font(bold=True, size=12)
    else:
        cell.font = Font(size=11)
    cell.alignment = Alignment(vertical='top', wrap_text=True)

# Set row heights for better readability
instructions_ws.row_dimensions[1].height = 20
for row in range(2, len(instructions_text) + 1):
    instructions_ws.row_dimensions[row].height = 18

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

# Count types
type_counts = {}
for q in questions:
    q_type = q.get('type', 'Unknown')
    type_counts[q_type] = type_counts.get(q_type, 0) + 1

for q_type, count in sorted(type_counts.items()):
    summary_data.append((f"  {q_type}", count))

summary_data.extend([
    ("", ""),
    ("Difficulty Levels", ""),
])

# Count levels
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
output_file = "MATH_annotation_workbook.xlsx"
wb.save(output_file)

print(f"\n✓ Created annotation workbook: {output_file}")
print(f"  - Main sheet: {current_row - 2} rows (questions + subclaims)")
print(f"  - Instructions sheet included")
print(f"  - Summary sheet included")
print("="*80)
print("\nReady for annotation! Open the Excel file and start filling in checkmarks.")
print("="*80)
