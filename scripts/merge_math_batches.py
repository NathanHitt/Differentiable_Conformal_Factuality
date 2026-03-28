"""
Merge MATH batch files into the main annotations file.

Deduplicates by prompt text. Preserves existing annotations.
"""

import json
import sys
from pathlib import Path


def main():
    main_file = "data/MATH_generated_annotations_with_nx_features.json"
    batch_files = ["data/MATH_batch_A.json", "data/MATH_batch_B.json"]

    # Load main file
    print(f"Loading main file: {main_file}")
    with open(main_file, 'r') as f:
        main_data = json.load(f)

    existing_prompts = set(p['prompt'] for p in main_data['data'])
    print(f"  {len(main_data['data'])} problems ({len(existing_prompts)} unique prompts)")

    # Merge each batch
    added = 0
    skipped = 0
    for batch_file in batch_files:
        path = Path(batch_file)
        if not path.exists():
            print(f"  Skipping {batch_file} (not found)")
            continue

        with open(batch_file, 'r') as f:
            batch_data = json.load(f)

        batch_problems = batch_data.get('data', [])
        print(f"\nLoading {batch_file}: {len(batch_problems)} problems")

        for problem in batch_problems:
            if problem['prompt'] not in existing_prompts:
                main_data['data'].append(problem)
                existing_prompts.add(problem['prompt'])
                added += 1
            else:
                skipped += 1

    print(f"\nMerge complete:")
    print(f"  Added: {added}")
    print(f"  Skipped (duplicates): {skipped}")
    print(f"  Total problems: {len(main_data['data'])}")

    # Count annotated vs unannotated
    annotated = sum(1 for p in main_data['data']
                    if any(c.get('manual_annotation') != '?' for c in p['claims']))
    print(f"  Annotated: {annotated}")
    print(f"  Unannotated: {len(main_data['data']) - annotated}")

    # Save
    print(f"\nSaving to {main_file}...")
    with open(main_file, 'w') as f:
        json.dump(main_data, f, indent=2)

    print("Done!")


if __name__ == "__main__":
    main()
