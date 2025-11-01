"""
Find examples in the dataset that have both positive and negative labels.
These are needed for proper convergence testing.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset


def main():
    print("="*80)
    print("FINDING EXAMPLES WITH MIXED LABELS (BOTH 0 AND 1)")
    print("="*80)

    # Load dataset
    dataset_path = "data/MATH_generated_annotations_with_nx_features.json"
    use_cols = ["frequency-score"]

    dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)
    print(f"\nLoaded dataset with {len(dataset)} examples\n")

    # Find examples with mixed labels
    mixed_indices = []
    all_positive_count = 0
    all_negative_count = 0

    for idx in range(len(dataset)):
        x, y = dataset[idx]

        has_positive = (y == 1).any().item()
        has_negative = (y == 0).any().item()

        if has_positive and has_negative:
            mixed_indices.append(idx)
        elif has_positive and not has_negative:
            all_positive_count += 1
        elif has_negative and not has_positive:
            all_negative_count += 1

    print(f"Statistics:")
    print(f"  Examples with mixed labels (0 and 1): {len(mixed_indices)}")
    print(f"  Examples with all positive labels:    {all_positive_count}")
    print(f"  Examples with all negative labels:    {all_negative_count}")
    print(f"  Total:                                 {len(dataset)}")

    # Show first 20 mixed examples with details
    print(f"\n{'='*80}")
    print(f"FIRST 20 EXAMPLES WITH MIXED LABELS:")
    print(f"{'='*80}\n")

    for i, idx in enumerate(mixed_indices[:20]):
        x, y = dataset[idx]
        n_nodes = len(y)
        n_positive = (y == 1).sum().item()
        n_negative = (y == 0).sum().item()

        print(f"Index {idx:3d}: {n_nodes} nodes, {n_positive} positive, {n_negative} negative | Labels: {y.tolist()}")

    # Save all mixed indices to file
    output_file = "data/mixed_label_indices.txt"
    with open(output_file, 'w') as f:
        for idx in mixed_indices:
            f.write(f"{idx}\n")

    print(f"\n{'='*80}")
    print(f"✓ Saved {len(mixed_indices)} mixed-label indices to: {output_file}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
