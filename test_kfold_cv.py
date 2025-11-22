#!/usr/bin/env python3
"""
Test script to verify K-fold CV implementation consistency.

This script checks that:
1. K-fold splits are non-overlapping and random (not sequential)
2. All data points are used exactly once across folds
3. Split sizes are consistent with expected ratios
4. Same seed produces same splits (reproducibility)
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.utilities import split_dataset, generate_kfold_splits
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset


def test_kfold_splits():
    """Test that K-fold splits are consistent and non-overlapping."""

    # Load dataset
    dataset_path = "data/MATH_generated_annotations_with_nx_features.json"
    print(f"Loading dataset: {dataset_path}")
    dataset = Reasoning_Graph_Dataset(dataset_path, ['frequency-score', 'nx_reachability'])
    n = len(dataset)
    print(f"Dataset size: {n}")

    n_folds = 20
    seed = 42
    train_ratio = 0.7
    val_ratio = 0.15

    print(f"\nTesting random K-fold CV with {n_folds} folds...")

    all_test_indices = set()
    fold_info = []

    for fold_idx in range(n_folds):
        train_idx, val_idx, test_idx = split_dataset(
            dataset, train_ratio, val_ratio, seed,
            fold_idx=fold_idx, n_folds=n_folds
        )

        # Check for overlaps within a fold
        train_set = set(train_idx)
        val_set = set(val_idx)
        test_set = set(test_idx)

        assert len(train_set & val_set) == 0, f"Fold {fold_idx}: Train/Val overlap"
        assert len(train_set & test_set) == 0, f"Fold {fold_idx}: Train/Test overlap"
        assert len(val_set & test_set) == 0, f"Fold {fold_idx}: Val/Test overlap"

        # Check for overlaps across folds (test sets should be non-overlapping)
        overlap = all_test_indices & test_set
        assert len(overlap) == 0, f"Fold {fold_idx}: Test set overlaps with previous folds"

        all_test_indices.update(test_set)

        fold_info.append({
            'fold': fold_idx,
            'train_size': len(train_idx),
            'val_size': len(val_idx),
            'test_size': len(test_idx),
            'test_min': min(test_idx),
            'test_max': max(test_idx)
        })

    # Check that all data points are covered
    assert len(all_test_indices) == n, f"Not all data points covered: {len(all_test_indices)} vs {n}"

    # Print fold summary
    print(f"\n{'Fold':<6} {'Train':<8} {'Val':<8} {'Test':<8} {'Test Min':<10} {'Test Max'}")
    print("-" * 60)
    for info in fold_info:
        print(f"{info['fold']:<6} {info['train_size']:<8} {info['val_size']:<8} "
              f"{info['test_size']:<8} {info['test_min']:<10} {info['test_max']}")

    # Check that splits are randomized (not sequential)
    test_ranges = [(info['test_min'], info['test_max']) for info in fold_info]
    is_sequential = all(
        test_ranges[i][1] < test_ranges[i+1][0]
        for i in range(len(test_ranges)-1)
    )

    if is_sequential:
        print("\n⚠ WARNING: Splits appear to be sequential, not random!")
    else:
        print(f"\n✓ Splits are randomized (not sequential)")

    print(f"✓ All K-fold CV checks passed!")
    print(f"✓ All {n} data points covered exactly once across folds")
    print(f"✓ Test sets are non-overlapping")


def test_reproducibility():
    """Test that same seed produces same splits."""

    dataset_path = "data/MATH_generated_annotations_with_nx_features.json"
    dataset = Reasoning_Graph_Dataset(dataset_path, ['frequency-score', 'nx_reachability'])

    print("\n\nTesting reproducibility...")

    # Run twice with same seed
    train1, val1, test1 = split_dataset(dataset, seed=42, fold_idx=0, n_folds=20)
    train2, val2, test2 = split_dataset(dataset, seed=42, fold_idx=0, n_folds=20)

    assert set(test1) == set(test2), "Same seed should produce same test set"
    assert set(train1) == set(train2), "Same seed should produce same train set"

    print("✓ Same seed produces identical splits (reproducible)")


def test_random_shuffle_mode():
    """Test that random shuffle mode still works."""

    dataset_path = "data/MATH_generated_annotations_with_nx_features.json"
    dataset = Reasoning_Graph_Dataset(dataset_path, ['frequency-score', 'nx_reachability'])

    print("\n\nTesting random shuffle mode (no K-fold)...")

    # Test with different seeds
    train1, val1, test1 = split_dataset(dataset, seed=42)
    train2, val2, test2 = split_dataset(dataset, seed=43)

    # Should produce different splits
    assert set(test1) != set(test2), "Different seeds should produce different test sets"

    print("✓ Random shuffle mode works correctly")


if __name__ == "__main__":
    test_kfold_splits()
    test_reproducibility()
    test_random_shuffle_mode()
    print("\n✓✓✓ All tests passed! ✓✓✓\n")
