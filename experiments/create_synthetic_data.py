"""
Create synthetic data for convergence testing.

Generates examples with:
- Mixed labels (both 0 and 1)
- Diverse frequency scores (varying across nodes)
- Simple graph structures
"""

import json
import numpy as np


def create_synthetic_example(n_nodes=10, seed=None):
    """
    Create a single synthetic example with diverse scores and mixed labels.

    Args:
        n_nodes: Number of nodes in the graph
        seed: Random seed for reproducibility

    Returns:
        Dictionary with claims, dep_graph, graph_annotations
    """
    if seed is not None:
        np.random.seed(seed)

    # Create a more realistic graph structure (not just a chain)
    # Mix of: tree-like structure, branching, multiple dependencies
    # dep_graph is an adjacency matrix where dep_graph[i][j] = 1 if node i depends on node j
    dep_graph = [[0 for _ in range(n_nodes)] for _ in range(n_nodes)]

    # Create a DAG with varied structure
    for i in range(1, n_nodes):
        # Each node can depend on 1-3 previous nodes
        n_deps = min(i, np.random.randint(1, 4))

        # Select which previous nodes to depend on
        possible_deps = list(range(i))
        deps = np.random.choice(possible_deps, size=n_deps, replace=False)

        for dep in deps:
            dep_graph[i][int(dep)] = 1

    # Create claims with diverse frequency scores
    # Scores range from 1.0 to 8.0 to ensure diverse risk values
    claims = []
    for i in range(n_nodes):
        score = 1.0 + (7.0 * i / (n_nodes - 1))  # Linearly spaced from 1 to 8

        # Mix labels: alternate pattern with some randomness
        if i < n_nodes // 2:
            label = 1 if np.random.rand() > 0.3 else 0
        else:
            label = 0 if np.random.rand() > 0.3 else 1

        claims.append({
            "claim": f"Synthetic claim {i}",
            "frequency-score": score,
            "manual_annotation": label
        })

    # Ensure we have at least one positive and one negative
    if all(c["manual_annotation"] == 1 for c in claims):
        claims[-1]["manual_annotation"] = 0
    if all(c["manual_annotation"] == 0 for c in claims):
        claims[0]["manual_annotation"] = 1

    # Create graph_annotations matching MATH dataset format
    # This enumerates all possible subgraphs and categorizes them as 'y' (coherently factual) or 'n' (has negatives)
    positive_nodes = [i for i, c in enumerate(claims) if c["manual_annotation"] == 1]
    negative_nodes = [i for i, c in enumerate(claims) if c["manual_annotation"] == 0]

    # Generate all subsets of nodes (power set)
    y_subgraphs = []
    n_subgraphs = []

    # Enumerate all possible subgraphs (2^n combinations)
    for mask in range(2**n_nodes):
        subgraph = [0] * n_nodes
        included_nodes = []

        for i in range(n_nodes):
            if mask & (1 << i):
                subgraph[i] = 1
                included_nodes.append(i)

        # Check if this subgraph is coherently factual (respects dependency structure)
        # A subgraph is coherent if: for every included node, all its dependencies are also included
        is_coherent = True
        for node in included_nodes:
            for dep in range(n_nodes):
                if dep_graph[node][dep] == 1 and subgraph[dep] == 0:
                    is_coherent = False
                    break
            if not is_coherent:
                break

        if not is_coherent:
            continue  # Skip incoherent subgraphs

        # Categorize into 'y' (all positive) or 'n' (has at least one negative)
        has_negative = any(i in negative_nodes for i in included_nodes)

        if has_negative:
            n_subgraphs.append(subgraph)
        else:
            y_subgraphs.append(subgraph)

    graph_annotations = {
        "y": y_subgraphs,
        "n": n_subgraphs
    }

    return {
        "claims": claims,
        "dep_graph": dep_graph,
        "graph_annotations": graph_annotations
    }


def create_synthetic_dataset(n_examples=50, n_nodes_range=(5, 15), seed=42):
    """
    Create a full synthetic dataset.

    Args:
        n_examples: Number of examples to generate
        n_nodes_range: (min, max) nodes per example
        seed: Random seed for reproducibility

    Returns:
        Dataset dictionary in the same format as MATH dataset
    """
    np.random.seed(seed)

    data = []
    for i in range(n_examples):
        n_nodes = np.random.randint(n_nodes_range[0], n_nodes_range[1] + 1)
        example = create_synthetic_example(n_nodes=n_nodes, seed=seed + i)
        data.append(example)

    dataset = {
        "data": data,
        "metadata": {
            "description": "Synthetic dataset for convergence testing",
            "n_examples": n_examples,
            "n_nodes_range": n_nodes_range,
            "seed": seed
        }
    }

    return dataset


def analyze_dataset(dataset):
    """Print statistics about the dataset."""
    data = dataset["data"]

    print(f"\nDataset Statistics:")
    print(f"  Total examples: {len(data)}")

    mixed_count = 0
    all_pos_count = 0
    all_neg_count = 0

    node_counts = []
    score_ranges = []

    for example in data:
        labels = [c["manual_annotation"] for c in example["claims"]]
        has_pos = any(l == 1 for l in labels)
        has_neg = any(l == 0 for l in labels)

        if has_pos and has_neg:
            mixed_count += 1
        elif has_pos:
            all_pos_count += 1
        else:
            all_neg_count += 1

        node_counts.append(len(example["claims"]))

        scores = [c["frequency-score"] for c in example["claims"]]
        score_ranges.append(max(scores) - min(scores))

    print(f"  Mixed labels: {mixed_count}")
    print(f"  All positive: {all_pos_count}")
    print(f"  All negative: {all_neg_count}")
    print(f"  Nodes per example: {min(node_counts)} - {max(node_counts)} (avg: {np.mean(node_counts):.1f})")
    print(f"  Score range per example: {min(score_ranges):.2f} - {max(score_ranges):.2f} (avg: {np.mean(score_ranges):.2f})")

    # Show first example
    print(f"\n  First example:")
    ex = data[0]
    print(f"    Nodes: {len(ex['claims'])}")
    print(f"    Labels: {[c['manual_annotation'] for c in ex['claims']]}")
    print(f"    Scores: {[c['frequency-score'] for c in ex['claims']]}")


def main():
    print("="*80)
    print("CREATING SYNTHETIC DATASET FOR CONVERGENCE TESTING")
    print("="*80)

    # Create dataset with 100 examples
    dataset = create_synthetic_dataset(
        n_examples=100,
        n_nodes_range=(5, 15),
        seed=42
    )

    # Analyze
    analyze_dataset(dataset)

    # Save
    output_path = "data/synthetic_convergence_test.json"
    with open(output_path, 'w') as f:
        json.dump(dataset, f, indent=2)

    print(f"\n{'='*80}")
    print(f"✓ Saved synthetic dataset to: {output_path}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
