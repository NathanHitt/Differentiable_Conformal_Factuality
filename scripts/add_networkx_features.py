#!/usr/bin/env python3
"""
Add NetworkX-based informative features to MATH dataset.

For each node in the dependency graph, computes graph-theoretic features
that may correlate with manual annotation labels (whether a claim should
be retained in valid reasoning chains).

Features computed per node:
1. In-degree: Number of incoming edges (claims that depend on this one)
2. Out-degree: Number of outgoing edges (claims this one depends on)
3. PageRank: Importance score based on graph structure
4. Betweenness centrality: How often node appears on shortest paths
5. Closeness centrality: Average distance to all other nodes
6. Clustering coefficient: How connected the node's neighbors are
7. Is source: Whether node has no dependencies (out-degree == 0 after transpose)
8. Is sink: Whether node has no dependents (in-degree == 0)
9. Reachability: Number of nodes reachable from this node
10. Depth from sources: Minimum distance from any source node

These features are designed to capture the structural importance of each
claim in the reasoning chain, which should correlate with whether it's
essential for a valid proof.
"""

import json
import numpy as np
import networkx as nx
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm


def compute_graph_features(adj_matrix: List[List[int]]) -> np.ndarray:
    """
    Compute NetworkX-based features for each node in the dependency graph.

    Args:
        adj_matrix: Adjacency matrix where adj[i][j]=1 means claim i depends on claim j

    Returns:
        features: [n_nodes, n_features] array of graph features
    """
    n_nodes = len(adj_matrix)

    # Handle empty graphs
    if n_nodes == 0:
        return np.zeros((0, 10))

    # Convert to NetworkX DiGraph
    # Note: adj[i][j]=1 means i is child of j (i depends on j)
    # In dependency graph convention: parent -> child (j -> i)
    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))

    for i in range(n_nodes):
        for j in range(n_nodes):
            if adj_matrix[i][j] == 1:
                # i is child of j (i depends on j)
                # Edge goes from parent to child: j -> i
                G.add_edge(j, i)

    # Initialize feature matrix
    features = np.zeros((n_nodes, 10))

    # Feature 0: In-degree (number of claims that depend on this one)
    in_degrees = dict(G.in_degree())
    features[:, 0] = [in_degrees[i] for i in range(n_nodes)]

    # Feature 1: Out-degree (number of claims this one depends on)
    out_degrees = dict(G.out_degree())
    features[:, 1] = [out_degrees[i] for i in range(n_nodes)]

    # Feature 2: PageRank (importance score)
    try:
        if G.number_of_edges() > 0:
            pagerank = nx.pagerank(G, alpha=0.85)
            features[:, 2] = [pagerank[i] for i in range(n_nodes)]
        else:
            features[:, 2] = 1.0 / n_nodes  # Uniform if no edges
    except:
        features[:, 2] = 1.0 / n_nodes

    # Feature 3: Betweenness centrality
    try:
        if G.number_of_edges() > 0:
            betweenness = nx.betweenness_centrality(G)
            features[:, 3] = [betweenness[i] for i in range(n_nodes)]
    except:
        features[:, 3] = 0.0

    # Feature 4: Closeness centrality
    try:
        # Use weakly connected component for directed graphs
        if G.number_of_edges() > 0:
            closeness = nx.closeness_centrality(G)
            features[:, 4] = [closeness[i] for i in range(n_nodes)]
    except:
        features[:, 4] = 0.0

    # Feature 5: Clustering coefficient (using undirected version)
    try:
        G_undirected = G.to_undirected()
        clustering = nx.clustering(G_undirected)
        features[:, 5] = [clustering[i] for i in range(n_nodes)]
    except:
        features[:, 5] = 0.0

    # Feature 6: Is source (no dependencies, out_degree == 0)
    features[:, 6] = (features[:, 1] == 0).astype(float)

    # Feature 7: Is sink (no dependents, in_degree == 0)
    features[:, 7] = (features[:, 0] == 0).astype(float)

    # Feature 8: Reachability (number of nodes reachable from this node)
    for i in range(n_nodes):
        try:
            descendants = nx.descendants(G, i)
            features[i, 8] = len(descendants)
        except:
            features[i, 8] = 0

    # Feature 9: Depth from sources (min distance from any source node)
    source_nodes = [i for i in range(n_nodes) if features[i, 6] == 1]
    if source_nodes:
        for i in range(n_nodes):
            min_dist = float('inf')
            for source in source_nodes:
                try:
                    if nx.has_path(G, source, i):
                        dist = nx.shortest_path_length(G, source, i)
                        min_dist = min(min_dist, dist)
                except:
                    pass
            features[i, 9] = min_dist if min_dist != float('inf') else 0
    else:
        # No source nodes, set all to 0
        features[:, 9] = 0

    return features


def compute_label_correlation(features: np.ndarray,
                              valid_subgraphs: List[List[int]],
                              invalid_subgraphs: List[List[int]]) -> Dict[str, float]:
    """
    Compute correlation between features and ground truth labels.

    Args:
        features: [n_nodes, n_features] array
        valid_subgraphs: List of valid subgraph node selections
        invalid_subgraphs: List of invalid subgraph node selections

    Returns:
        correlations: Dict mapping feature names to correlation coefficients
    """
    n_nodes = len(features)

    # Create label vector: 1 if node appears in more valid than invalid subgraphs
    node_labels = np.zeros(n_nodes)
    for i in range(n_nodes):
        valid_count = sum(1 for sg in valid_subgraphs if sg[i] == 1)
        invalid_count = sum(1 for sg in invalid_subgraphs if sg[i] == 1)
        node_labels[i] = 1 if valid_count > invalid_count else 0

    # Compute correlations
    feature_names = [
        'in_degree', 'out_degree', 'pagerank', 'betweenness', 'closeness',
        'clustering', 'is_source', 'is_sink', 'reachability', 'depth_from_sources'
    ]

    correlations = {}
    for idx, name in enumerate(feature_names):
        feature_vals = features[:, idx]
        # Compute Pearson correlation
        if np.std(feature_vals) > 0 and np.std(node_labels) > 0:
            corr = np.corrcoef(feature_vals, node_labels)[0, 1]
            correlations[name] = float(corr) if not np.isnan(corr) else 0.0
        else:
            correlations[name] = 0.0

    return correlations


def add_features_to_dataset(input_path: Path, output_path: Path):
    """
    Add NetworkX features to MATH dataset.

    Args:
        input_path: Path to input JSON file
        output_path: Path to save augmented JSON file
    """
    print(f"Loading dataset from: {input_path}")
    with open(input_path, 'r') as f:
        data = json.load(f)

    print(f"Processing {len(data['data'])} examples...")

    all_correlations = {
        'in_degree': [], 'out_degree': [], 'pagerank': [], 'betweenness': [],
        'closeness': [], 'clustering': [], 'is_source': [], 'is_sink': [],
        'reachability': [], 'depth_from_sources': []
    }

    feature_names = [
        'nx_in_degree', 'nx_out_degree', 'nx_pagerank', 'nx_betweenness',
        'nx_closeness', 'nx_clustering', 'nx_is_source', 'nx_is_sink',
        'nx_reachability', 'nx_depth_from_sources'
    ]

    for example in tqdm(data['data']):
        # Compute features
        adj_matrix = example['dep_graph']
        features = compute_graph_features(adj_matrix)

        # Add features to each claim
        n_claims = len(example.get('claims', []))
        if n_claims == len(features):
            for claim_idx, claim in enumerate(example['claims']):
                for feat_idx, feat_name in enumerate(feature_names):
                    claim[feat_name] = float(features[claim_idx, feat_idx])
        else:
            print(f"Warning: Mismatch between claims ({n_claims}) and features ({len(features)})")

        # Compute correlation with labels
        if 'graph_annotations' in example:
            valid_sgs = example['graph_annotations'].get('y', [])
            invalid_sgs = example['graph_annotations'].get('n', [])

            if valid_sgs or invalid_sgs:
                corrs = compute_label_correlation(features, valid_sgs, invalid_sgs)
                for key, val in corrs.items():
                    all_correlations[key].append(val)

    # Compute average correlations
    print("\n" + "="*80)
    print("FEATURE CORRELATION WITH MANUAL ANNOTATIONS")
    print("="*80)
    print("\nAverage correlation across all examples:")
    for feature_name in sorted(all_correlations.keys()):
        corr_vals = all_correlations[feature_name]
        if corr_vals:
            avg_corr = np.mean(corr_vals)
            std_corr = np.std(corr_vals)
            print(f"  {feature_name:20s}: {avg_corr:+.4f} ± {std_corr:.4f}")

    # Save augmented dataset
    print(f"\nSaving augmented dataset to: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"✓ Successfully added graph features to {len(data['data'])} examples")

    # Save correlation statistics
    stats_path = output_path.parent / f"{output_path.stem}_feature_stats.json"
    stats = {
        'feature_correlations': {
            name: {
                'mean': float(np.mean(vals)) if vals else 0.0,
                'std': float(np.std(vals)) if vals else 0.0,
                'min': float(np.min(vals)) if vals else 0.0,
                'max': float(np.max(vals)) if vals else 0.0
            }
            for name, vals in all_correlations.items()
        }
    }
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"✓ Saved feature statistics to: {stats_path}")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Add NetworkX-based graph features to MATH dataset'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='data/MATH_generated_annotations.json',
        help='Input JSON file path'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/MATH_generated_annotations_with_features.json',
        help='Output JSON file path'
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    add_features_to_dataset(input_path, output_path)


if __name__ == '__main__':
    main()
