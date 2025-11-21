#!/usr/bin/env python3
"""
Add graph_annotations to FinQA dataset based on manual_annotation values.

Given:
- dep_graph: adjacency matrix (child-to-parent convention)
- manual_annotation: 1 (correct) or 0 (incorrect) for each claim

Generate:
- graph_annotations: {"y": [...], "n": [...]}
  - "y": list of valid subgraphs (all claims correct, closure-valid)
  - "n": list of invalid subgraphs (at least one claim incorrect or not closure-valid)

Handles broken/cyclic graphs by printing warnings and attempting best-effort annotation.
"""

import argparse
import json
import networkx as nx
from typing import List, Dict, Any, Tuple
from itertools import combinations


def adjacency_to_dag(adj_matrix: List[List[int]], num_claims: int) -> Tuple[nx.DiGraph, bool]:
    """
    Convert adjacency matrix to NetworkX DAG.

    Args:
        adj_matrix: Adjacency matrix in child-to-parent convention
        num_claims: Number of claims

    Returns:
        (graph, is_valid_dag)
        - graph: NetworkX directed graph
        - is_valid_dag: True if graph is a valid DAG, False if cyclic or broken
    """
    G = nx.DiGraph()
    G.add_nodes_from(range(num_claims))

    # Add edges: adj_matrix[child][parent] = 1 means child depends on parent
    for child in range(num_claims):
        for parent in range(num_claims):
            if child < len(adj_matrix) and parent < len(adj_matrix[child]):
                if adj_matrix[child][parent] == 1 and child != parent:
                    # Edge from parent to child (parent -> child dependency)
                    G.add_edge(parent, child)

    # Check if it's a valid DAG
    is_valid_dag = nx.is_directed_acyclic_graph(G)

    return G, is_valid_dag


def get_ancestors(G: nx.DiGraph, node: int) -> set:
    """Get all ancestors of a node (NOT including the node itself)."""
    try:
        ancestors = nx.ancestors(G, node)
        return ancestors
    except nx.NetworkXError:
        # If graph has cycles, return empty set
        return set()


def is_closure_valid(subgraph_mask: List[int], G: nx.DiGraph) -> bool:
    """
    Check if a subgraph is closure-valid (ancestor-connected).

    From Definition 4: "for any subgraph Gsub that includes all ancestors of its nodes,
    if a coherently factual ordering exists for Vsub, then every topological ordering
    of Gsub must also be coherent."

    This means: every node in the subgraph must have ALL its ancestors also in the subgraph.

    Args:
        subgraph_mask: Binary mask indicating which nodes are in subgraph
        G: Dependency graph

    Returns:
        True if subgraph includes all ancestors of included nodes (ancestor-connected)
    """
    included_nodes = {i for i, included in enumerate(subgraph_mask) if included == 1}

    # For each included node, check if all its ancestors are also included
    for node in included_nodes:
        ancestors = get_ancestors(G, node)
        # Check if all ancestors are in the subgraph
        if not ancestors.issubset(included_nodes):
            return False

    return True


def generate_all_subgraphs(num_claims: int) -> List[List[int]]:
    """
    Generate all possible non-empty subgraphs as binary masks.

    Args:
        num_claims: Number of claims

    Returns:
        List of binary masks, where mask[i] = 1 means claim i is included
    """
    subgraphs = []

    # Generate all non-empty subsets (2^n - 1 possibilities)
    for size in range(1, num_claims + 1):
        for indices in combinations(range(num_claims), size):
            mask = [0] * num_claims
            for idx in indices:
                mask[idx] = 1
            subgraphs.append(mask)

    return subgraphs


def classify_subgraph(
    subgraph_mask: List[int],
    manual_annotations: List[int],
    G: nx.DiGraph
) -> str:
    """
    Classify a subgraph as valid ("y") or invalid ("n").

    Args:
        subgraph_mask: Binary mask of included nodes
        manual_annotations: List of manual annotation values (1=correct, 0=incorrect)
        G: Dependency graph

    Returns:
        "y" if valid (all claims correct AND closure-valid), "n" otherwise
    """
    # Check if all included claims are correct
    for i, included in enumerate(subgraph_mask):
        if included == 1:
            if i >= len(manual_annotations) or manual_annotations[i] != 1:
                return "n"

    # Check if subgraph is closure-valid
    if not is_closure_valid(subgraph_mask, G):
        return "n"

    return "y"


def add_graph_annotations_to_question(
    question: Dict[str, Any],
    question_idx: int
) -> Dict[str, Any]:
    """
    Add graph_annotations field to a single question.

    Args:
        question: Question dictionary with 'claims' and 'dep_graph'
        question_idx: Index of question (for warning messages)

    Returns:
        Updated question dictionary with 'graph_annotations' field
    """
    claims = question.get('claims', [])
    dep_graph = question.get('dep_graph', [])
    num_claims = len(claims)

    # Extract manual annotations
    manual_annotations = [
        claim.get('manual_annotation', '?') for claim in claims
    ]

    # Convert to numeric (handle both "?" and actual values)
    manual_annotations = [
        ann if isinstance(ann, int) else (1 if ann == "1" else 0)
        for ann in manual_annotations
    ]

    # Validate adjacency matrix dimensions
    if len(dep_graph) != num_claims:
        print(f"Warning Q{question_idx + 1}: dep_graph has {len(dep_graph)} rows but {num_claims} claims")
        question['adj_matrix_broken'] = True
        # Create empty adjacency matrix
        dep_graph = [[0] * num_claims for _ in range(num_claims)]

    # Check row dimensions
    for i, row in enumerate(dep_graph):
        if len(row) != num_claims:
            print(f"Warning Q{question_idx + 1}: dep_graph row {i} has {len(row)} columns but expected {num_claims}")
            question['adj_matrix_broken'] = True
            # Pad or truncate row
            if len(row) < num_claims:
                dep_graph[i] = row + [0] * (num_claims - len(row))
            else:
                dep_graph[i] = row[:num_claims]

    # Convert to NetworkX graph
    G, is_valid_dag = adjacency_to_dag(dep_graph, num_claims)

    # Check if graph is cyclic
    if not is_valid_dag:
        print(f"Warning Q{question_idx + 1}: Adjacency matrix is cyclic or broken (not a valid DAG)")
        question['adj_matrix_broken'] = True

    # Generate all possible subgraphs
    all_subgraphs = generate_all_subgraphs(num_claims)

    # Classify each subgraph
    valid_subgraphs = []
    invalid_subgraphs = []

    # Add empty subgraph first (always valid - no claims to be wrong)
    empty_subgraph = [0] * num_claims
    valid_subgraphs.append(empty_subgraph)

    for subgraph_mask in all_subgraphs:
        classification = classify_subgraph(subgraph_mask, manual_annotations, G)

        if classification == "y":
            valid_subgraphs.append(subgraph_mask)
        else:
            invalid_subgraphs.append(subgraph_mask)

    # Add graph_annotations field
    question['graph_annotations'] = {
        "y": valid_subgraphs,
        "n": invalid_subgraphs
    }

    return question


def main():
    parser = argparse.ArgumentParser(
        description="Add graph annotations to FinQA dataset"
    )
    parser.add_argument(
        '--input',
        type=str,
        default='data/finqa_with_nx_features.json',
        help='Input JSON file with FinQA data'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output JSON file path (default: overwrite input)'
    )

    args = parser.parse_args()

    input_path = args.input
    output_path = args.output if args.output else args.input

    print("=" * 80)
    print("ADDING GRAPH ANNOTATIONS TO FINQA DATASET")
    print("=" * 80)
    print()

    print(f"Loading data from: {input_path}")
    with open(input_path, 'r') as f:
        data = json.load(f)

    questions = data['data']
    print(f"Found {len(questions)} questions")
    print()

    print("Processing questions...")
    broken_count = 0

    for q_idx, question in enumerate(questions):
        # Track if this question has broken adjacency matrix
        had_broken = question.get('adj_matrix_broken', False)

        # Add graph annotations
        question = add_graph_annotations_to_question(question, q_idx)

        # Update question in data
        questions[q_idx] = question

        # Count newly broken matrices
        if question.get('adj_matrix_broken', False) and not had_broken:
            broken_count += 1

        # Print progress every 50 questions
        if (q_idx + 1) % 50 == 0:
            print(f"  Processed {q_idx + 1}/{len(questions)} questions...")

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total questions: {len(questions)}")
    print(f"Broken adjacency matrices: {broken_count}")
    print()

    # Sample statistics
    total_valid = 0
    total_invalid = 0
    for question in questions:
        graph_ann = question.get('graph_annotations', {})
        total_valid += len(graph_ann.get('y', []))
        total_invalid += len(graph_ann.get('n', []))

    print(f"Total valid subgraphs: {total_valid}")
    print(f"Total invalid subgraphs: {total_invalid}")
    print(f"Average valid per question: {total_valid / len(questions):.1f}")
    print(f"Average invalid per question: {total_invalid / len(questions):.1f}")
    print()

    print(f"Saving to: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print("Done!")
    print("=" * 80)


if __name__ == "__main__":
    main()
