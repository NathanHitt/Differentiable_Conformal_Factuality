"""
Visualize Approximate Deducibility Graphs (ADGs) for case study examples.

Creates side-by-side comparison of Hard Baseline vs Learned Model selections.
"""
import graphviz
import numpy as np
from pathlib import Path
from typing import List, Dict, Set, Optional
import textwrap


def truncate_text(text: str, max_length: int = 50) -> str:
    """Truncate text and add ellipsis if needed."""
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + '...'


def create_node_label(claim_idx: int, claim_text: str, is_true: bool,
                       is_included: bool, max_text_len: int = 45) -> str:
    """
    Create HTML-formatted label for a node.

    Format:
    ┌─────────────────────┐
    │ [idx]           [✓] │
    │ Claim text...       │
    └─────────────────────┘
    """
    # Truncate and escape HTML
    truncated = truncate_text(claim_text, max_text_len)
    truncated = truncated.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    truncated = truncated.replace('"', '&quot;')

    # Icon and color
    icon = '✓' if is_true else '✗'
    icon_color = '#4CAF50' if is_true else '#F44336'

    # Wrap text to multiple lines if needed
    wrapped_lines = textwrap.wrap(truncated, width=35)
    text_rows = ''.join([f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="9">{line}</FONT></TD></TR>'
                         for line in wrapped_lines])

    label = f'''<
<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="4">
  <TR>
    <TD ALIGN="LEFT"><FONT POINT-SIZE="10"><B>[{claim_idx}]</B></FONT></TD>
    <TD ALIGN="RIGHT"><FONT COLOR="{icon_color}" POINT-SIZE="12"><B>{icon}</B></FONT></TD>
  </TR>
  {text_rows}
</TABLE>
>'''

    return label


def get_node_attributes(is_included: bool, is_true: bool) -> Dict[str, str]:
    """Get graphviz node attributes based on inclusion status and correctness."""
    if is_included:
        # Included: light blue fill, thick border
        fill_color = '#E3F2FD'
        pen_width = '2.5'
        style = 'filled,bold'
    else:
        # Excluded: light gray fill, thin dashed border
        fill_color = '#F5F5F5'
        pen_width = '1.0'
        style = 'filled,dashed'

    return {
        'fillcolor': fill_color,
        'penwidth': pen_width,
        'style': style,
        'shape': 'box',
        'fontname': 'Arial',
        'margin': '0.2,0.1'
    }


def create_adg_graph(claims: List[Dict], adj_matrix: np.ndarray,
                     selection: Set[int], title: str) -> graphviz.Digraph:
    """
    Create a single ADG graph with graphviz.

    Parameters:
    - claims: List of claim dicts with 'subclaim' and label
    - adj_matrix: Adjacency matrix (parent->child convention)
    - selection: Set of claim indices included in prediction set
    - title: Title for this graph

    Returns:
    - graphviz.Digraph object
    """
    dot = graphviz.Digraph(comment=title)
    dot.attr(rankdir='TB')  # Top to bottom layout
    dot.attr('graph', splines='ortho', nodesep='0.5', ranksep='0.7')
    dot.attr('node', fontsize='10')
    dot.attr('edge', color='#757575', arrowsize='0.8')

    # Add title as a label
    dot.attr(label=title, labelloc='t', fontsize='14', fontname='Arial Bold')

    # Add nodes
    for idx, claim in enumerate(claims):
        claim_text = claim['subclaim']
        is_true = claim.get('label', True)  # Default to TRUE if not specified
        is_included = idx in selection

        # Create label
        label = create_node_label(idx, claim_text, is_true, is_included)

        # Get attributes
        attrs = get_node_attributes(is_included, is_true)

        # Add node
        dot.node(str(idx), label=label, **attrs)

    # Add edges
    n_claims = len(claims)
    for i in range(n_claims):
        for j in range(n_claims):
            if adj_matrix[i, j] == 1:
                # Edge from i to j (parent i -> child j)
                dot.edge(str(i), str(j))

    return dot


def create_side_by_side_comparison(
    claims: List[Dict],
    adj_matrix: np.ndarray,
    hard_selection: Set[int],
    learned_selection: Set[int],
    output_path: str,
    example_id: str = ""
):
    """
    Create side-by-side comparison of Hard Baseline vs Learned Model.

    Parameters:
    - claims: List of claim dicts
    - adj_matrix: Adjacency matrix
    - hard_selection: Claims selected by hard baseline
    - learned_selection: Claims selected by learned model
    - output_path: Path to save the output (without extension)
    - example_id: Example identifier for title
    """
    # Create main graph with subgraphs
    dot = graphviz.Digraph(comment=f'ADG Comparison - Example {example_id}')
    dot.attr(rankdir='TB', splines='ortho')
    dot.attr('graph', compound='true', nodesep='0.5', ranksep='0.7')

    # Create two subgraphs side by side
    with dot.subgraph(name='cluster_hard') as hard_graph:
        hard_graph.attr(label='Hard Baseline (α=0.05)\\nβ_mix=0.5',
                       fontsize='14', fontname='Arial Bold',
                       style='rounded', color='#FF9800', penwidth='2')

        # Add nodes for hard baseline
        for idx, claim in enumerate(claims):
            claim_text = claim['subclaim']
            is_true = claim.get('label', True)
            is_included = idx in hard_selection

            label = create_node_label(idx, claim_text, is_true, is_included)
            attrs = get_node_attributes(is_included, is_true)

            hard_graph.node(f'hard_{idx}', label=label, **attrs)

        # Add edges for hard baseline
        n_claims = len(claims)
        for i in range(n_claims):
            for j in range(n_claims):
                if adj_matrix[i, j] == 1:
                    hard_graph.edge(f'hard_{i}', f'hard_{j}', color='#757575')

    with dot.subgraph(name='cluster_learned') as learned_graph:
        learned_graph.attr(label='Learned Model (α=0.05)\\nLogistic Scorer',
                          fontsize='14', fontname='Arial Bold',
                          style='rounded', color='#1976D2', penwidth='2')

        # Add nodes for learned model
        for idx, claim in enumerate(claims):
            claim_text = claim['subclaim']
            is_true = claim.get('label', True)
            is_included = idx in learned_selection

            label = create_node_label(idx, claim_text, is_true, is_included)
            attrs = get_node_attributes(is_included, is_true)

            learned_graph.node(f'learned_{idx}', label=label, **attrs)

        # Add edges for learned model
        for i in range(n_claims):
            for j in range(n_claims):
                if adj_matrix[i, j] == 1:
                    learned_graph.edge(f'learned_{i}', f'learned_{j}', color='#757575')

    # Render to file
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    # Save as PDF and PNG
    dot.render(str(output_path_obj), format='pdf', cleanup=True)
    dot.render(str(output_path_obj), format='png', cleanup=True)

    print(f"✓ Saved ADG comparison: {output_path_obj}.pdf and .png")


def create_individual_graphs(
    claims: List[Dict],
    adj_matrix: np.ndarray,
    hard_selection: Set[int],
    learned_selection: Set[int],
    output_dir: str,
    example_id: str = ""
):
    """
    Create individual graphs for hard and learned (stacked vertically is better for some cases).

    This creates separate files that can be arranged manually.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Hard baseline graph
    hard_dot = create_adg_graph(
        claims, adj_matrix, hard_selection,
        f'Hard Baseline (α=0.05) - Example {example_id}'
    )
    hard_output = output_dir_path / f'adg_ex{example_id}_hard'
    hard_dot.render(str(hard_output), format='pdf', cleanup=True)
    hard_dot.render(str(hard_output), format='png', cleanup=True)
    print(f"✓ Saved: {hard_output}.pdf and .png")

    # Learned model graph
    learned_dot = create_adg_graph(
        claims, adj_matrix, learned_selection,
        f'Learned Model (α=0.05) - Example {example_id}'
    )
    learned_output = output_dir_path / f'adg_ex{example_id}_learned'
    learned_dot.render(str(learned_output), format='pdf', cleanup=True)
    learned_dot.render(str(learned_output), format='png', cleanup=True)
    print(f"✓ Saved: {learned_output}.pdf and .png")


def create_gold_solution_graph(
    claims: List[Dict],
    adj_matrix: np.ndarray,
    output_path: str,
    example_id: str = ""
):
    """
    Create a graph showing the gold solution (all claims are TRUE and included).

    Useful for Example 98 to show what the proper reasoning chain should look like.
    """
    # All claims are included (gold solution)
    all_indices = set(range(len(claims)))

    dot = create_adg_graph(
        claims, adj_matrix, all_indices,
        f'Gold Solution - Example {example_id}'
    )

    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    dot.render(str(output_path_obj), format='pdf', cleanup=True)
    dot.render(str(output_path_obj), format='png', cleanup=True)

    print(f"✓ Saved gold solution: {output_path_obj}.pdf and .png")


if __name__ == "__main__":
    # Test with a simple example
    test_claims = [
        {'subclaim': 'First premise: x = 2', 'label': True},
        {'subclaim': 'Second premise: y = 3', 'label': True},
        {'subclaim': 'Therefore x + y = 5', 'label': True},
        {'subclaim': 'Wrong conclusion: x * y = 8', 'label': False}
    ]

    # Simple DAG: 0 -> 2, 1 -> 2, 2 -> 3
    test_adj = np.array([
        [0, 0, 1, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])

    test_hard_sel = {0, 1, 2}  # Excludes false claim
    test_learned_sel = {0, 1, 2}  # Also excludes false claim

    create_side_by_side_comparison(
        test_claims, test_adj, test_hard_sel, test_learned_sel,
        'test_output/adg_test', example_id='TEST'
    )
