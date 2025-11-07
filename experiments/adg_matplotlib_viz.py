"""
Generate ADG visualizations using matplotlib with manual positioning.
Mimics the React visualization style with proper graph layouts.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path
import matplotlib.patheffects as path_effects
from typing import List, Dict, Set, Tuple
from pathlib import Path as FilePath


def compute_hierarchical_layout(adj_matrix: np.ndarray,
                                claims: List[Dict]) -> Dict[int, Tuple[float, float]]:
    """
    Compute hierarchical layout positions for nodes based on graph structure.

    Returns:
        Dictionary mapping claim index to (x, y) position
    """
    n = len(claims)
    positions = {}

    # Alternative: Use topological sorting to assign depths
    in_degree = np.sum(adj_matrix, axis=0).copy()
    depth = np.zeros(n, dtype=int)

    # Sources start at depth 0
    queue = [i for i in range(n) if in_degree[i] == 0]
    for i in queue:
        depth[i] = 0

    # Process nodes in topological order
    processed_in_degree = in_degree.copy()
    while queue:
        node = queue.pop(0)
        # Find children
        for child in range(n):
            if adj_matrix[node, child] == 1:
                depth[child] = max(depth[child], depth[node] + 1)
                # Decrement in-degree and add to queue if ready
                processed_in_degree[child] -= 1
                if processed_in_degree[child] == 0:
                    queue.append(child)

    # Group nodes by depth
    depth_groups = {}
    for i in range(n):
        d = depth[i]
        if d not in depth_groups:
            depth_groups[d] = []
        depth_groups[d].append(i)

    # Assign positions with better spacing
    max_depth = max(depth_groups.keys()) if depth_groups else 0
    y_spacing = 150  # Increased vertical spacing

    # Calculate figure width based on max nodes at any level
    max_nodes_per_level = max(len(nodes) for nodes in depth_groups.values())
    figure_width = max(800, max_nodes_per_level * 300)  # Even more compact horizontal spacing

    for d, nodes in depth_groups.items():
        y = d * y_spacing + 80  # Start lower for better top margin
        # Spread nodes horizontally with more space
        n_nodes = len(nodes)

        if n_nodes == 1:
            x_positions = [figure_width / 2]
        else:
            # Distribute evenly across width with margins
            margin = 100
            available_width = figure_width - 2 * margin
            x_spacing = available_width / (n_nodes - 1) if n_nodes > 1 else 0
            x_positions = [margin + i * x_spacing for i in range(n_nodes)]

        for idx, node in enumerate(nodes):
            x = x_positions[idx]
            positions[node] = (x, y)

    return positions


def draw_straight_edge_with_bends(ax, x1, y1, x2, y2, is_included: bool, box_height: float = 70):
    """Draw edges with gentle curves between nodes."""
    # Always use grey for edges
    edge_color = '#999999'

    # Calculate offset to start/end at box boundaries
    start_y = y1 + box_height/2 + 5
    end_y = y2 - box_height/2 - 5

    # Use a small curve radius for a subtle bend
    # This helps avoid boxes while keeping edges clean
    curve_rad = 0.1 if abs(x1 - x2) > 50 else 0

    arrow = FancyArrowPatch(
        (x1, start_y), (x2, end_y),
        connectionstyle=f"arc3,rad={curve_rad}",
        arrowstyle='->',
        linewidth=2,
        color=edge_color,
        alpha=0.6,
        zorder=1
    )
    ax.add_patch(arrow)


def draw_node(ax, x, y, claim_idx: int, claim_text: str,
              is_true: bool, is_included: bool, risk_score: float,
              show_risk: bool = False, max_text_len: int = 80, fontsize: int = 13,
              is_example_190: bool = False):
    """Draw a single node with label and styling."""

    # Colors based on inclusion and correctness
    if is_included:
        if is_true:
            fill_color = '#bbf7d0'  # Light green
            border_color = '#16a34a'  # Dark green
        else:
            fill_color = '#fecaca'  # Light red
            border_color = '#dc2626'  # Dark red
        alpha = 1.0
        linewidth = 3
    else:
        fill_color = '#f3f4f6'  # Light gray
        border_color = '#000000'  # Black for filtered boxes
        alpha = 0.4
        linewidth = 2

    # Add claim text with proper wrapping first to calculate box size (no claim numbers)
    import textwrap
    label_text = claim_text

    # Calculate box width based on text length - adjust for Example 190
    # Use a multiplier that balances readability with spacing
    if is_example_190:
        box_width = max(260, min(len(claim_text) * 4.5, 600))  # Slightly narrower for Example 190
    else:
        box_width = max(240, min(len(claim_text) * 4.2, 580))  # Standard boxes

    # Calculate max characters per line based on box width and fontsize
    # Use conservative estimate to prevent overflow: fontsize pixels per character ratio
    # For Example 190 with larger font, be more conservative
    if is_example_190:
        pixels_per_char = fontsize * 0.65  # More conservative for larger font
    else:
        pixels_per_char = fontsize * 0.58  # Slightly more conservative than before
    chars_per_line = int((box_width - 60) / pixels_per_char)  # 60px padding for more margin

    # Wrap text to fit within box width
    wrapped_lines = textwrap.wrap(label_text, width=chars_per_line)
    wrapped_text = '\n'.join(wrapped_lines)

    # Adjust box height based on number of lines
    # Base height + line_height * (num_lines - 1)
    num_lines = len(wrapped_lines)
    line_height = fontsize + 2  # Line height scales with fontsize
    if is_example_190:
        box_height = max(50, 35 + line_height * num_lines)  # Even less tall for Example 190
    else:
        box_height = max(60, 45 + line_height * num_lines)  # Standard height

    # Draw rounded rectangle
    box = FancyBboxPatch(
        (x - box_width/2, y - box_height/2),
        box_width, box_height,
        boxstyle="round,pad=5",
        facecolor=fill_color,
        edgecolor=border_color,
        linewidth=linewidth,
        alpha=alpha,
        zorder=2
    )
    ax.add_patch(box)

    ax.text(
        x, y,
        wrapped_text,
        ha='center', va='center',
        fontsize=fontsize,  # Use parameter for flexibility
        fontweight='bold',  # Always bold
        multialignment='center',
        zorder=3
    )

    # Add checkmark or X for correctness - larger and more visible
    symbol = '✓' if is_true else '✗'
    symbol_color = '#16a34a' if is_true else '#dc2626'
    ax.text(
        x - box_width/2 + 15, y - box_height/2 + 12,
        symbol,
        ha='center', va='center',
        fontsize=21,  # Increased by 1
        fontweight='bold',
        color=symbol_color,
        alpha=1.0 if is_included else 0.5,
        zorder=3
    )


def create_adg_single_panel(claims: List[Dict],
                           adj_matrix: np.ndarray,
                           selection: Set[int],
                           positions: Dict[int, Tuple[float, float]],
                           ax,
                           title: str,
                           show_risk: bool = True,
                           fontsize: int = 13,
                           is_example_190: bool = False):
    """Create a single ADG panel."""

    # Draw edges first (so they're behind nodes)
    for i in range(len(claims)):
        for j in range(len(claims)):
            if adj_matrix[i, j] == 1:
                x1, y1 = positions[i]
                x2, y2 = positions[j]

                is_included = i in selection and j in selection

                # Draw edge with straight lines and bends
                draw_straight_edge_with_bends(ax, x1, y1, x2, y2, is_included, box_height=80)

    # Draw nodes
    for i, claim in enumerate(claims):
        x, y = positions[i]
        is_included = i in selection
        is_true = claim['label']
        risk_score = claim.get('frequency-score', 0.5)
        claim_text = claim['subclaim']

        draw_node(ax, x, y, i, claim_text, is_true, is_included,
                 risk_score, show_risk=False, fontsize=fontsize,
                 is_example_190=is_example_190)

    # Set title (removed for cleaner look in PDFs)
    # ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # Set axis properties - use dynamic width based on positions
    x_vals = [x for x, y in positions.values()]
    y_vals = [y for x, y in positions.values()]

    if x_vals and y_vals:
        x_min = min(x_vals) - 200  # Increased left margin to prevent cutoff
        x_max = max(x_vals) + 150
        y_min = min(y_vals) - 60
        y_max = max(y_vals) + 60
    else:
        x_min, x_max = 0, 800
        y_min, y_max = 0, 500

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    # Don't invert y-axis - depth 0 (sources) should be at top naturally
    ax.axis('off')


def create_side_by_side_comparison(claims: List[Dict],
                                   adj_matrix: np.ndarray,
                                   hard_selection: Set[int],
                                   learned_selection: Set[int],
                                   output_path: str,
                                   example_id: str = "",
                                   alpha: float = 0.05,
                                   question: str = "",
                                   gold_answer: str = ""):
    """Create side-by-side comparison of hard baseline vs learned model."""

    # Detect if this is Example 190 for different layout
    is_example_190 = str(example_id) == "190"

    # Compute layout
    positions = compute_hierarchical_layout(adj_matrix, claims)

    # Create figure with two panels - much larger overall
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(30, 16))
    # Don't add title - will be removed for cleaner look in PDFs

    # Choose font size based on example
    node_fontsize = 16 if is_example_190 else 14

    # Left panel: Hard Baseline
    create_adg_single_panel(
        claims, adj_matrix, hard_selection, positions, ax1,
        f'Hard Baseline ({len(hard_selection)}/{len(claims)} claims)',
        show_risk=True,
        fontsize=node_fontsize,
        is_example_190=is_example_190
    )

    # Right panel: Learned Model
    create_adg_single_panel(
        claims, adj_matrix, learned_selection, positions, ax2,
        f'Learned Model ({len(learned_selection)}/{len(claims)} claims)',
        show_risk=True,
        fontsize=node_fontsize,
        is_example_190=is_example_190
    )

    # Add legend for claim status
    legend_elements = [
        mpatches.Patch(facecolor='#bbf7d0', edgecolor='#16a34a',
                      linewidth=2, label='Included & TRUE', alpha=1.0),
        mpatches.Patch(facecolor='#fecaca', edgecolor='#dc2626',
                      linewidth=2, label='Included & FALSE', alpha=1.0),
        mpatches.Patch(facecolor='#f3f4f6', edgecolor='#000000',
                      linewidth=2, label='Filtered', alpha=1.0)
    ]

    # Add legend for correctness symbols with larger size and solid backgrounds
    from matplotlib.lines import Line2D
    symbol_elements = [
        Line2D([0], [0], marker='$✓$', color='w', markerfacecolor='#16a34a',
               markersize=20, label='Correct claim', alpha=1.0,
               markeredgecolor='#16a34a', markeredgewidth=0),  # Solid symbol, no edge
        Line2D([0], [0], marker='$✗$', color='w', markerfacecolor='#dc2626',
               markersize=20, label='Incorrect claim', alpha=1.0,
               markeredgecolor='#dc2626', markeredgewidth=0)  # Solid symbol, no edge
    ]

    # Position legends differently for Example 190
    if is_example_190:
        # Top right corner for Example 190 with larger fonts
        legend1 = fig.legend(handles=legend_elements, loc='upper right',
                            bbox_to_anchor=(0.98, 0.95), ncol=1, fontsize=19,
                            frameon=True, title='Claim Status', title_fontsize=20,
                            framealpha=1.0)
        legend2 = fig.legend(handles=symbol_elements, loc='upper right',
                            bbox_to_anchor=(0.98, 0.82), ncol=1, fontsize=19,
                            frameon=True, title='Correctness', title_fontsize=20,
                            framealpha=1.0)
    else:
        # Bottom right corner for other examples
        legend1 = fig.legend(handles=legend_elements, loc='lower right',
                            bbox_to_anchor=(0.98, 0.18), ncol=1, fontsize=17,
                            frameon=True, title='Claim Status', title_fontsize=18,
                            framealpha=1.0)
        legend2 = fig.legend(handles=symbol_elements, loc='lower right',
                            bbox_to_anchor=(0.98, 0.05), ncol=1, fontsize=17,
                            frameon=True, title='Correctness', title_fontsize=18,
                            framealpha=1.0)
    fig.add_artist(legend1)  # Add back first legend since second one replaces it

    # Add question and solution with position based on example
    if question or gold_answer:
        import textwrap

        # Create text box with better formatting
        text_parts = []

        # Use standard width now that ADG boxes are fixed
        wrap_width = 65

        if question:
            # Add question with bold header - no extra space
            wrapped_q = textwrap.fill(question, width=wrap_width, break_long_words=False)
            text_parts.append(r"$\mathbf{Question}$" + f"\n{wrapped_q}")
        if gold_answer:
            # Add solution with bold header - no extra space
            wrapped_a = textwrap.fill(gold_answer, width=wrap_width, break_long_words=False)
            text_parts.append(r"$\mathbf{Solution}$" + f"\n{wrapped_a}")

        full_text = '\n\n'.join(text_parts)

        # Position text box differently for Example 190
        if is_example_190:
            # Top middle for Example 190 with more padding from top
            fig.text(0.5, 0.93, full_text,
                    ha='center', va='top',
                    fontsize=21,  # Increased by 1
                    bbox=dict(boxstyle='round,pad=2.0', facecolor='#dbeafe',
                             edgecolor='#3b82f6', linewidth=1.5, alpha=0.85),
                    wrap=True,
                    linespacing=1.7)
        else:
            # Bottom middle for other examples
            fig.text(0.5, 0.05, full_text,
                    ha='center', va='bottom',
                    fontsize=17,  # Increased by 1
                    bbox=dict(boxstyle='round,pad=1.8', facecolor='#dbeafe',
                             edgecolor='#3b82f6', linewidth=1.5, alpha=0.85),
                    wrap=True,
                    linespacing=1.7)

    plt.tight_layout()

    # Save
    output_path_obj = FilePath(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(f"{output_path}.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}.pdf", bbox_inches='tight')
    plt.close()

    print(f"✓ Saved ADG comparison: {output_path}.png and .pdf")


def create_individual_graphs(claims: List[Dict],
                            adj_matrix: np.ndarray,
                            hard_selection: Set[int],
                            learned_selection: Set[int],
                            output_dir: str,
                            example_id: str = "",
                            alpha: float = 0.05):
    """Create individual graphs for hard and learned separately."""

    positions = compute_hierarchical_layout(adj_matrix, claims)
    output_dir_path = FilePath(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Hard baseline - larger figure
    fig, ax = plt.subplots(1, 1, figsize=(18, 14))
    create_adg_single_panel(
        claims, adj_matrix, hard_selection, positions, ax,
        f'Hard Baseline - Example {example_id} (α={alpha})',
        show_risk=True
    )

    hard_output = output_dir_path / f'adg_ex{example_id}_hard'
    plt.savefig(f"{hard_output}.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{hard_output}.pdf", bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {hard_output}.png and .pdf")

    # Learned model - larger figure
    fig, ax = plt.subplots(1, 1, figsize=(18, 14))
    create_adg_single_panel(
        claims, adj_matrix, learned_selection, positions, ax,
        f'Learned Model - Example {example_id} (α={alpha})',
        show_risk=True
    )

    learned_output = output_dir_path / f'adg_ex{example_id}_learned'
    plt.savefig(f"{learned_output}.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{learned_output}.pdf", bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {learned_output}.png and .pdf")


if __name__ == "__main__":
    # Test with simple example
    test_claims = [
        {'subclaim': 'Setup', 'label': True},
        {'subclaim': 'First step', 'label': True},
        {'subclaim': 'Given fact', 'label': True},
        {'subclaim': 'Combine B+C', 'label': True},
        {'subclaim': 'Simplify', 'label': True},
        {'subclaim': 'False claim', 'label': False},
        {'subclaim': 'Conclusion', 'label': True},
    ]

    # Add frequency scores
    for i, claim in enumerate(test_claims):
        claim['frequency-score'] = [0.10, 0.15, 0.25, 0.12, 0.20, 0.80, 0.15][i]

    # Adjacency matrix
    test_adj = np.array([
        [0, 1, 1, 0, 0, 0, 0],  # A -> B, C
        [0, 0, 0, 1, 0, 0, 0],  # B -> D
        [0, 0, 0, 1, 0, 0, 0],  # C -> D
        [0, 0, 0, 0, 1, 0, 0],  # D -> E
        [0, 0, 0, 0, 0, 1, 1],  # E -> F, G
        [0, 0, 0, 0, 0, 0, 0],  # F (leaf)
        [0, 0, 0, 0, 0, 0, 0],  # G (leaf)
    ])

    # Test selections
    hard_sel = {0, 1, 2, 3, 4, 5, 6}  # All nodes
    learned_sel = {0, 1, 2, 3, 4, 6}  # Excludes F (false claim)

    output_dir = FilePath('test_output/matplotlib')
    output_dir.mkdir(parents=True, exist_ok=True)

    create_side_by_side_comparison(
        test_claims, test_adj, hard_sel, learned_sel,
        str(output_dir / 'adg_test'),
        example_id='test'
    )

    print("✓ Test visualization completed!")
