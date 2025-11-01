"""
Create computational graph visualizations for gradient flow analysis.

This generates publication-ready diagrams showing the DCF pipeline.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
import json


def create_calibration_graph(output_path: Path, gradient_data: dict = None):
    """
    Create calibration stage computational graph.

    Shows: π_θ → nonconformity scores → soft_quantile → τ_soft → L_cal
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(5, 9.5, 'Calibration Stage: Gradient Flow Through Soft Operations',
            ha='center', fontsize=18, fontweight='bold')

    # Node positions (x, y)
    nodes = {
        'π_θ': (1, 5),
        'scores': (2.5, 5),
        'soft_sort': (4, 5),
        'τ_soft': (5.5, 5),
        'L_cal': (7, 5)
    }

    # Node colors (green = has gradient)
    colors = {
        'π_θ': '#90EE90',
        'scores': '#90EE90',
        'soft_sort': '#90EE90',
        'τ_soft': '#90EE90',
        'L_cal': '#90EE90'
    }

    # Draw nodes
    for name, (x, y) in nodes.items():
        box = FancyBboxPatch(
            (x - 0.45, y - 0.35), 0.9, 0.7,
            boxstyle="round,pad=0.1",
            facecolor=colors[name],
            edgecolor='black',
            linewidth=2.5
        )
        ax.add_patch(box)

        # Node label
        ax.text(x, y + 0.1, name, ha='center', va='center',
                fontsize=14, fontweight='bold')

        # Add shape info
        if name == 'π_θ':
            ax.text(x, y - 0.15, '[n, m]', ha='center', va='center',
                    fontsize=10, style='italic', color='#333333')
        elif name == 'scores':
            ax.text(x, y - 0.15, '[n, m]', ha='center', va='center',
                    fontsize=10, style='italic', color='#333333')
        elif name == 'τ_soft':
            ax.text(x, y - 0.15, 'scalar', ha='center', va='center',
                    fontsize=10, style='italic', color='#333333')

    # Forward arrows with operations
    forward_arrows = [
        ('π_θ', 'scores', 'nonconformity\nscores'),
        ('scores', 'soft_sort', 'differentiable\nsorting'),
        ('soft_sort', 'τ_soft', 'select\nquantile'),
        ('τ_soft', 'L_cal', '(τ - τ*)²')
    ]

    for src, dst, label in forward_arrows:
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        # Forward arrow
        arrow = FancyArrowPatch(
            (x1 + 0.45, y1), (x2 - 0.45, y2),
            arrowstyle='->', mutation_scale=25,
            linewidth=3, color='black'
        )
        ax.add_patch(arrow)

        # Operation label
        mid_x = (x1 + x2) / 2
        mid_y = y1 + 0.6
        ax.text(mid_x, mid_y, label, ha='center', va='center',
                fontsize=11, bbox=dict(boxstyle='round,pad=0.4',
                                       facecolor='white',
                                       edgecolor='gray',
                                       linewidth=1.5))

    # Backward arrows (gradient flow)
    for src, dst, _ in reversed(forward_arrows):
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        # Backward arrow below
        arrow = FancyArrowPatch(
            (x2 - 0.45, y2 - 0.5), (x1 + 0.45, y1 - 0.5),
            arrowstyle='->', mutation_scale=20,
            linewidth=2.5, color='red', linestyle='--', alpha=0.8
        )
        ax.add_patch(arrow)

    # Add gradient labels
    if gradient_data:
        grad_norm = gradient_data.get('gradient_norm', 0)
        ax.text(1, 4, f'∂L_cal/∂π_θ\n||·|| = {grad_norm:.2e}',
                ha='center', fontsize=12, fontweight='bold', color='red',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                         edgecolor='red', linewidth=2))

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#90EE90', edgecolor='black', linewidth=2,
                      label='Differentiable operation'),
        mpatches.FancyArrow(0, 0, 0.5, 0, width=0.1, color='black',
                           label='Forward pass'),
        mpatches.FancyArrow(0, 0, 0.5, 0, width=0.1, color='red',
                           linestyle='--', label='Gradient flow (∂L/∂)')
    ]
    ax.legend(handles=legend_elements, loc='lower center', ncol=3,
             fontsize=12, bbox_to_anchor=(0.5, -0.05), frameon=True)

    # Key insight box
    ax.text(8.5, 5, 'KEY INSIGHT:\nSoft quantile uses\ndifferentiable sorting,\nallowing gradients\nto flow back to π_θ',
            ha='center', va='center', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow',
                     edgecolor='orange', linewidth=2))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Created calibration graph: {output_path}")


def create_prediction_graph(output_path: Path, gradient_data: dict = None):
    """
    Create prediction stage computational graph.

    Shows: π_θ → scores → soft_keep → soft_argmax → ŷ_soft → L_pred
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(5.5, 9.5, 'Prediction Stage: Gradient Flow Through Soft Operations',
            ha='center', fontsize=18, fontweight='bold')

    # Node positions
    nodes = {
        'π_θ': (1, 5),
        'scores': (2.5, 5),
        'soft_keep': (4, 5),
        'soft_argmax': (5.5, 5),
        'ŷ_soft': (7, 5),
        'L_pred': (8.5, 5)
    }

    # Node colors
    colors = {
        'π_θ': '#90EE90',
        'scores': '#90EE90',
        'soft_keep': '#90EE90',
        'soft_argmax': '#90EE90',
        'ŷ_soft': '#90EE90',
        'L_pred': '#90EE90'
    }

    # Draw nodes
    for name, (x, y) in nodes.items():
        box = FancyBboxPatch(
            (x - 0.45, y - 0.35), 0.9, 0.7,
            boxstyle="round,pad=0.1",
            facecolor=colors[name],
            edgecolor='black',
            linewidth=2.5
        )
        ax.add_patch(box)

        # Node label
        ax.text(x, y + 0.1, name, ha='center', va='center',
                fontsize=14, fontweight='bold')

        # Add shape info
        if name == 'π_θ':
            ax.text(x, y - 0.15, '[n, m]', ha='center', va='center',
                    fontsize=10, style='italic', color='#333333')
        elif name in ['scores', 'soft_keep']:
            ax.text(x, y - 0.15, '[n, m]', ha='center', va='center',
                    fontsize=10, style='italic', color='#333333')
        elif name == 'ŷ_soft':
            ax.text(x, y - 0.15, '[n]', ha='center', va='center',
                    fontsize=10, style='italic', color='#333333')

    # Forward arrows
    forward_arrows = [
        ('π_θ', 'scores', 'nonconformity\nscores'),
        ('scores', 'soft_keep', 'σ((τ - s)/T_p)\nfilter'),
        ('soft_keep', 'soft_argmax', 'softmax(β·k)\nselect'),
        ('soft_argmax', 'ŷ_soft', 'weighted\nsum'),
        ('ŷ_soft', 'L_pred', 'BCE loss')
    ]

    for src, dst, label in forward_arrows:
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        # Forward arrow
        arrow = FancyArrowPatch(
            (x1 + 0.45, y1), (x2 - 0.45, y2),
            arrowstyle='->', mutation_scale=25,
            linewidth=3, color='black'
        )
        ax.add_patch(arrow)

        # Operation label
        mid_x = (x1 + x2) / 2
        mid_y = y1 + 0.6
        ax.text(mid_x, mid_y, label, ha='center', va='center',
                fontsize=10, bbox=dict(boxstyle='round,pad=0.4',
                                       facecolor='white',
                                       edgecolor='gray',
                                       linewidth=1.5))

    # Backward arrows
    for src, dst, _ in reversed(forward_arrows):
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        arrow = FancyArrowPatch(
            (x2 - 0.45, y2 - 0.5), (x1 + 0.45, y1 - 0.5),
            arrowstyle='->', mutation_scale=20,
            linewidth=2.5, color='red', linestyle='--', alpha=0.8
        )
        ax.add_patch(arrow)

    # Add gradient labels
    if gradient_data:
        grad_norm = gradient_data.get('gradient_norm', 0)
        ax.text(1, 4, f'∂L_pred/∂π_θ\n||·|| = {grad_norm:.2e}',
                ha='center', fontsize=12, fontweight='bold', color='red',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                         edgecolor='red', linewidth=2))

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#90EE90', edgecolor='black', linewidth=2,
                      label='Differentiable operation'),
        mpatches.FancyArrow(0, 0, 0.5, 0, width=0.1, color='black',
                           label='Forward pass'),
        mpatches.FancyArrow(0, 0, 0.5, 0, width=0.1, color='red',
                           linestyle='--', label='Gradient flow (∂L/∂)')
    ]
    ax.legend(handles=legend_elements, loc='lower center', ncol=3,
             fontsize=12, bbox_to_anchor=(0.5, -0.05), frameon=True)

    # Key insight box
    ax.text(10, 5, 'KEY INSIGHT:\nSigmoid (soft keep) and\nsoftmax (soft argmax)\nare smooth operations,\nallowing gradients to\nflow back to π_θ',
            ha='center', va='center', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow',
                     edgecolor='orange', linewidth=2))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Created prediction graph: {output_path}")


def create_full_pipeline_diagram(output_path: Path):
    """
    Create comprehensive diagram showing both stages.
    """
    fig, ax = plt.subplots(figsize=(18, 12))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(6, 11.5, 'Differentiable Conformal Factuality: Full Pipeline',
            ha='center', fontsize=20, fontweight='bold')

    # CALIBRATION (top half)
    ax.text(6, 10, 'CALIBRATION STAGE', ha='center', fontsize=16,
            fontweight='bold', bbox=dict(boxstyle='round,pad=0.3',
                                        facecolor='lightblue',
                                        edgecolor='black', linewidth=2))

    cal_nodes = [
        (1, 8.5, 'π_θ', '[n, m]'),
        (3, 8.5, 'scores', '[n×m]'),
        (5, 8.5, 'soft_quantile', 'differentiable'),
        (7, 8.5, 'τ_soft', 'scalar'),
        (9, 8.5, 'L_cal', 'loss')
    ]

    for x, y, name, info in cal_nodes:
        box = FancyBboxPatch((x - 0.4, y - 0.3), 0.8, 0.6,
                            boxstyle="round,pad=0.08",
                            facecolor='lightgreen', edgecolor='black',
                            linewidth=2)
        ax.add_patch(box)
        ax.text(x, y + 0.05, name, ha='center', va='center',
                fontsize=12, fontweight='bold')
        ax.text(x, y - 0.15, info, ha='center', va='center',
                fontsize=9, style='italic')

    # Calibration arrows
    cal_arrow_pairs = [(1, 3), (3, 5), (5, 7), (7, 9)]
    for x1, x2 in cal_arrow_pairs:
        # Forward
        arrow = FancyArrowPatch((x1 + 0.4, 8.5), (x2 - 0.4, 8.5),
                               arrowstyle='->', mutation_scale=20,
                               linewidth=2.5, color='black')
        ax.add_patch(arrow)
        # Backward
        arrow_back = FancyArrowPatch((x2 - 0.4, 8.2), (x1 + 0.4, 8.2),
                                    arrowstyle='->', mutation_scale=15,
                                    linewidth=2, color='red',
                                    linestyle='--', alpha=0.7)
        ax.add_patch(arrow_back)

    # PREDICTION (bottom half)
    ax.text(6, 6.5, 'PREDICTION STAGE', ha='center', fontsize=16,
            fontweight='bold', bbox=dict(boxstyle='round,pad=0.3',
                                        facecolor='lightcoral',
                                        edgecolor='black', linewidth=2))

    pred_nodes = [
        (1, 5, 'π_θ', '[n, m]'),
        (2.5, 5, 'scores', '[n×m]'),
        (4, 5, 'soft_keep', 'sigmoid'),
        (5.5, 5, 'soft_argmax', 'softmax'),
        (7, 5, 'ŷ_soft', '[n]'),
        (8.5, 5, 'L_pred', 'BCE')
    ]

    for x, y, name, info in pred_nodes:
        box = FancyBboxPatch((x - 0.35, y - 0.25), 0.7, 0.5,
                            boxstyle="round,pad=0.06",
                            facecolor='lightyellow', edgecolor='black',
                            linewidth=2)
        ax.add_patch(box)
        ax.text(x, y + 0.05, name, ha='center', va='center',
                fontsize=11, fontweight='bold')
        ax.text(x, y - 0.13, info, ha='center', va='center',
                fontsize=8, style='italic')

    # Prediction arrows
    pred_arrow_pairs = [(1, 2.5), (2.5, 4), (4, 5.5), (5.5, 7), (7, 8.5)]
    for x1, x2 in pred_arrow_pairs:
        # Forward
        arrow = FancyArrowPatch((x1 + 0.35, 5), (x2 - 0.35, 5),
                               arrowstyle='->', mutation_scale=18,
                               linewidth=2.5, color='black')
        ax.add_patch(arrow)
        # Backward
        arrow_back = FancyArrowPatch((x2 - 0.35, 4.7), (x1 + 0.35, 4.7),
                                    arrowstyle='->', mutation_scale=13,
                                    linewidth=2, color='red',
                                    linestyle='--', alpha=0.7)
        ax.add_patch(arrow_back)

    # Connection between stages (τ flows from calibration to prediction)
    conn_arrow = FancyArrowPatch((7, 8.2), (4, 5.3),
                                arrowstyle='->', mutation_scale=25,
                                linewidth=4, color='blue', linestyle=':')
    ax.add_patch(conn_arrow)
    ax.text(5.5, 6.8, 'τ (calibrated\nthreshold)', ha='center',
            fontsize=11, fontweight='bold', color='blue',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                     edgecolor='blue', linewidth=2))

    # Gradient annotations
    ax.text(10.5, 8.5, '∂L_cal/∂π_θ ≠ 0\n✓ Differentiable',
            ha='left', fontsize=11, fontweight='bold', color='red',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                     edgecolor='red', linewidth=1.5))
    ax.text(10.5, 5, '∂L_pred/∂π_θ ≠ 0\n✓ Differentiable',
            ha='left', fontsize=11, fontweight='bold', color='red',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                     edgecolor='red', linewidth=1.5))

    # Main result box
    ax.text(6, 2, 'RESULT: End-to-end differentiable pipeline\nEnables gradient-based optimization of π_θ',
            ha='center', fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='lightgreen',
                     edgecolor='darkgreen', linewidth=3))

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='lightgreen', edgecolor='black',
                      label='Calibration ops'),
        mpatches.Patch(facecolor='lightyellow', edgecolor='black',
                      label='Prediction ops'),
        mpatches.FancyArrow(0, 0, 0.5, 0, width=0.08, color='black',
                           label='Forward'),
        mpatches.FancyArrow(0, 0, 0.5, 0, width=0.08, color='red',
                           linestyle='--', label='Gradient (∂L/∂π_θ)')
    ]
    ax.legend(handles=legend_elements, loc='lower center', ncol=4,
             fontsize=11, bbox_to_anchor=(0.5, 0.02), frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Created full pipeline diagram: {output_path}")


def main():
    """Generate all computational graph visualizations."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate gradient flow visualizations")
    parser.add_argument('--output', type=str, default='results/gradient_analysis',
                       help='Output directory')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CREATING COMPUTATIONAL GRAPH VISUALIZATIONS")
    print("=" * 80)

    # Load gradient data if available
    cal_data = None
    pred_data = None

    cal_json = output_dir / "calibration" / "gradient_flow_proof.json"
    pred_json = output_dir / "prediction" / "gradient_flow_proof.json"

    if cal_json.exists():
        with open(cal_json) as f:
            cal_data = json.load(f)
            print(f"\n✓ Loaded calibration data: ||∂L/∂π|| = {cal_data['gradient_norm']:.2e}")

    if pred_json.exists():
        with open(pred_json) as f:
            pred_data = json.load(f)
            print(f"✓ Loaded prediction data: ||∂L/∂π|| = {pred_data['gradient_norm']:.2e}")

    print("\nGenerating visualizations...")

    # Create individual graphs
    create_calibration_graph(output_dir / "calibration_computational_graph.pdf", cal_data)
    create_prediction_graph(output_dir / "prediction_computational_graph.pdf", pred_data)

    # Create full pipeline
    create_full_pipeline_diagram(output_dir / "full_pipeline_diagram.pdf")

    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"✓ calibration_computational_graph.pdf")
    print(f"✓ prediction_computational_graph.pdf")
    print(f"✓ full_pipeline_diagram.pdf")
    print(f"\nAll saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
