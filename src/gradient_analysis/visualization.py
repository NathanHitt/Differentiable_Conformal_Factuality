"""
Computational graph visualization for DCF pipeline.

Creates publication-ready diagrams showing:
1. Forward pass: π_θ → operations → loss
2. Backward pass: gradient flow arrows
3. Gradient magnitudes at each stage
"""

import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def visualize_computational_graph(
    gradient_flow: Dict[str, Dict],
    output_path: Path,
    stage: str = "Calibration"
):
    """
    Create a visual diagram of the computational graph with gradient flow.

    Args:
        gradient_flow: Gradient flow data from GradientFlowTracer
        output_path: Path to save figure
        stage: "Calibration" or "Prediction"
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    if stage == "Calibration":
        _plot_calibration_graph(ax, gradient_flow)
    else:
        _plot_prediction_graph(ax, gradient_flow)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved computational graph: {output_path}")


def _plot_calibration_graph(ax, gradient_flow: Dict[str, Dict]):
    """
    Plot calibration stage: π_θ → scores → τ_soft → L_cal
    """
    # Node positions (x, y)
    nodes = {
        'pi_theta': (1, 5),
        'scores': (3.5, 5),
        'tau_soft': (6, 5),
        'loss_cal': (8.5, 5)
    }

    # Forward pass labels
    operations = {
        ('pi_theta', 'scores'): 'nonconformity\nscores',
        ('scores', 'tau_soft'): 'soft_quantile\n(differentiable)',
        ('tau_soft', 'loss_cal'): '(τ - τ*)²'
    }

    # Draw nodes
    for name, (x, y) in nodes.items():
        # Get gradient info
        grad_data = gradient_flow.get(name)
        if grad_data and grad_data['norm_mean'] > 1e-6:
            color = '#90EE90'  # Light green - has gradient
            grad_text = f"||∂L/∂|| = {grad_data['norm_mean']:.2e}"
        else:
            color = '#FFB6C6'  # Light red - no gradient
            grad_text = "No gradient"

        # Node box
        box = FancyBboxPatch(
            (x - 0.4, y - 0.3), 0.8, 0.6,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor='black',
            linewidth=2
        )
        ax.add_patch(box)

        # Node label
        display_name = name.replace('_', ' ')
        ax.text(x, y + 0.1, display_name, ha='center', va='center',
                fontsize=11, fontweight='bold')

        # Gradient magnitude below
        ax.text(x, y - 0.15, grad_text, ha='center', va='center',
                fontsize=8, style='italic', color='#333333')

    # Draw forward arrows
    for (src, dst), label in operations.items():
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        # Forward arrow (black)
        arrow = FancyArrowPatch(
            (x1 + 0.4, y1), (x2 - 0.4, y2),
            arrowstyle='->', mutation_scale=20,
            linewidth=2, color='black'
        )
        ax.add_patch(arrow)

        # Operation label
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x, mid_y + 0.4, label, ha='center', va='bottom',
                fontsize=9, bbox=dict(boxstyle='round', facecolor='white',
                                     edgecolor='gray', alpha=0.8))

    # Draw backward arrows (gradient flow)
    for (src, dst) in list(operations.keys())[::-1]:
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        # Backward arrow (red, dashed)
        arrow = FancyArrowPatch(
            (x2 - 0.4, y2 - 0.4), (x1 + 0.4, y1 - 0.4),
            arrowstyle='->', mutation_scale=15,
            linewidth=1.5, color='red', linestyle='--', alpha=0.7
        )
        ax.add_patch(arrow)

    # Title
    ax.text(5, 9, 'Calibration Stage: Gradient Flow Analysis',
            ha='center', fontsize=16, fontweight='bold')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#90EE90', edgecolor='black', label='Has gradient'),
        mpatches.Patch(facecolor='#FFB6C6', edgecolor='black', label='No gradient'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.3, color='black', label='Forward pass'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.3, color='red', linestyle='--', label='Backward pass (∂L)')
    ]
    ax.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=9,
              bbox_to_anchor=(0.5, -0.05))


def _plot_prediction_graph(ax, gradient_flow: Dict[str, Dict]):
    """
    Plot prediction stage: π_θ → scores → ŷ_soft → L_pred
    """
    # Node positions
    nodes = {
        'pi_theta': (1, 5),
        'scores': (3.5, 5),
        'y_soft': (6, 5),
        'loss_pred': (8.5, 5)
    }

    # Forward pass labels
    operations = {
        ('pi_theta', 'scores'): 'nonconformity\nscores',
        ('scores', 'y_soft'): 'soft_predict\n(diff. selection)',
        ('y_soft', 'loss_pred'): 'BCE loss'
    }

    # Draw nodes
    for name, (x, y) in nodes.items():
        # Get gradient info
        grad_data = gradient_flow.get(name)
        if grad_data and grad_data['norm_mean'] > 1e-6:
            color = '#90EE90'  # Light green
            grad_text = f"||∂L/∂|| = {grad_data['norm_mean']:.2e}"
        else:
            color = '#FFB6C6'  # Light red
            grad_text = "No gradient"

        # Node box
        box = FancyBboxPatch(
            (x - 0.4, y - 0.3), 0.8, 0.6,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor='black',
            linewidth=2
        )
        ax.add_patch(box)

        # Node label
        display_name = name.replace('_', ' ')
        ax.text(x, y + 0.1, display_name, ha='center', va='center',
                fontsize=11, fontweight='bold')

        # Gradient magnitude
        ax.text(x, y - 0.15, grad_text, ha='center', va='center',
                fontsize=8, style='italic', color='#333333')

    # Draw forward arrows
    for (src, dst), label in operations.items():
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        # Forward arrow
        arrow = FancyArrowPatch(
            (x1 + 0.4, y1), (x2 - 0.4, y2),
            arrowstyle='->', mutation_scale=20,
            linewidth=2, color='black'
        )
        ax.add_patch(arrow)

        # Operation label
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x, mid_y + 0.4, label, ha='center', va='bottom',
                fontsize=9, bbox=dict(boxstyle='round', facecolor='white',
                                     edgecolor='gray', alpha=0.8))

    # Draw backward arrows
    for (src, dst) in list(operations.keys())[::-1]:
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]

        # Backward arrow (red, dashed)
        arrow = FancyArrowPatch(
            (x2 - 0.4, y2 - 0.4), (x1 + 0.4, y1 - 0.4),
            arrowstyle='->', mutation_scale=15,
            linewidth=1.5, color='red', linestyle='--', alpha=0.7
        )
        ax.add_patch(arrow)

    # Title
    ax.text(5, 9, 'Prediction Stage: Gradient Flow Analysis',
            ha='center', fontsize=16, fontweight='bold')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#90EE90', edgecolor='black', label='Has gradient'),
        mpatches.Patch(facecolor='#FFB6C6', edgecolor='black', label='No gradient'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.3, color='black', label='Forward pass'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.3, color='red', linestyle='--', label='Backward pass (∂L)')
    ]
    ax.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=9,
              bbox_to_anchor=(0.5, -0.05))


def plot_gradient_magnitude_flow(
    gradient_flow: Dict[str, Dict],
    output_path: Path,
    stage: str = "Calibration"
):
    """
    Create a bar chart showing gradient magnitudes at each stage.

    Args:
        gradient_flow: Gradient flow data
        output_path: Output path for figure
        stage: Stage name
    """
    # Extract data
    stages = []
    norms = []
    errors = []

    for name, data in gradient_flow.items():
        if data is not None:
            stages.append(name.replace('_', ' '))
            norms.append(data['norm_mean'])
            errors.append(data['norm_std'])

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    # Bar chart
    x = np.arange(len(stages))
    bars = ax.bar(x, norms, yerr=errors, capsize=5,
                  color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.5)

    # Styling
    ax.set_ylabel('Gradient Norm ||∂L/∂||', fontsize=12, fontweight='bold')
    ax.set_xlabel('Pipeline Stage', fontsize=12, fontweight='bold')
    ax.set_title(f'{stage}: Gradient Magnitude Flow', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=15, ha='right')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y')

    # Add threshold line
    ax.axhline(y=1e-6, color='red', linestyle='--', linewidth=2,
               label='Differentiability threshold', alpha=0.7)
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved gradient magnitude plot: {output_path}")


def create_full_pipeline_diagram(output_path: Path):
    """
    Create a comprehensive diagram showing the full DCF pipeline
    with both calibration and prediction stages.
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(6, 9.5, 'Differentiable Conformal Factuality: Full Pipeline',
            ha='center', fontsize=18, fontweight='bold')

    # Calibration stage (top)
    ax.text(6, 8, 'CALIBRATION STAGE', ha='center', fontsize=14,
            fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightblue',
                                        edgecolor='black', linewidth=2))

    cal_nodes = {
        'π_θ (cal)': (1, 6.5),
        'scores (cal)': (3, 6.5),
        'soft_quantile': (5, 6.5),
        'τ_soft': (7, 6.5),
        'L_cal': (9, 6.5)
    }

    for name, (x, y) in cal_nodes.items():
        box = FancyBboxPatch((x - 0.35, y - 0.25), 0.7, 0.5,
                            boxstyle="round,pad=0.05",
                            facecolor='lightgreen', edgecolor='black', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=9, fontweight='bold')

    # Calibration arrows
    cal_arrows = [
        ((1, 6.5), (3, 6.5), 'scores'),
        ((3, 6.5), (5, 6.5), 'vectorized\nmedian'),
        ((5, 6.5), (7, 6.5), 'τ'),
        ((7, 6.5), (9, 6.5), '(τ - τ*)²')
    ]

    for (x1, y1), (x2, y2), label in cal_arrows:
        arrow = FancyArrowPatch((x1 + 0.35, y1), (x2 - 0.35, y2),
                               arrowstyle='->', mutation_scale=15,
                               linewidth=2, color='black')
        ax.add_patch(arrow)
        ax.text((x1 + x2) / 2, y1 + 0.35, label, ha='center', fontsize=7,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # Prediction stage (bottom)
    ax.text(6, 4.5, 'PREDICTION STAGE', ha='center', fontsize=14,
            fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightcoral',
                                        edgecolor='black', linewidth=2))

    pred_nodes = {
        'π_θ (pred)': (1, 3),
        'scores (pred)': (3, 3),
        'soft_select': (5, 3),
        'ŷ_soft': (7, 3),
        'L_pred': (9, 3)
    }

    for name, (x, y) in pred_nodes.items():
        box = FancyBboxPatch((x - 0.35, y - 0.25), 0.7, 0.5,
                            boxstyle="round,pad=0.05",
                            facecolor='lightyellow', edgecolor='black', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=9, fontweight='bold')

    # Prediction arrows
    pred_arrows = [
        ((1, 3), (3, 3), 'scores'),
        ((3, 3), (5, 3), 'soft keep +\nsoft argmax'),
        ((5, 3), (7, 3), 'predictions'),
        ((7, 3), (9, 3), 'BCE')
    ]

    for (x1, y1), (x2, y2), label in pred_arrows:
        arrow = FancyArrowPatch((x1 + 0.35, y1), (x2 - 0.35, y2),
                               arrowstyle='->', mutation_scale=15,
                               linewidth=2, color='black')
        ax.add_patch(arrow)
        ax.text((x1 + x2) / 2, y1 + 0.35, label, ha='center', fontsize=7,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # Connection between stages
    arrow = FancyArrowPatch((7, 6.2), (5, 3.3),
                           arrowstyle='->', mutation_scale=20,
                           linewidth=3, color='blue', linestyle='--')
    ax.add_patch(arrow)
    ax.text(6.5, 4.8, 'τ (calibrated)', ha='center', fontsize=10,
            fontweight='bold', color='blue',
            bbox=dict(boxstyle='round', facecolor='white', edgecolor='blue',
                     linewidth=2))

    # Gradient flow annotations
    ax.text(10.5, 6.5, '∂L_cal/∂π_θ', ha='left', fontsize=11,
            fontweight='bold', color='red',
            bbox=dict(boxstyle='round', facecolor='white', edgecolor='red'))
    ax.text(10.5, 3, '∂L_pred/∂π_θ', ha='left', fontsize=11,
            fontweight='bold', color='red',
            bbox=dict(boxstyle='round', facecolor='white', edgecolor='red'))

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='lightgreen', edgecolor='black', label='Calibration ops'),
        mpatches.Patch(facecolor='lightyellow', edgecolor='black', label='Prediction ops'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.2, color='black', label='Forward'),
        mpatches.FancyArrow(0, 0, 1, 0, width=0.2, color='red', label='Gradient (∂L/∂π_θ)')
    ]
    ax.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=10,
              bbox_to_anchor=(0.5, 0))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved full pipeline diagram: {output_path}")
