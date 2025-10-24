#!/usr/bin/env python3
"""
Prediction Validation Analysis for ICML 2025

Compares three prediction methods at α=0.05:
1. Hard baseline with hard-calibrated threshold
2. Soft with soft-calibrated threshold (β=100)
3. Soft with hard-calibrated threshold (cross-validation)

Outputs: Three confusion matrices showing coverage and precision.
"""

import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, List, Tuple
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Import dataset and functions
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.differentiable_conformal_factuality import (
    compute_risk, soft_keep, ancestor_coherence
)
from src.hard_conformal_factuality.non_conformity import r_score as hard_r_score


# ============================================================================
# Quantile Functions
# ============================================================================

def hard_quantile(tau_values: np.ndarray, alpha: float) -> float:
    """
    Hard quantile (discrete) - same as calibration validation.

    Negates to convert risk → nonconformity.
    """
    n = len(tau_values)
    negated = -tau_values  # Risk to nonconformity
    sorted_scores = np.sort(negated)
    q_idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
    q_idx = max(0, min(n - 1, q_idx))
    return float(-sorted_scores[q_idx])  # Return to original scale


class SoftQuantileEstimator:
    """Soft quantile using high beta (mimics hard quantile)."""

    def __init__(self, beta: float = 100.0):
        self.beta = beta

    def compute_quantile(self, tau_values: np.ndarray, alpha: float) -> float:
        """Compute soft quantile with high beta."""
        n = len(tau_values)

        # Negate to convert risk → nonconformity (same as hard)
        negated_taus = -tau_values
        tau_tensor = torch.tensor(negated_taus, dtype=torch.float32)

        # Soft sorting
        k_values = torch.arange(1, n + 1, dtype=torch.float32)
        tau_expanded = tau_tensor.unsqueeze(0)  # [1, n]
        k_expanded = k_values.unsqueeze(1)      # [n, 1]

        diff = tau_expanded - k_expanded  # [n, n]
        weights = torch.softmax(self.beta * diff, dim=1)  # [n, n]
        soft_sorted = weights @ tau_tensor  # [n]

        # Quantile index
        q_continuous = (n + 1) * (1 - alpha)
        q_idx_low = max(0, int(np.floor(q_continuous)) - 1)
        q_idx_high = min(n - 1, int(np.ceil(q_continuous)) - 1)

        if q_idx_low == q_idx_high:
            soft_quantile_negated = soft_sorted[q_idx_low].item()
        else:
            frac = q_continuous - np.floor(q_continuous)
            soft_quantile_negated = (1 - frac) * soft_sorted[q_idx_low].item() + \
                                   frac * soft_sorted[q_idx_high].item()

        # Return to original scale (negate back)
        return float(-soft_quantile_negated)


# ============================================================================
# Prediction Functions
# ============================================================================

def hard_predict(dataset: Reasoning_Graph_Dataset, indices: List[int],
                 tau_hard: float, beta_mix: float, noise: float) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Hard baseline prediction: binary sets where risk <= tau_hard.

    Returns:
        predictions: List of binary arrays [n] (1 = keep, 0 = reject)
        risks: List of risk arrays [n] for analysis
    """
    predictions = []
    all_risks = []

    for idx in indices:
        question = dataset.raw_data['data'][idx]

        # Compute risk for this example (using hard baseline)
        risk = hard_r_score(
            question=question,
            noise=noise,
            method="simult",
            anno_type="graph",
            score_type="frequency-score",
            combine_w_graph_features=False,
            beta=beta_mix,
            mix_val=0,
            debug=False
        )

        # For multi-node graphs, we need per-node risks
        # The hard_r_score returns overall risk, but we need per-node predictions
        # Extract node-level information
        adj_matrix = np.array(question['adj_matrix'])
        n_nodes = len(adj_matrix)

        # Get per-node scores (frequency-score)
        scores = np.array([node.get('frequency-score', 0.0) for node in question['subclaim']])

        # Compute per-node risks (simplified - using same logic as hard_r_score)
        # For now, threshold based on individual node risk
        node_risks = scores  # Placeholder - actual computation more complex

        # Binary prediction: keep if risk <= tau_hard
        binary_pred = (node_risks <= tau_hard).astype(float)

        predictions.append(binary_pred)
        all_risks.append(node_risks)

    return predictions, all_risks


def soft_predict_with_tau(dataset: Reasoning_Graph_Dataset, indices: List[int],
                          tau: float, temp: float, beta_mix: float,
                          C: float, gamma: float, noise: float) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Soft prediction using given tau (can be hard or soft calibrated).

    Returns:
        predictions: List of probability arrays [n] (thresholded at 0.5 for confusion matrix)
        risks: List of risk arrays [n] for analysis
    """
    scorer = ForwardScorer(feature_index=0)  # frequency-score

    predictions = []
    all_risks = []

    tau_tensor = torch.tensor([tau], dtype=torch.float32)

    for idx in indices:
        x, y = dataset[idx]

        features = x['features']  # [n, m]
        adj = x['adj']            # [n, n]
        ancestors = x['ancestors'] # [n, n]

        # Get scores
        scores = scorer.forward(features)  # [n]

        # Compute risks
        risks = compute_risk(scores, adj, C, beta_mix, noise, debugger=None)  # [n]

        # Soft keep
        p_keep = soft_keep(risks, tau_tensor, temp, debugger=None)  # [n, 1]

        # Ancestor coherence
        log_coherent = ancestor_coherence(p_keep, ancestors, gamma, eps=1e-8, debugger=None)
        coherent_probs = log_coherent.exp().squeeze(-1)  # [n]

        predictions.append(coherent_probs.detach().numpy())
        all_risks.append(risks.detach().numpy())

    return predictions, all_risks


# ============================================================================
# Evaluation Metrics
# ============================================================================

def compute_confusion_matrix_data(predictions: List[np.ndarray],
                                 dataset: Reasoning_Graph_Dataset,
                                 indices: List[int],
                                 threshold: float = 0.5) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compute confusion matrix for predictions.

    For each example:
    - TP: Correct answer node is kept (pred >= threshold)
    - FN: Correct answer node is rejected (pred < threshold)
    - TN/FP: Based on incorrect nodes

    Returns:
        cm: 2x2 confusion matrix [[TN, FP], [FN, TP]]
        stats: Dict with coverage, precision, avg_set_size
    """
    y_true_all = []
    y_pred_all = []
    set_sizes = []

    for pred, idx in zip(predictions, indices):
        # Get ground truth labels for MATH dataset
        question = dataset.raw_data['data'][idx]
        n_nodes = len(pred)

        # MATH dataset: ground truth is graph_annotations with 'y' (correct) and 'n' (incorrect)
        # Each example has multiple valid/invalid subgraphs
        # For simplicity, we'll check if the answer node (typically node 0) is included
        # A more sophisticated approach would compare full subgraph sets

        # Create binary labels: 1 if node should be kept in ANY valid graph, 0 otherwise
        graph_anns = question.get('graph_annotations', {'y': [], 'n': []})
        valid_graphs = graph_anns.get('y', [])

        # Mark nodes that appear in at least one valid graph
        labels = np.zeros(n_nodes, dtype=int)
        for valid_graph in valid_graphs:
            for node_idx, included in enumerate(valid_graph):
                if included == 1:
                    labels[node_idx] = 1

        # Binary predictions (threshold at 0.5 for soft)
        binary_pred = (pred >= threshold).astype(int)

        y_true_all.extend(labels)
        y_pred_all.extend(binary_pred)
        set_sizes.append(binary_pred.sum())

    # Confusion matrix
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])

    # Statistics
    tn, fp, fn, tp = cm.ravel()
    coverage = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    avg_set_size = np.mean(set_sizes)

    stats = {
        'coverage': coverage,
        'precision': precision,
        'avg_set_size': avg_set_size,
        'n_examples': len(predictions)
    }

    return cm, stats


# ============================================================================
# Visualization
# ============================================================================

def compute_comparison_confusion_matrix(preds_hard: List[np.ndarray],
                                        preds_soft: List[np.ndarray],
                                        threshold: float = 0.5) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compare hard vs soft predictions directly.

    Confusion matrix shows:
    - How often hard and soft agree on excluding (TN)
    - How often hard excludes but soft includes (FP)
    - How often hard includes but soft excludes (FN)
    - How often hard and soft agree on including (TP)

    Returns:
        cm: 2x2 matrix [[TN, FP], [FN, TP]] where rows=Hard, cols=Soft
        stats: Agreement statistics
    """
    hard_all = []
    soft_all = []

    for h_pred, s_pred in zip(preds_hard, preds_soft):
        # Binarize predictions
        h_binary = (h_pred >= threshold).astype(int)
        s_binary = (s_pred >= threshold).astype(int)

        hard_all.extend(h_binary)
        soft_all.extend(s_binary)

    # Confusion matrix: rows=Hard (reference), cols=Soft (prediction)
    cm = confusion_matrix(hard_all, soft_all, labels=[0, 1])

    # Statistics
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp
    agreement = (tn + tp) / total if total > 0 else 0.0
    disagreement = (fp + fn) / total if total > 0 else 0.0

    stats = {
        'agreement': agreement,
        'disagreement': disagreement,
        'total_nodes': total
    }

    return cm, stats


def plot_comparison_confusion_matrices(preds_hard: List[np.ndarray],
                                       preds_soft_soft: List[np.ndarray],
                                       preds_soft_hard: List[np.ndarray],
                                       output_dir: Path,
                                       alpha: float):
    """
    Create comparison confusion matrices (hard vs soft).

    Two matrices (swapped order):
    1. Hard vs Soft (τ_hard)
    2. Hard vs Soft (τ_soft, β=100)

    Creates two versions: PNG (with labels/titles) and PDF (clean for paper)
    """
    # Compute comparison matrices
    cm_hard_vs_soft_soft, stats_ss = compute_comparison_confusion_matrix(
        preds_hard, preds_soft_soft, threshold=0.5
    )
    cm_hard_vs_soft_hard, stats_sh = compute_comparison_confusion_matrix(
        preds_hard, preds_soft_hard, threshold=0.5
    )

    # Swapped order: τ_hard first, then τ_soft
    cms = [cm_hard_vs_soft_hard, cm_hard_vs_soft_soft]
    stats = [stats_sh, stats_ss]
    titles = ['Soft (τ_hard)', 'Soft (τ_soft, β=100)']

    # ==================== PNG VERSION (with labels) ====================
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for idx, (ax, cm, stat, title) in enumerate(zip(axes, cms, stats, titles)):
        # Use raw counts instead of percentages
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Exclude', 'Include'],
                   yticklabels=['Exclude', 'Include'],
                   ax=ax, cbar=False, square=True,
                   annot_kws={'fontsize': 14}, linewidths=1.5, linecolor='gray')

        # Add labels and titles for PNG
        ax.set_xlabel('Soft Prediction', fontsize=12)
        if idx == 0:
            ax.set_ylabel('Hard Prediction', fontsize=12)

        ax.set_title(title, fontsize=13, fontweight='bold')

        # Add agreement stats
        stats_text = f"Agreement: {stat['agreement']*100:.1f}%"
        ax.text(0.5, -0.20, stats_text, transform=ax.transAxes,
               fontsize=10, ha='center', va='top',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    plt.suptitle(f'Prediction Agreement (α={alpha})', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Save PNG
    output_path_png = output_dir / f'prediction_comparison_alpha_{alpha:.2f}.png'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.close()

    # ==================== PDF VERSION (clean, no labels) ====================
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for idx, (ax, cm, stat) in enumerate(zip(axes, cms, stats)):
        # Use raw counts instead of percentages
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Exclude', 'Include'],
                   yticklabels=['Exclude', 'Include'],
                   ax=ax, cbar=False, square=True,
                   annot_kws={'fontsize': 14}, linewidths=1.5, linecolor='gray')

        # Remove axis labels for publication
        ax.set_xlabel('')
        ax.set_ylabel('')

        # Remove tick labels on y-axis for second plot
        if idx == 1:
            ax.set_yticklabels([])

    plt.tight_layout()

    # Save PDF
    output_path_pdf = output_dir / f'prediction_comparison_alpha_{alpha:.2f}.pdf'
    plt.savefig(output_path_pdf, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Saved: {output_path_png}")
    print(f"✓ Saved: {output_path_pdf} (vector format for paper)")

    # Return stats for table generation
    return {
        'alpha': alpha,
        'cm_soft_hard': cm_hard_vs_soft_hard,
        'cm_soft_soft': cm_hard_vs_soft_soft,
        'stats_soft_hard': stats_sh,
        'stats_soft_soft': stats_ss
    }


def generate_icml_table(all_results: List[Dict], stats_hard_list: List[Dict],
                       stats_soft_soft_list: List[Dict], stats_soft_hard_list: List[Dict],
                       output_dir: Path):
    """
    Generate ICML-compatible LaTeX table comparing metrics across alphas.

    Columns:
    - α (miscoverage level)
    - Hard (baseline) - Coverage, Precision, Set Size
    - Soft (τ_hard) - Agreement, Coverage, Precision, Set Size
    - Soft (τ_soft) - Agreement, Coverage, Precision, Set Size
    """

    latex_table = r"""\begin{table}[t]
\centering
\caption{Prediction validation across miscoverage levels. Agreement measures node-level prediction concordance with hard baseline (100\% by definition). Coverage and precision computed against ground truth labels.}
\label{tab:prediction_validation}
\small
\begin{tabular}{c|ccc|cccc|cccc}
\toprule
& \multicolumn{3}{c|}{\textbf{Hard}} & \multicolumn{4}{c|}{\textbf{Soft ($\tau_{\text{hard}}$)}} & \multicolumn{4}{c}{\textbf{Soft ($\tau_{\text{soft}}$, $\beta$=100)}} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-8} \cmidrule(lr){9-12}
$\alpha$ & Cov & Prec & Size & Agr & Cov & Prec & Size & Agr & Cov & Prec & Size \\
\midrule
"""

    for i, res in enumerate(all_results):
        alpha = res['alpha']

        # Hard baseline stats
        hard = stats_hard_list[i]

        # Soft (τ_hard) stats
        sh = stats_soft_hard_list[i]
        agr_sh = res['stats_soft_hard']['agreement'] * 100

        # Soft (τ_soft) stats
        ss = stats_soft_soft_list[i]
        agr_ss = res['stats_soft_soft']['agreement'] * 100

        # Format row
        latex_table += f"{alpha:.2f} & "
        latex_table += f"{hard['coverage']:.2f} & {hard['precision']:.2f} & {hard['avg_set_size']:.1f} & "
        latex_table += f"{agr_sh:.1f} & {sh['coverage']:.2f} & {sh['precision']:.2f} & {sh['avg_set_size']:.1f} & "
        latex_table += f"{agr_ss:.1f} & {ss['coverage']:.2f} & {ss['precision']:.2f} & {ss['avg_set_size']:.1f} \\\\\n"

    latex_table += r"""\bottomrule
\end{tabular}
\end{table}
"""

    # Save to file
    table_path = output_dir / 'prediction_validation_table.tex'
    with open(table_path, 'w') as f:
        f.write(latex_table)

    print(f"\n✓ Saved: {table_path}")
    print("\nLaTeX Table Preview:")
    print("=" * 80)
    print(latex_table)
    print("=" * 80)


# ============================================================================
# Main Analysis
# ============================================================================

def main():
    """Run prediction validation analysis."""

    print("="*80)
    print("PREDICTION VALIDATION ANALYSIS")
    print("="*80)

    # Load config
    config_path = Path(__file__).parent / 'evaluation_config.json'
    with open(config_path, 'r') as f:
        config = json.load(f)

    cal_config = config['calibration_validation']
    dataset_path = Path(cal_config['dataset'])

    # Parameters
    alphas = [0.01, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]  # Multiple miscoverage levels
    beta_quantile = 100.0  # High beta for hard-like quantile
    hyperparams = cal_config['hyperparams'].copy()

    print(f"\nDataset: {dataset_path}")
    print(f"Alphas: {alphas}")
    print(f"Quantile beta: {beta_quantile}")
    print(f"Temperature: {hyperparams['temp']}")

    # Load dataset
    dataset = Reasoning_Graph_Dataset(str(dataset_path), ["frequency-score"])
    print(f"Total examples: {len(dataset)}")

    # Create output directory
    output_dir = Path(cal_config['output_dir']) / 'prediction'
    output_dir.mkdir(parents=True, exist_ok=True)

    # 20-fold cross-validation setup
    n_folds = 20
    np.random.seed(cal_config['seed'])
    indices = np.arange(len(dataset))
    np.random.shuffle(indices)

    fold_size = len(indices) // n_folds

    print(f"\n20-fold cross-validation setup:")
    print(f"Total examples: {len(dataset)}")
    print(f"Fold size: ~{fold_size} examples")

    # ========================================================================
    # STEP 1: Compute calibration taus (only once, reused for all alphas)
    # ========================================================================
    print("\n" + "="*80)
    print("COMPUTING CALIBRATION TAUS")
    print("="*80)

    print(f"\nComputing tau values for {len(cal_indices)} calibration examples...")

    hard_taus_cal = []
    soft_taus_cal = []

    scorer = ForwardScorer(feature_index=0)

    for i, idx in enumerate(cal_indices):
        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{len(cal_indices)}")

        # Hard tau
        question = dataset.raw_data['data'][idx]
        hard_tau = hard_r_score(
            question=question, noise=hyperparams['noise'], method="simult",
            anno_type="graph", score_type="frequency-score",
            combine_w_graph_features=False, beta=hyperparams['beta_mix'],
            mix_val=0, debug=False
        )
        hard_taus_cal.append(float(hard_tau))

        # Soft tau
        x, _ = dataset[idx]
        features = x['features']
        adj = x['adj']
        scores = scorer.forward(features)
        soft_tau = compute_risk(scores, adj, hyperparams['C'],
                               hyperparams['beta_mix'], hyperparams['noise'],
                               debugger=None)
        soft_tau_val = soft_tau.max().item()
        soft_taus_cal.append(float(soft_tau_val))

    hard_taus_cal = np.array(hard_taus_cal)
    soft_taus_cal = np.array(soft_taus_cal)
    soft_quantile_estimator = SoftQuantileEstimator(beta=beta_quantile)

    print(f"✓ Computed {len(hard_taus_cal)} calibration tau values")

    # ========================================================================
    # STEP 2-4: Loop over alphas
    # ========================================================================
    all_results = []
    all_stats_hard = []
    all_stats_soft_soft = []
    all_stats_soft_hard = []

    for alpha in alphas:
        print("\n" + "="*80)
        print(f"ALPHA = {alpha} ({alpha*100:.0f}% MISCOVERAGE)")
        print("="*80)

        # Compute quantiles for this alpha
        tau_hard = hard_quantile(hard_taus_cal, alpha)
        tau_soft = soft_quantile_estimator.compute_quantile(soft_taus_cal, alpha)

        print(f"\nCalibrated thresholds:")
        print(f"  τ_hard = {tau_hard:.4f}")
        print(f"  τ_soft = {tau_soft:.4f} (β={beta_quantile})")

        # Make predictions
        print(f"\nMaking predictions on {len(test_indices)} test examples...")

        # Soft with soft-calibrated tau
        preds_soft_soft, risks_soft_soft = soft_predict_with_tau(
            dataset, test_indices, tau_soft,
            hyperparams['temp'], hyperparams['beta_mix'],
            hyperparams['C'], hyperparams['gamma'], hyperparams['noise']
        )

        # Soft with hard-calibrated tau
        preds_soft_hard, _ = soft_predict_with_tau(
            dataset, test_indices, tau_hard,
            hyperparams['temp'], hyperparams['beta_mix'],
            hyperparams['C'], hyperparams['gamma'], hyperparams['noise']
        )

        # Hard baseline (using same risk computation)
        preds_hard = []
        for risks in risks_soft_soft:
            binary_pred = (risks <= tau_hard).astype(float)
            preds_hard.append(binary_pred)

        # Compute stats
        _, stats_hard = compute_confusion_matrix_data(preds_hard, dataset, test_indices, threshold=0.5)
        _, stats_soft_soft = compute_confusion_matrix_data(preds_soft_soft, dataset, test_indices, threshold=0.5)
        _, stats_soft_hard = compute_confusion_matrix_data(preds_soft_hard, dataset, test_indices, threshold=0.5)

        print(f"\nResults:")
        print(f"  Hard:           Cov={stats_hard['coverage']:.3f}, Prec={stats_hard['precision']:.3f}, Size={stats_hard['avg_set_size']:.2f}")
        print(f"  Soft (τ_soft):  Cov={stats_soft_soft['coverage']:.3f}, Prec={stats_soft_soft['precision']:.3f}, Size={stats_soft_soft['avg_set_size']:.2f}")
        print(f"  Soft (τ_hard):  Cov={stats_soft_hard['coverage']:.3f}, Prec={stats_soft_hard['precision']:.3f}, Size={stats_soft_hard['avg_set_size']:.2f}")

        # Generate comparison confusion matrices
        result = plot_comparison_confusion_matrices(
            preds_hard, preds_soft_soft, preds_soft_hard,
            output_dir, alpha
        )

        # Store for table
        all_results.append(result)
        all_stats_hard.append(stats_hard)
        all_stats_soft_soft.append(stats_soft_soft)
        all_stats_soft_hard.append(stats_soft_hard)

    # ========================================================================
    # STEP 5: Generate ICML Table
    # ========================================================================
    print("\n" + "="*80)
    print("GENERATING ICML TABLE")
    print("="*80)

    generate_icml_table(
        all_results, all_stats_hard, all_stats_soft_soft, all_stats_soft_hard,
        output_dir
    )

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nOutputs in: {output_dir}/")


if __name__ == "__main__":
    main()
