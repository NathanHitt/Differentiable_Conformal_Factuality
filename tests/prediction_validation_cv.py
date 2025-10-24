#!/usr/bin/env python3
"""
Prediction Validation Analysis for ICML 2025

Compares three prediction methods at multiple alpha levels:
1. Hard baseline with hard-calibrated threshold (τ_hard)
2. Soft with hard-calibrated threshold (τ_hard)
3. Soft with soft-calibrated threshold (τ_soft, β=100)

Uses entire dataset for both calibration and prediction (no training, just validation).
"""

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple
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
    """Hard quantile (discrete) - negates to convert risk → nonconformity."""
    n = len(tau_values)
    negated = -tau_values
    sorted_scores = np.sort(negated)
    q_idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
    q_idx = max(0, min(n - 1, q_idx))
    return float(-sorted_scores[q_idx])


class SoftQuantileEstimator:
    """Soft quantile using log-sum-exp (same as calibration validation)."""

    def __init__(self, beta: float = 100.0):
        self.beta = beta

    def compute_quantile(self, tau_values: np.ndarray, alpha: float) -> float:
        """
        Compute soft quantile using log-sum-exp.

        Args:
            tau_values: [n] array of tau values (nonconformity scores)
            alpha: miscoverage level (e.g., 0.1 for 90% coverage)

        Returns:
            Soft quantile threshold
        """
        tau_tensor = torch.tensor(tau_values, dtype=torch.float32)
        n = len(tau_values)

        # Negate to convert risk → nonconformity (as in hard implementation)
        negated = -tau_tensor

        # Quantile index (1-alpha quantile)
        q_idx = np.ceil((n + 1) * (1 - alpha)) - 1
        q_idx = max(0, min(n - 1, int(q_idx)))

        # Sort negated values
        sorted_scores, _ = torch.sort(negated)

        # Use log-sum-exp for soft selection around quantile
        # High beta means sharper focus on the quantile region
        weights = torch.softmax(-self.beta * torch.abs(torch.arange(n) - q_idx), dim=0)
        soft_quantile_negated = torch.sum(weights * sorted_scores)

        # Return in original (risk) scale
        return float(-soft_quantile_negated)


# ============================================================================
# Prediction Functions
# ============================================================================

def soft_predict_with_tau(dataset: Reasoning_Graph_Dataset, indices: List[int],
                          tau: float, temp: float, beta_mix: float,
                          C: float, gamma: float, noise: float) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Soft prediction using given tau."""
    scorer = ForwardScorer(feature_index=0)
    predictions = []
    all_risks = []

    tau_tensor = torch.tensor([tau], dtype=torch.float32)

    for idx in indices:
        x, _ = dataset[idx]

        features = x['features']
        adj = x['adj']
        ancestors = x['ancestors']

        scores = scorer.forward(features)
        risks = compute_risk(scores, adj, C, beta_mix, noise, debugger=None)
        p_keep = soft_keep(risks, tau_tensor, temp, debugger=None)
        log_coherent = ancestor_coherence(p_keep, ancestors, gamma, eps=1e-8, debugger=None)
        coherent_probs = log_coherent.exp().squeeze(-1)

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
    """Compute confusion matrix for predictions."""
    y_true_all = []
    y_pred_all = []
    set_sizes = []

    for pred, idx in zip(predictions, indices):
        question = dataset.raw_data['data'][idx]
        n_nodes = len(pred)

        # MATH dataset: ground truth from graph_annotations
        graph_anns = question.get('graph_annotations', {'y': [], 'n': []})
        valid_graphs = graph_anns.get('y', [])

        # Mark nodes in any valid graph
        labels = np.zeros(n_nodes, dtype=int)
        for valid_graph in valid_graphs:
            for node_idx, included in enumerate(valid_graph):
                if included == 1:
                    labels[node_idx] = 1

        # Binary predictions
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


def compute_comparison_confusion_matrix(preds_hard: List[np.ndarray],
                                        preds_soft: List[np.ndarray],
                                        threshold: float = 0.5) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compare hard vs soft predictions directly."""
    hard_all = []
    soft_all = []

    for h_pred, s_pred in zip(preds_hard, preds_soft):
        h_binary = (h_pred >= threshold).astype(int)
        s_binary = (s_pred >= threshold).astype(int)

        hard_all.extend(h_binary)
        soft_all.extend(s_binary)

    cm = confusion_matrix(hard_all, soft_all, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp
    agreement = (tn + tp) / total if total > 0 else 0.0

    stats = {
        'agreement': agreement,
        'total_nodes': total
    }

    return cm, stats


# ============================================================================
# Visualization
# ============================================================================

def plot_comparison_confusion_matrices(cm_soft_hard: np.ndarray,
                                       cm_soft_soft: np.ndarray,
                                       tau_hard_val: float,
                                       tau_soft_val: float,
                                       output_dir: Path,
                                       alpha: float):
    """Create comparison confusion matrices."""

    cms = [cm_soft_hard, cm_soft_soft]
    titles = [f'Soft (τ_hard={tau_hard_val:.2f})', f'Soft (τ_soft={tau_soft_val:.2f})']

    # ==================== PNG VERSION (with labels) ====================
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for idx, (ax, cm, title) in enumerate(zip(axes, cms, titles)):
        sns.heatmap(cm, annot=True, fmt='.0f', cmap='Blues',
                   xticklabels=['Exclude', 'Include'],
                   yticklabels=['Exclude', 'Include'],
                   ax=ax, cbar=False, square=True,
                   annot_kws={'fontsize': 14}, linewidths=1.5, linecolor='gray')

        ax.set_xlabel('Soft Prediction', fontsize=12)
        if idx == 0:
            ax.set_ylabel('Hard Prediction', fontsize=12)

        ax.set_title(title, fontsize=13, fontweight='bold')

    plt.suptitle(f'Prediction Agreement (α={alpha})', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    output_path_png = output_dir / f'prediction_comparison_alpha_{alpha:.2f}.png'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.close()

    # ==================== PDF VERSION (clean, no labels) ====================
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for idx, (ax, cm) in enumerate(zip(axes, cms)):
        sns.heatmap(cm, annot=True, fmt='.0f', cmap='Blues',
                   xticklabels=['Exclude', 'Include'],
                   yticklabels=['Exclude', 'Include'],
                   ax=ax, cbar=False, square=True,
                   annot_kws={'fontsize': 14}, linewidths=1.5, linecolor='gray')

        ax.set_xlabel('')
        ax.set_ylabel('')

        if idx == 1:
            ax.set_yticklabels([])

    plt.tight_layout()

    output_path_pdf = output_dir / f'prediction_comparison_alpha_{alpha:.2f}.pdf'
    plt.savefig(output_path_pdf, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {output_path_png}")
    print(f"✓ Saved: {output_path_pdf} (vector format for paper)")


def generate_icml_table(all_results: List[Dict], output_dir: Path):
    """Generate ICML-compatible LaTeX table with explicit tau values."""

    latex_table = r"""\begin{table*}[t]
\centering
\caption{Prediction validation across miscoverage levels. Each method uses its specified threshold: Hard uses $\tau_{\text{hard}}$ from discrete quantile; Soft ($\tau_{\text{hard}}$) uses differentiable prediction with $\tau_{\text{hard}}$; Soft ($\tau_{\text{soft}}$) uses differentiable prediction with $\tau_{\text{soft}}$ from soft quantile ($\beta=100$). Coverage (Cov) = proportion of correct claims retained; Precision (Prec) = proportion of retained claims correct; Size = avg.\ claims in prediction sets; Agreement (Agr) = node-level concordance with hard baseline (\%).}
\label{tab:prediction_validation}
\small
\begin{tabular}{c|cc|ccc|cccc|cccc}
\toprule
& \multicolumn{2}{c|}{\textbf{Thresholds}} & \multicolumn{3}{c|}{\textbf{Hard ($\tau_{\text{hard}}$)}} & \multicolumn{4}{c|}{\textbf{Soft ($\tau_{\text{hard}}$)}} & \multicolumn{4}{c}{\textbf{Soft ($\tau_{\text{soft}}$)}} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-10} \cmidrule(lr){11-14}
$\alpha$ & $\tau_{\text{hard}}$ & $\tau_{\text{soft}}$ & Cov & Prec & Size & Agr & Cov & Prec & Size & Agr & Cov & Prec & Size \\
\midrule
"""

    for res in all_results:
        alpha = res['alpha']
        tau_h = res['tau_hard']
        tau_s = res['tau_soft']

        hard = res['stats_hard']
        sh = res['stats_soft_hard']
        ss = res['stats_soft_soft']

        agr_sh = res['agreement_soft_hard'] * 100
        agr_ss = res['agreement_soft_soft'] * 100

        latex_table += f"{alpha:.2f} & {tau_h:.2f} & {tau_s:.2f} & "
        latex_table += f"{hard['coverage']:.2f} & {hard['precision']:.2f} & {hard['avg_set_size']:.1f} & "
        latex_table += f"{agr_sh:.1f} & {sh['coverage']:.2f} & {sh['precision']:.2f} & {sh['avg_set_size']:.1f} & "
        latex_table += f"{agr_ss:.1f} & {ss['coverage']:.2f} & {ss['precision']:.2f} & {ss['avg_set_size']:.1f} \\\\\n"

    latex_table += r"""\bottomrule
\end{tabular}
\end{table*}
"""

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
    """Run prediction validation using entire dataset."""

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
    alphas = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
              0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20]
    beta_quantile = 100.0
    hyperparams = cal_config['hyperparams'].copy()

    print(f"\nDataset: {dataset_path}")
    print(f"Alphas: {len(alphas)} values from {min(alphas)} to {max(alphas)}")
    print(f"Quantile beta: {beta_quantile}")
    print(f"Temperature: {hyperparams['temp']}")
    print(f"Hyperparameters: C={hyperparams['C']}, beta_mix={hyperparams['beta_mix']}, gamma={hyperparams['gamma']}")

    # Load dataset
    dataset = Reasoning_Graph_Dataset(str(dataset_path), ["frequency-score"])
    print(f"Total examples: {len(dataset)}")

    # Create output directory
    output_dir = Path(cal_config['output_dir']) / 'prediction_full'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use all indices
    all_indices = list(range(len(dataset)))

    # Pre-compute all tau values for calibration
    print("\n" + "="*80)
    print("COMPUTING CALIBRATION TAUS FOR ALL EXAMPLES")
    print("="*80)

    scorer = ForwardScorer(feature_index=0)
    soft_quantile_estimator = SoftQuantileEstimator(beta=beta_quantile)

    hard_taus_all = []
    soft_taus_all = []

    for idx in all_indices:
        if (idx + 1) % 50 == 0:
            print(f"  Processing example {idx + 1}/{len(dataset)}...")

        # Hard tau
        question = dataset.raw_data['data'][idx]
        hard_tau = hard_r_score(
            question=question, noise=hyperparams['noise'], method="simult",
            anno_type="graph", score_type="frequency-score",
            combine_w_graph_features=False, beta=hyperparams['beta_mix'],
            mix_val=0, debug=False
        )
        hard_taus_all.append(float(hard_tau))

        # Soft tau - use compute_nonconformity_score (same as calibration validation)
        x, y = dataset[idx]
        from src.differentiable_conformal_factuality import compute_nonconformity_score as soft_nonconformity_score
        soft_tau = soft_nonconformity_score(
            x=x, y=y, noise_val=hyperparams['noise'], scorer=scorer,
            C=hyperparams['C'], beta_mix=hyperparams['beta_mix'],
            margin=hyperparams['margin'], temp=hyperparams['temp'],
            beta=hyperparams['beta'], gamma=hyperparams['gamma'],
            lambda_=hyperparams['lambda_'],
            violation_mode=hyperparams.get('violation_mode', 'exponential'),
            debugger=None
        )
        soft_tau_val = soft_tau.item() if torch.is_tensor(soft_tau) else soft_tau
        soft_taus_all.append(float(soft_tau_val))

    hard_taus_all = np.array(hard_taus_all)
    soft_taus_all = np.array(soft_taus_all)

    print(f"\n✓ Computed {len(hard_taus_all)} calibration values")

    # Store results across alphas
    all_results = []

    for alpha in alphas:
        print("\n" + "="*80)
        print(f"ALPHA = {alpha} ({alpha*100:.0f}% MISCOVERAGE)")
        print("="*80)

        # Compute quantiles using all calibration data
        tau_hard = hard_quantile(hard_taus_all, alpha)
        tau_soft = soft_quantile_estimator.compute_quantile(soft_taus_all, alpha)

        print(f"  τ_hard = {tau_hard:.4f}")
        print(f"  τ_soft = {tau_soft:.4f}")

        # Make predictions on all data
        print("  Computing predictions...")
        preds_soft_soft, risks_soft_soft = soft_predict_with_tau(
            dataset, all_indices, tau_soft,
            hyperparams['temp'], hyperparams['beta_mix'],
            hyperparams['C'], hyperparams['gamma'], hyperparams['noise']
        )

        preds_soft_hard, _ = soft_predict_with_tau(
            dataset, all_indices, tau_hard,
            hyperparams['temp'], hyperparams['beta_mix'],
            hyperparams['C'], hyperparams['gamma'], hyperparams['noise']
        )

        preds_hard = []
        for risks in risks_soft_soft:
            binary_pred = (risks <= tau_hard).astype(float)
            preds_hard.append(binary_pred)

        # Compute stats
        _, stats_hard = compute_confusion_matrix_data(preds_hard, dataset, all_indices, threshold=0.5)
        _, stats_soft_soft = compute_confusion_matrix_data(preds_soft_soft, dataset, all_indices, threshold=0.5)
        _, stats_soft_hard = compute_confusion_matrix_data(preds_soft_hard, dataset, all_indices, threshold=0.5)

        # Compute comparison matrices
        cm_soft_hard, agr_soft_hard = compute_comparison_confusion_matrix(preds_hard, preds_soft_hard, threshold=0.5)
        cm_soft_soft, agr_soft_soft = compute_comparison_confusion_matrix(preds_hard, preds_soft_soft, threshold=0.5)

        print(f"\nResults:")
        print(f"  Hard:           Cov={stats_hard['coverage']:.3f}, Prec={stats_hard['precision']:.3f}, Size={stats_hard['avg_set_size']:.2f}")
        print(f"  Soft (τ_hard):  Cov={stats_soft_hard['coverage']:.3f}, Prec={stats_soft_hard['precision']:.3f}, Size={stats_soft_hard['avg_set_size']:.2f}, Agr={agr_soft_hard['agreement']*100:.1f}%")
        print(f"  Soft (τ_soft):  Cov={stats_soft_soft['coverage']:.3f}, Prec={stats_soft_soft['precision']:.3f}, Size={stats_soft_soft['avg_set_size']:.2f}, Agr={agr_soft_soft['agreement']*100:.1f}%")

        # Generate plots for select alphas (0.05 and 0.15 for paper)
        if alpha in [0.05, 0.15]:
            plot_comparison_confusion_matrices(
                cm_soft_hard, cm_soft_soft,
                tau_hard, tau_soft,
                output_dir, alpha
            )

        # Store results
        all_results.append({
            'alpha': alpha,
            'tau_hard': tau_hard,
            'tau_soft': tau_soft,
            'stats_hard': stats_hard,
            'stats_soft_hard': stats_soft_hard,
            'stats_soft_soft': stats_soft_soft,
            'agreement_soft_hard': agr_soft_hard['agreement'],
            'agreement_soft_soft': agr_soft_soft['agreement']
        })

    # Generate table
    print("\n" + "="*80)
    print("GENERATING ICML TABLE")
    print("="*80)

    generate_icml_table(all_results, output_dir)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nOutputs in: {output_dir}/")


if __name__ == "__main__":
    main()
