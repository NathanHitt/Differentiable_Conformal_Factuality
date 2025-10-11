"""
Prediction Comparison: Hard vs Soft Conformal Factuality

This script compares the PREDICTION step (applying calibrated tau to test data)
between the hard (original) and soft (differentiable) implementations.

Key methodology:
1. Use HARD calibration to get the true tau threshold
2. Apply that tau to BOTH hard and soft prediction
3. Compare resulting prediction sets using agreement metrics

Usage:
    python test_prediction_hard_vs_soft.py                    # Uses example 0
    python test_prediction_hard_vs_soft.py --index 5          # Uses example 5
    python test_prediction_hard_vs_soft.py --debug            # Enable debug output
    python test_prediction_hard_vs_soft.py --alpha 0.05       # Set miscoverage level
"""

import sys
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer
from src.debugger import FactualityDebugger

# Soft (differentiable) implementation
from src.differentiable_conformal_factuality import predict as soft_predict

# Hard (original) implementation
from src.hard_conformal_factuality.non_conformity import (
    r_score as hard_r_score,
    highest_risk_graph as hard_predict
)


@dataclass
class PredictionMetrics:
    """Metrics comparing soft vs hard prediction sets."""
    tp: int = 0   # True positives: both include the claim
    fp: int = 0   # False positives: soft includes, hard excludes
    fn: int = 0   # False negatives: soft excludes, hard includes
    tn: int = 0   # True negatives: both exclude the claim

    @property
    def positive_agreement(self) -> float:
        """TP / (TP + FN) - how well soft matches hard's inclusions."""
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def negative_agreement(self) -> float:
        """TN / (TN + FP) - how well soft matches hard's exclusions."""
        denom = self.tn + self.fp
        return self.tn / denom if denom > 0 else 0.0

    @property
    def positive_precision(self) -> float:
        """TP / (TP + FP) - of soft's inclusions, how many match hard."""
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def total_accuracy(self) -> float:
        """(TP + TN) / total - overall agreement rate."""
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total > 0 else 0.0

    @property
    def mismatch_rate(self) -> float:
        """(FP + FN) / total - overall disagreement rate."""
        return 1.0 - self.total_accuracy

    @property
    def exact_match(self) -> bool:
        """Whether prediction sets match exactly."""
        return self.fp == 0 and self.fn == 0


def parse_args():
    """Parse command line arguments."""
    import argparse
    parser = argparse.ArgumentParser(description='Compare hard vs soft prediction')
    parser.add_argument('--index', type=int, default=0,
                        help='Which example index to use from the dataset (default: 0)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug output for both implementations')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='Miscoverage level (default: 0.1)')
    parser.add_argument('--prob-thresh', type=float, default=0.5,
                        help='Probability threshold for soft prediction (default: 0.5)')
    return parser.parse_args()


def prepare_data_for_hard(x_soft, y_soft, dataset_idx, dataset):
    """
    Convert soft (tensor) data format back to hard (dict) format.

    The hard implementation expects the original JSON structure,
    so we extract it from the dataset.
    """
    # Get the raw data from the dataset
    raw_question = dataset.raw_data['data'][dataset_idx]
    return raw_question


def compute_prediction_metrics(soft_pred_set, hard_pred_set):
    """
    Compute agreement metrics between soft and hard prediction sets.

    Args:
        soft_pred_set: Binary tensor indicating soft predictions (1=include, 0=exclude)
        hard_pred_set: Binary list/array indicating hard predictions

    Returns:
        PredictionMetrics object
    """
    metrics = PredictionMetrics()

    # Convert to numpy for easier comparison
    soft_np = soft_pred_set.cpu().numpy() if torch.is_tensor(soft_pred_set) else np.array(soft_pred_set)
    hard_np = np.array(hard_pred_set)

    # Compute confusion matrix
    for soft_val, hard_val in zip(soft_np, hard_np):
        if soft_val == 1 and hard_val == 1:
            metrics.tp += 1
        elif soft_val == 1 and hard_val == 0:
            metrics.fp += 1
        elif soft_val == 0 and hard_val == 1:
            metrics.fn += 1
        else:  # soft_val == 0 and hard_val == 0
            metrics.tn += 1

    return metrics


def main():
    args = parse_args()

    print("="*80)
    print("HARD vs SOFT PREDICTION COMPARISON")
    print("="*80)
    print(f"Example index: {args.index}")
    print(f"Alpha: {args.alpha}")
    print(f"Probability threshold: {args.prob_thresh}")
    print(f"Debug mode: {'ON' if args.debug else 'OFF'}")

    # Load dataset
    print("\n[1] Loading Reasoning_Graph_Dataset...")
    dataset_path = "/Users/nathanhittesdorf/Desktop/diff_conf_factuality/data/MATH_open_subclaims_with_scores.json"
    use_cols = ["frequency-score"]

    try:
        dataset = Reasoning_Graph_Dataset(dataset_path, use_cols)
        print(f"    ✓ Loaded dataset with {len(dataset)} examples")
    except FileNotFoundError:
        print(f"    ✗ Cannot find the dataset at {dataset_path}! Aborting.")
        return

    # Get the specified example
    if args.index >= len(dataset):
        print(f"    ✗ Index {args.index} out of range (dataset has {len(dataset)} examples)")
        return

    x, y = dataset[args.index]
    print(f"\n[2] Using example {args.index}")
    print(f"    - Number of nodes: {x['features'].shape[0]}")
    print(f"    - Feature dimension: {x['features'].shape[1]}")
    print(f"    - Labels (ground truth): {y.tolist()}")
    print(f"    - Positive claims: {y.sum().item()}/{len(y)}")

    # Hyperparameters
    C = 6.0
    beta_mix = 0.5  # Standard descendant mixing
    noise_val = 0.0
    temp = 0.2
    beta = 8.0
    gamma = 1.0     # Full ancestor coherence (as suggested)
    lambda_ = 1.0   # Full validity weighting (as suggested)

    print(f"\n[3] Hyperparameters:")
    print(f"    - C (risk constant): {C}")
    print(f"    - beta_mix (descendant mixing): {beta_mix}")
    print(f"    - gamma (ancestor coherence): {gamma}")
    print(f"    - lambda (validity weighting): {lambda_}")
    print(f"    - temp (sigmoid smoothing): {temp}")
    print(f"    - beta (softmax sharpness): {beta}")
    print(f"    - noise: {noise_val}")

    # ===========================================
    # STEP 1: HARD CALIBRATION (Get True Tau)
    # ===========================================
    print("\n" + "="*80)
    print("STEP 1: HARD CALIBRATION (Computing True Tau)")
    print("="*80)

    question_hard = prepare_data_for_hard(x, y, args.index, dataset)

    hard_tau = hard_r_score(
        question=question_hard,
        noise=noise_val,
        method="simult",
        anno_type="graph",
        score_type="frequency-score",
        combine_w_graph_features=False,
        beta=beta_mix,
        mix_val=0,
        debug=args.debug
    )

    print(f"\n[HARD Calibration] Tau (r_score): {hard_tau:.6f}")

    # ===========================================
    # STEP 2: HARD PREDICTION
    # ===========================================
    print("\n" + "="*80)
    print("STEP 2: HARD PREDICTION (Apply Tau)")
    print("="*80)

    # hard_predict returns INDICES of included claims (not binary mask)
    hard_pred_indices = hard_predict(
        tau=hard_tau,
        noise=noise_val,
        question=question_hard,
        method="simult",
        beta=beta_mix,
        score_type="frequency-score",
        combine_w_graph_features=False,
        mix_val=0
    )

    # Convert indices to binary mask for comparison
    n_claims = len(question_hard["claims"])
    hard_pred_set = [1 if i in hard_pred_indices else 0 for i in range(n_claims)]

    num_hard_included = sum(hard_pred_set)
    print(f"\n[HARD Prediction] Claims included: {num_hard_included}/{n_claims}")
    print(f"[HARD Prediction] Included indices: {hard_pred_indices}")
    print(f"[HARD Prediction] Prediction set: {hard_pred_set}")

    # ===========================================
    # STEP 3: SOFT PREDICTION (Same Tau)
    # ===========================================
    print("\n" + "="*80)
    print("STEP 3: SOFT PREDICTION (Using Same Tau)")
    print("="*80)

    scorer = ForwardScorer(feature_index=0)  # Use frequency-score
    debugger = FactualityDebugger(enabled=args.debug) if args.debug else None

    # predict expects LIST of examples
    soft_probs_list = soft_predict(
        X=[x],  # Single example in a list
        noise=[noise_val],
        scorer=scorer,
        tau_tilde=torch.tensor(hard_tau, dtype=torch.float32),  # Use HARD tau!
        C=C,
        beta_mix=beta_mix,
        temp=temp,
        gamma=gamma,
        debugger=debugger
    )

    # Extract probabilities for single example
    soft_probs = soft_probs_list[0]

    # Convert probabilities to binary predictions using threshold
    soft_pred_set = (soft_probs >= args.prob_thresh).long()
    num_soft_included = soft_pred_set.sum().item()

    print(f"\n[SOFT Prediction] Tau used: {hard_tau:.6f} (from hard calibration)")
    print(f"[SOFT Prediction] Probability threshold: {args.prob_thresh}")
    print(f"[SOFT Prediction] Claims included: {num_soft_included}/{len(soft_pred_set)}")
    print(f"[SOFT Prediction] Probabilities: {soft_probs.tolist()}")
    print(f"[SOFT Prediction] Prediction set: {soft_pred_set.tolist()}")

    # ===========================================
    # STEP 4: COMPUTE AGREEMENT METRICS
    # ===========================================
    print("\n" + "="*80)
    print("STEP 4: AGREEMENT METRICS")
    print("="*80)

    metrics = compute_prediction_metrics(soft_pred_set, hard_pred_set)

    print(f"\nConfusion Matrix:")
    print(f"  TP (both include):     {metrics.tp}")
    print(f"  FP (soft only):        {metrics.fp}")
    print(f"  FN (hard only):        {metrics.fn}")
    print(f"  TN (both exclude):     {metrics.tn}")

    print(f"\nAgreement Metrics:")
    print(f"  Positive Agreement:    {metrics.positive_agreement:.3f}  (how well soft matches hard's inclusions)")
    print(f"  Negative Agreement:    {metrics.negative_agreement:.3f}  (how well soft matches hard's exclusions)")
    print(f"  Positive Precision:    {metrics.positive_precision:.3f}  (of soft's inclusions, how many match hard)")
    print(f"  Total Accuracy:        {metrics.total_accuracy:.3f}  (overall agreement rate)")
    print(f"  Mismatch Rate:         {metrics.mismatch_rate:.3f}  (overall disagreement rate)")
    print(f"  Exact Match:           {'YES ✓' if metrics.exact_match else 'NO'}")

    # ===========================================
    # STEP 5: CLAIM-LEVEL ANALYSIS
    # ===========================================
    print("\n" + "="*80)
    print("STEP 5: CLAIM-LEVEL ANALYSIS")
    print("="*80)

    print(f"\n{'Claim':<8} {'Hard':<8} {'Soft Prob':<12} {'Soft Pred':<10} {'Match':<8} {'Label':<8}")
    print("-" * 64)

    for i, (hard_val, soft_prob, soft_val, label) in enumerate(zip(
        hard_pred_set, soft_probs, soft_pred_set, y
    )):
        match_str = "✓" if hard_val == soft_val.item() else "✗"
        label_str = "TRUE" if label == 1 else "FALSE"
        print(f"{i:<8} {hard_val:<8} {soft_prob.item():<12.4f} {soft_val.item():<10} {match_str:<8} {label_str:<8}")

    # ===========================================
    # STEP 6: INTERPRETATION
    # ===========================================
    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)

    if metrics.exact_match:
        print("\n✓ PERFECT: Soft and hard prediction sets match exactly!")
    elif metrics.total_accuracy >= 0.95:
        print(f"\n✓ EXCELLENT: Very high agreement ({metrics.total_accuracy:.1%})")
    elif metrics.total_accuracy >= 0.90:
        print(f"\n✓ GOOD: High agreement ({metrics.total_accuracy:.1%})")
    elif metrics.total_accuracy >= 0.80:
        print(f"\n~ FAIR: Reasonable agreement ({metrics.total_accuracy:.1%})")
    else:
        print(f"\n! NEEDS ATTENTION: Low agreement ({metrics.total_accuracy:.1%})")

    print(f"\nNote: The soft implementation uses differentiable approximations:")
    print(f"      - Sigmoid for soft_keep (temp={temp})")
    print(f"      - Softmax for risk aggregation (beta={beta})")
    print(f"      - Geometric mean for ancestor coherence (gamma={gamma})")
    print(f"      - Both use the SAME tau from hard calibration")
    print(f"\nKey parameters:")
    print(f"      - gamma={gamma}, lambda={lambda_} (as suggested)")
    print(f"      - prob_thresh={args.prob_thresh} (for binarizing soft predictions)")

    if metrics.fp > 0 or metrics.fn > 0:
        print(f"\nDisagreements:")
        if metrics.fp > 0:
            print(f"  - {metrics.fp} claims: Soft includes, Hard excludes (FP)")
            print(f"    → Soft is more conservative (lower risk estimates)")
        if metrics.fn > 0:
            print(f"  - {metrics.fn} claims: Hard includes, Soft excludes (FN)")
            print(f"    → Soft is more aggressive (higher risk estimates)")

    print("\n" + "="*80)
    print("Test complete!")
    print("="*80)


if __name__ == "__main__":
    main()
