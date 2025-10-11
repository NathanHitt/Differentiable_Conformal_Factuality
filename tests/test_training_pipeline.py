"""
Training Pipeline Test: Verify Learning Improvement

This script tests the full training pipeline to ensure:
1. Training completes successfully with the learned model
2. The learned model improves claim retention over baseline
3. Calibration validity is maintained (coverage >= 1-alpha)

Usage:
    python test_training_pipeline.py                    # Run with default settings
    python test_training_pipeline.py --no-debug         # Disable debug output
    python test_training_pipeline.py --alpha 0.03       # Test different alpha
"""

import sys
import torch
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.training import train_conformal_scorer, evaluate_hard_baseline

FEATURE_COLS = [
    "frequency-score", "claim_index", "relevance_to_prompt",
    "supported_by_context", "coherence_with_ancestors",
    "arithmetic_validity", "unit_consistency", "table_grounding",
    "overall_risk", "numeral_grounding_ambiguity", "forbidden_op_flag",
    "div_by_zero_flag", "percent_format_mismatch", "unit_conversion_count",
    "contradiction_adjacent_count", "self_consistency_frequency",
    "question_is_ambiguous"
]


def parse_args():
    """Parse command line arguments."""
    import argparse
    parser = argparse.ArgumentParser(description='Test training pipeline')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Miscoverage level (default: 0.05)')
    parser.add_argument('--no-debug', action='store_true',
                        help='Disable debug output')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Max training epochs (default: 100)')
    return parser.parse_args()


def main():
    args = parse_args()

    print("="*80)
    print("TRAINING PIPELINE TEST")
    print("="*80)
    print(f"Alpha (miscoverage): {args.alpha}")
    print(f"Target coverage: {1 - args.alpha:.2f}")
    print(f"Debug mode: {'ON' if not args.no_debug else 'OFF'}")
    print(f"Random seed: {args.seed}")
    print(f"Max epochs: {args.epochs}")

    # Dataset path
    data_path = 'data/NEW_finqa_open_subclaims_with_scores_&_graphs_computed_risk_scre.json'

    # Optimal hyperparameters for α=0.05 (from previous tuning)
    # These were found to give good performance in the refactoring session
    hyperparams = {
        'C': 6.0,           # Risk transformation constant
        'beta_mix': 1.0,    # Descendant median mixing for training (β=1.0)
        'temp': 0.2,        # Temperature for sigmoid smoothing
        'beta': 60,        # Standard beta for evaluation (β=0.5)
        'gamma': 1.0,       # Geometric mean parameter for ancestor coherence
        'lambda_': 1.0      # Loss weighting parameter
    }

    print("\n" + "="*80)
    print("HYPERPARAMETERS")
    print("="*80)
    for key, value in hyperparams.items():
        print(f"  {key:12s} = {value}")

    # ===========================================
    # STEP 1: TRAIN CONFORMAL SCORER
    # ===========================================
    print("\n" + "="*80)
    print("STEP 1: TRAINING LEARNED MODEL")
    print("="*80)
    print("\nStarting training with learned scorer...")

    try:
        model, metrics = train_conformal_scorer(
            data_path=data_path,
            hyperparams=hyperparams,
            n_epochs=args.epochs,
            lr=0.01,
            alpha=args.alpha,
            seed=args.seed,
            cal_ratio=0.5,
            train_ratio=0.6,
            val_ratio=0.2,
            verbose=not args.no_debug,
            use_cols=FEATURE_COLS
        )

        print("\n✓ Training completed successfully!")
        print(f"\nLearned Model Metrics:")
        print(f"  Hard Coverage:          {metrics['hard_coverage']:.3f}")
        print(f"  Hard Avg Claims:        {metrics['hard_avg_claims_retained']:.3f}")
        print(f"  Hard Precision:         {metrics['hard_precision']:.3f}")

    except Exception as e:
        print(f"\n✗ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return

    # ===========================================
    # STEP 2: EVALUATE BASELINE
    # ===========================================
    print("\n" + "="*80)
    print("STEP 2: EVALUATING BASELINE")
    print("="*80)
    print("\nEvaluating baseline with frequency scores...")

    try:
        baseline_results = evaluate_hard_baseline(
            data_path=data_path,
            alpha=args.alpha,
            score_type='frequency-score',
            seed=args.seed,
            n_trials=20,  # Use 20 trials for stable baseline estimate
            beta=hyperparams['beta']  # Use standard beta for evaluation
        )

        print("\n✓ Baseline evaluation completed!")
        print(f"\nBaseline Metrics:")
        print(f"  Coverage:               {baseline_results['coverage']:.3f}")
        print(f"  Avg Claims Retained:    {baseline_results['avg_claims_retained']:.3f}")
        print(f"  Precision:              {baseline_results['precision']:.3f}")

    except Exception as e:
        print(f"\n✗ Baseline evaluation failed with error: {e}")
        import traceback
        traceback.print_exc()
        return

    # ===========================================
    # STEP 3: COMPARISON AND VALIDATION
    # ===========================================
    print("\n" + "="*80)
    print("STEP 3: RESULTS AND VALIDATION")
    print("="*80)

    learned_coverage = metrics['hard_coverage']
    learned_claims = metrics['hard_avg_claims_retained']
    baseline_coverage = baseline_results['coverage']
    baseline_claims = baseline_results['avg_claims_retained']

    target_coverage = 1 - args.alpha

    print(f"\n{'Metric':<30} {'Learned':<12} {'Baseline':<12} {'Improvement':<12}")
    print("-" * 66)
    print(f"{'Coverage':<30} {learned_coverage:<12.3f} {baseline_coverage:<12.3f} {learned_coverage - baseline_coverage:+.3f}")
    print(f"{'Avg Claims Retained':<30} {learned_claims:<12.3f} {baseline_claims:<12.3f} {learned_claims - baseline_claims:+.3f}")
    print(f"{'Precision':<30} {metrics['hard_precision']:<12.3f} {baseline_results['precision']:<12.3f} {metrics['hard_precision'] - baseline_results['precision']:+.3f}")

    # Validation checks
    print("\n" + "="*80)
    print("VALIDATION CHECKS")
    print("="*80)

    tests_passed = 0
    total_tests = 3

    # Test 1: Learned model maintains valid coverage
    print(f"\n[Test 1] Coverage validity (>= {target_coverage:.2f})")
    if learned_coverage >= target_coverage:
        print(f"  ✓ PASS: Learned coverage {learned_coverage:.3f} >= {target_coverage:.2f}")
        tests_passed += 1
    else:
        print(f"  ✗ FAIL: Learned coverage {learned_coverage:.3f} < {target_coverage:.2f}")

    # Test 2: Baseline maintains valid coverage
    print(f"\n[Test 2] Baseline coverage validity (>= {target_coverage:.2f})")
    if baseline_coverage >= target_coverage:
        print(f"  ✓ PASS: Baseline coverage {baseline_coverage:.3f} >= {target_coverage:.2f}")
        tests_passed += 1
    else:
        print(f"  ✗ FAIL: Baseline coverage {baseline_coverage:.3f} < {target_coverage:.2f}")

    # Test 3: Learned model improves claim retention
    print(f"\n[Test 3] Claim retention improvement")
    improvement = learned_claims - baseline_claims
    if improvement > 0:
        improvement_pct = (improvement / baseline_claims * 100) if baseline_claims > 0 else 0
        print(f"  ✓ PASS: Learned retains {improvement:+.3f} more claims ({improvement_pct:+.1f}%)")
        tests_passed += 1
    else:
        print(f"  ✗ FAIL: Learned retains {improvement:.3f} fewer claims than baseline")

    # Final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"\nTests passed: {tests_passed}/{total_tests}")

    if tests_passed == total_tests:
        print("\n🎉 SUCCESS: All tests passed!")
        print("   - Learned model maintains valid coverage")
        print("   - Learned model improves claim retention over baseline")
        print("   - Training pipeline is working correctly")
        return 0
    else:
        print(f"\n⚠️  PARTIAL SUCCESS: {tests_passed}/{total_tests} tests passed")
        if learned_coverage < target_coverage:
            print("   - Coverage issue: Try adjusting hyperparameters or increasing training epochs")
        if improvement <= 0:
            print("   - Retention issue: Model may need more training or better hyperparameters")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
