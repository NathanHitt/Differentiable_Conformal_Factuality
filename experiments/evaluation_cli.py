"""
Unified Evaluation CLI for Conformal Factuality

This provides a single command-line interface for all evaluation types:
- Calibration comparison (hard vs soft tau thresholds)
- Prediction comparison (hard vs soft prediction sets)
- Training evaluation (learned vs baseline models)

Each can run in single or aggregate mode.

Usage Examples:

    # Single-example mode (debugging)
    python evaluation_cli.py calibration --index 0 --debug
    python evaluation_cli.py prediction --index 5 --alpha 0.1
    python evaluation_cli.py training --alpha 0.05 --epochs 200

    # Aggregate mode (full dataset evaluation)
    python evaluation_cli.py calibration --aggregate --debug
    python evaluation_cli.py prediction --aggregate --prob-thresh 0.5
    python evaluation_cli.py training --aggregate --trials 20

    # Override dataset
    python evaluation_cli.py calibration --aggregate --dataset path/to/data.json
"""

import sys
import argparse
from pathlib import Path

# Add parent directory for src imports
sys.path.append(str(Path(__file__).parent.parent))

# Add tests directory for evaluation imports
sys.path.append(str(Path(__file__).parent))
from evaluation_config import get_config
from evaluation_framework import EvaluationRunner, ComparisonType, EvaluationMode
from src.debugger import FactualityDebugger, EvaluationDebugger


def create_parser():
    """Create the argument parser for the unified CLI."""
    parser = argparse.ArgumentParser(
        description='Unified evaluation CLI for conformal factuality',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single-example debugging
  %(prog)s calibration --index 0 --debug
  %(prog)s prediction --index 5 --alpha 0.1
  %(prog)s training --alpha 0.05 --epochs 200

  # Full dataset evaluation
  %(prog)s calibration --aggregate --debug
  %(prog)s prediction --aggregate
  %(prog)s training --aggregate --trials 20
        """
    )

    # Positional: evaluation type
    parser.add_argument(
        'eval_type',
        choices=['calibration', 'prediction', 'training'],
        help='Type of evaluation to run'
    )

    # Mode selection
    parser.add_argument(
        '--aggregate',
        action='store_true',
        help='Run on full dataset (default: single example/trial)'
    )

    # Common arguments
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Path to dataset JSON file (default: from config)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug output'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=None,
        help='Miscoverage level (default: 0.1 for single, all alphas from config for aggregate)'
    )

    # Single mode arguments
    parser.add_argument(
        '--index',
        type=int,
        default=0,
        help='Example index for single mode (default: 0, ignored for training)'
    )

    # Training-specific arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Max training epochs (default: from config)'
    )
    parser.add_argument(
        '--trials',
        type=int,
        default=None,
        help='Number of training trials for aggregate mode (default: from config)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for training (default: 42)'
    )
    parser.add_argument(
        '--no-debug',
        action='store_true',
        help='Disable training debug output (for training type only)'
    )

    # Prediction-specific arguments
    parser.add_argument(
        '--prob-thresh',
        type=float,
        default=0.5,
        help='Probability threshold for binarizing soft predictions (default: 0.5)'
    )

    return parser


def print_header(eval_type: str, mode: str):
    """Print a nice header for the evaluation."""
    title = f"{eval_type.upper()} EVALUATION ({mode.upper()} MODE)"
    print("=" * 80)
    print(title.center(80))
    print("=" * 80)


def print_single_calibration_results(metrics, hyperparams):
    """Print results for single calibration comparison."""
    print(f"\n[SOFT Result] Nonconformity score (tau): {metrics.soft_tau:.6f}")
    print(f"[HARD Result] Nonconformity score (r_score): {metrics.hard_tau:.6f}")

    print("\n" + "=" * 80)
    print("COMPARISON")
    print("=" * 80)

    print(f"\nSoft (Differentiable) tau:  {metrics.soft_tau:.6f}")
    print(f"Hard (Original) r_score:    {metrics.hard_tau:.6f}")
    print(f"Absolute difference:        {metrics.abs_diff:.6f}")

    if metrics.hard_tau < 1000:
        print(f"Relative difference:        {metrics.rel_diff:.2%}")

        print("\nInterpretation:")
        if metrics.rel_diff < 0.05:
            print("  ✓ EXCELLENT: Soft and hard implementations are very close (<5% difference)")
        elif metrics.rel_diff < 0.10:
            print("  ✓ GOOD: Soft and hard implementations are reasonably close (<10% difference)")
        elif metrics.rel_diff < 0.20:
            print("  ~ FAIR: Some difference exists, but within expected range")
        else:
            print("  ! SIGNIFICANT: Large difference detected - may need investigation")
    else:
        print("\nNote: Hard r_score returned 1000 (all subgraphs are valid)")


def print_single_prediction_results(metrics):
    """Print results for single prediction comparison."""
    print("\n" + "=" * 80)
    print("AGREEMENT METRICS")
    print("=" * 80)

    print(f"\nConfusion Matrix:")
    print(f"  TP (both predict 1): {metrics.tp}")
    print(f"  FP (soft=1, hard=0): {metrics.fp}")
    print(f"  FN (soft=0, hard=1): {metrics.fn}")
    print(f"  TN (both predict 0): {metrics.tn}")

    print(f"\nAgreement Metrics:")
    print(f"  Accuracy:  {metrics.accuracy:.3f}")
    print(f"  Precision: {metrics.precision:.3f}")
    print(f"  Recall:    {metrics.recall:.3f}")
    print(f"  F1 Score:  {metrics.f1:.3f}")

    print("\nInterpretation:")
    if metrics.accuracy >= 0.95:
        print("  ✓ EXCELLENT: Soft and hard predictions are very close (≥95% accuracy)")
    elif metrics.accuracy >= 0.90:
        print("  ✓ GOOD: Soft and hard predictions are reasonably close (≥90% accuracy)")
    elif metrics.accuracy >= 0.80:
        print("  ~ FAIR: Some difference exists, but within expected range")
    else:
        print("  ! SIGNIFICANT: Large difference detected - may need investigation")


def print_single_training_results(learned_metrics, baseline_metrics, alpha):
    """Print results for single training trial."""
    print("\n✓ Training and evaluation completed successfully!")

    print(f"\nLearned Model Metrics:")
    print(f"  Coverage:               {learned_metrics.coverage:.3f}")
    print(f"  Avg Claims Retained:    {learned_metrics.claims_retained:.3f}")
    print(f"  Precision:              {learned_metrics.precision:.3f}")

    print(f"\nBaseline Metrics:")
    print(f"  Coverage:               {baseline_metrics.coverage:.3f}")
    print(f"  Avg Claims Retained:    {baseline_metrics.claims_retained:.3f}")
    print(f"  Precision:              {baseline_metrics.precision:.3f}")

    # Validation
    print("\n" + "=" * 80)
    print("VALIDATION")
    print("=" * 80)

    target_coverage = 1 - alpha
    improvement = learned_metrics.claims_retained - baseline_metrics.claims_retained

    print(f"\n{'Metric':<30} {'Learned':<12} {'Baseline':<12} {'Improvement':<12}")
    print("-" * 66)
    print(f"{'Coverage':<30} {learned_metrics.coverage:<12.3f} {baseline_metrics.coverage:<12.3f} {learned_metrics.coverage - baseline_metrics.coverage:+.3f}")
    print(f"{'Claims Retained':<30} {learned_metrics.claims_retained:<12.3f} {baseline_metrics.claims_retained:<12.3f} {improvement:+.3f}")

    # Check validity
    coverage_valid = learned_metrics.coverage >= target_coverage
    improvement_positive = improvement > 0

    print("\nValidation Results:")
    if coverage_valid:
        print(f"  ✓ Coverage: {learned_metrics.coverage:.3f} >= {target_coverage:.2f}")
    else:
        print(f"  ✗ Coverage: {learned_metrics.coverage:.3f} < {target_coverage:.2f}")

    if improvement_positive:
        improvement_pct = (improvement / baseline_metrics.claims_retained * 100) if baseline_metrics.claims_retained > 0 else 0
        print(f"  ✓ Improvement: +{improvement:.3f} claims ({improvement_pct:+.1f}%)")
    else:
        print(f"  ✗ Improvement: {improvement:.3f} claims (worse than baseline)")


def print_aggregate_summary(eval_type: str, results_by_alpha):
    """Print summary table for aggregate results."""
    print("\n" + "=" * 120)
    print(f"{eval_type.upper()} EVALUATION SUMMARY")
    print("=" * 120)

    alphas = sorted(results_by_alpha.keys())

    if eval_type == 'calibration':
        print(f"{'Alpha':<10} {'N':<8} {'Mean Error':<15} {'Median Error':<15} {'Std Error':<15}")
        print("-" * 120)
        for alpha in alphas:
            results = results_by_alpha[alpha]
            print(f"{alpha:<10.3f} {len(results.metrics):<8} "
                  f"{results.mean_rel_diff:<15.2%} {results.median_rel_diff:<15.2%} "
                  f"{results.std_rel_diff:<15.2%}")

    elif eval_type == 'prediction':
        print(f"{'Alpha':<10} {'N':<8} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'Exact Match':<12}")
        print("-" * 120)
        for alpha in alphas:
            results = results_by_alpha[alpha]
            print(f"{alpha:<10.3f} {len(results.metrics):<8} "
                  f"{results.mean_accuracy:<12.3f} {results.mean_precision:<12.3f} "
                  f"{results.mean_recall:<12.3f} {results.exact_match_rate:<12.1%}")

    else:  # training
        print(f"{'Alpha':<10} {'N':<8} {'Learned Claims':<18} {'Baseline Claims':<18} {'Improvement':<18} {'Improvement %':<15}")
        print("-" * 120)
        for alpha in alphas:
            results = results_by_alpha[alpha]
            print(f"{alpha:<10.3f} {len(results.learned_metrics):<8} "
                  f"{results.avg_learned_claims_retained:<18.3f} "
                  f"{results.avg_baseline_claims_retained:<18.3f} "
                  f"{results.avg_improvement:<18.3f} "
                  f"{results.avg_improvement_pct:<15.1f}%")

    print("=" * 120)


def main():
    """Main entry point for the unified evaluation CLI."""
    args = create_parser().parse_args()

    # Load configuration
    config = get_config()

    # Determine mode
    mode = EvaluationMode.AGGREGATE if args.aggregate else EvaluationMode.SINGLE

    # Print header
    print_header(args.eval_type, mode.value)

    # Get dataset path
    dataset_path = args.dataset if args.dataset else config.get_dataset()
    print(f"Dataset: {dataset_path}")

    # Get hyperparameters
    hyperparam_mode = 'training' if args.eval_type == 'training' else 'evaluation'
    hyperparams = config.get_hyperparams(mode=hyperparam_mode)

    # Create runner
    comparison_type = ComparisonType(args.eval_type)
    runner = EvaluationRunner(comparison_type, config)

    if mode == EvaluationMode.SINGLE:
        # =====================================================================
        # SINGLE MODE
        # =====================================================================
        alpha = args.alpha if args.alpha else 0.1
        print(f"Alpha: {alpha}")
        print(f"Debug mode: {'ON' if args.debug else 'OFF'}")

        if args.eval_type != 'training':
            print(f"Example index: {args.index}")

        print(f"\nHyperparameters:")
        for key, value in hyperparams.items():
            print(f"  {key}: {value}")

        print("\n" + "=" * 80)
        print("RUNNING EVALUATION")
        print("=" * 80)

        # Create debugger for single mode
        debugger = FactualityDebugger(enabled=args.debug) if args.debug else None

        # Build kwargs
        kwargs = {
            'dataset_path': dataset_path,
            'alpha': alpha,
            'hyperparams': hyperparams,
            'debugger': debugger
        }

        if args.eval_type == 'training':
            training_config = config.get_training_config()
            if args.epochs:
                training_config['n_epochs'] = args.epochs
            kwargs['training_config'] = training_config
            kwargs['seed'] = args.seed
            kwargs['verbose'] = not args.no_debug

            # Run training
            learned_metrics, baseline_metrics = runner.run(mode, **kwargs)
            print_single_training_results(learned_metrics, baseline_metrics, alpha)

        else:
            kwargs['dataset_idx'] = args.index
            if args.eval_type == 'prediction':
                kwargs['prob_thresh'] = args.prob_thresh

            # Run comparison
            metrics = runner.run(mode, **kwargs)

            if args.eval_type == 'calibration':
                print_single_calibration_results(metrics, hyperparams)
            else:
                print_single_prediction_results(metrics)

    else:
        # =====================================================================
        # AGGREGATE MODE
        # =====================================================================
        alphas = [args.alpha] if args.alpha else config.get_alphas()
        print(f"Alpha levels: {alphas}")
        print(f"Debug mode: {'ON' if args.debug else 'OFF'}")

        print(f"\nHyperparameters:")
        for key, value in hyperparams.items():
            print(f"  {key}: {value}")

        # Create debugger for aggregate mode
        debugger = EvaluationDebugger(enabled=args.debug) if args.debug else None

        # Build kwargs
        kwargs = {
            'dataset_path': dataset_path,
            'alphas': alphas,
            'hyperparams': hyperparams,
            'debugger': debugger
        }

        if args.eval_type == 'training':
            training_config = config.get_training_config()
            if args.trials:
                training_config['n_trials'] = args.trials
            if args.epochs:
                training_config['n_epochs'] = args.epochs
            kwargs['training_config'] = training_config
        elif args.eval_type == 'prediction':
            kwargs['prob_thresh'] = args.prob_thresh

        print("\n" + "=" * 80)
        print("RUNNING AGGREGATE EVALUATION")
        print("=" * 80)

        # Run aggregate evaluation
        results_by_alpha = runner.run(mode, **kwargs)

        # Print summary
        print_aggregate_summary(args.eval_type, results_by_alpha)

        # Generate plots
        runner.generate_plots(results_by_alpha)

        # Export metrics
        runner.export_metrics(results_by_alpha)

    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
