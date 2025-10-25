"""
Run All Evaluations

This script runs all three aggregate evaluations sequentially:
1. Calibration comparison (hard vs soft tau thresholds)
2. Prediction comparison (hard vs soft prediction sets)
3. Training evaluation (learned vs baseline models)

All evaluations use hyperparameters from evaluation_config.json. If per-alpha
hyperparameters are configured, they will be used automatically.

Usage:
    # Run all evaluations with current config
    python run_all_evaluations.py              # Run all with defaults
    python run_all_evaluations.py --debug      # Enable debug output
    python run_all_evaluations.py --quick      # Quick mode (fewer trials)

    # Import optimal hyperparameters from optimization results
    python run_all_evaluations.py --import-optimal-hyperparams ./results

    # Then run evaluations with optimal hyperparameters
    python run_all_evaluations.py
"""

import sys
import argparse
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

# Add parent directory for src imports
sys.path.append(str(Path(__file__).parent.parent))

# Add tests directory for evaluation imports
sys.path.append(str(Path(__file__).parent))
from evaluation_config import get_config, EvaluationConfig
from evaluation_framework import EvaluationRunner, ComparisonType, EvaluationMode
from src.debugger import EvaluationDebugger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run all aggregate evaluations with default config values'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug output for progress tracking'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick mode: use fewer trials for training (5 instead of default)'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Override dataset path (default: from config)'
    )
    parser.add_argument(
        '--import-optimal-hyperparams',
        type=str,
        metavar='RESULTS_DIR',
        help='Import optimal hyperparameters from optimization results directory'
    )
    parser.add_argument(
        '--optimization-dataset-name',
        type=str,
        default='finqa',
        help='Dataset name in optimization results (default: finqa)'
    )
    return parser.parse_args()


def print_banner(text: str):
    """Print a nice banner."""
    width = 100
    print("\n" + "=" * width)
    print(text.center(width))
    print("=" * width + "\n")


def import_optimal_hyperparams(
    results_dir: str,
    dataset_name: str = "finqa",
    config: EvaluationConfig = None
) -> Dict[float, Dict[str, Any]]:
    """
    Import optimal hyperparameters from optimization results.

    Reads the optimization results CSV files and extracts the best hyperparameters
    for each alpha level. Updates the evaluation config if provided.

    Args:
        results_dir: Path to optimization results directory
        dataset_name: Dataset name subdirectory (e.g., 'finqa')
        config: EvaluationConfig to update (optional)

    Returns:
        Dictionary mapping alpha -> hyperparameters dict
    """
    results_path = Path(results_dir) / dataset_name
    summary_path = results_path / 'alpha_sweep_summary.csv'
    all_results_path = results_path / 'alpha_sweep_all_results.csv'

    print_banner("IMPORTING OPTIMAL HYPERPARAMETERS")
    print(f"Results directory: {results_path}")

    # Check files exist
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")
    if not all_results_path.exists():
        raise FileNotFoundError(f"All results file not found: {all_results_path}")

    # Load results
    print(f"\nLoading optimization results...")
    summary = pd.read_csv(summary_path)
    all_results = pd.read_csv(all_results_path)

    print(f"  ✓ Summary: {len(summary)} alpha levels")
    print(f"  ✓ All results: {len(all_results)} trials")

    # Extract optimal hyperparams for each alpha
    optimal_per_alpha = {}
    print(f"\nExtracting optimal hyperparameters per alpha:")
    print("-" * 100)

    for _, row in summary.iterrows():
        alpha = row['alpha']
        target_coverage = row['target_coverage']

        # Get all results for this alpha
        alpha_results = all_results[all_results['alpha'] == alpha]

        # Find best: highest claims_retained with coverage >= target
        valid = alpha_results[alpha_results['hard_coverage'] >= target_coverage]

        if valid.empty:
            print(f"  WARNING: No valid results for α={alpha:.3f} (coverage >= {target_coverage:.3f})")
            continue

        # Get best trial (highest claims retained)
        best_idx = valid['hard_avg_claims_retained'].idxmax()
        best = valid.loc[best_idx]

        # Extract hyperparameters
        hyperparam_keys = ['temp', 'beta', 'gamma', 'lambda_', 'lr', 'cal_ratio', 'train_ratio', 'val_ratio']
        optimal_hyperparams = {}
        for key in hyperparam_keys:
            if key in best:
                optimal_hyperparams[key] = best[key]

        optimal_per_alpha[alpha] = optimal_hyperparams

        print(f"  α={alpha:.3f}: coverage={best['hard_coverage']:.3f}, "
              f"claims={best['hard_avg_claims_retained']:.3f}, "
              f"temp={optimal_hyperparams.get('temp', 'N/A')}, "
              f"beta={optimal_hyperparams.get('beta', 'N/A')}, "
              f"lr={optimal_hyperparams.get('lr', 'N/A')}")

    print("-" * 100)
    print(f"\n✓ Extracted optimal hyperparameters for {len(optimal_per_alpha)} alpha levels")

    # Update config if provided
    if config is not None:
        print(f"\nUpdating evaluation configuration...")

        # Set per-alpha hyperparams
        for alpha, hyperparams in optimal_per_alpha.items():
            config.set_per_alpha_hyperparams(alpha, hyperparams)

        # Enable per-alpha mode
        config.enable_per_alpha_mode()

        # Check if n_folds info is available in results
        if 'n_folds' in all_results.columns and not all_results['n_folds'].isna().all():
            n_folds = int(all_results['n_folds'].iloc[0])
            print(f"\n  Detected {n_folds} folds in optimization results")
            print(f"  Setting evaluation n_trials to {n_folds} to match optimization seeds")
            config.config['training']['n_trials'] = n_folds

        # Save config
        config.save()

        print(f"✓ Configuration updated and saved")
        print(f"  Mode: per_alpha")
        print(f"  Alphas configured: {list(optimal_per_alpha.keys())}")
        print(f"  Evaluation n_trials: {config.config['training']['n_trials']}")

    return optimal_per_alpha


def run_evaluation(
    eval_type: ComparisonType,
    config,
    dataset_path: str,
    alphas: list,
    hyperparams: dict,
    debugger: EvaluationDebugger,
    training_config: dict = None
):
    """
    Run a single aggregate evaluation.

    Args:
        eval_type: Type of evaluation to run
        config: Configuration object
        dataset_path: Path to dataset
        alphas: List of alpha values
        hyperparams: Hyperparameters dict
        debugger: Debugger for progress tracking
        training_config: Training config (for training evaluation only)

    Returns:
        Results dictionary mapping alpha -> Results object
    """
    print_banner(f"Running {eval_type.value.upper()} Evaluation")

    # Create runner
    runner = EvaluationRunner(eval_type, config)

    # Build kwargs
    kwargs = {
        'dataset_path': dataset_path,
        'alphas': alphas,
        'hyperparams': hyperparams,
        'debugger': debugger
    }

    # Add training-specific kwargs
    if eval_type == ComparisonType.TRAINING and training_config:
        kwargs['training_config'] = training_config

    # Add prediction-specific kwargs
    if eval_type == ComparisonType.PREDICTION:
        kwargs['prob_thresh'] = config.config.get('prediction', {}).get('prob_thresh', 0.5)

    # Run aggregate evaluation
    start_time = datetime.now()
    results_by_alpha = runner.run(EvaluationMode.AGGREGATE, **kwargs)
    elapsed = (datetime.now() - start_time).total_seconds()

    # Generate plots
    print(f"\nGenerating plots...")
    runner.generate_plots(results_by_alpha)

    # Export metrics
    print(f"Exporting metrics...")
    runner.export_metrics(results_by_alpha)

    print(f"\n✓ {eval_type.value.capitalize()} evaluation complete in {elapsed:.1f}s")

    return results_by_alpha


def print_final_summary(calibration_results, prediction_results, training_results):
    """Print a final summary of all evaluations."""
    print_banner("FINAL SUMMARY - ALL EVALUATIONS")

    # Calibration
    print("1. CALIBRATION (Hard vs Soft Tau)")
    print("-" * 100)
    alphas = sorted(calibration_results.keys())
    for alpha in alphas[:3]:  # Show first 3 alphas
        results = calibration_results[alpha]
        print(f"  α={alpha:.3f}: Mean error {results.mean_rel_diff:.2%}, "
              f"Median error {results.median_rel_diff:.2%} "
              f"({len(results.metrics)} examples)")
    if len(alphas) > 3:
        print(f"  ... and {len(alphas) - 3} more alpha levels")

    # Prediction
    print("\n2. PREDICTION (Hard vs Soft Prediction Sets)")
    print("-" * 100)
    for alpha in alphas[:3]:
        results = prediction_results[alpha]
        print(f"  α={alpha:.3f}: Accuracy {results.mean_accuracy:.3f}, "
              f"Exact match {results.exact_match_rate:.1%} "
              f"({len(results.metrics)} examples)")
    if len(alphas) > 3:
        print(f"  ... and {len(alphas) - 3} more alpha levels")

    # Training
    print("\n3. TRAINING (Learned vs Baseline)")
    print("-" * 100)
    for alpha in alphas[:3]:
        results = training_results[alpha]
        improvement_pct = results.avg_improvement_pct
        status = "✓" if improvement_pct > 0 else "✗"
        print(f"  α={alpha:.3f}: Learned {results.avg_learned_claims_retained:.3f} claims, "
              f"Baseline {results.avg_baseline_claims_retained:.3f} claims, "
              f"{status} Improvement {improvement_pct:+.1f}% "
              f"({len(results.learned_metrics)} trials)")
    if len(alphas) > 3:
        print(f"  ... and {len(alphas) - 3} more alpha levels")

    print("\n" + "=" * 100)
    print("All results saved to tests/plots/")
    print("  - Calibration: tests/plots/calibration/")
    print("  - Prediction:  tests/plots/prediction/")
    print("  - Training:    tests/plots/training/")
    print("=" * 100)


def main():
    """Main entry point."""
    args = parse_args()

    # Handle import-only mode
    if args.import_optimal_hyperparams:
        config = get_config()
        import_optimal_hyperparams(
            results_dir=args.import_optimal_hyperparams,
            dataset_name=args.optimization_dataset_name,
            config=config
        )
        print("\n✓ Import complete! Re-run without --import-optimal-hyperparams to use them.")
        return

    print_banner("RUN ALL AGGREGATE EVALUATIONS")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Debug mode: {'ON' if args.debug else 'OFF'}")

    # Load configuration
    config = get_config()

    # Get common parameters
    dataset_path = args.dataset if args.dataset else config.get_dataset()
    alphas = config.get_alphas()

    print(f"\nConfiguration:")
    print(f"  Dataset: {dataset_path}")
    print(f"  Alpha levels: {alphas}")

    # Show hyperparameter mode
    if 'mode' in config.config['hyperparams']:
        mode = config.config['hyperparams']['mode']
        print(f"  Hyperparameter mode: {mode}")
        if mode == 'per_alpha':
            n_configured = len(config.config['hyperparams']['per_alpha'])
            print(f"  Per-alpha configs: {n_configured} alphas")

    # Create debugger
    debugger = EvaluationDebugger(enabled=args.debug)

    # ===========================================================================
    # 1. CALIBRATION EVALUATION
    # ===========================================================================
    # Use None for hyperparams to enable per-alpha mode if configured
    calibration_results = run_evaluation(
        ComparisonType.CALIBRATION,
        config,
        dataset_path,
        alphas,
        None,  # Let evaluation framework get per-alpha hyperparams
        debugger
    )

    # ===========================================================================
    # 2. PREDICTION EVALUATION
    # ===========================================================================
    prediction_results = run_evaluation(
        ComparisonType.PREDICTION,
        config,
        dataset_path,
        alphas,
        None,  # Let evaluation framework get per-alpha hyperparams
        debugger
    )

    # ===========================================================================
    # 3. TRAINING EVALUATION
    # ===========================================================================
    training_config = config.get_training_config()

    # Quick mode: reduce number of trials
    if args.quick:
        training_config['n_trials'] = 5
        print("\n⚡ Quick mode enabled: Using 5 trials instead of default")

    print(f"\nTraining configuration:")
    for key, value in training_config.items():
        print(f"  {key}: {value}")

    training_results = run_evaluation(
        ComparisonType.TRAINING,
        config,
        dataset_path,
        alphas,
        None,  # Let evaluation framework get per-alpha hyperparams
        debugger,
        training_config
    )

    # ===========================================================================
    # FINAL SUMMARY
    # ===========================================================================
    print_final_summary(calibration_results, prediction_results, training_results)

    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n✓ All evaluations completed successfully!")


if __name__ == "__main__":
    main()
