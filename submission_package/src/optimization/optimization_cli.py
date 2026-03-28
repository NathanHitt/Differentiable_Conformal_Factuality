"""
Unified Hyperparameter Optimization CLI

This provides a command-line interface for running hyperparameter searches
using the unified optimization framework.

Usage:
    # Use default config
    python optimization_cli.py

    # Use custom config
    python optimization_cli.py --config configs/my_search.json

    # Quick mode (fewer alphas/trials for testing)
    python3.10 optimization_cli.py --quick

    # Override workers
    python optimization_cli.py --workers 8

    # Enable debug mode (detailed analysis of top 3 models)
    python optimization_cli.py --debug

    # Exclude models that reject all claims
    python optimization_cli.py --exclude-perfect-coverage

    # Show config without running
    python optimization_cli.py --show-config
"""

import sys
import os
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.optimization.optimization_config import SearchConfig
from src.optimization.optimization_framework import HyperparamSearch


def create_parser():
    """Create argument parser for optimization CLI."""
    parser = argparse.ArgumentParser(
        description='Hyperparameter optimization for conformal factuality',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default config
  %(prog)s

  # Use custom config file
  %(prog)s --config configs/custom_search.json

  # Quick test mode
  %(prog)s --quick

  # Use 8 parallel workers
  %(prog)s --workers 8

  # Enable debug mode for detailed model analysis
  %(prog)s --debug

  # Exclude models that reject all claims (coverage=1.0)
  %(prog)s --exclude-perfect-coverage

  # Show configuration without running
  %(prog)s --show-config
        """
    )

    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to search configuration JSON file (default: create from defaults)'
    )

    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (overrides config)'
    )

    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick mode: use fewer alphas and trials for testing'
    )

    parser.add_argument(
        '--no-baseline',
        action='store_true',
        help='Skip baseline evaluation'
    )

    parser.add_argument(
        '--save-models',
        action='store_true',
        help='Save trained models to disk'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for results (overrides config)'
    )

    parser.add_argument(
        '--show-config',
        action='store_true',
        help='Show configuration and exit (do not run search)'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode (detailed analysis of top 3 models per alpha)'
    )

    parser.add_argument(
        '--exclude-perfect-coverage',
        action='store_true',
        help='Exclude models with coverage=1.0 (reject all claims) from best model selection'
    )

    parser.add_argument(
        '--no-resume',
        action='store_true',
        help='Start fresh instead of resuming from checkpoint'
    )

    return parser


def create_default_config() -> SearchConfig:
    """
    Create default search configuration.

    Returns:
        Default SearchConfig instance
    """
    return SearchConfig(
        alphas=[0.02, 0.03, 0.05, 0.10, 0.20],
        dataset_path='data/NEW_finqa_open_subclaims_with_scores_&_graphs_computed_risk_scre.json',
        base_hyperparams={
            'C': 6.0,
            'beta_mix': 1.0  # No beta mixing helps logistic regression learn cleaner
        },
        search_space={
            # Model hyperparameters
            'temp': [0.1, 0.2],
            'beta': [20, 40, 60],
            'gamma': [1.0],
            'lambda_': [1.0],
            # Training configuration
            'lr': [0.015, 0.02],
            'cal_ratio': [0.3, 0.5, 0.7],
            'train_ratio': [0.55, 0.6, 0.7, 0.75],
            'val_ratio': [0.10, 0.15, 0.20]
        },
        training_config={
            'n_epochs': 100,
            'seed': 42
        },
        evaluate_baseline=True,
        baseline_n_trials=100,
        n_workers=6,
        save_models=False,
        output_dir='./results'
    )


def main():
    """Main entry point for optimization CLI."""
    args = create_parser().parse_args()

    print("\n" + "=" * 80)
    print("HYPERPARAMETER OPTIMIZATION")
    print("=" * 80)

    # Load or create configuration
    if args.config:
        print(f"Loading configuration from: {args.config}")
        config = SearchConfig.from_json(args.config)
    else:
        print("Using default configuration")
        config = create_default_config()

    # Apply command-line overrides
    if args.workers is not None:
        print(f"Overriding workers: {config.n_workers} → {args.workers}")
        config.n_workers = args.workers

    if args.output_dir:
        print(f"Overriding output directory: {config.output_dir} → {args.output_dir}")
        config.output_dir = args.output_dir

    if args.no_baseline:
        print("Disabling baseline evaluation")
        config.evaluate_baseline = False

    if args.save_models:
        print("Enabling model saving")
        config.save_models = True

    if args.debug:
        print("Enabling debug mode (detailed analysis of top 3 models)")
        config.debug_mode = True

    if args.exclude_perfect_coverage:
        print("Excluding models with perfect coverage (reject all claims)")
        config.exclude_perfect_coverage = True

    if args.quick:
        print("\n⚡ QUICK MODE ENABLED")
        config.quick_mode()
        print(f"  - Alphas reduced to: {config.alphas}")
        print(f"  - Baseline trials reduced to: {config.baseline_n_trials}")
        print(f"  - Epochs reduced to: {config.training_config.get('n_epochs', 'N/A')}")

    # Show configuration
    print("\n" + config.summary())

    # Exit if just showing config
    if args.show_config:
        print("\n(Exiting: --show-config flag was set)\n")
        return

    # Confirm before running (if not quick mode)
    if not args.quick:
        print("\n" + "=" * 80)
        total_trials = sum(config.get_n_combinations(a) for a in config.alphas)
        print(f"WARNING: This will run {total_trials} training trials.")
        if config.evaluate_baseline:
            print(f"         Plus {len(config.alphas) * config.baseline_n_trials} baseline trials.")
        print("\nPress Ctrl+C to cancel, or Enter to continue...")
        print("=" * 80)
        try:
            input()
        except KeyboardInterrupt:
            print("\n\nCancelled by user.\n")
            return

    # Run search
    print("\n" + "=" * 80)
    print("STARTING HYPERPARAMETER SEARCH")
    print("=" * 80)

    search = HyperparamSearch(config)
    results = search.run_alpha_sweep(resume=not args.no_resume)

    # Save results
    save_dir = search.save_results(results)

    # Print final summary
    print("\n" + "=" * 80)
    print("SEARCH COMPLETE!")
    print("=" * 80)
    print(f"\nResults saved to: {save_dir}")
    print("\nTop Results (by alpha):")
    print(results['summary'].to_string(index=False))

    if config.evaluate_baseline and 'improvement' in results['summary'].columns:
        mean_improvement = results['summary']['improvement'].mean()
        print(f"\nMean improvement over baseline: {mean_improvement:+.3f} claims")

    print("\n✅ Done!\n")


if __name__ == "__main__":
    import torch
    import numpy as np

    # Set number of threads for better parallel performance
    torch.set_num_threads(1)
    np.random.seed(42)

    main()
