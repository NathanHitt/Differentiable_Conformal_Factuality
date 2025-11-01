"""
Full Hyperparameter Optimization Pipeline

Runs all configs in config/optimization/, selects the best one based on
claim retention boost, then runs final comparison plots.

Usage:
    python3.10 src/optimization/full_optimization_pipeline.py [--dry-run]
"""

import sys
import os
import json
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple
import argparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tqdm import tqdm


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a JSON configuration file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def run_optimization(config_path: str, log_file: str) -> Dict[str, Any]:
    """
    Run hyperparameter optimization for a single config.

    Returns results dict with metrics.
    """
    print(f"\n{'='*80}")
    print(f"Running optimization: {Path(config_path).stem}")
    print(f"{'='*80}\n")

    # Run the optimization script
    # Note: We send newline to stdin to automatically confirm the prompt
    cmd = f"python3.10 src/optimization/optimization_cli.py --config {config_path}"

    with open(log_file, 'a') as log:
        log.write(f"\n{'='*80}\n")
        log.write(f"Config: {config_path}\n")
        log.write(f"Started: {datetime.now()}\n")
        log.write(f"{'='*80}\n\n")

        process = subprocess.Popen(
            cmd,
            shell=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        # Send newline to bypass confirmation prompt
        process.stdin.write('\n')
        process.stdin.flush()
        process.stdin.close()

        # Stream output to both terminal and log
        for line in process.stdout:
            print(line, end='')
            log.write(line)
            log.flush()

        process.wait()

        log.write(f"\nFinished: {datetime.now()}\n")
        log.write(f"Exit code: {process.returncode}\n")

    if process.returncode != 0:
        print(f"⚠️  Optimization failed for {config_path}")
        return None

    # Load results
    config = load_config(config_path)
    output_file = Path(config['output_dir']) / f"{config['output_filename']}.json"

    if not output_file.exists():
        print(f"⚠️  Results file not found: {output_file}")
        return None

    with open(output_file, 'r') as f:
        results = json.load(f)

    return results


def compute_retention_boost(results: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Compute claim retention boost compared to hard baseline.

    Returns (boost, best_hyperparams) where boost is the average increase
    in claim retention (precision) across alphas.
    """
    if 'results' not in results:
        return 0.0, {}

    alpha_results = results['results']

    total_boost = 0.0
    count = 0
    best_hyperparams = None

    for alpha_data in alpha_results.values():
        if 'learned' not in alpha_data or 'baseline' not in alpha_data:
            continue

        # Use precision (avg_claims_retained) as the retention metric
        learned_retention = alpha_data['learned'].get('avg_claims_retained', 0.0)
        baseline_retention = alpha_data['baseline'].get('avg_claims_retained', 0.0)

        boost = learned_retention - baseline_retention
        total_boost += boost
        count += 1

        # Store hyperparameters (same across all alphas for a given config)
        if best_hyperparams is None and 'hyperparams' in alpha_data:
            best_hyperparams = alpha_data['hyperparams']

    avg_boost = total_boost / count if count > 0 else 0.0
    return avg_boost, best_hyperparams if best_hyperparams else {}


def select_best_config(all_results: List[Tuple[str, Dict[str, Any]]], log_file: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """
    Select the best configuration based on retention boost.

    Returns (config_path, results, best_hyperparams) tuple.
    """
    print(f"\n{'='*80}")
    print("SELECTING BEST CONFIGURATION")
    print(f"{'='*80}\n")

    with open(log_file, 'a') as log:
        log.write(f"\n{'='*80}\n")
        log.write("BEST CONFIGURATION SELECTION\n")
        log.write(f"{'='*80}\n\n")

        config_scores = []

        for config_path, results in all_results:
            if results is None:
                continue

            boost, hyperparams = compute_retention_boost(results)
            config_scores.append((config_path, results, boost, hyperparams))

            msg = f"{Path(config_path).stem}: retention boost = {boost:+.4f}\n"
            print(msg, end='')
            log.write(msg)

        if not config_scores:
            raise ValueError("No valid results found!")

        # Sort by boost (descending)
        config_scores.sort(key=lambda x: x[2], reverse=True)

        best_config_path, best_results, best_boost, best_hyperparams = config_scores[0]

        msg = f"\n✓ Best config: {Path(best_config_path).stem}\n"
        msg += f"  Retention boost: {best_boost:+.4f}\n"
        print(msg)
        log.write(f"\n{msg}")

        # Log best hyperparameters
        log.write("\nBest hyperparameters:\n")
        for key, value in best_hyperparams.items():
            if not key.startswith('hard_'):  # Skip hard baseline metrics
                log.write(f"  {key}: {value}\n")

    return best_config_path, best_results, best_hyperparams


def run_final_comparison(best_config_path: str, best_hyperparams: Dict[str, Any], log_file: str):
    """
    Run final comparison plots using the best hyperparameters.
    """
    print(f"\n{'='*80}")
    print("RUNNING FINAL COMPARISON")
    print(f"{'='*80}\n")

    # Load config to get dataset and feature info
    config = load_config(best_config_path)

    # Create comparison config
    comparison_config = {
        "dataset_path": config['dataset_path'],
        "feature_cols": config['feature_cols'],
        "alphas": config['alphas'],
        "n_trials": 100,  # More trials for final comparison
        "seed": 42,
        "output_dir": "results/ablation/final_optimized",

        # Best hyperparameters
        "soft_hyperparams": {
            "C": config['base_hyperparams'].get('C', 6.0),
            "beta_mix": config['base_hyperparams'].get('beta_mix', 0.5),
            "temp": best_hyperparams.get('temp', 0.2),
            "beta": best_hyperparams.get('beta', 20.0),
            "gamma": best_hyperparams.get('gamma', 1.0),
            "lambda_": best_hyperparams.get('lambda_', 1.0),
            "violation_mode": best_hyperparams.get('violation_mode', 'exponential'),
            "squash_temp": best_hyperparams.get('squash_temp', 1.0),
            "eps_q": best_hyperparams.get('eps_q', 1e-4),  # Soft quantile regularization
            "margin": 20.0
        },

        "hard_params": {
            "beta": config['base_hyperparams'].get('beta_mix', 0.5)
        }
    }

    # Save comparison config
    comparison_config_path = "config/ablation/final_comparison_optimized.json"
    os.makedirs(Path(comparison_config_path).parent, exist_ok=True)
    with open(comparison_config_path, 'w') as f:
        json.dump(comparison_config, f, indent=2)

    print(f"Created comparison config: {comparison_config_path}")

    # Log the config
    with open(log_file, 'a') as log:
        log.write(f"\n{'='*80}\n")
        log.write("FINAL COMPARISON CONFIGURATION\n")
        log.write(f"{'='*80}\n\n")
        log.write(json.dumps(comparison_config, indent=2))
        log.write("\n\n")

    # Run comparison
    cmd = f"python3.10 src/ablation/comparison_runner.py {comparison_config_path}"

    print(f"\nRunning: {cmd}\n")

    with open(log_file, 'a') as log:
        log.write(f"Running comparison: {cmd}\n\n")

        process = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        # Stream output
        for line in process.stdout:
            print(line, end='')
            log.write(line)
            log.flush()

        process.wait()

        log.write(f"\nComparison finished: {datetime.now()}\n")
        log.write(f"Exit code: {process.returncode}\n")

    if process.returncode == 0:
        print(f"\n✓ Comparison complete! Results in: {comparison_config['output_dir']}")
    else:
        print(f"\n⚠️  Comparison failed with exit code {process.returncode}")


def main():
    parser = argparse.ArgumentParser(description="Full hyperparameter optimization pipeline")
    parser.add_argument('--dry-run', action='store_true', help="List configs without running")
    parser.add_argument('--configs', nargs='+', help="Specific configs to run (optional)")
    args = parser.parse_args()

    # Setup
    config_dir = Path("config/optimization")
    log_dir = Path("results/optimization")
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"full_pipeline_{timestamp}.log"

    # Find all optimization configs
    if args.configs:
        config_files = [config_dir / f"{c}.json" if not c.endswith('.json') else config_dir / c
                       for c in args.configs]
        config_files = [c for c in config_files if c.exists()]
    else:
        config_files = sorted(config_dir.glob("hyperparam_search_*.json"))

    if not config_files:
        print("No configuration files found!")
        return

    print(f"{'='*80}")
    print("FULL HYPERPARAMETER OPTIMIZATION PIPELINE")
    print(f"{'='*80}")
    print(f"Found {len(config_files)} configuration(s):")
    for cf in config_files:
        print(f"  - {cf.stem}")
    print(f"\nLog file: {log_file}")

    if args.dry_run:
        print("\n[DRY RUN] Exiting without running optimizations.")
        return

    # Initialize log
    with open(log_file, 'w') as log:
        log.write(f"Full Hyperparameter Optimization Pipeline\n")
        log.write(f"Started: {datetime.now()}\n")
        log.write(f"{'='*80}\n\n")
        log.write(f"Configuration files:\n")
        for cf in config_files:
            log.write(f"  - {cf}\n")
        log.write("\n")

    # Run optimizations
    all_results = []

    for config_path in tqdm(config_files, desc="Optimization configs", unit="config"):
        results = run_optimization(str(config_path), str(log_file))
        all_results.append((str(config_path), results))

    # Select best configuration
    best_config_path, _best_results, best_hyperparams = select_best_config(all_results, str(log_file))

    # Run final comparison
    run_final_comparison(best_config_path, best_hyperparams, str(log_file))

    # Final summary
    print(f"\n{'='*80}")
    print("PIPELINE COMPLETE")
    print(f"{'='*80}")
    print(f"Log file: {log_file}")
    print(f"Best config: {Path(best_config_path).stem}")
    print(f"Final comparison results: results/ablation/final_optimized")

    with open(log_file, 'a') as log:
        log.write(f"\n{'='*80}\n")
        log.write("PIPELINE COMPLETE\n")
        log.write(f"Finished: {datetime.now()}\n")
        log.write(f"{'='*80}\n")


if __name__ == "__main__":
    main()
