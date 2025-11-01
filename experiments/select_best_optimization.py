"""
Manually select the best optimization configuration.

This script loads all optimization results and selects the best one based on
retention boost (learned vs baseline).
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple


def compute_retention_boost(results: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Compute retention boost for a configuration.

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


def main():
    # Find all optimization results in results/math/
    results_dir = Path("results/math")
    result_files = sorted(results_dir.glob("optimization_results_*.json"))

    if not result_files:
        print("No optimization result files found in results/math/")
        return

    print("="*80)
    print("SELECTING BEST OPTIMIZATION CONFIGURATION")
    print("="*80)
    print(f"Found {len(result_files)} result files:\n")

    config_scores = []

    for result_file in result_files:
        print(f"Loading: {result_file.name}")

        with open(result_file, 'r') as f:
            results = json.load(f)

        boost, hyperparams = compute_retention_boost(results)
        config_scores.append((result_file, results, boost, hyperparams))

        print(f"  Retention boost: {boost:+.4f}")
        print()

    if not config_scores:
        print("No valid results found!")
        return

    # Sort by boost (descending)
    config_scores.sort(key=lambda x: x[2], reverse=True)

    print("="*80)
    print("RANKING")
    print("="*80)

    for i, (result_file, results, boost, hyperparams) in enumerate(config_scores, 1):
        config_name = result_file.stem.replace('optimization_results_', '')
        print(f"{i}. {config_name:30s}: {boost:+.4f}")

    print()
    print("="*80)
    print("BEST CONFIGURATION")
    print("="*80)

    best_file, best_results, best_boost, best_hyperparams = config_scores[0]
    best_config_name = best_file.stem.replace('optimization_results_', '')

    print(f"Config: {best_config_name}")
    print(f"Retention boost: {best_boost:+.4f}")
    print()
    print("Best hyperparameters:")
    for key, value in best_hyperparams.items():
        if not key.startswith('hard_'):  # Skip hard baseline metrics
            print(f"  {key}: {value}")

    # Save best config info
    output = {
        'best_config': best_config_name,
        'retention_boost': best_boost,
        'hyperparams': best_hyperparams,
        'ranking': [
            {
                'config': f.stem.replace('optimization_results_', ''),
                'boost': float(boost)
            }
            for f, _, boost, _ in config_scores
        ]
    }

    output_file = Path("results/math/best_config_selection.json")
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n✓ Saved best config selection to: {output_file}")


if __name__ == '__main__':
    main()
