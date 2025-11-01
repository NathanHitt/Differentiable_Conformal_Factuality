"""Summarize convergence test results from hyperparameter sweep."""

import json
import numpy as np
from pathlib import Path
from scipy import stats


def analyze_results(results_file):
    """Analyze a single convergence test result file."""
    with open(results_file, 'r') as f:
        data = json.load(f)

    config = data['config']
    results = data['results']
    trials = results['trials']

    # Extract temperature values and threshold distances
    temp_values = []
    threshold_dists = []

    for trial in trials:
        for temp_result in trial['temp_sweep']:
            temp = temp_result['temp']
            dist = temp_result['threshold_distance']

            if temp not in [t for t, _ in zip(temp_values, threshold_dists)]:
                temp_values.append(temp)
                threshold_dists.append([])

            idx = [i for i, t in enumerate(temp_values) if t == temp][0]
            threshold_dists[idx].append(dist)

    # Compute statistics per temperature
    temp_stats = []
    for temp, dists in zip(temp_values, threshold_dists):
        temp_stats.append({
            'temp': temp,
            'mean_dist': np.mean(dists),
            'std_dist': np.std(dists)
        })

    # Sort by temperature
    temp_stats = sorted(temp_stats, key=lambda x: x['temp'], reverse=True)

    # Compute Spearman correlation
    temps = [s['temp'] for s in temp_stats]
    means = [s['mean_dist'] for s in temp_stats]

    rho, p_value = stats.spearmanr(temps, means)

    return {
        'name': config['name'],
        'description': config['description'],
        'beta': config['beta'],
        'temp_stats': temp_stats,
        'spearman_rho': rho,
        'spearman_p': p_value,
        'converging': p_value < 0.05 and rho < 0  # Negative correlation = converging
    }


def main():
    print("="*80)
    print("CONVERGENCE TEST RESULTS SUMMARY")
    print("="*80)
    print()

    results_dir = Path("results/convergence/hyperparameter_sweep")

    # Find all result files
    result_files = sorted(results_dir.glob("temp_beta*_results.json"))

    all_summaries = []

    for result_file in result_files:
        print(f"\n{'='*80}")
        summary = analyze_results(result_file)
        all_summaries.append(summary)

        print(f"TEST: {summary['name']}")
        print(f"Description: {summary['description']}")
        print(f"Beta: {summary['beta']}")
        print(f"\nResults:")
        print(f"  temp   | threshold_dist (mean ± std)")
        print(f"  " + "-"*40)

        for stat in summary['temp_stats']:
            print(f"  {stat['temp']:6.2f} | {stat['mean_dist']:8.4f} ± {stat['std_dist']:6.4f}")

        print(f"\nSpearman correlation: ρ = {summary['spearman_rho']:.3f}, p = {summary['spearman_p']:.4f}")

        if summary['converging']:
            print("✓ CONVERGING (p < 0.05, negative correlation)")
        else:
            print("✗ Not converging")

    # Overall summary
    print(f"\n{'='*80}")
    print("OVERALL SUMMARY")
    print(f"{'='*80}")
    print(f"\nTested configurations:")

    for summary in all_summaries:
        status = "✓ CONVERGING" if summary['converging'] else "✗ Not converging"
        print(f"  {summary['name']:<15} (beta={summary['beta']:<5.1f}): {status} (ρ={summary['spearman_rho']:+.3f}, p={summary['spearman_p']:.4f})")

    n_converging = sum(1 for s in all_summaries if s['converging'])
    print(f"\nConverging: {n_converging}/{len(all_summaries)} configurations")
    print("="*80)


if __name__ == "__main__":
    main()
