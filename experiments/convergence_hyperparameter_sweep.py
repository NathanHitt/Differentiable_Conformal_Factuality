"""
Comprehensive convergence testing across multiple hyperparameters.

Tests convergence of:
- temp (temperature for soft keep sigmoid)
- beta (softmax sharpness for soft argmax)
- squash_temp (temperature for violation squashing)

on synthetic data with diverse scores and mixed labels.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
from pathlib import Path

# Import the simple convergence test function
from src.convergence_ablation.simple_convergence_test import run_simple_convergence_test


def run_hyperparameter_sweep():
    """Run convergence tests across multiple hyperparameter configurations."""

    print("="*80)
    print("HYPERPARAMETER CONVERGENCE SWEEP ON SYNTHETIC DATA")
    print("="*80)
    print()

    # Create output directory
    output_dir = Path("results/convergence/hyperparameter_sweep")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Hyperparameter configurations to test
    configs = [
        # Test 1: temp convergence with low beta (soft argmax)
        {
            'name': 'temp_beta1',
            'description': 'Temperature convergence with beta=1.0 (soft argmax)',
            'dataset_path': 'data/synthetic_convergence_test.json',
            'alpha': 0.05,
            'n_trials': 20,
            'temp_values': [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
            'beta': 1.0,
            'squash_temp': 0.01,
            'C': 6.0,
            'beta_mix': 0.5,
            'seed': 42
        },
        # Test 2: temp convergence with medium beta
        {
            'name': 'temp_beta5',
            'description': 'Temperature convergence with beta=5.0 (medium argmax)',
            'dataset_path': 'data/synthetic_convergence_test.json',
            'alpha': 0.05,
            'n_trials': 20,
            'temp_values': [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
            'beta': 5.0,
            'squash_temp': 0.01,
            'C': 6.0,
            'beta_mix': 0.5,
            'seed': 42
        },
        # Test 3: temp convergence with high beta (approaching hard)
        {
            'name': 'temp_beta20',
            'description': 'Temperature convergence with beta=20.0 (sharp argmax)',
            'dataset_path': 'data/synthetic_convergence_test.json',
            'alpha': 0.05,
            'n_trials': 20,
            'temp_values': [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
            'beta': 20.0,
            'squash_temp': 0.01,
            'C': 6.0,
            'beta_mix': 0.5,
            'seed': 42
        },
        # Test 4: beta convergence with fixed temp
        {
            'name': 'beta_temp0.2',
            'description': 'Beta convergence with fixed temp=0.2',
            'dataset_path': 'data/synthetic_convergence_test.json',
            'alpha': 0.05,
            'n_trials': 20,
            'temp_values': [0.2],  # Fixed temp
            'beta': None,  # Will sweep beta instead
            'beta_values': [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0],
            'squash_temp': 0.01,
            'C': 6.0,
            'beta_mix': 0.5,
            'seed': 42
        },
        # Test 5: squash_temp convergence with fixed temp and beta
        {
            'name': 'squash_temp',
            'description': 'Squash temperature convergence with fixed temp=0.2, beta=5.0',
            'dataset_path': 'data/synthetic_convergence_test.json',
            'alpha': 0.05,
            'n_trials': 20,
            'temp_values': [0.2],  # Fixed temp
            'beta': 5.0,
            'squash_temp': None,  # Will sweep squash_temp instead
            'squash_temp_values': [10.0, 5.0, 2.0, 1.0, 0.5, 0.1, 0.05, 0.01, 0.001],
            'C': 6.0,
            'beta_mix': 0.5,
            'seed': 42
        },
    ]

    all_results = {}

    for i, config in enumerate(configs):
        print(f"\n{'='*80}")
        print(f"TEST {i+1}/{len(configs)}: {config['name']}")
        print(f"Description: {config['description']}")
        print(f"{'='*80}\n")

        # Run the appropriate test
        if 'beta_values' in config:
            # Beta sweep test - need to modify approach
            print("⚠ Beta sweep not yet implemented in simple test - skipping")
            continue
        elif 'squash_temp_values' in config:
            # Squash temp sweep - need to modify approach
            print("⚠ Squash_temp sweep not yet implemented in simple test - skipping")
            continue
        else:
            # Standard temp sweep
            results = run_simple_convergence_test(
                dataset_path=config['dataset_path'],
                alpha=config['alpha'],
                n_trials=config['n_trials'],
                temp_values=config['temp_values'],
                beta=config['beta'],
                squash_temp=config['squash_temp'],
                C=config['C'],
                beta_mix=config['beta_mix'],
                seed=config['seed']
            )

        if results is None:
            print(f"⚠ Test {config['name']} failed!")
            continue

        all_results[config['name']] = {
            'config': config,
            'results': results
        }

        # Save individual result
        output_file = output_dir / f"{config['name']}_results.json"
        with open(output_file, 'w') as f:
            json.dump(all_results[config['name']], f, indent=2)

        print(f"\n✓ Saved results to: {output_file}")

    # Save combined results
    combined_file = output_dir / "all_results.json"
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"SWEEP COMPLETE")
    print(f"{'='*80}")
    print(f"✓ Ran {len(all_results)}/{len(configs)} tests successfully")
    print(f"✓ Saved combined results to: {combined_file}")
    print(f"{'='*80}")


if __name__ == "__main__":
    run_hyperparameter_sweep()
