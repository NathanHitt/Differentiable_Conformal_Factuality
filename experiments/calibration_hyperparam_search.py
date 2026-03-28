#!/usr/bin/env python3.10
"""
Hyperparameter search to maximize correlation between soft and hard tau values.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import numpy as np
import torch
from itertools import product

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.differentiable_conformal_factuality import compute_nonconformity_score as soft_nonconformity_score
from src.hard.non_conformity import r_score as hard_r_score
from src.models import ForwardScorer


def compute_taus_for_config(dataset, hyperparams):
    """Compute soft and hard taus for all examples with given hyperparams."""
    scorer = ForwardScorer(feature_index=0)

    hard_taus = []
    soft_taus = []

    for idx in range(len(dataset)):
        x, y = dataset[idx]

        # Soft tau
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

        # Hard tau
        question = dataset.raw_data['data'][idx]
        hard_tau = hard_r_score(
            question=question, noise=hyperparams['noise'], method="simult",
            anno_type="graph", score_type="frequency-score",
            combine_w_graph_features=False, beta=hyperparams['beta_mix'],
            mix_val=0, debug=False
        )

        hard_taus.append(float(hard_tau))
        soft_taus.append(float(soft_tau_val))

    return np.array(hard_taus), np.array(soft_taus)


def compute_correlation(hard_taus, soft_taus):
    """Compute correlation for non-sentinel examples."""
    mask = (hard_taus < 1000) & (hard_taus > -1000)
    if mask.sum() < 2:
        return 0.0, float('inf')

    r = np.corrcoef(hard_taus[mask], soft_taus[mask])[0, 1]
    mae = np.mean(np.abs(hard_taus[mask] - soft_taus[mask]))
    return r, mae


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Hyperparameter search for calibration')
    parser.add_argument('--config', type=str, default='config/evaluation_config_felm.json',
                        help='Path to config file')
    args = parser.parse_args()

    # Load base config
    with open(args.config) as f:
        config = json.load(f)['calibration_validation']

    dataset = Reasoning_Graph_Dataset(config["dataset"], ["frequency-score"])
    print(f"Dataset: {config['dataset']} ({len(dataset)} examples)")

    # Define search grid
    beta_values = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    lambda_values = [0.5, 1.0, 1.5, 2.0, 3.0]
    temp_values = [0.001, 0.01, 0.1]
    gamma_values = [0.5, 1.0, 2.0]

    # Base hyperparams
    base_hp = {
        'C': config['hyperparams']['C'],
        'beta_mix': config['hyperparams']['beta_mix'],
        'margin': config['hyperparams']['margin'],
        'noise': config['hyperparams']['noise'],
        'violation_mode': config['hyperparams'].get('violation_mode', 'exponential'),
    }

    print(f"\nSearch grid:")
    print(f"  beta: {beta_values}")
    print(f"  lambda: {lambda_values}")
    print(f"  temp: {temp_values}")
    print(f"  gamma: {gamma_values}")

    total_configs = len(beta_values) * len(lambda_values) * len(temp_values) * len(gamma_values)
    print(f"\nTotal configurations to test: {total_configs}")
    print("=" * 80)

    best_r = -1
    best_config = None
    best_mae = float('inf')
    results = []

    count = 0
    for beta, lambda_, temp, gamma in product(beta_values, lambda_values, temp_values, gamma_values):
        count += 1

        hp = {**base_hp, 'beta': beta, 'lambda_': lambda_, 'temp': temp, 'gamma': gamma}

        hard_taus, soft_taus = compute_taus_for_config(dataset, hp)
        r, mae = compute_correlation(hard_taus, soft_taus)

        results.append({
            'beta': beta, 'lambda_': lambda_, 'temp': temp, 'gamma': gamma,
            'r': r, 'mae': mae
        })

        if r > best_r:
            best_r = r
            best_config = hp.copy()
            best_mae = mae
            print(f"[{count}/{total_configs}] NEW BEST: r={r:.4f}, MAE={mae:.2f} | beta={beta}, lambda={lambda_}, temp={temp}, gamma={gamma}")
        elif count % 20 == 0:
            print(f"[{count}/{total_configs}] r={r:.4f} | beta={beta}, lambda={lambda_}, temp={temp}, gamma={gamma}")

    print("\n" + "=" * 80)
    print("SEARCH COMPLETE")
    print("=" * 80)
    print(f"\nBest correlation: r = {best_r:.4f}")
    print(f"Best MAE: {best_mae:.2f}")
    print(f"\nBest hyperparameters:")
    print(f"  beta: {best_config['beta']}")
    print(f"  lambda_: {best_config['lambda_']}")
    print(f"  temp: {best_config['temp']}")
    print(f"  gamma: {best_config['gamma']}")

    # Save results
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / 'hyperparam_search_results.json'
    with open(results_file, 'w') as f:
        json.dump({
            'best_config': best_config,
            'best_r': best_r,
            'best_mae': best_mae,
            'all_results': results
        }, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    # Print top 10
    sorted_results = sorted(results, key=lambda x: x['r'], reverse=True)
    print("\nTop 10 configurations:")
    print("-" * 80)
    for i, res in enumerate(sorted_results[:10]):
        print(f"{i+1}. r={res['r']:.4f}, MAE={res['mae']:.2f} | beta={res['beta']}, lambda={res['lambda_']}, temp={res['temp']}, gamma={res['gamma']}")


if __name__ == '__main__':
    main()
