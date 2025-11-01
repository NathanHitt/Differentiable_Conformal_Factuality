"""
Quick test of ablation framework.

Runs 1 trial per method to verify everything works.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from comparison_runner import ComparisonRunner
import json

def create_test_config():
    """Create minimal test config."""
    config = {
        "dataset_path": "data/MATH_generated_annotations_with_nx_features.json",

        "feature_cols": [
            "frequency-score",
            "nx_pagerank",
            "nx_betweenness",
            "nx_closeness"
        ],

        "alphas": [0.1],

        "evaluation_protocol": {
            "n_trials": 2,  # Just 2 trials for testing
            "train_ratio": 0.7,
            "cal_ratio": 0.5,
            "test_ratio": 0.15,
            "base_seed": 42
        },

        "methods": {
            "differentiable_coherent": {
                "enabled": True,
                "feature_cols": "all",
                "hyperparams": {
                    "C": 6.0,
                    "beta_mix": 0.0,
                    "temp": 0.2,
                    "beta": 40,
                    "gamma": 1.0,
                    "lambda_": 1.0,
                    "violation_mode": "exponential",
                    "squash_temp": 1.0,
                    "margin": 20.0
                }
            },

            "hard_baseline": {
                "enabled": True,
                "feature_cols": ["frequency-score"],
                "hyperparams": {
                    "C": 6.0
                }
            },

            "hashimoto_independent": {
                "enabled": True,
                "feature_cols": ["frequency-score"],
                "hyperparams": {
                    "C": 6.0
                }
            },

            "boosted_independent": {
                "enabled": True,
                "feature_cols": "all",
                "hyperparams": {
                    "C": 6.0
                },
                "learning_config": {
                    "lr": 0.01,
                    "n_iters": 20,  # Fewer iterations for testing
                    "quantile": 0.9
                }
            }
        },

        "output": {
            "dir": "./results/ablation_test",
            "save_predictions": False,
            "save_plots": True,
            "latex_tables": False
        }
    }

    # Save test config
    os.makedirs('config/ablation', exist_ok=True)
    config_path = 'config/ablation/test_config.json'

    with open(config_path, 'w') as f:
        json.dump(config, indent=2, fp=f)

    return config_path


def main():
    """Run quick test."""
    print("\n" + "=" * 80)
    print("TESTING ABLATION FRAMEWORK")
    print("=" * 80 + "\n")

    print("Creating minimal test config...")
    config_path = create_test_config()
    print(f"✓ Config saved: {config_path}\n")

    print("Running test (2 trials, 1 alpha, 4 methods)...\n")

    runner = ComparisonRunner(config_path)

    try:
        runner.run()

        print("\n" + "=" * 80)
        print("✓ TEST PASSED - Framework is working!")
        print("=" * 80 + "\n")

        print("To run full comparison:")
        print("  python src/ablation/comparison_runner.py config/ablation/method_comparison.json")
        print()

    except Exception as e:
        print("\n" + "=" * 80)
        print("✗ TEST FAILED")
        print("=" * 80 + "\n")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
