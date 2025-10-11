"""
run_alpha_sweep.py
----------------------------------
Runner script to test a parallel hyperparameter sweep
for Differentiable Coherent Factuality models.
"""

import os
import sys
import json
import torch
import numpy as np

# Ensure imports work from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from hyperparameter_tuning import run_alpha_sweep, save_alpha_sweep_results
from models import LogisticClaimScorer

# ============================================================================
# CONFIGURATION
# ============================================================================

ALPHAS = [0.02, 0.03, 0.05, 0.10, 0.20]      # Target error levels (1 - coverage)
N_WORKERS = 6                          # Number of parallel jobs (set <= CPU cores)
SAVE_MODELS = False                    # Skip saving models to speed up test
EVAL_BASELINE = True                   # Evaluate baseline (hard frequency scorer)
BASELINE_TRIALS = 100                  # 100 Trials for Robust Testing
OUTPUT_DIR = "./results"               # Directory to save outputs


DATA_PATH = '/Users/nathanhittesdorf/Desktop/diff_conf_factuality/data/NEW_finqa_open_subclaims_with_scores_&_graphs_computed_risk_scre.json'

FEATURE_COLS = [
    "frequency-score", "claim_index", "relevance_to_prompt",
    "supported_by_context", "coherence_with_ancestors",
    "arithmetic_validity", "unit_consistency", "table_grounding",
    "overall_risk", "numeral_grounding_ambiguity", "forbidden_op_flag",
    "div_by_zero_flag", "percent_format_mismatch", "unit_conversion_count",
    "contradiction_adjacent_count", "self_consistency_frequency",
    "question_is_ambiguous"
]

BASE_HPARAMS = {
    'C': 6.0,
    'beta_mix': 1.0, # No beta mixing in soft version of scores helps logistic regresion learn cleaner
    'temp': 0.1,
    'beta': 20,
    'gamma': 1.0,
    'lambda_': 1.0
}

SEARCH_SPACE = {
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
}

TRAIN_CONFIG_BASE = {
    'n_epochs': 100,
    'alpha': 0.03,  # Overridden during sweep
    'seed': 42,
    'model_class': LogisticClaimScorer
}

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "=" * 80)
    print("🚀 Starting parallel alpha sweep test run")
    print("=" * 80)

    results = run_alpha_sweep(
        alphas=ALPHAS,
        base_hparams=BASE_HPARAMS,
        search_space=SEARCH_SPACE,
        train_config_base=TRAIN_CONFIG_BASE,
        data_path=DATA_PATH,
        feature_cols=FEATURE_COLS,
        save_models=SAVE_MODELS,
        evaluate_baseline=EVAL_BASELINE,
        baseline_n_trials=BASELINE_TRIALS,
        n_workers=N_WORKERS
    )

    save_path = save_alpha_sweep_results(results, data_path=DATA_PATH, output_dir=OUTPUT_DIR, save_models=True)
    print(f"\n✅ Sweep completed and saved to: {save_path}")

    print("\nTop Results:")
    print(results['summary'].head())

    print("\nDone!\n")

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    torch.set_num_threads(1)
    np.random.seed(42)
    main()
