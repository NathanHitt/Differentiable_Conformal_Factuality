# ============================================================================
# UPDATED ALPHA SWEEP - Uses HARD metrics for filtering and ranking
# ============================================================================

import pandas as pd
import numpy as np
from typing import Dict, List
import itertools


def run_alpha_sweep_updated(
    alphas: List[float],
    base_hparams: Dict,
    search_space: Dict,
    train_config: Dict,
    data_path: str,
    feature_cols: List[str],
    save_models: bool = False,
    evaluate_baseline: bool = True,
    baseline_n_trials: int = 100,
    train_conformal_scorer_func=None,  # Pass the function
    evaluate_hard_baseline_func=None,  # Pass the function
    make_model_key_func=None,  # Pass the function
    get_hparam_combinations_func=None  # Pass the function
) -> Dict:
    """
    Run hyperparameter sweep for each alpha level using HARD metrics for selection.

    IMPORTANT: This version uses hard_coverage and hard_avg_claims_retained for:
    - Filtering valid models (hard_coverage >= target)
    - Ranking models (highest hard_avg_claims_retained wins)

    Soft metrics are included for reference but NOT used for model selection.

    Args:
        alphas: List of alpha levels to test (e.g., [0.01, 0.03, 0.05, 0.10])
        base_hparams: Base hyperparameters
        search_space: Hyperparameter search space
        train_config: Training configuration
        data_path: Path to data file
        feature_cols: Feature columns to use
        save_models: Whether to save trained models
        evaluate_baseline: Whether to evaluate hard baseline for comparison
        baseline_n_trials: Number of trials for baseline evaluation
        train_conformal_scorer_func: Training function
        evaluate_hard_baseline_func: Baseline evaluation function
        make_model_key_func: Model key creation function
        get_hparam_combinations_func: Hyperparam combination generator

    Returns:
        Dictionary with results for each alpha
    """
    print(f"Running alpha sweep for {len(alphas)} alpha levels: {alphas}")
    print("NOTE: Using HARD metrics for model selection!")
    print("="*80)

    all_results = []
    best_models = []
    trained_models = [] if save_models else None
    hard_baseline_results = [] if evaluate_baseline else None

    for alpha_idx, alpha in enumerate(alphas, 1):
        print(f"\n[{alpha_idx}/{len(alphas)}] Testing α = {alpha} (target coverage = {1-alpha:.3f})")
        print("-"*80)

        # Update config with current alpha
        config = train_config.copy()
        config['alpha'] = alpha

        # Run hyperparameter sweep for this alpha
        combinations = list(get_hparam_combinations_func(base_hparams, search_space))
        alpha_results = []
        alpha_models = {}

        for i, hparams in enumerate(combinations, 1):
            if i % 10 == 0 or i == 1:
                print(f"  [{i}/{len(combinations)}] Testing hyperparameters...")

            try:
                model, metrics = train_conformal_scorer_func(
                    data_path=data_path,
                    hyperparams=hparams,
                    use_cols=feature_cols,
                    verbose=False,
                    **config
                )
                result = {**{k: hparams[k] for k in search_space.keys()}, **metrics}
                result['alpha'] = alpha
                alpha_results.append(result)
                all_results.append(result)

                if save_models:
                    key = make_model_key_func(hparams['temp'], hparams['beta'],
                                             hparams['gamma'], hparams['lambda_'])
                    alpha_models[key] = model
            except Exception as e:
                print(f"  ⚠️ Error in trial {i}: {str(e)[:100]}")
                continue

        if not alpha_results:
            print(f"  ❌ All trials failed for α = {alpha}")
            continue

        # Convert to DataFrame
        df = pd.DataFrame(alpha_results)
        target_coverage = 1 - alpha

        # CRITICAL: Filter and rank using HARD metrics
        valid = df[df['hard_coverage'] >= target_coverage].copy()

        if len(valid) == 0:
            print(f"  ⚠️ No models met HARD coverage ≥ {target_coverage:.3f}")
            # Pick best hard coverage even if it doesn't pass
            best = df.sort_values('hard_coverage', ascending=False).iloc[0].to_dict()
            print(f"  Using best available:")
            print(f"    HARD: coverage={best['hard_coverage']:.3f}, "
                  f"claims={best['hard_avg_claims_retained']:.3f}")
            print(f"    SOFT (reference): coverage={best['coverage']:.3f}, "
                  f"claims={best['avg_claims_retained']:.2f}")
        else:
            # Sort by HARD claims retained (primary), then temperature (secondary)
            valid = valid.sort_values(['hard_avg_claims_retained', 'temp'],
                                    ascending=[False, False])
            best = valid.iloc[0].to_dict()
            print(f"  ✅ Best model selected using HARD metrics:")
            print(f"    HARD: coverage={best['hard_coverage']:.3f}, "
                  f"claims={best['hard_avg_claims_retained']:.3f}, "
                  f"precision={best['hard_precision']:.3f}")
            print(f"    Hyperparams: temp={best['temp']}, beta={best['beta']}, "
                  f"gamma={best['gamma']}, lambda={best['lambda_']}")
            print(f"    SOFT (reference): coverage={best['coverage']:.3f}, "
                  f"claims={best['avg_claims_retained']:.2f}")

        best_models.append(best)

        # Store the best trained model for this alpha
        if save_models:
            key = make_model_key_func(best['temp'], best['beta'],
                                     best['gamma'], best['lambda_'])
            if key in alpha_models:
                trained_models.append(alpha_models[key])
            else:
                print(f"  ⚠️ Warning: Best model not found (key: {key})")
                trained_models.append(None)

        # Evaluate hard baseline for this alpha
        if evaluate_baseline:
            print(f"  Evaluating hard baseline ({baseline_n_trials} trials)...")
            hard_result = evaluate_hard_baseline_func(
                data_path=data_path,
                alpha=alpha,
                score_type="frequency-score",
                seed=train_config['seed'],
                n_trials=baseline_n_trials
            )
            hard_baseline_results.append(hard_result)
            print(f"  ✅ Hard baseline: coverage={hard_result['coverage']:.3f}, "
                  f"size={hard_result['avg_claims_retained']:.3f}")

    # Prepare plotting data - NOW INCLUDING HARD METRICS FROM LEARNED MODELS
    plotting_data = {
        'learned_soft': {
            'alpha': [m['alpha'] for m in best_models],
            'target_factuality': [1 - m['alpha'] for m in best_models],
            'realized_coverage': [m['coverage'] for m in best_models],
            'claims_retained': [m['avg_claims_retained'] for m in best_models],
            'retention': [m['retention'] for m in best_models],
            'loss': [m['loss'] for m in best_models],
        },
        'learned_hard': {
            'alpha': [m['alpha'] for m in best_models],
            'target_factuality': [1 - m['alpha'] for m in best_models],
            'realized_coverage': [m['hard_coverage'] for m in best_models],
            'claims_retained': [m['hard_avg_claims_retained'] for m in best_models],
            'precision': [m['hard_precision'] for m in best_models],
            'temp': [m['temp'] for m in best_models],
            'beta': [m['beta'] for m in best_models],
            'gamma': [m['gamma'] for m in best_models],
            'lambda_': [m['lambda_'] for m in best_models]
        }
    }

    if evaluate_baseline:
        plotting_data['baseline_hard'] = {
            'alpha': [h['alpha'] for h in hard_baseline_results],
            'target_factuality': [1 - h['alpha'] for h in hard_baseline_results],
            'realized_coverage': [h['coverage'] for h in hard_baseline_results],
            'coverage_std': [h['coverage_std'] for h in hard_baseline_results],
            'claims_retained': [h['avg_claims_retained'] for h in hard_baseline_results],
            'set_size_std': [h['set_size_std'] for h in hard_baseline_results],
            'precision': [h['precision'] for h in hard_baseline_results],
            'precision_std': [h['precision_std'] for h in hard_baseline_results]
        }

    print("\n" + "="*80)
    print("ALPHA SWEEP SUMMARY (HARD METRICS)")
    print("="*80)

    # Create comparison summary
    summary_data = {
        'alpha': plotting_data['learned_hard']['alpha'],
        'target_coverage': plotting_data['learned_hard']['target_factuality'],
        'learned_hard_coverage': plotting_data['learned_hard']['realized_coverage'],
        'learned_hard_claims': plotting_data['learned_hard']['claims_retained'],
        'learned_soft_coverage': plotting_data['learned_soft']['realized_coverage'],
        'learned_soft_claims': plotting_data['learned_soft']['claims_retained'],
        'temp': plotting_data['learned_hard']['temp'],
        'beta': plotting_data['learned_hard']['beta'],
        'gamma': plotting_data['learned_hard']['gamma'],
        'lambda_': plotting_data['learned_hard']['lambda_']
    }

    if evaluate_baseline:
        summary_data['baseline_hard_coverage'] = plotting_data['baseline_hard']['realized_coverage']
        summary_data['baseline_hard_claims'] = plotting_data['baseline_hard']['claims_retained']
        summary_data['improvement'] = [
            l - b for l, b in zip(
                plotting_data['learned_hard']['claims_retained'],
                plotting_data['baseline_hard']['claims_retained']
            )
        ]

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    result_dict = {
        'alpha_levels': alphas,
        'best_models': best_models,
        'all_results': pd.DataFrame(all_results),
        'plotting_data': plotting_data,
        'summary': summary_df
    }

    if save_models:
        result_dict['trained_models'] = trained_models

    if evaluate_baseline:
        result_dict['hard_baseline'] = hard_baseline_results

    return result_dict
