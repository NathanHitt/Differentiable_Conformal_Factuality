"""Hyperparameter tuning and alpha sweep for conformal coherent factuality."""

import sys
import os
import json
import itertools
from typing import Dict, List
import traceback
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from joblib import Parallel, delayed, cpu_count

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
from src.utilities import *
from src.models import *
from src.training import train_conformal_scorer, evaluate_hard_baseline

# ============================================================================
# HYPERPARAMETER UTILITIES
# ============================================================================

def get_hparam_combinations(base: Dict, search: Dict):
    """Generate all hyperparameter combinations from search space."""
    keys, values = zip(*search.items())
    for combo in itertools.product(*values):
        hparams = base.copy()
        hparams.update(dict(zip(keys, combo)))
        yield hparams


def make_model_key(params: Dict) -> str:
    """Create unique key for model configuration."""
    return (f"temp{params['temp']}_beta{params['beta']}_gamma{params['gamma']}_"
            f"lambda{params['lambda_']}_lr{params['lr']}_cal{params['cal_ratio']}_"
            f"train{params['train_ratio']}_val{params['val_ratio']}")


def _split_params(all_params: Dict) -> tuple[Dict, Dict]:
    """Separate model hyperparameters from training config."""
    model_hparams = {
        'C': all_params.get('C', 6.0),
        'beta_mix': all_params.get('beta_mix', 1.0),
        'temp': all_params['temp'],
        'beta': all_params['beta'],
        'gamma': all_params['gamma'],
        'lambda_': all_params['lambda_']
    }

    train_params = {
        'lr': all_params['lr'],
        'cal_ratio': all_params['cal_ratio'],
        'train_ratio': all_params['train_ratio'],
        'val_ratio': all_params['val_ratio']
    }

    return model_hparams, train_params



def run_single_trial(
    all_params: Dict,
    base_config: Dict,
    data_path: str,
    feature_cols: List[str],
    return_model: bool = False
):
    """
    Run single training trial with given hyperparameters.
    Prints every exception immediately to stderr for debugging.
    """
    try:
        model_hparams, train_params = _split_params(all_params)
        train_config = {**base_config, **train_params}

        model, metrics = train_conformal_scorer(
            data_path=data_path,
            hyperparams=model_hparams,
            use_cols=feature_cols,
            verbose=False,
            **train_config
        )

        result = {**all_params, **metrics}
        return (result, model) if return_model else result

    except Exception as e:
        # Force print to stderr (tqdm and joblib safe)
        print("\n" + "="*70, file=sys.stderr, flush=True)
        print(f"[ERROR] Trial failed!", file=sys.stderr, flush=True)
        print(f"Params: {all_params}", file=sys.stderr, flush=True)
        print(f"Exception: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        print("="*70 + "\n", file=sys.stderr, flush=True)
        sys.stderr.flush()
        return (None, None) if return_model else None


# ============================================================================
# ALPHA SWEEP CORE LOGIC
# ============================================================================

def _find_best_model(alpha_results: List[Dict], target_coverage: float) -> Dict:
    """Find best model from results, prioritizing coverage then claims retained."""
    df = pd.DataFrame(alpha_results)
    valid = df[df['hard_coverage'] >= target_coverage].copy()

    if len(valid) == 0:
        best = df.sort_values('hard_coverage', ascending=False).iloc[0].to_dict()
        print(f"⚠️ No models met HARD coverage ≥ {target_coverage:.3f}")
        print(f"   Using best available: coverage={best['hard_coverage']:.3f}, "
              f"claims={best['hard_avg_claims_retained']:.3f}")
    else:
        valid = valid.sort_values(['hard_avg_claims_retained'], ascending=[False])
        best = valid.iloc[0].to_dict()
        print(f"✅ Best model (HARD metrics):")
        print(f"   Coverage: {best['hard_coverage']:.3f}, Claims: {best['hard_avg_claims_retained']:.3f}")
        print(f"   Model: temp={best['temp']}, beta={best['beta']}, gamma={best['gamma']}, lambda={best['lambda_']}")
        print(f"   Train: lr={best['lr']}, cal_ratio={best['cal_ratio']}, "
              f"train_ratio={best['train_ratio']}, val_ratio={best['val_ratio']}")

    return best


def _prepare_plotting_data(best_models: List[Dict], baseline_results: List[Dict] = None) -> Dict:
    """Prepare data structure for plotting."""
    plotting_data = {
        'learned_soft': {
            'alpha': [m['alpha'] for m in best_models],
            'target_factuality': [1 - m['alpha'] for m in best_models],
            'realized_coverage': [m['coverage'] for m in best_models],
            'claims_retained': [m['avg_claims_retained'] for m in best_models],
        },
        'learned_hard': {
            'alpha': [m['alpha'] for m in best_models],
            'target_factuality': [1 - m['alpha'] for m in best_models],
            'realized_coverage': [m['hard_coverage'] for m in best_models],
            'claims_retained': [m['hard_avg_claims_retained'] for m in best_models],
        }
    }

    if baseline_results:
        plotting_data['baseline_hard'] = {
            'alpha': [h['alpha'] for h in baseline_results],
            'target_factuality': [1 - h['alpha'] for h in baseline_results],
            'realized_coverage': [h['coverage'] for h in baseline_results],
            'claims_retained': [h['avg_claims_retained'] for h in baseline_results],
        }

    return plotting_data


def _create_summary(plotting_data: Dict) -> pd.DataFrame:
    """Create summary DataFrame from plotting data."""
    hard = plotting_data['learned_hard']
    summary = pd.DataFrame({
        'alpha': hard['alpha'],
        'target_coverage': hard['target_factuality'],
        'hard_coverage': hard['realized_coverage'],
        'hard_claims': hard['claims_retained']
    })

    if 'baseline_hard' in plotting_data:
        base = plotting_data['baseline_hard']
        summary['baseline_coverage'] = base['realized_coverage']
        summary['baseline_claims'] = base['claims_retained']
        summary['improvement'] = [
            l - b for l, b in zip(hard['claims_retained'], base['claims_retained'])
        ]

    return summary


# ============================================================================
# UNIFIED ALPHA SWEEP
# ============================================================================

def run_alpha_sweep(
    alphas: List[float],
    base_hparams: Dict,
    search_space: Dict,
    train_config_base: Dict,
    data_path: str,
    feature_cols: List[str],
    save_models: bool,
    evaluate_baseline: bool,
    baseline_n_trials: int,
    n_workers: int
) -> Dict:
    """
    Run hyperparameter sweep sequentially or in parallel.
    Includes debugging output to catch and print exceptions during trials.
    """

    parallel = n_workers > 1
    print(f"{'Running PARALLEL' if parallel else 'Running SEQUENTIAL'} alpha sweep "
          f"({n_workers} worker{'s' if n_workers > 1 else ''})")
    print("=" * 80)

    all_results, best_models = [], []
    baseline_results = [] if evaluate_baseline else None
    trained_models = [] if save_models else None

    # ----------------------------------------------------------------------
    # Main alpha sweep loop
    # ----------------------------------------------------------------------
    for idx, alpha in enumerate(alphas, 1):
        print(f"\n[{idx}/{len(alphas)}] α={alpha} → target coverage={1 - alpha:.3f}")
        base_config = {**train_config_base, 'alpha': alpha}
        combos = list(get_hparam_combinations(base_hparams, search_space))
        print(f"Testing {len(combos)} hyperparameter combinations...")

        # Run all trials
        if parallel:
            results = Parallel(n_jobs=n_workers, verbose=0)(
                delayed(run_single_trial)(params, base_config, data_path, feature_cols)
                for params in tqdm(combos, desc=f"α={alpha}", ncols=100)
            )
        else:
            results, models = [], {}
            for params in tqdm(combos, desc=f"α={alpha}", ncols=100):
                if save_models:
                    r, m = run_single_trial(params, base_config, data_path, feature_cols, True)
                    if r:
                        results.append(r)
                        models[make_model_key(params)] = m
                else:
                    r = run_single_trial(params, base_config, data_path, feature_cols)
                    if r:
                        results.append(r)
            if save_models:
                trained_models.append(models)

        # ------------------------------------------------------------------
        # Collect & handle results
        # ------------------------------------------------------------------
        results = [r for r in results if r is not None]
        for r in results:
            r['alpha'] = alpha
            all_results.append(r)

        if not results:
            print(f"❌ All trials failed for α={alpha}")
            continue

        # Select best model
        best = _find_best_model(results, target_coverage=1 - alpha)
        best_models.append(best)

        # Baseline evaluation (use same beta as best model for fair comparison)
        if evaluate_baseline:
            best_beta = best.get('beta_mix', 0.5)
            print(f"Evaluating baseline ({baseline_n_trials} trials, beta={best_beta})...", end=' ')
            try:
                b = evaluate_hard_baseline(
                    data_path, alpha, "frequency-score",
                    train_config_base['seed'], baseline_n_trials,
                    beta=best_beta
                )
                baseline_results.append(b)
                print(f"coverage={b['coverage']:.3f}, claims={b['avg_claims_retained']:.3f}")
            except Exception as e:
                import traceback
                print(f"\n[ERROR] Baseline evaluation failed: {e}")
                traceback.print_exc()

    # ----------------------------------------------------------------------
    # Summary & return
    # ----------------------------------------------------------------------
    plotting_data = _prepare_plotting_data(best_models, baseline_results)
    summary_df = _create_summary(plotting_data)

    print("\n" + "=" * 80)
    print("ALPHA SWEEP SUMMARY (HARD METRICS)")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    return {
        'alpha_levels': alphas,
        'best_models': best_models,
        'all_results': pd.DataFrame(all_results),
        'plotting_data': plotting_data,
        'summary': summary_df,
        'trained_models': trained_models,
        'hard_baseline': baseline_results
    }



# ============================================================================
# SAVE RESULTS
# ============================================================================

def save_alpha_sweep_results(results: Dict, data_path: str, output_dir: str, save_models: bool) -> str:
    """Save alpha sweep results to disk."""
    dataset_name = 'finqa' if 'finqa' in data_path.lower() else 'math'
    save_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'=' * 80}")
    print(f"SAVING RESULTS FOR {dataset_name.upper()}")
    print(f"{'=' * 80}\n")

    results['summary'].to_csv(os.path.join(save_dir, 'alpha_sweep_summary.csv'), index=False)
    results['all_results'].to_csv(os.path.join(save_dir, 'alpha_sweep_all_results.csv'), index=False)

    with open(os.path.join(save_dir, 'plotting_data.json'), 'w') as f:
        json.dump(results['plotting_data'], f, indent=2)

    if results.get('hard_baseline'):
        with open(os.path.join(save_dir, 'hard_baseline_results.json'), 'w') as f:
            json.dump(results['hard_baseline'], f, indent=2)

    if save_models and results.get('trained_models'):
        models_dir = os.path.join(save_dir, 'models')
        os.makedirs(models_dir, exist_ok=True)
        for i, (alpha, model) in enumerate(zip(results['alpha_levels'], results['trained_models'])):
            if model is not None:
                model_path = os.path.join(models_dir, f'best_model_alpha_{alpha:.3f}.pt')
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'alpha': alpha,
                    'hyperparams': results['best_models'][i]
                }, model_path)

    print(f"\n{'=' * 80}")
    print(f"All results saved to: {save_dir}")
    print(f"{'=' * 80}\n")
    return save_dir
