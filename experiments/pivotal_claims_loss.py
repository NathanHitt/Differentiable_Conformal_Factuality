"""
Test centrality-weighted loss functions for prioritizing pivotal claims.

Compares uniform weighting (baseline) vs weighting claims by graph centrality
(PageRank, reachability) in the retention loss. This tests whether the optimizer
can learn to prioritize "hub" claims that are structurally important.

Usage:
    python experiments/pivotal_claims_loss.py --alpha 0.06
    python experiments/pivotal_claims_loss.py --alpha 0.06 --n-workers 6
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import traceback
import numpy as np
from scipy import stats
from joblib import Parallel, delayed, parallel_backend
from tqdm import tqdm

from src.models import LogisticClaimScorer
from src.training import Trainer, compute_soft_retention_loss


# Feature columns (must match training setup)
FEATURE_COLS = [
    'frequency-score', 'claim_index', 'coherent_to_ancestors',
    'inference_gap_size', 'has_missing_dependencies',
    'has_unnecessary_dependencies', 'problem_relevance', 'uses_problem_data',
    'linear_equations', 'quadratic_equations', 'polynomial_algebra',
    'rational_expressions', 'exponents_logarithms', 'inequalities',
    'sequences_series', 'functions', 'word_problems', 'coordinate_geometry',
    'abstract_algebra', 'complex_numbers',
    'nx_in_degree', 'nx_out_degree', 'nx_pagerank', 'nx_betweenness',
    'nx_closeness', 'nx_clustering', 'nx_is_source', 'nx_is_sink',
    'nx_reachability', 'nx_depth_from_sources'
]

# Centrality feature indices within FEATURE_COLS
CENTRALITY_INDICES = {
    'pagerank': FEATURE_COLS.index('nx_pagerank'),       # 22
    'reachability': FEATURE_COLS.index('nx_reachability'), # 28
    'betweenness': FEATURE_COLS.index('nx_betweenness'),   # 23
}


class CentralityWeightedTrainer(Trainer):
    """Trainer that weights the retention loss by claim centrality."""

    def __init__(self, model, optimizer, scheduler, hparams,
                 centrality_type='pagerank', weight_strength=1.0,
                 debugger=None):
        super().__init__(model, optimizer, scheduler, hparams, debugger)
        self.centrality_idx = CENTRALITY_INDICES[centrality_type]
        self.weight_strength = weight_strength

    def _extract_centrality_weights(self, X_batch):
        """Extract and normalize centrality weights from feature tensors."""
        import torch
        weights = []
        for x in X_batch:
            feats = x['features']  # [n_claims, n_features]
            raw_w = feats[:, self.centrality_idx]  # [n_claims]
            # Normalize: shift to [0, 1] then blend with uniform
            # w = (1 - strength) * 1 + strength * normalized_centrality
            if raw_w.max() > raw_w.min():
                norm_w = (raw_w - raw_w.min()) / (raw_w.max() - raw_w.min())
            else:
                norm_w = torch.ones_like(raw_w)
            blended = (1 - self.weight_strength) + self.weight_strength * norm_w
            # Scale so mean weight = 1 (keeps loss scale comparable)
            blended = blended * (len(blended) / blended.sum())
            weights.append(blended)
        return weights

    def train_epoch(self, dataset, indices, noise_dict, alpha, cal_ratio, device):
        """Train one epoch with centrality-weighted loss."""
        import torch
        from src.utilities import split_indices, get_data_batch
        self.model.train()
        cal_idx, pred_idx = split_indices(indices, cal_ratio)
        X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
        X_pred, Y_pred, noise_pred = get_data_batch(dataset, pred_idx, noise_dict)

        probs, _ = self._cal_pred(X_cal, Y_cal, noise_cal, X_pred, noise_pred, alpha)
        weights = self._extract_centrality_weights(X_pred)
        loss = compute_soft_retention_loss(probs, Y_pred, reduction='mean',
                                           claim_weights=weights)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def validate(self, dataset, indices, noise_dict, alpha, cal_ratio, device):
        """Validate with centrality-weighted loss."""
        import torch
        from src.utilities import split_indices, get_data_batch
        from src.training import Metrics
        self.model.eval()
        with torch.no_grad():
            cal_idx, pred_idx = split_indices(indices, cal_ratio)
            X_cal, Y_cal, noise_cal = get_data_batch(dataset, cal_idx, noise_dict)
            X_pred, Y_pred, noise_pred = get_data_batch(dataset, pred_idx, noise_dict)

            probs, _ = self._cal_pred(X_cal, Y_cal, noise_cal, X_pred, noise_pred, alpha)
            weights = self._extract_centrality_weights(X_pred)
            loss = compute_soft_retention_loss(probs, Y_pred, reduction='mean',
                                               claim_weights=weights)
            metrics = Metrics.from_soft(probs, Y_pred, dataset, pred_idx)
            metrics.loss = loss.item()

        return metrics


# ---------------------------------------------------------------------------
# Worker dataset cache
# ---------------------------------------------------------------------------
_worker_dataset = None
_worker_dataset_key = None


def _ensure_worker_dataset(dataset_path, feature_cols):
    global _worker_dataset, _worker_dataset_key
    key = (dataset_path, tuple(feature_cols))
    if _worker_dataset is None or _worker_dataset_key != key:
        from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
        _worker_dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
        _worker_dataset_key = key
    return _worker_dataset


def evaluate_with_centrality(evaluator, cal_idx, pred_idx, alpha,
                             model=None, score_type='frequency-score',
                             centrality_keys=None):
    """
    Run hard conformal evaluation and also compute centrality metrics
    of the retained claim set.

    Returns standard hard metrics plus:
      - mean/sum centrality of retained claims (per centrality_key)
      - mean/sum centrality of ALL true claims (for comparison)
      - fraction of total graph centrality captured by retained set
    """
    if centrality_keys is None:
        centrality_keys = ['nx_pagerank', 'nx_reachability', 'nx_betweenness']

    from src.hard.non_conformity import r_score, highest_risk_graph
    from src.utilities import compute_quantile

    dataset = evaluator.dataset

    # Inject scores
    st = evaluator._inject_scores(cal_idx + pred_idx, model, score_type)

    # Calibration
    cal_scores = [r_score(dataset.raw_data['data'][i], evaluator.noise_dict[i],
                          'simult', 'graph', beta=evaluator.beta, score_type=st)
                  for i in cal_idx]
    quantile = compute_quantile(cal_scores, alpha)

    # Prediction with centrality tracking
    correct = 0
    all_sizes = []
    all_precision = []
    # Per centrality key: lists of per-problem metrics
    centrality_metrics = {k: {
        'retained_sum': [], 'retained_mean': [],
        'all_true_sum': [], 'all_true_mean': [],
        'fraction_captured': [],
    } for k in centrality_keys}

    for idx in pred_idx:
        question = dataset.raw_data['data'][idx]
        claims = question['claims']
        U_filt = highest_risk_graph(quantile, evaluator.noise_dict[idx], question,
                                    'simult', beta=evaluator.beta, score_type=st)

        pred_subgraph = [0] * len(claims)
        for i in U_filt:
            pred_subgraph[i] = 1

        if pred_subgraph in question.get('graph_annotations', {}).get('y', []):
            correct += 1

        all_sizes.append(len(U_filt))
        correct_claims = {i for i, c in enumerate(claims) if int(c['manual_annotation']) == 1}
        all_precision.append(len(correct_claims & set(U_filt)) / len(U_filt) if U_filt else 0.0)

        # Centrality metrics of retained vs all claims
        for ckey in centrality_keys:
            all_vals = [float(claims[i].get(ckey, 0.0)) for i in range(len(claims))]
            retained_vals = [float(claims[i].get(ckey, 0.0)) for i in U_filt]
            true_vals = [float(claims[i].get(ckey, 0.0)) for i in correct_claims]
            total_centrality = sum(all_vals) if all_vals else 0.0

            cm = centrality_metrics[ckey]
            cm['retained_sum'].append(sum(retained_vals) if retained_vals else 0.0)
            cm['retained_mean'].append(np.mean(retained_vals) if retained_vals else 0.0)
            cm['all_true_sum'].append(sum(true_vals) if true_vals else 0.0)
            cm['all_true_mean'].append(np.mean(true_vals) if true_vals else 0.0)
            cm['fraction_captured'].append(
                sum(retained_vals) / total_centrality if total_centrality > 0 else 0.0)

    # Cleanup
    if model is not None:
        evaluator._cleanup_scores(cal_idx + pred_idx)

    coverage = correct / len(pred_idx) if pred_idx else 0.0

    result = {
        'coverage': coverage,
        'avg_claims_retained': float(np.mean(all_sizes)),
        'precision': float(np.mean(all_precision)),
    }

    # Aggregate centrality metrics
    for ckey in centrality_keys:
        cm = centrality_metrics[ckey]
        short = ckey.replace('nx_', '')
        result[f'{short}_retained_sum'] = float(np.mean(cm['retained_sum']))
        result[f'{short}_retained_mean'] = float(np.mean(cm['retained_mean']))
        result[f'{short}_all_true_mean'] = float(np.mean(cm['all_true_mean']))
        result[f'{short}_fraction_captured'] = float(np.mean(cm['fraction_captured']))

    return result


def _run_fold_in_worker(fold_idx, n_folds, dataset_path, feature_cols,
                        hyperparams, training_config, alpha, beta_mix,
                        seed, centrality_type, weight_strength):
    """Run a single fold comparing uniform vs centrality-weighted loss."""
    try:
        import torch
        dataset = _ensure_worker_dataset(dataset_path, feature_cols)

        from src.training import train_conformal_scorer, HardEvaluator, Trainer
        from src.utilities import set_seed, split_dataset, get_data_batch
        import torch.optim as optim

        set_seed(seed + fold_idx)

        device_name = os.environ.get('PYTORCH_DEVICE', None)
        if device_name:
            device = torch.device(device_name)
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')

        noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

        train_idx, val_idx, test_idx = split_dataset(
            dataset, training_config['train_ratio'], training_config['val_ratio'],
            seed, fold_idx=fold_idx, n_folds=n_folds
        )

        feature_dim = dataset.x[0]['features'].shape[1]
        results = {}

        for label, use_centrality in [('uniform', False), (centrality_type, True)]:
            set_seed(seed + fold_idx)
            noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

            model = LogisticClaimScorer(feature_dim).to(device)
            optimizer = optim.Adam(model.parameters(), lr=training_config['lr'])
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5)

            if use_centrality:
                trainer = CentralityWeightedTrainer(
                    model, optimizer, scheduler, hyperparams,
                    centrality_type=centrality_type,
                    weight_strength=weight_strength)
            else:
                trainer = Trainer(model, optimizer, scheduler, hyperparams)

            best_state, best_epoch = trainer.fit(
                dataset, train_idx, val_idx, noise_dict,
                training_config['n_epochs'], alpha,
                training_config['cal_ratio'], device,
                patience=10)

            # Hard evaluation with centrality metrics
            evaluator = HardEvaluator(dataset, noise_dict, beta_mix)
            results[label] = evaluate_with_centrality(
                evaluator, val_idx, test_idx, alpha, model=model)

        # CF baseline (frequency only)
        np.random.seed(seed)
        noise_dict_baseline = {i: np.random.normal(0, 1) for i in range(len(dataset))}
        evaluator = HardEvaluator(dataset, noise_dict_baseline, beta_mix)
        results['cf_baseline'] = evaluate_with_centrality(
            evaluator, val_idx, test_idx, alpha, model=None,
            score_type='frequency-score')

        return {'fold_idx': fold_idx, **results}

    except Exception as e:
        print(f"\n[ERROR] Fold {fold_idx} failed: {type(e).__name__}: {e}",
              file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        return None


def paired_comparison(values_a, values_b, label_a, label_b):
    """Paired t-test between two sets of per-fold values."""
    a = np.array(values_a)
    b = np.array(values_b)
    diff = a - b

    t_stat, t_p = stats.ttest_rel(a, b)

    if np.all(diff == 0):
        w_stat, w_p = 0.0, 1.0
    else:
        try:
            w_stat, w_p = stats.wilcoxon(a, b, alternative='two-sided')
        except ValueError:
            w_stat, w_p = 0.0, 1.0

    cohens_d = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) > 0 else 0

    return {
        'comparison': f'{label_a} vs {label_b}',
        'mean_diff': float(np.mean(diff)),
        'std_diff': float(np.std(diff, ddof=1)),
        'paired_t': {'t': float(t_stat), 'p': float(t_p)},
        'wilcoxon': {'W': float(w_stat), 'p': float(w_p)},
        'cohens_d': float(cohens_d),
        'a_wins': int(np.sum(diff > 0)),
        'b_wins': int(np.sum(diff < 0)),
        'ties': int(np.sum(diff == 0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Pivotal claims loss experiment")
    parser.add_argument('--alpha', type=float, default=0.06)
    parser.add_argument('--dataset', type=str,
                        default='data/MATH_annotated_final.json')
    parser.add_argument('--results', type=str,
                        default='results/math_best_optimization_results_407.json')
    parser.add_argument('--centrality', type=str, default='pagerank',
                        choices=['pagerank', 'reachability', 'betweenness'])
    parser.add_argument('--weight-strength', type=float, default=1.0,
                        help='Blend factor: 0=uniform, 1=full centrality weighting')
    parser.add_argument('--n-folds', type=int, default=20)
    parser.add_argument('--n-workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = f'results/pivotal_claims_{args.centrality}_a{args.alpha:.2f}.json'

    print("=" * 70)
    print(f"PIVOTAL CLAIMS LOSS — {args.centrality} weighting, alpha={args.alpha}")
    print(f"Weight strength: {args.weight_strength}")
    print(f"Mode: {'PARALLEL' if args.n_workers > 1 else 'SEQUENTIAL'} "
          f"({args.n_workers} worker{'s' if args.n_workers > 1 else ''})")
    print("=" * 70)

    # Force CPU in multi-worker mode
    original_device = os.environ.get('PYTORCH_DEVICE', None)
    if args.n_workers > 1:
        os.environ['PYTORCH_DEVICE'] = 'cpu'
        print("Device: CPU (forced for multi-worker mode)")

    try:
        _run_experiment(args)
    finally:
        if args.n_workers > 1:
            if original_device is not None:
                os.environ['PYTORCH_DEVICE'] = original_device
            else:
                os.environ.pop('PYTORCH_DEVICE', None)


def _run_experiment(args):
    # Load hyperparams
    with open(args.results) as f:
        opt_results = json.load(f)

    alpha_str = str(args.alpha)
    if alpha_str not in opt_results['results']:
        alpha_str = f"{args.alpha:.2f}"
    if alpha_str not in opt_results['results']:
        print(f"ERROR: alpha={args.alpha} not found in results")
        return

    alpha_data = opt_results['results'][alpha_str]
    hp = alpha_data['hyperparams']

    hyperparams = {
        'C': 6.0,
        'beta_mix': 0.0,
        'gamma': hp.get('gamma', 4.0),
        'lambda_': hp.get('lambda_', 1.5),
        'beta': hp.get('beta', 1),
        'temp': hp.get('temp', 0.1),
        'violation_mode': hp.get('violation_mode', 'exponential'),
        'squash_temp': hp.get('squash_temp', 1.0),
        'cutoff_temp': hp.get('cutoff_temp', 0.1),
    }

    training_config = {
        'n_epochs': 100,
        'seed': args.seed,
        'train_ratio': 0.7,
        'val_ratio': 0.15,
        'cal_ratio': 0.5,
        'lr': hp.get('lr', 0.015),
    }

    baseline = alpha_data.get('baseline', {})
    beta_mix = baseline.get('beta_mix', 0.0)

    print(f"\nHyperparams: gamma={hyperparams['gamma']}, lambda={hyperparams['lambda_']}, "
          f"temp={hyperparams['temp']}")
    print(f"Training: lr={training_config['lr']}, epochs={training_config['n_epochs']}, "
          f"n_folds={args.n_folds}")
    print(f"Centrality feature: {args.centrality} (index {CENTRALITY_INDICES[args.centrality]})")

    # Pre-load dataset for display
    from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
    print(f"\nLoading dataset: {args.dataset}")
    dataset = Reasoning_Graph_Dataset(args.dataset, FEATURE_COLS)
    print(f"Loaded {len(dataset)} examples, {len(FEATURE_COLS)} features")

    # Run folds
    common_kwargs = dict(
        n_folds=args.n_folds,
        dataset_path=args.dataset,
        feature_cols=FEATURE_COLS,
        hyperparams=hyperparams,
        training_config=training_config,
        alpha=args.alpha,
        beta_mix=beta_mix,
        seed=args.seed,
        centrality_type=args.centrality,
        weight_strength=args.weight_strength,
    )

    if args.n_workers > 1:
        with parallel_backend('loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=args.n_workers, verbose=0)(
                delayed(_run_fold_in_worker)(fold_idx=fi, **common_kwargs)
                for fi in tqdm(range(args.n_folds), desc="Folds", ncols=90)
            )
    else:
        results = []
        for fi in tqdm(range(args.n_folds), desc="Folds", ncols=90):
            results.append(_run_fold_in_worker(fold_idx=fi, **common_kwargs))

    fold_results = [r for r in results if r is not None]
    if not fold_results:
        print("ALL FOLDS FAILED")
        return

    # Aggregate
    methods = ['uniform', args.centrality, 'cf_baseline']
    centrality_short_keys = ['pagerank', 'reachability', 'betweenness']
    method_data = {}
    for method in methods:
        coverages = [r[method]['coverage'] for r in fold_results]
        retentions = [r[method]['avg_claims_retained'] for r in fold_results]
        precisions = [r[method]['precision'] for r in fold_results]
        d = {
            'coverage_per_fold': coverages,
            'retention_per_fold': retentions,
            'precision_per_fold': precisions,
            'coverage_mean': float(np.mean(coverages)),
            'coverage_std': float(np.std(coverages)),
            'retention_mean': float(np.mean(retentions)),
            'retention_std': float(np.std(retentions)),
            'precision_mean': float(np.mean(precisions)),
            'precision_std': float(np.std(precisions)),
        }
        # Aggregate centrality metrics
        for ck in centrality_short_keys:
            for metric in ['retained_sum', 'retained_mean', 'fraction_captured']:
                key = f'{ck}_{metric}'
                vals = [r[method].get(key, 0.0) for r in fold_results]
                d[f'{key}_per_fold'] = vals
                d[f'{key}_mean'] = float(np.mean(vals))
                d[f'{key}_std'] = float(np.std(vals))
        method_data[method] = d

    # Print summary
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY (alpha={args.alpha}, {len(fold_results)} folds)")
    print(f"{'='*70}")
    print(f"\n{'Method':<20} {'Coverage':>10} {'Retention':>10} {'Precision':>10}")
    print("-" * 52)
    for method in methods:
        d = method_data[method]
        print(f"{method:<20} {d['coverage_mean']:>10.4f} {d['retention_mean']:>10.3f} "
              f"{d['precision_mean']:>10.3f}")

    # Centrality quality table
    print(f"\n{'='*70}")
    print(f"CENTRALITY OF RETAINED CLAIMS")
    print(f"{'='*70}")
    for ck in centrality_short_keys:
        print(f"\n  {ck}:")
        print(f"  {'Method':<20} {'Mean(retained)':>15} {'Sum(retained)':>15} {'Frac captured':>15}")
        print(f"  " + "-" * 67)
        for method in methods:
            d = method_data[method]
            print(f"  {method:<20} "
                  f"{d[f'{ck}_retained_mean_mean']:>15.4f} "
                  f"{d[f'{ck}_retained_sum_mean']:>15.4f} "
                  f"{d[f'{ck}_fraction_captured_mean']:>15.4f}")

    # Paired comparisons on retention
    print(f"\n{'='*70}")
    print(f"PAIRED COMPARISONS — Retention (claim count)")
    print(f"{'='*70}")

    comparisons = {}

    comp1 = paired_comparison(
        method_data[args.centrality]['retention_per_fold'],
        method_data['uniform']['retention_per_fold'],
        args.centrality, 'uniform')
    comparisons[f'{args.centrality}_vs_uniform_retention'] = comp1

    sig1 = "***" if comp1['paired_t']['p'] < 0.001 else \
           "**" if comp1['paired_t']['p'] < 0.01 else \
           "*" if comp1['paired_t']['p'] < 0.05 else "ns"
    print(f"\n{args.centrality} vs uniform:")
    print(f"  Retention diff: {comp1['mean_diff']:+.3f} (p={comp1['paired_t']['p']:.4f}, {sig1})")
    print(f"  Cohen's d: {comp1['cohens_d']:.3f}")
    print(f"  Wins: {comp1['a_wins']}/{comp1['b_wins']}/{comp1['ties']} "
          f"({args.centrality}/uniform/tie)")

    comp2 = paired_comparison(
        method_data[args.centrality]['retention_per_fold'],
        method_data['cf_baseline']['retention_per_fold'],
        args.centrality, 'cf_baseline')
    comparisons[f'{args.centrality}_vs_cf_baseline_retention'] = comp2

    sig2 = "***" if comp2['paired_t']['p'] < 0.001 else \
           "**" if comp2['paired_t']['p'] < 0.01 else \
           "*" if comp2['paired_t']['p'] < 0.05 else "ns"
    print(f"\n{args.centrality} vs CF baseline:")
    print(f"  Retention diff: {comp2['mean_diff']:+.3f} (p={comp2['paired_t']['p']:.4f}, {sig2})")
    print(f"  Cohen's d: {comp2['cohens_d']:.3f}")

    comp3 = paired_comparison(
        method_data['uniform']['retention_per_fold'],
        method_data['cf_baseline']['retention_per_fold'],
        'uniform', 'cf_baseline')
    comparisons['uniform_vs_cf_baseline_retention'] = comp3

    # Paired comparisons on centrality metrics
    print(f"\n{'='*70}")
    print(f"PAIRED COMPARISONS — Centrality quality of retained claims")
    print(f"{'='*70}")

    for ck in centrality_short_keys:
        for metric in ['retained_mean', 'retained_sum', 'fraction_captured']:
            key = f'{ck}_{metric}_per_fold'
            comp_key = f'{args.centrality}_vs_uniform_{ck}_{metric}'

            vals_c = method_data[args.centrality].get(key, [])
            vals_u = method_data['uniform'].get(key, [])
            if not vals_c or not vals_u:
                continue

            comp = paired_comparison(vals_c, vals_u, args.centrality, 'uniform')
            comparisons[comp_key] = comp

            sig = "***" if comp['paired_t']['p'] < 0.001 else \
                  "**" if comp['paired_t']['p'] < 0.01 else \
                  "*" if comp['paired_t']['p'] < 0.05 else "ns"
            print(f"\n{ck}.{metric} — {args.centrality} vs uniform:")
            print(f"  Diff: {comp['mean_diff']:+.4f} (p={comp['paired_t']['p']:.4f}, {sig})")
            print(f"  Wins: {comp['a_wins']}/{comp['b_wins']}/{comp['ties']}")

    # Save
    output = {
        'config': {
            'alpha': args.alpha,
            'centrality_type': args.centrality,
            'weight_strength': args.weight_strength,
            'dataset': args.dataset,
            'n_folds': args.n_folds,
            'seed': args.seed,
            'hyperparams': hyperparams,
            'training_config': training_config,
            'beta_mix': beta_mix,
        },
        'results': method_data,
        'comparisons': comparisons,
        'fold_results': fold_results,
    }

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()
