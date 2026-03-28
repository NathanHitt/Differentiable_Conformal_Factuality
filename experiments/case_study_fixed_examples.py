"""
Case Study: Re-evaluate Fixed Examples with Updated Model Weights

Re-runs case study analysis on the specific examples used in the paper:
- Type 1 (Retain): Example 186, Claim 8 - "Rearranging gives 0 = -4bc + 4c^2 + 4c" (freq=0, TRUE)
- Type 2 (Reject): Example 190, Claim 2 - "The integer represented by the input is greater than 0" (freq=5, FALSE)

Uses 20-fold CV to get averaged model weights and scores.

Usage:
    python experiments/case_study_fixed_examples.py
    python experiments/case_study_fixed_examples.py --alpha 0.03
    python experiments/case_study_fixed_examples.py --alpha 0.05
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
import argparse
from pathlib import Path
from collections import defaultdict

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer
from src.hard.non_conformity import r_score, highest_risk_graph
from src.utilities import compute_quantile

# Fixed examples from the paper
FIXED_EXAMPLES = {
    'type1': {'example_idx': 186, 'claim_idx': 8, 'description': 'Rearranging gives 0 = -4bc + 4c^2 + 4c'},
    'type2': {'example_idx': 190, 'claim_idx': 2, 'description': 'The integer represented by the input is greater than 0'}
}

def main():
    parser = argparse.ArgumentParser(description='Case Study with Fixed Examples')
    parser.add_argument('--alpha', type=float, default=0.05, help='Alpha value (default: 0.05)')
    parser.add_argument('--output', type=str, default=None, help='Output directory')
    args = parser.parse_args()

    ALPHA = args.alpha
    N_FOLDS = 20
    DATASET_PATH = 'data/MATH_generated_annotations_with_nx_features.json'
    CONFIG_PATH = 'config/ablation/final_comparison.json'
    RESULTS_PATH = 'results/math/optimization_results_all_graph.json'

    if args.output:
        OUTPUT_DIR = Path(args.output)
    else:
        OUTPUT_DIR = Path(f'results/case_study_fixed_alpha_{ALPHA:.2f}')

    print(f"{'='*80}")
    print(f"CASE STUDY: Fixed Examples at α = {ALPHA}")
    print(f"{'='*80}")
    print(f"\nFixed examples:")
    print(f"  Type 1 (Retain): Example {FIXED_EXAMPLES['type1']['example_idx']}, "
          f"Claim {FIXED_EXAMPLES['type1']['claim_idx']} - \"{FIXED_EXAMPLES['type1']['description']}\"")
    print(f"  Type 2 (Reject): Example {FIXED_EXAMPLES['type2']['example_idx']}, "
          f"Claim {FIXED_EXAMPLES['type2']['claim_idx']} - \"{FIXED_EXAMPLES['type2']['description']}\"")
    print()

    # Load dataset
    print("Loading dataset...")
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)

    feature_cols = config.get('feature_cols', [])
    dataset = Reasoning_Graph_Dataset(DATASET_PATH, feature_cols)
    print(f"✓ Loaded {len(dataset)} examples\n")

    # Load hyperparameters
    with open(RESULTS_PATH, 'r') as f:
        opt_results = json.load(f)

    alpha_key = str(ALPHA)
    if alpha_key in opt_results['results']:
        hp = opt_results['results'][alpha_key]['hyperparams'].copy()
    else:
        print(f"Warning: Alpha {ALPHA} not found in results, using defaults")
        hp = {}

    # Add defaults
    hp.setdefault('C', 6.0)
    hp.setdefault('beta_mix', 0.4)  # Optimized value for frequency-only baseline at alpha=0.06
    hp.setdefault('margin', 20.0)
    hp.setdefault('cal_ratio', 0.5)
    hp.setdefault('temp', 0.2)
    hp.setdefault('beta', 8.0)
    hp.setdefault('gamma', 1.0)
    hp.setdefault('lambda_', 1.0)
    hp.setdefault('violation_mode', 'minmax')
    hp.setdefault('squash_temp', 1.0)
    hp.setdefault('lr', 0.01)

    print(f"Hyperparameters from optimization:")
    for k, v in hp.items():
        print(f"  {k}: {v}")
    print()

    # Storage
    model_weights_list = []
    model_biases_list = []

    # Per-claim scores across folds
    claim_scores = {
        'type1': [],
        'type2': []
    }

    # Prediction sets across folds
    prediction_sets = {
        'type1': {'learned': [], 'hard': []},
        'type2': {'learned': [], 'hard': []}
    }

    noise_dict = {i: 0.0 for i in range(len(dataset))}
    all_indices = list(range(len(dataset)))

    # ============================================================================
    # 20-FOLD CROSS-VALIDATION
    # ============================================================================
    print(f"{'='*80}")
    print(f"20-FOLD CV")
    print(f"{'='*80}\n")

    np.random.seed(42)

    for fold in range(N_FOLDS):
        print(f"Fold {fold+1}/{N_FOLDS}...", end=" ")

        # Split into train/val/test
        shuffled = all_indices.copy()
        np.random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)

        train_idx = shuffled[:n_train]
        val_idx = shuffled[n_train:n_train+n_val]
        test_idx = shuffled[n_train+n_val:]

        # Further split train into cal/train
        n_cal = int(len(train_idx) * hp['cal_ratio'])
        cal_idx = train_idx[:n_cal]
        train_proper_idx = train_idx[n_cal:]

        # Train model
        model = LogisticClaimScorer(dataset.x[0]['features'].shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        trainer = Trainer(model, optimizer, scheduler, hp, debugger=None)
        best_state, best_epoch = trainer.fit(dataset, train_proper_idx, val_idx, noise_dict,
                                             n_epochs=50, alpha=ALPHA, cal_ratio=0.5, device='cpu')

        model.load_state_dict(best_state)
        model.eval()

        # Store model weights
        weights = model.linear.weight.detach().cpu().numpy().flatten()
        bias = model.linear.bias.detach().cpu().numpy().flatten()[0]
        model_weights_list.append(weights)
        model_biases_list.append(bias)

        # Inject learned scores for calibration and fixed examples
        fixed_indices = [FIXED_EXAMPLES['type1']['example_idx'], FIXED_EXAMPLES['type2']['example_idx']]

        with torch.no_grad():
            for idx in cal_idx + fixed_indices:
                scores = model(dataset.x[idx]['features']).squeeze(-1).cpu().numpy()
                scores_list = np.atleast_1d(scores).tolist()
                for claim_idx, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                    claim['learned_scores'] = scores_list[claim_idx]

        # Compute calibration quantiles
        learned_cal_scores = []
        for idx in cal_idx:
            q = dataset.raw_data['data'][idx]
            score = r_score(q, noise_dict[idx], method='simult', anno_type='graph',
                           beta=hp['beta_mix'], score_type='learned_scores')
            learned_cal_scores.append(score)
        learned_quantile = compute_quantile(learned_cal_scores, ALPHA)

        hard_cal_scores = []
        for idx in cal_idx:
            q = dataset.raw_data['data'][idx]
            score = r_score(q, noise_dict[idx], method='simult', anno_type='graph',
                           beta=hp['beta_mix'], score_type='frequency-score')
            hard_cal_scores.append(score)
        hard_quantile = compute_quantile(hard_cal_scores, ALPHA)

        # Evaluate fixed examples
        for ex_type in ['type1', 'type2']:
            ex_idx = FIXED_EXAMPLES[ex_type]['example_idx']
            claim_idx = FIXED_EXAMPLES[ex_type]['claim_idx']
            question = dataset.raw_data['data'][ex_idx]

            # Get learned score for specific claim
            learned_score = question['claims'][claim_idx]['learned_scores']
            claim_scores[ex_type].append(learned_score)

            # Get prediction sets
            learned_pred = highest_risk_graph(learned_quantile, noise_dict[ex_idx],
                                             question, method='simult', beta=hp['beta_mix'],
                                             score_type='learned_scores')
            hard_pred = highest_risk_graph(hard_quantile, noise_dict[ex_idx],
                                          question, method='simult', beta=hp['beta_mix'],
                                          score_type='frequency-score')

            prediction_sets[ex_type]['learned'].append(set(learned_pred))
            prediction_sets[ex_type]['hard'].append(set(hard_pred))

        # Clean up
        for idx in cal_idx + fixed_indices:
            for claim in dataset.raw_data['data'][idx]['claims']:
                claim.pop('learned_scores', None)

        print(f"done (best epoch: {best_epoch})")

    print(f"\n✓ Completed {N_FOLDS}-fold CV\n")

    # ============================================================================
    # AGGREGATE RESULTS
    # ============================================================================
    print(f"{'='*80}")
    print(f"AGGREGATED RESULTS")
    print(f"{'='*80}\n")

    # Average model weights
    avg_weights = np.mean(np.array(model_weights_list), axis=0)
    std_weights = np.std(np.array(model_weights_list), axis=0)
    avg_bias = np.mean(model_biases_list)

    print("Average Model Weights (Top 10 by magnitude):")
    print("-" * 60)
    weight_importance = [(feature_cols[i], avg_weights[i], std_weights[i])
                         for i in range(len(feature_cols))]
    weight_importance.sort(key=lambda x: abs(x[1]), reverse=True)

    for i, (feat, w, s) in enumerate(weight_importance[:10]):
        print(f"  {i+1:2d}. {feat:30s}: {w:+.4f} ± {s:.4f}")
    print(f"\n  Bias: {avg_bias:.4f}")

    # ============================================================================
    # DETAILED ANALYSIS FOR EACH FIXED EXAMPLE
    # ============================================================================
    print(f"\n{'='*80}")
    print(f"FIXED EXAMPLE ANALYSIS")
    print(f"{'='*80}")

    results = {
        'alpha': ALPHA,
        'n_folds': N_FOLDS,
        'hyperparameters': hp,
        'feature_names': feature_cols,
        'avg_model_weights': {feat: float(avg_weights[i]) for i, feat in enumerate(feature_cols)},
        'std_model_weights': {feat: float(std_weights[i]) for i, feat in enumerate(feature_cols)},
        'avg_bias': float(avg_bias),
        'examples': {}
    }

    for ex_type in ['type1', 'type2']:
        ex_idx = FIXED_EXAMPLES[ex_type]['example_idx']
        claim_idx = FIXED_EXAMPLES[ex_type]['claim_idx']
        question = dataset.raw_data['data'][ex_idx]
        claim = question['claims'][claim_idx]

        print(f"\n{'-'*80}")
        print(f"{ex_type.upper()}: Example {ex_idx}, Claim {claim_idx}")
        print(f"{'-'*80}")
        print(f"Claim: \"{claim['subclaim']}\"")
        print(f"Label: {'TRUE' if claim.get('manual_annotation', '1') == '1' else 'FALSE'}")

        # Get features
        features = dataset.x[ex_idx]['features'][claim_idx].numpy()

        # Compute contributions
        contributions = []
        for i, feat in enumerate(feature_cols):
            val = features[i]
            weight = avg_weights[i]
            contrib = val * weight
            contributions.append({
                'feature': feat,
                'value': float(val),
                'weight': float(weight),
                'contribution': float(contrib)
            })

        # Sort by absolute contribution
        contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)

        # Frequency score
        freq_score = claim.get('frequency-score', 0.0)

        # Learned score stats
        learned_scores = claim_scores[ex_type]
        avg_learned_score = np.mean(learned_scores)
        std_learned_score = np.std(learned_scores)

        print(f"\nFrequency Score: {freq_score}")
        print(f"Learned Score: {avg_learned_score:.3f} ± {std_learned_score:.3f}")

        # Prediction set analysis
        learned_preds = prediction_sets[ex_type]['learned']
        hard_preds = prediction_sets[ex_type]['hard']

        # Count how often claim is retained
        learned_retained_count = sum(1 for pred in learned_preds if claim_idx in pred)
        hard_retained_count = sum(1 for pred in hard_preds if claim_idx in pred)

        # Full prediction set sizes
        n_claims = len(question['claims'])
        learned_set_sizes = [len(pred) for pred in learned_preds]
        hard_set_sizes = [len(pred) for pred in hard_preds]
        avg_learned_set_size = np.mean(learned_set_sizes)
        avg_hard_set_size = np.mean(hard_set_sizes)

        # Majority vote for which claims are retained (for figure)
        learned_claim_counts = {i: sum(1 for pred in learned_preds if i in pred) for i in range(n_claims)}
        hard_claim_counts = {i: sum(1 for pred in hard_preds if i in pred) for i in range(n_claims)}
        learned_majority = sum(1 for i in range(n_claims) if learned_claim_counts[i] > N_FOLDS/2)
        hard_majority = sum(1 for i in range(n_claims) if hard_claim_counts[i] > N_FOLDS/2)

        print(f"\nRetention across {N_FOLDS} folds (highlighted claim {claim_idx}):")
        print(f"  Learned: {learned_retained_count}/{N_FOLDS} ({100*learned_retained_count/N_FOLDS:.0f}%)")
        print(f"  Hard:    {hard_retained_count}/{N_FOLDS} ({100*hard_retained_count/N_FOLDS:.0f}%)")

        print(f"\nFull prediction set (for figure):")
        print(f"  Total claims in example: {n_claims}")
        print(f"  Learned avg set size: {avg_learned_set_size:.1f}/{n_claims}")
        print(f"  Hard avg set size: {avg_hard_set_size:.1f}/{n_claims}")
        print(f"  Learned majority-vote retained: {learned_majority}/{n_claims}")
        print(f"  Hard majority-vote retained: {hard_majority}/{n_claims}")

        print(f"\nTop Feature Contributions:")
        print(f"{'Feature':30s} {'Value':>8s} {'Weight':>8s} {'Contrib':>10s}")
        print("-" * 60)
        for c in contributions[:10]:
            print(f"{c['feature']:30s} {c['value']:8.2f} {c['weight']:+8.4f} {c['contribution']:+10.4f}")

        # Total score computation
        total_contrib = sum(c['contribution'] for c in contributions)
        total_score = total_contrib + avg_bias
        print(f"\n{'Total contribution':30s} {'':8s} {'':8s} {total_contrib:+10.4f}")
        print(f"{'+ Bias':30s} {'':8s} {'':8s} {avg_bias:+10.4f}")
        print(f"{'= Raw score':30s} {'':8s} {'':8s} {total_score:+10.4f}")
        print(f"{'Sigmoid(score)':30s} {'':8s} {'':8s} {1/(1+np.exp(-total_score)):10.4f}")

        # Store results
        results['examples'][ex_type] = {
            'example_idx': ex_idx,
            'claim_idx': claim_idx,
            'subclaim': claim['subclaim'],
            'label': claim.get('manual_annotation', '1'),
            'frequency_score': freq_score,
            'learned_score_mean': float(avg_learned_score),
            'learned_score_std': float(std_learned_score),
            'learned_retained_folds': learned_retained_count,
            'hard_retained_folds': hard_retained_count,
            'raw_score': float(total_score),
            'sigmoid_score': float(1/(1+np.exp(-total_score))),
            'bias': float(avg_bias),
            'contributions': contributions,
            'problem': question.get('prompt', 'N/A'),
            'solution': question.get('original-output', 'N/A'),
            # Full prediction set info for figures
            'n_claims': n_claims,
            'avg_learned_set_size': float(avg_learned_set_size),
            'avg_hard_set_size': float(avg_hard_set_size),
            'learned_majority_retained': learned_majority,
            'hard_majority_retained': hard_majority,
            'per_claim_retention': {
                'learned': {str(i): learned_claim_counts[i] for i in range(n_claims)},
                'hard': {str(i): hard_claim_counts[i] for i in range(n_claims)}
            }
        }

    # ============================================================================
    # SAVE RESULTS
    # ============================================================================
    print(f"\n{'='*80}")
    print(f"SAVING RESULTS")
    print(f"{'='*80}\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / 'case_study_fixed_examples.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Saved: {output_file}")

    # Also save a LaTeX-friendly table
    latex_file = OUTPUT_DIR / 'case_study_tables.tex'
    with open(latex_file, 'w') as f:
        for ex_type in ['type1', 'type2']:
            ex = results['examples'][ex_type]
            f.write(f"% {ex_type.upper()}: Example {ex['example_idx']}, Claim {ex['claim_idx']}\n")
            f.write(f"% \"{ex['subclaim']}\"\n")
            f.write(f"% Frequency: {ex['frequency_score']}, Learned: {ex['learned_score_mean']:.2f}\n\n")
            f.write("\\begin{tabular}{lrrr}\n")
            f.write("\\toprule\n")
            f.write("Feature & Value & Weight & Contribution \\\\\n")
            f.write("\\midrule\n")
            for c in ex['contributions'][:8]:
                feat_name = c['feature'].replace('_', '\\_')
                f.write(f"\\texttt{{{feat_name}}} & {c['value']:.2f} & {c['weight']:.3f} & {c['contribution']:+.3f} \\\\\n")
            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n\n")

    print(f"✓ Saved: {latex_file}")

    print(f"\n{'='*80}")
    print(f"CASE STUDY COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
