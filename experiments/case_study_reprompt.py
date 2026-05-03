"""
Case Study: DCF-Guided Reprompting for Hallucination Correction

Demonstrates the full DCF pipeline on Example 79 (radical equation):
1. Run 20-fold CV to get learned vs hard prediction sets across alpha levels
2. Identify claims rejected by DCF but kept by naive CF (hallucination signal)
3. Reprompt the LLM with DCF feedback to produce a more coherently factual solution
4. Compare original vs reprompted claim-level factuality

Example 79: Solve for x: (sqrt(12x)+12)(sqrt(3x)-6)=4(x+3)+x-34
- Claims 0-1 (TRUE): Valid substitution t=sqrt(3x), sqrt(12x)=2t
- Claim 2 (FALSE): Compresses multiple steps into one incoherent jump
- Claims 3-9 (FALSE): Downstream computation follows from the incoherent step

Usage:
    python3.10 experiments/case_study_reprompt.py
    python3.10 experiments/case_study_reprompt.py --alpha 0.05
    python3.10 experiments/case_study_reprompt.py --alpha 0.05 --reprompt
    python3.10 experiments/case_study_reprompt.py --sweep   # sweep alpha levels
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
from tqdm import tqdm

# Target example
EXAMPLE_IDX = 79

# Paths
DATASET_PATH = 'data/MATH_202_clean.json'
CONFIG_PATH = 'config/ablation/final_comparison.json'
RESULTS_PATH = 'results/math/optimization_results_all_graph.json'

# Optimized beta_mix per alpha from paper (Table in Appendix B.1)
BETA_MIX_MATH = {
    0.01: 0.0, 0.02: 0.0, 0.03: 0.8, 0.04: 0.0, 0.05: 0.0,
    0.06: 0.0, 0.07: 0.9, 0.08: 0.8, 0.09: 0.2, 0.10: 0.8,
}


def run_cv_for_example(dataset, feature_cols, hp, alpha, n_folds=20, example_idx=EXAMPLE_IDX):
    """Run 20-fold CV and collect prediction sets for a specific example."""

    noise_dict = {i: 0.0 for i in range(len(dataset))}
    all_indices = list(range(len(dataset)))
    np.random.seed(42)

    # Per-fold results
    learned_pred_sets = []
    hard_pred_sets = []
    claim_scores_per_fold = []  # learned scores for each claim per fold
    model_weights_list = []
    model_biases_list = []

    for fold in tqdm(range(n_folds), desc=f'  CV folds (alpha={alpha})', leave=True):
        # Split
        shuffled = all_indices.copy()
        np.random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)

        train_idx = shuffled[:n_train]
        val_idx = shuffled[n_train:n_train + n_val]
        test_idx = shuffled[n_train + n_val:]

        n_cal = int(len(train_idx) * hp.get('cal_ratio', 0.5))
        cal_idx = train_idx[:n_cal]
        train_proper_idx = train_idx[n_cal:]

        # Train
        model = LogisticClaimScorer(dataset.x[0]['features'].shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=hp.get('lr', 0.01))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        trainer = Trainer(model, optimizer, scheduler, hp, debugger=None)
        best_state, best_epoch = trainer.fit(
            dataset, train_proper_idx, val_idx, noise_dict,
            n_epochs=50, alpha=alpha, cal_ratio=0.5, device='cpu'
        )

        model.load_state_dict(best_state)
        model.eval()

        # Store weights
        weights = model.linear.weight.detach().cpu().numpy().flatten()
        bias = model.linear.bias.detach().cpu().numpy().flatten()[0]
        model_weights_list.append(weights)
        model_biases_list.append(bias)

        # Inject learned scores for cal + target example
        with torch.no_grad():
            for idx in list(cal_idx) + [example_idx]:
                scores = model(dataset.x[idx]['features']).squeeze(-1).cpu().numpy()
                scores_list = np.atleast_1d(scores).tolist()
                for ci, claim in enumerate(dataset.raw_data['data'][idx]['claims']):
                    claim['learned_scores'] = scores_list[ci]

        # Store claim scores for target
        fold_scores = []
        for ci, claim in enumerate(dataset.raw_data['data'][example_idx]['claims']):
            fold_scores.append(claim['learned_scores'])
        claim_scores_per_fold.append(fold_scores)

        # Calibration quantiles
        learned_cal = []
        hard_cal = []
        for idx in cal_idx:
            q = dataset.raw_data['data'][idx]
            learned_cal.append(r_score(q, noise_dict[idx], method='simult', anno_type='graph',
                                       beta=hp.get('beta_mix', 0.5), score_type='learned_scores'))
            hard_cal.append(r_score(q, noise_dict[idx], method='simult', anno_type='graph',
                                    beta=hp.get('beta_mix', 0.5), score_type='frequency-score'))

        learned_q = compute_quantile(learned_cal, alpha)
        hard_q = compute_quantile(hard_cal, alpha)

        # Prediction sets for target example
        question = dataset.raw_data['data'][example_idx]
        learned_pred = highest_risk_graph(learned_q, noise_dict[example_idx],
                                          question, method='simult', beta=hp.get('beta_mix', 0.5),
                                          score_type='learned_scores')
        hard_pred = highest_risk_graph(hard_q, noise_dict[example_idx],
                                       question, method='simult', beta=hp.get('beta_mix', 0.5),
                                       score_type='frequency-score')

        learned_pred_sets.append(set(learned_pred))
        hard_pred_sets.append(set(hard_pred))

        # Clean up
        for idx in list(cal_idx) + [example_idx]:
            for claim in dataset.raw_data['data'][idx]['claims']:
                claim.pop('learned_scores', None)

    return {
        'learned_pred_sets': learned_pred_sets,
        'hard_pred_sets': hard_pred_sets,
        'claim_scores_per_fold': claim_scores_per_fold,
        'model_weights_list': model_weights_list,
        'model_biases_list': model_biases_list,
    }


def analyze_prediction_sets(cv_results, claims, n_folds=20):
    """Analyze prediction sets using majority voting."""
    n_claims = len(claims)

    # Majority vote
    learned_counts = {i: 0 for i in range(n_claims)}
    hard_counts = {i: 0 for i in range(n_claims)}

    for pred_set in cv_results['learned_pred_sets']:
        for ci in pred_set:
            learned_counts[ci] += 1
    for pred_set in cv_results['hard_pred_sets']:
        for ci in pred_set:
            hard_counts[ci] += 1

    learned_retained = {i for i, c in learned_counts.items() if c > n_folds / 2}
    hard_retained = {i for i, c in hard_counts.items() if c > n_folds / 2}

    # Avg learned scores
    scores_array = np.array(cv_results['claim_scores_per_fold'])  # (n_folds, n_claims)
    avg_scores = np.mean(scores_array, axis=0)
    std_scores = np.std(scores_array, axis=0)

    return {
        'learned_retained': learned_retained,
        'hard_retained': hard_retained,
        'learned_counts': learned_counts,
        'hard_counts': hard_counts,
        'avg_learned_scores': avg_scores,
        'std_learned_scores': std_scores,
    }


def reprompt_with_dcf_feedback(problem, original_solution, claims, dep_graph,
                               rejected_indices, retained_indices, api_key):
    """Reprompt the LLM with DCF feedback, then rebuild the ADG.

    Pipeline:
      1. Send a reprompt asking for a corrected, step-by-step solution
      2. Break the new solution into subclaims  (breakdown_prompt)
      3. Generate a dependency graph              (dependency_graph_generation)
    """
    from openai import OpenAI
    from pathlib import Path as _Path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.hard.sayless import get_subclaims, query_model

    client = OpenAI(api_key=api_key)
    prompts_dir = _Path(__file__).parent.parent / 'prompts'

    # Build adjacency info strings
    n_claims = len(claims)
    dep_lines = []
    for i in range(n_claims):
        parents = [j for j in range(n_claims) if dep_graph[i][j] == 1]
        dep_lines.append(f"  Claim {i} depends on: {parents if parents else '[] (root)'}")
    dep_str = chr(10).join(dep_lines)

    # Verified claims block with their dependencies
    verified_block = []
    for i in sorted(retained_indices):
        parents = [j for j in range(n_claims) if dep_graph[i][j] == 1]
        verified_block.append(f'  [{i}] {claims[i]["subclaim"]}  (depends on: {parents if parents else "none"})')
    verified_str = chr(10).join(verified_block)

    # Flagged claims block with their dependencies
    flagged_block = []
    for i in sorted(rejected_indices):
        parents = [j for j in range(n_claims) if dep_graph[i][j] == 1]
        flagged_block.append(f'  [{i}] {claims[i]["subclaim"]}  (depends on: {parents})')
    flagged_str = chr(10).join(flagged_block)

    # ------------------------------------------------------------------
    # Step 1: Reprompt for corrected solution
    # ------------------------------------------------------------------
    reprompt_text = f"""You are a careful mathematician reviewing a solution that was checked by an automated coherent-factuality system.

DEFINITION: A reasoning step is "coherently factual" if it can be logically deduced from:
  (1) the immediately preceding steps it depends on (its parents in the dependency graph),
  (2) standard mathematical knowledge (identities, axioms, definitions), and
  (3) the problem statement itself.

A step is NOT coherently factual if it compresses multiple algebraic manipulations into one jump, skips necessary intermediate substitutions, or references results that were not explicitly derived in the preceding steps — even if the final arithmetic happens to be correct.

IMPORTANT: The flagged claims below are very likely numerically correct. They are flagged NOT because the arithmetic is wrong, but because they compress too many intermediate steps into a single claim, making the reasoning gap between parent and child too large to verify in one logical step.

EXAMPLE:

Consider the problem: Solve x^2 + 5x + 6 = 0.

Flagged claim: "x^2 + 5x + 6 factors as (x+2)(x+3)."
This claim is correct, but not coherently factual — it jumps to the factored form without showing the intermediate reasoning. To fix it, we insert the missing intermediate steps:
  Step A: We seek two numbers p, q such that p*q = 6 and p+q = 5.
  Step B: p = 2 and q = 3 satisfy 2*3 = 6 and 2+3 = 5.
  Step C: Therefore x^2 + 5x + 6 = (x+2)(x+3).

The original claim is preserved as Step C, but now it follows coherently from Steps A and B.

PROBLEM:
{problem}

ORIGINAL SOLUTION:
{original_solution}

DEPENDENCY GRAPH (child depends on parents):
{dep_str}

VERIFIED CLAIMS (coherent — these are correct and stay as-is):
{verified_str}

FLAGGED CLAIMS (likely correct, but not coherently factual — need intermediate steps inserted):
Each of these claims compresses multiple algebraic operations into one step. The claims themselves are probably correct; the issue is the gap between each claim and its parents.

{flagged_str}

TASK:
Identify which flagged claims have the largest reasoning gaps — where multiple algebraic operations are compressed into one step. For those claims only, insert the minimum number of intermediate steps needed to bridge the gap. If a flagged claim is already close to a single logical step from its parents, leave it as-is.

Output the complete, stitched-together solution that includes the verified claims, any new intermediates, and the original flagged claims. Be concise — only add steps where there is a genuine multi-step gap."""

    print("\n--- REPROMPT ---")
    print(reprompt_text)
    print("--- END REPROMPT ---\n")

    print("Step 1/3: Generating corrected solution...")
    new_solution = query_model(client, reprompt_text, "gpt-5-mini", max_tokens=16000)
    print(f"\n--- REPROMPTED SOLUTION ---\n{new_solution}\n--- END ---\n")

    # ------------------------------------------------------------------
    # Step 2: Break into subclaims (using prompt from prompts/ folder)
    # ------------------------------------------------------------------
    print("Step 2/3: Breaking solution into subclaims...")
    with open(prompts_dir / 'breakdown_prompt.txt', 'r') as f:
        breakdown_prompt = f.read().strip() + " "
    new_subclaims = get_subclaims(client, new_solution, "gpt-5-mini",
                                  breakdown_prompt=breakdown_prompt)
    if not new_subclaims:
        print("WARNING: Failed to parse subclaims, returning raw solution only")
        return {
            'reprompt_text': reprompt_text,
            'new_solution': new_solution,
            'new_subclaims': [],
            'new_dep_graph': [],
        }

    print(f"  Got {len(new_subclaims)} subclaims:")
    for i, sc in enumerate(new_subclaims):
        print(f"    [{i}] {sc['subclaim']}")

    # ------------------------------------------------------------------
    # Step 3: Generate dependency graph
    # ------------------------------------------------------------------
    print("\nStep 3/3: Generating dependency graph...")
    with open(prompts_dir / 'dependency_graph_generation.txt', 'r') as f:
        dep_prompt_template = f.read()

    subclaim_text = "\n\n".join([
        f"Subclaim {i+1}: {sc['subclaim']}"
        for i, sc in enumerate(new_subclaims)
    ])
    dep_full_prompt = f"{dep_prompt_template}\n\nQuestion: {problem}\n\n{subclaim_text}"
    dep_response = query_model(client, dep_full_prompt, "gpt-5-mini", max_tokens=4000)

    # Parse adjacency matrix
    try:
        dep_clean = dep_response.strip()
        if dep_clean.startswith("```"):
            lines = dep_clean.split('\n')
            dep_clean = '\n'.join([l for l in lines if not l.startswith('```')])
        new_dep_graph = json.loads(dep_clean)
        n_sc = len(new_subclaims)
        if len(new_dep_graph) != n_sc or any(len(row) != n_sc for row in new_dep_graph):
            print(f"  WARNING: dep graph wrong size ({len(new_dep_graph)}), expected {n_sc}x{n_sc}")
            new_dep_graph = [[0] * n_sc for _ in range(n_sc)]
    except (json.JSONDecodeError, TypeError) as e:
        print(f"  WARNING: Failed to parse dep graph: {e}")
        n_sc = len(new_subclaims)
        new_dep_graph = [[0] * n_sc for _ in range(n_sc)]

    print("  Dependency graph:")
    for i, row in enumerate(new_dep_graph):
        deps = [j for j, v in enumerate(row) if v == 1]
        print(f"    Claim {i} depends on: {deps}")

    return {
        'reprompt_text': reprompt_text,
        'new_solution': new_solution,
        'new_subclaims': new_subclaims,
        'new_dep_graph': new_dep_graph,
    }


def main():
    parser = argparse.ArgumentParser(description='Case Study: DCF-Guided Reprompting')
    parser.add_argument('--alpha', type=float, default=0.05, help='Alpha level (default: 0.05)')
    parser.add_argument('--example', type=int, default=EXAMPLE_IDX, help=f'Example index (default: {EXAMPLE_IDX})')
    parser.add_argument('--sweep', action='store_true', help='Sweep across multiple alpha levels')
    parser.add_argument('--reprompt', action='store_true', help='Actually call OpenAI to reprompt')
    parser.add_argument('--api-key', type=str, default=None, help='OpenAI API key (required for --reprompt)')
    parser.add_argument('--output', type=str, default=None, help='Output directory')
    parser.add_argument('--version', type=str, default='v2', help='Reprompt version tag (default: v2)')
    args = parser.parse_args()

    example_idx = args.example
    OUTPUT_DIR = Path(args.output) if args.output else Path(f'results/case_study_reprompt_ex{example_idx}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset and config
    print(f"{'=' * 80}")
    print(f"CASE STUDY: DCF-Guided Reprompting (Example {example_idx})")
    print(f"{'=' * 80}\n")

    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    feature_cols = config.get('feature_cols', [])

    dataset = Reasoning_Graph_Dataset(DATASET_PATH, feature_cols)
    print(f"Loaded {len(dataset)} examples\n")

    # Load optimization results
    with open(RESULTS_PATH, 'r') as f:
        opt_results = json.load(f)

    # Get example data
    example = dataset.raw_data['data'][example_idx]
    claims = example['claims']
    n_claims = len(claims)

    print(f"Problem: {example['prompt']}")
    print(f"Solution: {example['original-output']}")
    print(f"Claims: {n_claims}")
    print()

    # Show claim details
    print(f"{'Idx':<4} {'Label':<6} {'Freq':<5} {'Claim'}")
    print("-" * 90)
    for i, c in enumerate(claims):
        label = 'TRUE' if c['manual_annotation'] == '1' else 'FALSE'
        freq = c.get('frequency-score', '?')
        print(f"  {i:<3} {label:<6} {freq:<5} {c['subclaim'][:75]}")
    print()

    # ========================================================================
    # ALPHA SWEEP or SINGLE ALPHA
    # ========================================================================
    if args.sweep:
        alphas = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
    else:
        alphas = [args.alpha]

    all_results = {}

    for alpha in alphas:
        print(f"\n{'=' * 80}")
        print(f"ALPHA = {alpha}")
        print(f"{'=' * 80}\n")

        # Get hyperparams for this alpha
        alpha_key = str(alpha)
        if alpha_key in opt_results['results']:
            hp = opt_results['results'][alpha_key]['hyperparams'].copy()
        else:
            print(f"  Warning: alpha={alpha} not in optimization results, using defaults")
            hp = {}

        hp.setdefault('C', 6.0)
        hp.setdefault('beta_mix', BETA_MIX_MATH.get(alpha, 0.0))
        hp.setdefault('margin', 20.0)
        hp.setdefault('cal_ratio', 0.5)
        hp.setdefault('temp', 0.2)
        hp.setdefault('beta', 8.0)
        hp.setdefault('gamma', 1.0)
        hp.setdefault('lambda_', 1.0)
        hp.setdefault('violation_mode', 'minmax')
        hp.setdefault('squash_temp', 1.0)
        hp.setdefault('lr', 0.01)

        # Run CV
        print(f"  Running 20-fold CV...")
        cv_results = run_cv_for_example(dataset, feature_cols, hp, alpha, example_idx=example_idx)

        # Analyze
        analysis = analyze_prediction_sets(cv_results, claims)

        # Display
        learned_ret = analysis['learned_retained']
        hard_ret = analysis['hard_retained']

        true_indices = {i for i, c in enumerate(claims) if c['manual_annotation'] == '1'}
        false_indices = {i for i, c in enumerate(claims) if c['manual_annotation'] == '0'}

        # Key metrics
        dcf_only_rejected = hard_ret - learned_ret  # In hard but not learned = DCF rejects
        dcf_only_retained = learned_ret - hard_ret  # In learned but not hard = DCF retains

        print(f"\n  --- Prediction Set Comparison (majority vote over 20 folds) ---")
        print(f"  Hard baseline retains: {sorted(hard_ret)} ({len(hard_ret)}/{n_claims} claims)")
        print(f"  DCF learned retains:   {sorted(learned_ret)} ({len(learned_ret)}/{n_claims} claims)")
        print(f"  DCF uniquely rejects:  {sorted(dcf_only_rejected)} ({len(dcf_only_rejected)} claims)")
        print(f"  DCF uniquely retains:  {sorted(dcf_only_retained)} ({len(dcf_only_retained)} claims)")

        # Correctness
        learned_true_kept = len(learned_ret & true_indices)
        learned_false_kept = len(learned_ret & false_indices)
        hard_true_kept = len(hard_ret & true_indices)
        hard_false_kept = len(hard_ret & false_indices)

        print(f"\n  --- Correctness ---")
        print(f"  Hard:    {hard_true_kept} TRUE kept, {hard_false_kept} FALSE kept (precision: {hard_true_kept/max(len(hard_ret),1):.2f})")
        print(f"  Learned: {learned_true_kept} TRUE kept, {learned_false_kept} FALSE kept (precision: {learned_true_kept/max(len(learned_ret),1):.2f})")

        # Per-claim detail
        print(f"\n  --- Per-Claim Detail ---")
        print(f"  {'Idx':<4} {'Label':<6} {'Freq':<5} {'LScore':<14} {'Hard':<6} {'DCF':<6} {'Folds(L)':<10} {'Folds(H)':<10}")
        print(f"  {'-'*75}")
        for i in range(n_claims):
            label = 'TRUE' if claims[i]['manual_annotation'] == '1' else 'FALSE'
            freq = claims[i].get('frequency-score', '?')
            ls = f"{analysis['avg_learned_scores'][i]:.2f}+/-{analysis['std_learned_scores'][i]:.2f}"
            in_hard = 'KEEP' if i in hard_ret else 'DROP'
            in_learned = 'KEEP' if i in learned_ret else 'DROP'
            lc = f"{analysis['learned_counts'][i]}/20"
            hc = f"{analysis['hard_counts'][i]}/20"
            print(f"  {i:<4} {label:<6} {freq:<5} {ls:<14} {in_hard:<6} {in_learned:<6} {lc:<10} {hc:<10}")

        # Feature analysis for rejected claims
        if dcf_only_rejected:
            avg_weights = np.mean(np.array(cv_results['model_weights_list']), axis=0)
            print(f"\n  --- Feature Analysis for DCF-Rejected Claims ---")
            for ci in sorted(dcf_only_rejected):
                features = dataset.x[example_idx]['features'][ci].numpy()
                contributions = [(feature_cols[j], features[j], avg_weights[j], features[j] * avg_weights[j])
                                 for j in range(len(feature_cols))]
                contributions.sort(key=lambda x: abs(x[3]), reverse=True)

                print(f"\n  Claim {ci}: \"{claims[ci]['subclaim'][:70]}\"")
                print(f"  {'Feature':<30} {'Value':>6} {'Weight':>8} {'Contrib':>8}")
                for feat, val, wt, contrib in contributions[:5]:
                    print(f"  {feat:<30} {val:>6.2f} {wt:>+8.4f} {contrib:>+8.4f}")

        # Store results
        all_results[str(alpha)] = {
            'alpha': alpha,
            'hyperparameters': hp,
            'learned_retained': sorted(learned_ret),
            'hard_retained': sorted(hard_ret),
            'dcf_only_rejected': sorted(dcf_only_rejected),
            'learned_true_kept': learned_true_kept,
            'learned_false_kept': learned_false_kept,
            'hard_true_kept': hard_true_kept,
            'hard_false_kept': hard_false_kept,
            'learned_precision': learned_true_kept / max(len(learned_ret), 1),
            'hard_precision': hard_true_kept / max(len(hard_ret), 1),
            'per_claim': [
                {
                    'idx': i,
                    'subclaim': claims[i]['subclaim'],
                    'label': claims[i]['manual_annotation'],
                    'frequency_score': claims[i].get('frequency-score', None),
                    'learned_score_mean': float(analysis['avg_learned_scores'][i]),
                    'learned_score_std': float(analysis['std_learned_scores'][i]),
                    'in_learned': i in learned_ret,
                    'in_hard': i in hard_ret,
                    'learned_fold_count': analysis['learned_counts'][i],
                    'hard_fold_count': analysis['hard_counts'][i],
                }
                for i in range(n_claims)
            ],
        }

    # ========================================================================
    # REPROMPTING (optional)
    # ========================================================================
    best_alpha = args.alpha
    best_result = all_results[str(best_alpha)]
    rejected = set(best_result['dcf_only_rejected'])
    retained = set(best_result['learned_retained'])

    if args.reprompt and rejected:
        if not args.api_key:
            print("ERROR: --api-key is required for --reprompt")
            sys.exit(1)

        print(f"\n{'=' * 80}")
        print(f"REPROMPTING WITH DCF FEEDBACK (alpha={best_alpha})")
        print(f"{'=' * 80}")
        print(f"\nDCF rejected claims: {sorted(rejected)}")
        for ci in sorted(rejected):
            print(f"  [{ci}] {claims[ci]['subclaim']}")

        reprompt_result = reprompt_with_dcf_feedback(
            example['prompt'], example['original-output'],
            claims, example['dep_graph'],
            rejected, retained, api_key=args.api_key
        )

        all_results['reprompt'] = {
            'alpha': best_alpha,
            'rejected_claims': sorted(rejected),
            'retained_claims': sorted(retained),
            'reprompt_text': reprompt_result['reprompt_text'],
            'new_solution': reprompt_result['new_solution'],
            'new_subclaims': [
                {'idx': i, 'subclaim': sc['subclaim'], 'gpt_score': sc.get('gpt-score', None)}
                for i, sc in enumerate(reprompt_result['new_subclaims'])
            ],
            'new_dep_graph': reprompt_result['new_dep_graph'],
        }
    elif args.reprompt and not rejected:
        print(f"\nNo claims uniquely rejected by DCF at alpha={best_alpha} — nothing to reprompt.")

    # ========================================================================
    # SAVE
    # ========================================================================
    output = {
        'example_idx': example_idx,
        'problem': example['prompt'],
        'original_solution': example['original-output'],
        'claims': [
            {
                'idx': i,
                'subclaim': c['subclaim'],
                'label': c['manual_annotation'],
                'frequency_score': c.get('frequency-score', None),
            }
            for i, c in enumerate(claims)
        ],
        'dep_graph': example['dep_graph'],
        'alpha_results': all_results,
    }

    output_file = OUTPUT_DIR / f'case_study_reprompt_{args.version}.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_file}")

    # Print summary table if sweep
    if args.sweep:
        print(f"\n{'=' * 80}")
        print(f"ALPHA SWEEP SUMMARY")
        print(f"{'=' * 80}")
        print(f"{'Alpha':<8} {'Learned':<12} {'Hard':<12} {'DCF Rej':<10} {'L Prec':<8} {'H Prec':<8} {'L True':<8} {'H True':<8}")
        print("-" * 78)
        for alpha in alphas:
            r = all_results[str(alpha)]
            print(f"{alpha:<8.2f} {len(r['learned_retained']):>3}/{n_claims:<7} "
                  f"{len(r['hard_retained']):>3}/{n_claims:<7} "
                  f"{len(r['dcf_only_rejected']):<10} "
                  f"{r['learned_precision']:<8.2f} {r['hard_precision']:<8.2f} "
                  f"{r['learned_true_kept']:<8} {r['hard_true_kept']:<8}")


if __name__ == '__main__':
    main()
