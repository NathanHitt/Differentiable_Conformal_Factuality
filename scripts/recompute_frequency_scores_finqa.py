#!/usr/bin/env python3
"""
Recompute frequency scores for FinQA using the same methodology as MATH.

The original FinQA frequency scores may have been computed differently.
This script uses the proper get_frequency_scores from sayless.py which:
1. Generates n_samples alternate outputs with temperature=1.0
2. For each output, scores each claim as: +1 (supports), -1 (contradicts), 0 (unrelated)
3. Sums the scores across all samples

This should produce scores in range [-n_samples, +n_samples].
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from openai import OpenAI
from hard.sayless import get_frequency_scores, query_model


def get_claim_text(claim: Dict[str, Any]) -> str:
    """Extract text from claim, handling both string and dict subclaims."""
    text = claim.get('subclaim', '')
    if isinstance(text, dict):
        # For FinQA, subclaim is often a dict with operation info
        # Convert to readable format
        op = text.get('op', '')
        arg1 = text.get('arg1', '')
        arg2 = text.get('arg2', '')
        res = text.get('res', '')
        text = f"{op}({arg1}, {arg2}) = {res}"
    return str(text)


def build_finqa_prompt(question: Dict[str, Any]) -> str:
    """Build full FinQA prompt using the finqa_prompt.txt template format."""
    # Load the base prompt template
    prompt_path = Path(__file__).parent.parent / "prompts" / "finqa_prompt.txt"
    with open(prompt_path, 'r') as f:
        base_prompt = f.read()

    # Build the input section
    parts = []

    # Pre-text
    pre_text = question.get('pre_text', [])
    if pre_text:
        parts.append('Pre-Text:\n"pre_text": ' + json.dumps(pre_text, indent=2))
    else:
        parts.append('Pre-Text:\n"pre_text": []')

    # Table
    table = question.get('table', [])
    if table:
        parts.append('Table:\n"table": ' + json.dumps(table, indent=2))
    else:
        parts.append('Table:\n"table": []')

    # Post-text
    post_text = question.get('post_text', [])
    if post_text:
        parts.append('Post-Text:\n"post_text": ' + json.dumps(post_text, indent=2))
    else:
        parts.append('Post-Text:\n"post_text": []')

    # Question
    q = question.get('question', question.get('prompt', ''))
    parts.append('Question:\n"question": ' + json.dumps(q))

    # Combine base prompt with the specific question
    full_prompt = base_prompt + "\n\n---\n\nNow solve this problem:\n\n" + "\n\n".join(parts)

    return full_prompt


def recompute_frequency_scores_for_question(
    client: OpenAI,
    question: Dict[str, Any],
    n_samples: int = 5,
    model: str = "gpt-4"
) -> Dict[str, Any]:
    """
    Recompute frequency scores for all claims in a question.
    """
    claims = question.get('claims', [])
    n = len(claims)

    if n == 0:
        return question

    # Build the original problem prompt using FinQA prompt format
    problem_context = build_finqa_prompt(question)

    # Create subclaims list in the format expected by get_frequency_scores
    subclaims = []
    for claim in claims:
        text = get_claim_text(claim)
        subclaims.append({"subclaim": text})

    # Get frequency scores using the proper method
    frequency_scores = get_frequency_scores(
        client,
        subclaims,
        problem_context,
        n_samples=n_samples,
        model=model
    )

    # Update claims with new frequency scores
    for i, claim in enumerate(claims):
        old_score = claim.get('frequency-score', 'N/A')
        new_score = frequency_scores[i]
        claim['frequency-score-old'] = old_score
        claim['frequency-score'] = new_score

        # Also update frequency+gpt-score
        gpt_score = claim.get('gpt-score', claim.get('gpt_score', 0.5))
        claim['frequency+gpt-score'] = new_score + gpt_score

    return question


def main():
    parser = argparse.ArgumentParser(
        description="Recompute frequency scores for FinQA using MATH methodology"
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input JSON file with FinQA data'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output JSON file path (default: overwrite input)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-4',
        help='Model to use (default: gpt-4)'
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=5,
        help='Number of consistency samples (default: 5)'
    )
    parser.add_argument(
        '--start-idx',
        type=int,
        default=0,
        help='Start index for processing (for resuming)'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of questions to process'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        default=None,
        help='OpenAI API key (or set OPENAI_API_KEY env var)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force recomputation even if already processed'
    )

    args = parser.parse_args()

    input_path = args.input
    output_path = args.output if args.output else args.input

    print("=" * 80)
    print("RECOMPUTING FREQUENCY SCORES FOR FINQA")
    print("=" * 80)
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Model: {args.model}")
    print(f"N samples: {args.n_samples}")
    print()

    # Initialize OpenAI client
    if args.api_key:
        client = OpenAI(api_key=args.api_key)
    else:
        client = OpenAI()

    # Load input data
    print(f"Loading data from {input_path}...")
    with open(input_path, 'r') as f:
        data = json.load(f)

    questions = data.get('data', [])
    print(f"Found {len(questions)} questions")

    # Check which questions already have been recomputed
    processed_indices = set()
    if not args.force:
        for i, q in enumerate(questions):
            if q.get('claims') and len(q['claims']) > 0:
                if 'frequency-score-old' in q['claims'][0]:
                    processed_indices.add(i)
        print(f"Found {len(processed_indices)} questions already recomputed")
    else:
        print("Force mode: reprocessing all questions")

    # Determine range to process
    start_idx = args.start_idx
    end_idx = len(questions) if args.limit is None else min(start_idx + args.limit, len(questions))

    # Filter to only unprocessed questions (unless force mode)
    indices_to_process = [i for i in range(start_idx, end_idx) if i not in processed_indices]

    if len(indices_to_process) == 0:
        print("All questions already processed!")
        return

    print(f"Processing {len(indices_to_process)} questions")
    print()

    # Process questions
    for idx in tqdm(indices_to_process, desc="Recomputing frequency scores", unit="question"):
        question = questions[idx]
        n_claims = len(question.get('claims', []))

        try:
            tqdm.write(f"[{idx}] Processing {n_claims} claims...")

            recompute_frequency_scores_for_question(
                client,
                question,
                n_samples=args.n_samples,
                model=args.model
            )

            # Save after each question
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)

            # Show comparison for first claim
            if n_claims > 0:
                old = question['claims'][0].get('frequency-score-old', 'N/A')
                new = question['claims'][0].get('frequency-score', 'N/A')
                tqdm.write(f"  First claim: old={old}, new={new}")

        except KeyboardInterrupt:
            tqdm.write("\n\nInterrupted by user. Progress saved.")
            tqdm.write(f"Resume with: --start-idx {idx}")
            sys.exit(0)

        except Exception as e:
            tqdm.write(f"  Error: {e}")
            import traceback
            traceback.print_exc()

    print()
    print("=" * 80)
    print("COMPLETE")
    print("=" * 80)
    print(f"Output saved to: {output_path}")

    # Show summary
    print("\nSummary of score changes:")
    old_scores = []
    new_scores = []
    for q in questions:
        for c in q.get('claims', []):
            old = c.get('frequency-score-old')
            new = c.get('frequency-score')
            if old is not None and new is not None:
                old_scores.append(old)
                new_scores.append(new)

    if old_scores:
        import numpy as np
        print(f"  Old scores: range=[{min(old_scores)}, {max(old_scores)}], mean={np.mean(old_scores):.2f}")
        print(f"  New scores: range=[{min(new_scores)}, {max(new_scores)}], mean={np.mean(new_scores):.2f}")


if __name__ == "__main__":
    main()
