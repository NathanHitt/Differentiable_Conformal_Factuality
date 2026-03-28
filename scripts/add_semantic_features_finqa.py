#!/usr/bin/env python3
"""
Add semantic features to FinQA dataset using GPT-4.

This script adds semantic features (coherence, relevance, problem type) to each claim
in the FinQA dataset using GPT-4 with temperature=0 for deterministic outputs.

Usage:
    python scripts/add_semantic_features_finqa.py --input data/NEW_finqa_open_subclaims.json --output data/finqa_with_features.json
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


def query_model(client: OpenAI, prompt: str, model: str = "gpt-4",
                max_tokens: int = 4000, temperature: float = 0) -> str:
    """
    Query the OpenAI model.

    Args:
        client: OpenAI client
        prompt: The prompt to send
        model: Model to use
        max_tokens: Maximum tokens in response
        temperature: Temperature for sampling (0 for deterministic)

    Returns:
        Model response text
    """
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature
    )
    return response.choices[0].message.content


def generate_semantic_features(
    client: OpenAI,
    problem_statement: str,
    all_claims: List[Dict[str, Any]],
    dep_graph: List[List[int]],
    claim_index: int,
    model: str = "gpt-4"
) -> Dict[str, Any]:
    """
    Generate semantic features for a single claim using GPT-4o.

    Args:
        client: OpenAI client
        problem_statement: The original problem text
        all_claims: List of all claim dictionaries
        dep_graph: Adjacency matrix (child-to-parent convention)
        claim_index: Index of the claim to evaluate
        model: Model to use (default: gpt-4)

    Returns:
        Dictionary of semantic features
    """
    # Load feature generation prompt (FinQA-specific)
    feature_prompt_path = Path(__file__).parent.parent / "prompts" / "gpt4-feature-generation-finqa.txt"
    with open(feature_prompt_path, 'r') as f:
        feature_prompt_template = f.read()

    # Get current claim and its text
    current_claim = all_claims[claim_index]
    # Handle both string and dict formats for subclaim
    claim_text = current_claim.get("subclaim", "")
    if isinstance(claim_text, dict):
        # If subclaim is a dict, try to extract text or convert to string
        claim_text = claim_text.get("text", str(claim_text))
    claim_text = str(claim_text)  # Ensure it's a string

    # Format all claims list (handle dict subclaims)
    def get_claim_text(claim):
        text = claim.get('subclaim', '')
        if isinstance(text, dict):
            text = text.get('text', str(text))
        return str(text)

    claims_list = "\n".join([
        f"Claim {i}: {get_claim_text(claim)}"
        for i, claim in enumerate(all_claims)
    ])

    # Format adjacency matrix
    adjacency_matrix = "\n".join([
        f"Claim {i}: {row}"
        for i, row in enumerate(dep_graph)
    ])

    # Get parent claims from adjacency matrix
    parent_indices = [j for j, val in enumerate(dep_graph[claim_index]) if val == 1]
    if parent_indices:
        parent_claims = ", ".join([
            f"Claim {j}: \"{get_claim_text(all_claims[j])}\""
            for j in parent_indices
        ])
    else:
        parent_claims = "None (a priori claim)"

    # Format the prompt
    formatted_prompt = feature_prompt_template.replace("{problem_statement}", problem_statement)
    formatted_prompt = formatted_prompt.replace("{claims_list}", claims_list)
    formatted_prompt = formatted_prompt.replace("{adjacency_matrix}", adjacency_matrix)
    formatted_prompt = formatted_prompt.replace("{claim_index}", str(claim_index))
    formatted_prompt = formatted_prompt.replace("{claim_text}", claim_text)
    formatted_prompt = formatted_prompt.replace("{parent_claims}", parent_claims)

    # Query model with temperature=0 for deterministic output
    # Use smaller max_tokens since we only need a small JSON response
    response = query_model(client, formatted_prompt, model, max_tokens=500, temperature=0)

    # Parse JSON response
    try:
        # Clean response
        response = response.strip()

        if not response:
            tqdm.write(f"    Warning: Empty response from model for claim {claim_index}")
            raise json.JSONDecodeError("Empty response", "", 0)

        if response.startswith("```"):
            # Remove markdown code blocks
            lines = response.split('\n')
            response = '\n'.join([l for l in lines if not l.startswith('```')])
            response = response.strip()

        features = json.loads(response)

        # Add claim_index as a feature
        features["claim_index"] = claim_index

        return features

    except json.JSONDecodeError as e:
        tqdm.write(f"    Warning: Failed to parse semantic features for claim {claim_index}: {e}")
        tqdm.write(f"    Response was: {response[:200] if response else '(empty)'}")
        # Return default features for FinQA
        return {
            "claim_index": claim_index,
            "coherent_to_ancestors": 0.5,
            "inference_gap_size": 2,
            "has_missing_dependencies": 0.5,
            "has_unnecessary_dependencies": 0.5,
            "problem_relevance": 0.5,
            "uses_problem_data": 0.5,
            "reverse_percentage": 0,
            "proportion_calculation": 0,
            "growth_rate": 0,
            "periodic_value": 0,
            "ratio_analysis": 0,
            "percentage_change": 0,
            "aggregation": 0,
            "unit_conversion": 0,
            "table_extraction": 1,  # Default to table_extraction
            "time_comparison": 0,
            "difference_calculation": 0,
            "weighted_calculation": 0
        }


def build_problem_context(question: Dict[str, Any]) -> str:
    """
    Build full problem context from FinQA question components.

    Concatenates pre_text, table, post_text, and question for full context.
    """
    parts = []

    # Add pre_text (list of strings)
    pre_text = question.get('pre_text', [])
    if pre_text:
        if isinstance(pre_text, list):
            parts.append("Context:\n" + "\n".join(pre_text))
        else:
            parts.append("Context:\n" + str(pre_text))

    # Add table if present
    table = question.get('table', [])
    if table:
        if isinstance(table, list):
            # Format table rows
            table_str = "\n".join([" | ".join(str(cell) for cell in row) if isinstance(row, list) else str(row) for row in table])
            parts.append("Table:\n" + table_str)
        else:
            parts.append("Table:\n" + str(table))

    # Add post_text (list of strings)
    post_text = question.get('post_text', [])
    if post_text:
        if isinstance(post_text, list):
            parts.append("Additional Context:\n" + "\n".join(post_text))
        else:
            parts.append("Additional Context:\n" + str(post_text))

    # Add the actual question
    q = question.get('question', question.get('prompt', ''))
    if q:
        parts.append("Question: " + str(q))

    return "\n\n".join(parts)


def add_features_to_question(
    client: OpenAI,
    question: Dict[str, Any],
    model: str = "gpt-4"
) -> Dict[str, Any]:
    """
    Add semantic features to all claims in a question.

    Args:
        client: OpenAI client
        question: Question dictionary with 'claims' and 'dep_graph'
        model: Model to use

    Returns:
        Updated question dictionary with features added to claims
    """
    # Build full problem context from pre_text, table, post_text, and question
    problem_statement = build_problem_context(question)
    claims = question.get('claims', [])
    dep_graph = question.get('dep_graph', [])
    n = len(claims)

    if n == 0:
        return question

    # Validate dep_graph dimensions
    if len(dep_graph) != n:
        tqdm.write(f"  Warning: dep_graph has {len(dep_graph)} rows but {n} claims")
        # Create empty graph
        dep_graph = [[0] * n for _ in range(n)]

    for i in range(n):
        features = generate_semantic_features(
            client,
            problem_statement,
            claims,
            dep_graph,
            i,
            model
        )
        # Merge features into the claim
        claims[i].update(features)

    return question


def main():
    parser = argparse.ArgumentParser(
        description="Add semantic features to FinQA dataset using GPT-4o"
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
        required=True,
        help='Output JSON file path'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-4',
        help='Model to use (default: gpt-4)'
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

    print("=" * 80)
    print("ADDING SEMANTIC FEATURES TO FINQA DATASET")
    print("=" * 80)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Model: {args.model}")
    print(f"Temperature: 0 (deterministic)")
    print()

    # Initialize OpenAI client
    if args.api_key:
        client = OpenAI(api_key=args.api_key)
    else:
        client = OpenAI()  # Will use OPENAI_API_KEY env var

    # Load input data
    print(f"Loading data from {args.input}...")
    with open(args.input, 'r') as f:
        data = json.load(f)

    questions = data.get('data', [])
    print(f"Found {len(questions)} questions")

    # Load existing output for resume capability
    processed_indices = set()
    if Path(args.output).exists() and not args.force:
        print(f"Loading existing output from {args.output}...")
        with open(args.output, 'r') as f:
            existing_data = json.load(f)

        # Check which questions already have features
        for i, q in enumerate(existing_data.get('data', [])):
            if q.get('claims') and len(q['claims']) > 0:
                if 'claim_index' in q['claims'][0]:
                    processed_indices.add(i)

        print(f"Found {len(processed_indices)} questions already processed")
        # Use existing data as base
        data = existing_data
        questions = data.get('data', [])
    elif args.force:
        print("Force mode: reprocessing all questions")

    # Determine range to process
    start_idx = args.start_idx
    end_idx = len(questions) if args.limit is None else min(start_idx + args.limit, len(questions))

    # Filter to only unprocessed questions in range
    indices_to_process = [i for i in range(start_idx, end_idx) if i not in processed_indices]

    if len(indices_to_process) == 0:
        print("All questions already processed!")
        return

    print(f"Processing {len(indices_to_process)} questions (indices {indices_to_process[0]} to {indices_to_process[-1]})")
    print()

    # Ensure output directory exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Process questions
    for idx in tqdm(indices_to_process, desc="Adding features", unit="question"):
        question = questions[idx]
        prompt_preview = question.get('question', question.get('prompt', ''))[:50]
        tqdm.write(f"[{idx}] Processing: {prompt_preview}...")

        try:
            n_claims = len(question.get('claims', []))
            tqdm.write(f"  Adding features to {n_claims} claims...")

            add_features_to_question(client, question, model=args.model)

            # Update in place
            questions[idx] = question

            # Save after each question
            with open(args.output, 'w') as f:
                json.dump(data, f, indent=2)

            tqdm.write(f"  ✓ Saved")

        except KeyboardInterrupt:
            tqdm.write("\n\n⚠️  Interrupted by user. Progress saved to disk.")
            tqdm.write(f"Resume with: --start-idx {idx}")
            sys.exit(0)

        except Exception as e:
            tqdm.write(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            # Continue processing other questions

    print()
    print("=" * 80)
    print("COMPLETE")
    print("=" * 80)
    print(f"Output saved to: {args.output}")
    print(f"Total questions: {len(questions)}")


if __name__ == "__main__":
    main()
