#!/usr/bin/env python3
"""
FELM Data Generation Script

Generates annotated FELM dataset for conformal factuality experiments.
Uses gpt-5-mini for ADG generation, feature extraction, and cross-model frequency scoring.

FELM dataset structure:
- Claims are pre-segmented (segmented_response)
- Labels are provided (True/False human annotations)
- We add: ADGs, frequency scores (cross-model), semantic features

Domains supported:
- "science" (science/tech questions)
- "reasoning" (logical/mathematical reasoning)
- "math" (mathematical problems)
- "wk" (world knowledge)
- "writing_rec" (writing recommendations)

Usage:
    python scripts/generate_felm_data.py --domains science reasoning --output data/felm_annotated.json
    python scripts/generate_felm_data.py --domains science --limit 50 --output data/felm_science_test.json
"""

import argparse
import json
import sys
import hashlib
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from openai import OpenAI
from hard.sayless import (
    query_model,
    parse_jsonl_output
)

# Add scripts to path for graph annotations
sys.path.insert(0, str(Path(__file__).parent))
from add_graph_annotations import add_graph_annotations_to_question


# =============================================================================
# FELM Dataset Loading
# =============================================================================

def load_felm_dataset(
    domains: List[str],
    cache_dir: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Load FELM dataset from Hugging Face for specified domains.

    Args:
        domains: List of domain codes ("st", "reasoning", etc.)
        cache_dir: Optional cache directory for HuggingFace

    Returns:
        List of problem dictionaries with standardized fields
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: datasets library not installed. Install with: pip install datasets")
        sys.exit(1)

    all_problems = []

    for domain in domains:
        print(f"Loading FELM domain: {domain}...")
        dataset = load_dataset("hkust-nlp/felm", domain, cache_dir=cache_dir)

        # FELM uses 'test' split
        for item in dataset['test']:
            # Extract pre-segmented claims and labels
            segmented = item.get('segmented_response', [])
            labels = item.get('labels', [])

            # Skip if no claims
            if not segmented:
                continue

            # Build claims list matching our format
            claims = []
            for i, (claim_text, label) in enumerate(zip(segmented, labels)):
                claims.append({
                    "subclaim": claim_text,
                    "manual_annotation": 1 if label else 0,  # True->1, False->0
                    "original_label": label,  # Keep original for reference
                })

            problem = {
                "prompt": item.get('prompt', ''),
                "original-output": item.get('response', ''),
                "claims": claims,
                "domain": domain,
                "source": "felm",
                # Preserve FELM metadata
                "felm_id": item.get('id', ''),
                "felm_model": item.get('model', ''),
            }
            all_problems.append(problem)

    print(f"Loaded {len(all_problems)} problems total from FELM")
    return all_problems


# =============================================================================
# Utility Functions
# =============================================================================

def deterministic_noise(subclaim: str, seed: int = 42) -> float:
    """Generate deterministic noise for a subclaim using hash-based seeding."""
    hash_input = f"{subclaim}_{seed}".encode('utf-8')
    hash_value = int(hashlib.sha256(hash_input).hexdigest(), 16)
    rng = random.Random(hash_value)
    return rng.uniform(-0.0001, 0.0001)


def create_problem_id(problem: Dict[str, Any]) -> str:
    """Create a unique ID for a problem for checkpoint tracking."""
    # Use hash of prompt + domain for uniqueness
    content = f"{problem.get('domain', '')}:{problem.get('prompt', '')[:200]}"
    return hashlib.md5(content.encode()).hexdigest()[:16]


# =============================================================================
# Cross-Model Frequency Scoring
# =============================================================================

def get_cross_model_frequency_scores(
    client: OpenAI,
    claims: List[Dict[str, Any]],
    prompt: str,
    n_samples: int,
    model: str,
    pbar: Optional[tqdm] = None
) -> List[float]:
    """
    Compute cross-model frequency scores.

    This measures whether GPT-5-mini would generate similar claims,
    providing a "cross-model agreement" signal.

    Args:
        client: OpenAI client
        claims: List of claim dictionaries with 'subclaim' field
        prompt: Original question/prompt
        n_samples: Number of alternate responses to generate
        model: Model to use for generation
        pbar: Optional progress bar to update

    Returns:
        List of frequency scores for each claim
    """
    if pbar:
        pbar.set_postfix_str("generating alternates")

    # Generate n_samples alternate outputs with temperature 1.0
    messages = [{"role": "user", "content": prompt}]

    is_gpt5 = "gpt-5" in model.lower()

    if is_gpt5:
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": 1.0,
            "n": n_samples,
        }
    else:
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": 1.0,
            "n": n_samples,
        }

    completion = client.chat.completions.create(**kwargs)
    alternate_outputs = [choice.message.content for choice in completion.choices]

    # Build claim string for scoring
    claim_string = "\n".join([
        f"{i}: {claim['subclaim']}"
        for i, claim in enumerate(claims)
    ])

    # Score each alternate output
    final_scores = [0.0] * len(claims)

    for j, output in enumerate(alternate_outputs):
        if pbar:
            pbar.set_postfix_str(f"scoring alternate {j+1}/{n_samples}")

        counting_prompt = (
            'You will get a list of claims and a piece of text. For each claim, score whether '
            'the text supports, contradicts, or is unrelated to the claim. Directly return a jsonl, '
            'where each line is {"id":[CLAIM_ID], "score":[SCORE]}. Directly return the jsonl with '
            'no explanation or other formatting. For the [SCORE], return 1 for supports, -1 for '
            'contradicts, and 0 for unrelated. The claims are:\n'
            + claim_string
            + "\n\nThe text is:\n"
            + output
        )

        response = query_model(client, counting_prompt, model, max_tokens=2000, temperature=0)
        response = response.replace("```jsonl\n", "").replace("```", "")

        try:
            for line in response.splitlines():
                if line.strip():
                    scores = json.loads(line)
                    idx = int(scores["id"])
                    if 0 <= idx < len(final_scores):
                        final_scores[idx] += float(scores["score"])
        except Exception as ex:
            tqdm.write(f"    Warning: Failed to parse frequency scores: {ex}")

    return final_scores


# =============================================================================
# Dependency Graph Generation
# =============================================================================

def generate_dependency_graph_felm(
    client: OpenAI,
    prompt: str,
    claims: List[Dict[str, Any]],
    domain: str,
    model: str = "gpt-5-mini"
) -> List[List[int]]:
    """
    Generate dependency graph for FELM claims.

    Args:
        client: OpenAI client
        prompt: Original question
        claims: List of claim dictionaries
        domain: FELM domain ("st" or "reasoning")
        model: Model to use

    Returns:
        Adjacency matrix as list of lists
    """
    # Load the dependency graph prompt
    prompt_path = Path(__file__).parent.parent / "prompts" / "dependency_graph_generation_felm.txt"

    # Fall back to general prompt if domain-specific doesn't exist
    if not prompt_path.exists():
        prompt_path = Path(__file__).parent.parent / "prompts" / "dependency_graph_generation.txt"

    with open(prompt_path, 'r') as f:
        dep_prompt_template = f.read()

    # Format claims
    n = len(claims)
    subclaim_text = "\n\n".join([
        f"Subclaim {i+1}: {claim['subclaim']}"
        for i, claim in enumerate(claims)
    ])

    full_prompt = f"Question: {prompt}\n\n{subclaim_text}"

    response = query_model(
        client,
        dep_prompt_template + "\n\n" + full_prompt,
        model,
        max_tokens=16000,
        temperature=0
    )

    # Parse response
    try:
        response = response.strip()
        if response.startswith("```"):
            lines = response.split('\n')
            response = '\n'.join([l for l in lines if not l.startswith('```')])

        graph = json.loads(response)

        # Validate dimensions
        if len(graph) != n or any(len(row) != n for row in graph):
            tqdm.write(f"    Warning: Graph dimensions mismatch. Expected {n}x{n}")
            return [[0] * n for _ in range(n)]

        return graph

    except json.JSONDecodeError as e:
        tqdm.write(f"    Warning: Failed to parse dependency graph: {e}")
        return [[0] * n for _ in range(n)]


# =============================================================================
# Semantic Feature Generation
# =============================================================================

def generate_semantic_features_felm(
    client: OpenAI,
    problem_statement: str,
    all_claims: List[Dict[str, Any]],
    dep_graph: List[List[int]],
    claim_index: int,
    domain: str,
    model: str = "gpt-5-mini"
) -> Dict[str, Any]:
    """
    Generate semantic features for a FELM claim.

    Uses domain-agnostic coherence features plus domain-specific features.

    Args:
        client: OpenAI client
        problem_statement: Original question
        all_claims: All claims in the problem
        dep_graph: Adjacency matrix
        claim_index: Index of claim to evaluate
        domain: FELM domain
        model: Model to use

    Returns:
        Dictionary of features
    """
    # Load feature generation prompt
    prompt_path = Path(__file__).parent.parent / "prompts" / "feature_generation_felm.txt"

    if not prompt_path.exists():
        tqdm.write(f"    Warning: {prompt_path} not found, using defaults")
        return get_default_features_felm(claim_index, domain)

    with open(prompt_path, 'r') as f:
        feature_prompt_template = f.read()

    # Get current claim
    current_claim = all_claims[claim_index]
    claim_text = current_claim.get("subclaim", "")

    # Format claims list
    claims_list = "\n".join([
        f"Claim {i}: {claim.get('subclaim', '')}"
        for i, claim in enumerate(all_claims)
    ])

    # Format adjacency matrix
    adjacency_matrix = "\n".join([
        f"Claim {i}: {row}"
        for i, row in enumerate(dep_graph)
    ])

    # Get parent claims
    parent_indices = [j for j, val in enumerate(dep_graph[claim_index]) if val == 1]
    if parent_indices:
        parent_claims = ", ".join([
            f"Claim {j}: \"{all_claims[j].get('subclaim', '')}\""
            for j in parent_indices
        ])
    else:
        parent_claims = "None (a priori claim)"

    # Format prompt
    formatted_prompt = feature_prompt_template.replace("{problem_statement}", problem_statement)
    formatted_prompt = formatted_prompt.replace("{claims_list}", claims_list)
    formatted_prompt = formatted_prompt.replace("{adjacency_matrix}", adjacency_matrix)
    formatted_prompt = formatted_prompt.replace("{claim_index}", str(claim_index))
    formatted_prompt = formatted_prompt.replace("{claim_text}", claim_text)
    formatted_prompt = formatted_prompt.replace("{parent_claims}", parent_claims)
    formatted_prompt = formatted_prompt.replace("{domain}", domain)

    response = query_model(client, formatted_prompt, model, max_tokens=10000)

    try:
        response = response.strip()
        if response.startswith("```"):
            lines = response.split('\n')
            response = '\n'.join([l for l in lines if not l.startswith('```')])
            response = response.strip()

        features = json.loads(response)
        features["claim_index"] = claim_index
        return features

    except json.JSONDecodeError as e:
        tqdm.write(f"    Warning: Failed to parse features for claim {claim_index}: {e}")
        return get_default_features_felm(claim_index, domain)


def get_default_features_felm(claim_index: int, domain: str) -> Dict[str, Any]:
    """Return default features when generation fails."""
    features = {
        "claim_index": claim_index,
        # Coherence features (domain-agnostic)
        "coherent_to_ancestors": 0.5,
        "inference_gap_size": 2,
        "has_missing_dependencies": 0.5,
        "has_unnecessary_dependencies": 0.5,
        "problem_relevance": 0.5,
        "uses_problem_data": 0.5,
        # Domain indicator
        "domain_science": 1 if domain == "science" else 0,
        "domain_reasoning": 1 if domain == "reasoning" else 0,
    }

    # Add domain-specific features with defaults
    if domain == "science":
        features.update({
            "requires_scientific_knowledge": 0.5,
            "cites_specific_facts": 0.5,
            "makes_causal_claim": 0.5,
            "quantitative_claim": 0.5,
        })
    elif domain == "reasoning":
        features.update({
            "logical_deduction": 0.5,
            "mathematical_reasoning": 0.5,
            "uses_given_constraints": 0.5,
            "intermediate_step": 0.5,
        })

    return features


# =============================================================================
# Main Processing Pipeline
# =============================================================================

def enrich_problem(
    client: OpenAI,
    problem: Dict[str, Any],
    model: str = "gpt-5-mini",
    n_consistency_samples: int = 5,
    generate_features: bool = True,
    pbar: Optional[tqdm] = None
) -> Dict[str, Any]:
    """
    Enrich a single FELM problem with all annotations.

    Args:
        client: OpenAI client
        problem: Problem dictionary
        model: Model to use
        n_consistency_samples: Samples for frequency scoring
        generate_features: Whether to generate semantic features
        pbar: Optional progress bar

    Returns:
        Enriched problem dictionary
    """
    prompt = problem['prompt']
    claims = problem['claims']
    domain = problem.get('domain', 'st')
    n = len(claims)

    # Step 1: Cross-model frequency scores
    if pbar:
        pbar.set_postfix_str("frequency scores")

    frequency_scores = get_cross_model_frequency_scores(
        client, claims, prompt, n_consistency_samples, model, pbar
    )

    # Step 2: Dependency graph
    if pbar:
        pbar.set_postfix_str("dependency graph")

    dep_graph = generate_dependency_graph_felm(client, prompt, claims, domain, model)

    # Step 3: Enrich claims
    for i, claim in enumerate(claims):
        gpt_score = claim.get("gpt-score", claim.get("gpt_score", 0.5))

        claim.update({
            "noise": deterministic_noise(claim["subclaim"]),
            "random-score": random.random(),
            "baseline-score": n - i,
            "frequency-score": frequency_scores[i],
            "frequency+gpt-score": frequency_scores[i] + gpt_score,
        })

    # Step 4: Semantic features (if requested)
    if generate_features:
        for i in range(n):
            if pbar:
                pbar.set_postfix_str(f"features {i+1}/{n}")

            features = generate_semantic_features_felm(
                client, prompt, claims, dep_graph, i, domain, model
            )
            claims[i].update(features)

    # Build enriched problem
    enriched = {
        "prompt": prompt,
        "original-output": problem.get("original-output", ""),
        "claims": claims,
        "dep_graph": dep_graph,
        "domain": domain,
        "source": "felm",
    }

    # Preserve metadata
    for key in ["felm_id", "felm_model", "level", "type"]:
        if key in problem:
            enriched[key] = problem[key]

    # Step 5: Add graph annotations (y/n subgraph classifications)
    if pbar:
        pbar.set_postfix_str("graph annotations")

    enriched = add_graph_annotations_to_question(enriched, 0)  # 0 is dummy index for warnings

    return enriched


def load_checkpoint(output_path: str) -> tuple[List[Dict], Set[str]]:
    """Load existing output and extract processed problem IDs."""
    if not Path(output_path).exists():
        return [], set()

    with open(output_path, 'r') as f:
        data = json.load(f)

    existing = data.get('data', [])
    processed_ids = set()

    for item in existing:
        pid = create_problem_id(item)
        processed_ids.add(pid)

    return existing, processed_ids


def save_checkpoint(output_path: str, data: List[Dict], metadata: Dict = None):
    """Save current progress to disk."""
    output = {"data": data}
    if metadata:
        output["metadata"] = metadata

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Generate annotated FELM dataset for conformal factuality"
    )
    parser.add_argument(
        '--domains',
        type=str,
        nargs='+',
        default=['science', 'reasoning'],
        help='FELM domains to load (default: science reasoning)'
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
        default='gpt-5-mini',
        help='Model to use (default: gpt-5-mini)'
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=5,
        help='Number of samples for frequency scoring (default: 5)'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of problems to process (for testing)'
    )
    parser.add_argument(
        '--cache-dir',
        type=str,
        default=None,
        help='Cache directory for HuggingFace datasets'
    )
    parser.add_argument(
        '--no-features',
        action='store_true',
        help='Skip semantic feature generation'
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing output instead of resuming'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        default=None,
        help='OpenAI API key (or set OPENAI_API_KEY env var)'
    )

    args = parser.parse_args()

    print("=" * 70)
    print("FELM DATA GENERATION")
    print("=" * 70)
    print(f"Domains: {args.domains}")
    print(f"Model: {args.model}")
    print(f"Output: {args.output}")
    print(f"Frequency samples: {args.n_samples}")
    print(f"Generate features: {not args.no_features}")
    print()

    # Initialize OpenAI client
    if args.api_key:
        client = OpenAI(api_key=args.api_key)
    else:
        client = OpenAI()  # Uses OPENAI_API_KEY env var

    # Load checkpoint
    if args.overwrite:
        existing_data = []
        processed_ids = set()
        print("Starting fresh (--overwrite specified)")
    else:
        existing_data, processed_ids = load_checkpoint(args.output)
        if existing_data:
            print(f"Resuming from checkpoint: {len(existing_data)} problems already processed")
    print()

    # Load FELM dataset
    print("Loading FELM dataset...")
    all_problems = load_felm_dataset(args.domains, args.cache_dir)

    # Apply limit
    if args.limit:
        all_problems = all_problems[:args.limit]
        print(f"Limited to {args.limit} problems")

    # Filter out already processed
    problems_to_process = [
        p for p in all_problems
        if create_problem_id(p) not in processed_ids
    ]

    print(f"Problems to process: {len(problems_to_process)}")
    print()

    if not problems_to_process:
        print("All problems already processed!")
        return

    # Process problems with progress bar
    print("Processing problems...")
    print()

    with tqdm(total=len(problems_to_process), desc="Overall progress", unit="problem") as pbar_main:
        for problem in problems_to_process:
            prompt_preview = problem['prompt'][:50].replace('\n', ' ')
            pbar_main.set_description(f"Processing: {prompt_preview}...")

            try:
                enriched = enrich_problem(
                    client,
                    problem,
                    model=args.model,
                    n_consistency_samples=args.n_samples,
                    generate_features=not args.no_features,
                    pbar=pbar_main
                )

                if enriched:
                    existing_data.append(enriched)

                    # Save after each problem
                    save_checkpoint(
                        args.output,
                        existing_data,
                        metadata={
                            "domains": args.domains,
                            "model": args.model,
                            "n_samples": args.n_samples,
                            "total_processed": len(existing_data),
                        }
                    )

                    pbar_main.set_postfix_str(f"saved ({len(existing_data)} total)")

            except KeyboardInterrupt:
                print("\n")
                print("=" * 70)
                print("INTERRUPTED BY USER")
                print("=" * 70)
                print(f"Progress saved: {len(existing_data)} problems")
                print(f"Resume by running the same command again.")
                print("=" * 70)
                sys.exit(0)

            except Exception as e:
                tqdm.write(f"Error processing problem: {e}")
                import traceback
                traceback.print_exc()
                # Continue with next problem

            pbar_main.update(1)

    print()
    print("=" * 70)
    print("COMPLETE")
    print("=" * 70)
    print(f"Total problems: {len(existing_data)}")
    print(f"Output saved to: {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
