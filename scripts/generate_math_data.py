#!/usr/bin/env python3
"""
MATH Data Generation Script

Generates annotated MATH dataset following the methodology from coherent-factuality.pdf.
Uses gpt-5-mini for all operations and reuses functions from sayless.py.

Usage:
    python scripts/generate_math_data.py --config configs/math_generation.json
    python scripts/generate_math_data.py --output data/math_annotated.json --n-samples 5 --limit 50
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any
import hashlib
import random
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from openai import OpenAI
from hard_conformal_factuality.sayless import (
    get_subclaims,
    get_frequency_scores,
    query_model,
    parse_jsonl_output
)


def load_math_dataset_from_hf(split: str = "test", cache_dir: str = None) -> List[Dict[str, Any]]:
    """
    Load MATH dataset from Hugging Face and cache it locally.

    Args:
        split: Dataset split to load (train or test)
        cache_dir: Directory to cache the dataset (default: ~/.cache/huggingface)

    Returns:
        List of problem dictionaries with 'problem' and 'solution' fields
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: datasets library not installed. Install with: pip install datasets")
        sys.exit(1)

    print(f"Loading MATH dataset from Hugging Face (split: {split})...")
    print("This will be cached locally for future runs.")

    # Note: hendrycks/competition_math was taken down by DMCA, using EleutherAI mirror
    # The dataset is split by subject, so we need to load all subjects
    subjects = ['algebra', 'counting_and_probability', 'geometry',
                'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus']

    all_problems = []

    for subject in subjects:
        print(f"  Loading {subject}...")
        dataset = load_dataset("EleutherAI/hendrycks_math", subject, split=split, cache_dir=cache_dir)

        # Convert to list of dicts with standardized field names
        for item in dataset:
            all_problems.append({
                "prompt": item["problem"],
                "reference_solution": item["solution"],  # Keep original solution for reference
                "level": item.get("level", ""),
                "type": item.get("type", subject)  # Use subject as type
            })

    print(f"Loaded {len(all_problems)} problems total from MATH dataset")
    return all_problems


def deterministic_noise(subclaim: str, seed: int = 42) -> float:
    """
    Generate deterministic noise for a subclaim using hash-based seeding.

    Args:
        subclaim: The subclaim text
        seed: Base seed for reproducibility

    Returns:
        Noise value in range [-0.0001, 0.0001]
    """
    # Create hash from subclaim + seed
    hash_input = f"{subclaim}_{seed}".encode('utf-8')
    hash_value = int(hashlib.sha256(hash_input).hexdigest(), 16)

    # Use hash to seed random
    rng = random.Random(hash_value)

    # Generate noise in range [-0.0001, 0.0001]
    return rng.uniform(-0.0001, 0.0001)


def generate_solution(client: OpenAI, prompt: str, model: str = "gpt-5-mini") -> str:
    """
    Generate a solution to a MATH problem using gpt-5-mini.

    Args:
        client: OpenAI client
        prompt: The problem prompt
        model: Model to use (default: gpt-5-mini)

    Returns:
        Generated solution text
    """
    return query_model(client, prompt, model, max_tokens=16000, temperature=0)


def generate_dependency_graph(
    client: OpenAI,
    prompt: str,
    subclaims: List[Dict[str, Any]],
    model: str = "gpt-5-mini"
) -> List[List[int]]:
    """
    Generate dependency graph adjacency matrix for subclaims.

    Args:
        client: OpenAI client
        prompt: Original problem prompt
        subclaims: List of subclaim dictionaries
        model: Model to use (default: gpt-5-mini)

    Returns:
        Adjacency matrix as list of lists
    """
    # Load dependency graph generation prompt
    dep_prompt_path = Path(__file__).parent.parent / "prompts" / "dependency_graph_generation.txt"
    with open(dep_prompt_path, 'r') as f:
        dep_prompt_template = f.read()

    # Format subclaims for prompt
    subclaim_text = "\n\n".join([
        f"Subclaim {i+1}: {claim['subclaim']}"
        for i, claim in enumerate(subclaims)
    ])

    # Construct full prompt
    full_prompt = f"Question: {prompt}\n\n{subclaim_text}"

    # Query model
    response = query_model(
        client,
        dep_prompt_template + "\n\n" + full_prompt,
        model,
        max_tokens=16000,
        temperature=0
    )

    # Parse response - should be a JSON array
    try:
        # Clean response
        response = response.strip()
        if response.startswith("```"):
            # Remove markdown code blocks
            lines = response.split('\n')
            response = '\n'.join([l for l in lines if not l.startswith('```')])

        graph = json.loads(response)

        # Validate dimensions
        n = len(subclaims)
        if len(graph) != n or any(len(row) != n for row in graph):
            print(f"    Warning: Generated graph has wrong dimensions. Expected {n}x{n}, got {len(graph)}x{len(graph[0]) if graph else 0}")
            # Return empty graph
            return [[0] * n for _ in range(n)]

        return graph

    except json.JSONDecodeError as e:
        print(f"    Warning: Failed to parse dependency graph: {e}")
        # Return empty graph
        n = len(subclaims)
        return [[0] * n for _ in range(n)]


def generate_semantic_features(
    client: OpenAI,
    problem_statement: str,
    all_claims: List[Dict[str, Any]],
    dep_graph: List[List[int]],
    claim_index: int,
    model: str = "gpt-5-mini"
) -> Dict[str, Any]:
    """
    Generate semantic features for a single claim using GPT-5-mini.

    Args:
        client: OpenAI client
        problem_statement: The original problem text
        all_claims: List of all claim dictionaries
        dep_graph: Adjacency matrix (child-to-parent convention)
        claim_index: Index of the claim to evaluate
        model: Model to use (default: gpt-5-mini)

    Returns:
        Dictionary of semantic features
    """
    # Load feature generation prompt
    feature_prompt_path = Path(__file__).parent.parent / "prompts" / "gpt-5-mini-feature-generation.txt"
    with open(feature_prompt_path, 'r') as f:
        feature_prompt_template = f.read()

    # Get current claim and its text
    current_claim = all_claims[claim_index]
    claim_text = current_claim.get("subclaim", "")

    # Format all claims list
    claims_list = "\n".join([
        f"Claim {i}: {claim.get('subclaim', '')}"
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
            f"Claim {j}: \"{all_claims[j].get('subclaim', '')}\""
            for j in parent_indices
        ])
    else:
        parent_claims = "None (a priori claim)"

    # Format the prompt using replace to avoid issues with JSON braces in the template
    formatted_prompt = feature_prompt_template.replace("{problem_statement}", problem_statement)
    formatted_prompt = formatted_prompt.replace("{claims_list}", claims_list)
    formatted_prompt = formatted_prompt.replace("{adjacency_matrix}", adjacency_matrix)
    formatted_prompt = formatted_prompt.replace("{claim_index}", str(claim_index))
    formatted_prompt = formatted_prompt.replace("{claim_text}", claim_text)
    formatted_prompt = formatted_prompt.replace("{parent_claims}", parent_claims)

    # Query model (GPT-5 doesn't support temperature=0, use default)
    response = query_model(client, formatted_prompt, model, max_tokens=10_000)

    # Parse JSON response
    try:
        # Clean response
        response = response.strip()

        # Debug: Check if response is empty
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
        # Return default features
        return {
            "claim_index": claim_index,
            "coherent_to_ancestors": 0.5,
            "inference_gap_size": 2,
            "has_missing_dependencies": 0.5,
            "has_unnecessary_dependencies": 0.5,
            "problem_relevance": 0.5,
            "uses_problem_data": 0.5,
            "linear_equations": 0,
            "quadratic_equations": 0,
            "polynomial_algebra": 0,
            "rational_expressions": 0,
            "exponents_logarithms": 0,
            "inequalities": 0,
            "sequences_series": 0,
            "functions": 0,
            "word_problems": 0,
            "coordinate_geometry": 0,
            "abstract_algebra": 1,
            "complex_numbers": 0
        }


def add_features_to_existing_problem(
    client: OpenAI,
    problem: Dict[str, Any],
    model: str = "gpt-5-mini"
) -> Dict[str, Any]:
    """
    Add semantic features to an existing problem that already has claims and dep_graph.

    Args:
        client: OpenAI client
        problem: Existing problem dictionary with 'claims' and 'dep_graph'
        model: Model to use (default: gpt-5-mini)

    Returns:
        Updated problem dictionary with features added to claims
    """
    prompt = problem['prompt']
    claims = problem['claims']
    dep_graph = problem['dep_graph']
    n = len(claims)

    tqdm.write(f"  Adding semantic features to {n} claims...")

    for i in range(n):
        features = generate_semantic_features(
            client,
            prompt,
            claims,
            dep_graph,
            i,
            model
        )
        # Merge features into the claim
        claims[i].update(features)

    tqdm.write(f"  ✓ Added semantic features")
    return problem


def enrich_problem(
    client: OpenAI,
    problem: Dict[str, Any],
    model: str = "gpt-5-mini",
    n_consistency_samples: int = 5,
    generate_features: bool = False,
) -> Dict[str, Any]:
    """
    Enrich a single MATH problem with all annotations.

    Args:
        client: OpenAI client
        problem: Problem dictionary with 'prompt' field
        model: Model to use (default: gpt-5-mini)
        n_consistency_samples: Number of samples for frequency scoring
        generate_features: Whether to generate semantic features (default: False)

    Returns:
        Enriched problem dictionary with all fields
    """
    prompt = problem['prompt']

    # Determine total steps
    total_steps = 5 if generate_features else 4

    # 1. Generate solution with gpt-5-mini
    tqdm.write(f"  [1/{total_steps}] Generating solution...")
    solution = generate_solution(client, prompt, model)

    # 2. Break into subclaims (reuse sayless.py)
    tqdm.write(f"  [2/{total_steps}] Breaking into subclaims...")
    tqdm.write(f"  Solution length: {len(solution)} chars")
    breakdown_prompt_path = Path(__file__).parent.parent / "prompts" / "breakdown_prompt.txt"
    with open(breakdown_prompt_path, 'r') as f:
        breakdown_prompt = f.read()

    subclaims = get_subclaims(client, solution, model, breakdown_prompt=breakdown_prompt)

    if not subclaims:
        tqdm.write("  ⚠️  Warning: No subclaims generated (check error messages above)")
        tqdm.write(f"  Solution was: {solution[:200]}...")
        return None

    tqdm.write(f"  Generated {len(subclaims)} subclaims")

    # 3. Add frequency scores (reuse sayless.py, paper uses 5 samples)
    tqdm.write(f"  [3/{total_steps}] Computing frequency scores ({n_consistency_samples} samples)...")
    frequency_scores = get_frequency_scores(
        client,
        subclaims,
        prompt,
        n_consistency_samples,
        model
    )

    # 4. Generate dependency graph
    tqdm.write(f"  [4/{total_steps}] Generating dependency graph...")
    dep_graph = generate_dependency_graph(client, prompt, subclaims, model)

    # 5. Enrich each subclaim with all required fields
    n = len(subclaims)
    enriched_claims = []

    for i, claim in enumerate(subclaims):
        # Start with all fields from the breakdown prompt output (field-agnostic)
        enriched_claim = dict(claim)

        # Get gpt-score for frequency+gpt-score calculation (handle both naming conventions)
        gpt_score_value = enriched_claim.get("gpt-score") or enriched_claim.get("gpt_score", 0.5)

        # Add computed/required fields
        enriched_claim.update({
            "manual_annotation": "?",  # Placeholder for human annotation
            "noise": deterministic_noise(claim["subclaim"]),
            "random-score": random.random(),  # Random baseline
            "baseline-score": n - i,  # Descending order
            "frequency-score": frequency_scores[i],
            "frequency+gpt-score": frequency_scores[i] + gpt_score_value
        })
        enriched_claims.append(enriched_claim)

    # 6. Generate semantic features if requested
    if generate_features:
        tqdm.write(f"  [5/{total_steps}] Generating semantic features for {n} claims...")
        for i in range(n):
            features = generate_semantic_features(
                client,
                prompt,
                enriched_claims,
                dep_graph,
                i,
                model
            )
            # Merge features into the claim
            enriched_claims[i].update(features)
        tqdm.write(f"  ✓ Generated semantic features")

    # 6. Construct final problem dictionary
    enriched_problem = {
        "prompt": prompt,
        "original-output": solution,
        "claims": enriched_claims,
        "dep_graph": dep_graph
    }

    # Preserve any additional fields from input
    for key, value in problem.items():
        if key not in enriched_problem and key != 'reference_solution':
            enriched_problem[key] = value

    return enriched_problem


def main():
    parser = argparse.ArgumentParser(
        description="Generate annotated MATH dataset using gpt-5-mini"
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to JSON config file'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output JSON file for annotated data (required if not using --config)'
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
        '--split',
        type=str,
        default='test',
        choices=['train', 'test'],
        help='MATH dataset split to use (default: test)'
    )
    parser.add_argument(
        '--cache-dir',
        type=str,
        default=None,
        help='Cache directory for Hugging Face datasets (default: ~/.cache/huggingface)'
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
        help='Limit number of problems to process (for testing)'
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing output file instead of appending (default: append/resume)'
    )
    parser.add_argument(
        '--generate-features',
        action='store_true',
        help='Generate semantic features for each claim using GPT-5-mini'
    )

    args = parser.parse_args()

    # Load config if provided
    api_key = None
    generate_features = args.generate_features
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)

        # Override with command line args
        output_path = args.output or config.get('output_path')
        model = config.get('model', args.model)
        n_samples = config.get('n_consistency_samples', args.n_samples)
        split = config.get('split', args.split)
        cache_dir = config.get('cache_dir', args.cache_dir)
        api_key = config.get('openai_api_key')
        generate_features = config.get('generate_features', args.generate_features)
    else:
        output_path = args.output
        model = args.model
        n_samples = args.n_samples
        split = args.split
        cache_dir = args.cache_dir

    # Validate required parameters
    if not output_path:
        parser.error("--output is required when not using --config")

    print(f"=== MATH Data Generation ===")
    print(f"Model: {model}")
    print(f"Output: {output_path}")
    print(f"Split: {split}")
    print(f"Consistency samples: {n_samples}")
    print()

    # Initialize OpenAI client
    if api_key and api_key != "your-api-key-here":
        client = OpenAI(api_key=api_key)
    else:
        # Fall back to environment variable
        client = OpenAI()

    # Load existing output for crash recovery or appending
    existing_data = []
    processed_prompts = set()
    problems_needing_features = []

    if Path(output_path).exists() and not args.overwrite:
        print(f"Loading existing output from {output_path}...")
        with open(output_path, 'r') as f:
            existing_output = json.load(f)
            existing_data = existing_output.get('data', [])

        # If generating features, check which existing problems need features added
        if generate_features:
            for item in existing_data:
                # Check if any claim is missing semantic features
                needs_features = False
                for claim in item.get('claims', []):
                    if 'claim_index' not in claim:
                        needs_features = True
                        break

                if needs_features:
                    problems_needing_features.append(item)
                else:
                    processed_prompts.add(item['prompt'])

            print(f"Found {len(existing_data)} existing problems")
            print(f"  {len(problems_needing_features)} need semantic features added")
            print(f"  {len(processed_prompts)} already have semantic features")

            # If we're only adding features to existing problems, don't load MATH dataset
            if len(problems_needing_features) > 0:
                print(f"\nMode: Adding features to existing problems only (not loading new problems from MATH dataset)")
                print()
                # Just process existing problems, no new ones
                problems_to_process = []
            else:
                print(f"\nAll existing problems already have features. Will load MATH dataset for new problems.")
                print()
                # Load MATH dataset for new problems
                problems = load_math_dataset_from_hf(split=split, cache_dir=cache_dir)
                start_idx = args.start_idx
                if args.limit:
                    end_idx = start_idx + args.limit
                    problems = problems[start_idx:end_idx]
                    print(f"Processing problems {start_idx} to {end_idx-1} ({len(problems)} total)")
                else:
                    problems = problems[start_idx:]
                    print(f"Processing problems from {start_idx} ({len(problems)} total)")
                print()
                problems_to_process = [p for p in problems if p['prompt'] not in processed_prompts]
        else:
            # Track which prompts have already been processed
            for item in existing_data:
                processed_prompts.add(item['prompt'])
            print(f"Found {len(existing_data)} existing problems (will skip these)")
            print()
            # Load MATH dataset for new problems
            problems = load_math_dataset_from_hf(split=split, cache_dir=cache_dir)
            start_idx = args.start_idx
            if args.limit:
                end_idx = start_idx + args.limit
                problems = problems[start_idx:end_idx]
                print(f"Processing problems {start_idx} to {end_idx-1} ({len(problems)} total)")
            else:
                problems = problems[start_idx:]
                print(f"Processing problems from {start_idx} ({len(problems)} total)")
            print()
            problems_to_process = [p for p in problems if p['prompt'] not in processed_prompts]
    elif Path(output_path).exists() and args.overwrite:
        print(f"Overwriting existing output file {output_path}")
        print()
        # Load MATH dataset
        problems = load_math_dataset_from_hf(split=split, cache_dir=cache_dir)
        start_idx = args.start_idx
        if args.limit:
            end_idx = start_idx + args.limit
            problems = problems[start_idx:end_idx]
            print(f"Processing problems {start_idx} to {end_idx-1} ({len(problems)} total)")
        else:
            problems = problems[start_idx:]
            print(f"Processing problems from {start_idx} ({len(problems)} total)")
        print()
        problems_to_process = problems
    else:
        # No existing file, load MATH dataset
        problems = load_math_dataset_from_hf(split=split, cache_dir=cache_dir)
        start_idx = args.start_idx
        if args.limit:
            end_idx = start_idx + args.limit
            problems = problems[start_idx:end_idx]
            print(f"Processing problems {start_idx} to {end_idx-1} ({len(problems)} total)")
        else:
            problems = problems[start_idx:]
            print(f"Processing problems from {start_idx} ({len(problems)} total)")
        print()
        problems_to_process = problems

    if len(problems_to_process) == 0 and len(problems_needing_features) == 0:
        print("All problems already processed!")
        return

    print(f"Processing {len(problems_to_process)} new problems + {len(problems_needing_features)} existing problems needing features")
    print()

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # First, add features to existing problems that need them
    if problems_needing_features:
        for problem in tqdm(problems_needing_features, desc="Adding features to existing", unit="problem"):
            tqdm.write(f"Processing: {problem['prompt'][:60]}...")

            try:
                add_features_to_existing_problem(client, problem, model=model)

                # Save after each update
                output_data = {"data": existing_data}
                with open(output_path, 'w') as f:
                    json.dump(output_data, f, indent=2)

                tqdm.write(f"  ✓ Saved (total: {len(existing_data)})")

            except KeyboardInterrupt:
                tqdm.write("\n\n⚠️  Interrupted by user. Progress saved to disk.")
                tqdm.write(f"Updated {len(existing_data)} problems total.")
                tqdm.write(f"Resume by running the same command again.\n")
                sys.exit(0)

            except Exception as e:
                tqdm.write(f"  ✗ Error: {e}")
                import traceback
                traceback.print_exc()
                # Continue processing other problems

    # Then process new problems
    for problem in tqdm(problems_to_process, desc="Generating annotations", unit="problem"):
        tqdm.write(f"Processing: {problem['prompt'][:60]}...")

        try:
            enriched = enrich_problem(
                client,
                problem,
                model=model,
                n_consistency_samples=n_samples,
                generate_features=generate_features,
            )

            if enriched:
                # Immediately append to existing data and save
                existing_data.append(enriched)

                # Save incrementally after each problem
                output_data = {"data": existing_data}
                with open(output_path, 'w') as f:
                    json.dump(output_data, f, indent=2)

                tqdm.write(f"  ✓ Saved (total: {len(existing_data)})")
            else:
                tqdm.write(f"  ✗ Failed to enrich problem")

        except KeyboardInterrupt:
            tqdm.write("\n\n⚠️  Interrupted by user. Progress saved to disk.")
            tqdm.write(f"Processed {len(existing_data)} problems total.")
            tqdm.write(f"Resume by running the same command again.\n")
            sys.exit(0)

        except Exception as e:
            tqdm.write(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            # Continue processing other problems

    print(f"\n✓ Done! Saved to {output_path}")
    print(f"  Total problems: {len(existing_data)}")


if __name__ == "__main__":
    main()
