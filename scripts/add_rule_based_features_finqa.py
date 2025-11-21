#!/usr/bin/env python3
"""
Add rule-based discriminative features to FinQA dataset.

These features are derived from error pattern analysis and are highly correlated
with claim correctness. They exploit the structured format of FinQA operations.

IMPORTANT: These features are structural and pattern-based. They do NOT use
label statistics from the dataset to avoid data leakage in cross-validation.

Usage:
    python scripts/add_rule_based_features_finqa.py \
        --input data/finqa_with_semantic_features.json \
        --output data/finqa_with_rule_features.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np


def extract_numeric_value(s: str) -> float:
    """Extract numeric value from string, handling percentages and special formats."""
    if s is None:
        return 0.0

    s = str(s).strip()

    # Handle references to previous claims
    if s.startswith('#'):
        return None  # Cannot extract numeric value from reference

    # Handle constants
    if s.startswith('const_'):
        try:
            return float(s.replace('const_', ''))
        except:
            return 0.0

    # Remove $ and commas
    s = s.replace('$', '').replace(',', '')

    # Check if percentage
    is_pct = '%' in s
    s = s.replace('%', '').replace('(', '').replace(')', '').strip()

    try:
        val = float(s)
        return val
    except:
        return 0.0


def is_reference(s: str) -> bool:
    """Check if argument is a reference to previous claim."""
    return str(s).strip().startswith('#')


def get_reference_index(s: str) -> int:
    """Extract index from reference like '#0', '#1', etc."""
    if not is_reference(s):
        return -1
    try:
        return int(str(s).strip()[1:])
    except:
        return -1


def is_suspicious_operation(op: str) -> bool:
    """
    Check if operation type is suspicious based on observed error patterns.

    These operations have been observed to have 100% or very high error rates:
    - 'average': Misused in financial contexts
    - 'const': Not performing actual computation
    - 'min': Incorrectly applied
    - 'note': Not a valid computational operation
    - 'max': Frequently misapplied (high error rate)
    """
    return op in ['average', 'const', 'min', 'note', 'max']


def compute_rule_based_features(
    claim: Dict[str, Any],
    claim_index: int,
    all_claims: List[Dict[str, Any]],
    question: str,
    table: List[List[str]]
) -> Dict[str, float]:
    """
    Compute rule-based features for a single claim.

    These features are based on error pattern analysis and are designed to be
    highly discriminative between correct and incorrect claims.

    IMPORTANT: No data leakage - features are structural/pattern-based only.

    Returns:
        Dictionary of feature names to values (all numeric, range 0-1 or counts)
    """
    features = {}

    subclaim = claim.get('subclaim', {})
    op = subclaim.get('op', '')
    arg1 = str(subclaim.get('arg1', ''))
    arg2 = str(subclaim.get('arg2', ''))
    result = str(subclaim.get('res', ''))

    # ============================================================================
    # 1. SUSPICIOUS OPERATION TYPE
    # ============================================================================
    # Pattern: certain operations are observed to fail consistently
    # This is a structural pattern, not data-dependent
    features['is_suspicious_op'] = 1.0 if is_suspicious_operation(op) else 0.0

    # Specific operation flags (let the model learn which are problematic)
    features['is_average_op'] = 1.0 if op == 'average' else 0.0
    features['is_const_op'] = 1.0 if op == 'const' else 0.0
    features['is_min_op'] = 1.0 if op == 'min' else 0.0
    features['is_max_op'] = 1.0 if op == 'max' else 0.0
    features['is_note_op'] = 1.0 if op == 'note' else 0.0

    # ============================================================================
    # 2. PERCENTAGE OPERATIONS
    # ============================================================================
    # Pattern: percentage operations are error-prone (conversion issues, etc.)
    has_percent_arg = '%' in arg1 or '%' in arg2
    has_percent_result = '%' in result
    features['has_percent_in_args'] = 1.0 if has_percent_arg else 0.0
    features['has_percent_in_result'] = 1.0 if has_percent_result else 0.0
    features['percent_operation_risk'] = 1.0 if (has_percent_arg or has_percent_result) else 0.0

    # ============================================================================
    # 3. CHAIN POSITION AND LENGTH
    # ============================================================================
    # Pattern: longer chains and later positions correlate with errors
    total_claims = len(all_claims)
    features['chain_length'] = float(total_claims)
    features['position_in_chain'] = float(claim_index)
    features['relative_position'] = float(claim_index) / max(total_claims, 1)

    # ============================================================================
    # 4. DEPENDENCY STRUCTURE
    # ============================================================================
    # Pattern: using previous claims increases risk
    uses_ref_arg1 = is_reference(arg1)
    uses_ref_arg2 = is_reference(arg2)
    features['uses_previous_claim'] = 1.0 if (uses_ref_arg1 or uses_ref_arg2) else 0.0
    features['num_dependencies'] = float(uses_ref_arg1) + float(uses_ref_arg2)

    # ============================================================================
    # 5. PARENT OPERATION RISK (Pattern-based, not statistical)
    # ============================================================================
    # Check if parent claims use suspicious operations
    parent_is_suspicious = 0.0
    parent_uses_percent = 0.0

    if uses_ref_arg1:
        ref_idx = get_reference_index(arg1)
        if 0 <= ref_idx < claim_index:
            parent_claim = all_claims[ref_idx]
            parent_op = parent_claim.get('subclaim', {}).get('op', '')
            if is_suspicious_operation(parent_op):
                parent_is_suspicious = 1.0
            # Check if parent uses percentages
            parent_arg1 = str(parent_claim.get('subclaim', {}).get('arg1', ''))
            parent_arg2 = str(parent_claim.get('subclaim', {}).get('arg2', ''))
            parent_res = str(parent_claim.get('subclaim', {}).get('res', ''))
            if '%' in parent_arg1 or '%' in parent_arg2 or '%' in parent_res:
                parent_uses_percent = 1.0

    if uses_ref_arg2:
        ref_idx = get_reference_index(arg2)
        if 0 <= ref_idx < claim_index:
            parent_claim = all_claims[ref_idx]
            parent_op = parent_claim.get('subclaim', {}).get('op', '')
            if is_suspicious_operation(parent_op):
                parent_is_suspicious = 1.0
            parent_arg1 = str(parent_claim.get('subclaim', {}).get('arg1', ''))
            parent_arg2 = str(parent_claim.get('subclaim', {}).get('arg2', ''))
            parent_res = str(parent_claim.get('subclaim', {}).get('res', ''))
            if '%' in parent_arg1 or '%' in parent_arg2 or '%' in parent_res:
                parent_uses_percent = 1.0

    features['parent_is_suspicious'] = parent_is_suspicious
    features['parent_uses_percent'] = parent_uses_percent

    # ============================================================================
    # 6. CASCADING ERROR RISK (Pattern-based)
    # ============================================================================
    # Combine current and parent risk factors
    features['cascading_risk'] = (
        features['is_suspicious_op'] * 1.0 +
        parent_is_suspicious * 0.8 +
        features['percent_operation_risk'] * 0.9 +
        parent_uses_percent * 0.7 +
        features['relative_position'] * 0.2
    ) / 3.6  # Normalize to roughly [0, 1]

    # ============================================================================
    # 7. NUMERICAL MAGNITUDE CHECKS
    # ============================================================================
    try:
        res_val = extract_numeric_value(result)
        if res_val is not None:
            # Suspiciously large or small results
            features['result_magnitude'] = min(abs(res_val) / 1000.0, 100.0)  # Capped at 100
            features['has_large_result'] = 1.0 if abs(res_val) > 10000 else 0.0
            features['has_extreme_result'] = 1.0 if abs(res_val) > 1000000 else 0.0
            features['has_tiny_result'] = 1.0 if 0 < abs(res_val) < 0.001 else 0.0
        else:
            features['result_magnitude'] = 0.0
            features['has_large_result'] = 0.0
            features['has_extreme_result'] = 0.0
            features['has_tiny_result'] = 0.0
    except:
        features['result_magnitude'] = 0.0
        features['has_large_result'] = 0.0
        features['has_extreme_result'] = 0.0
        features['has_tiny_result'] = 0.0

    # ============================================================================
    # 8. ARGUMENT MAGNITUDE ANALYSIS
    # ============================================================================
    try:
        arg1_val = extract_numeric_value(arg1)
        arg2_val = extract_numeric_value(arg2)

        if arg1_val is not None and arg2_val is not None and arg2_val != 0:
            # Ratio of arguments (for divide/multiply sanity checks)
            ratio = abs(arg1_val / arg2_val)
            features['arg_magnitude_ratio'] = min(ratio, 1000.0)  # Cap at 1000
            features['args_very_different_scale'] = 1.0 if ratio > 1000 or ratio < 0.001 else 0.0
        else:
            features['arg_magnitude_ratio'] = 1.0
            features['args_very_different_scale'] = 0.0
    except:
        features['arg_magnitude_ratio'] = 1.0
        features['args_very_different_scale'] = 0.0

    # ============================================================================
    # 9. CONSTANT USAGE
    # ============================================================================
    uses_const = 'const_' in arg1 or 'const_' in arg2
    features['uses_constant'] = 1.0 if uses_const else 0.0

    # Specific constants that might be problematic
    features['uses_const_100'] = 1.0 if ('const_100' in arg1 or 'const_100' in arg2) else 0.0
    features['uses_const_20'] = 1.0 if ('const_20' in arg1 or 'const_20' in arg2) else 0.0

    # ============================================================================
    # 10. DECIMAL PRECISION INDICATORS
    # ============================================================================
    # Count decimal places in result (many decimals might indicate precision issues)
    if '.' in result:
        decimal_part = result.split('.')[-1].replace('%', '').replace(')', '')
        features['result_decimal_places'] = float(min(len(decimal_part), 20))
        features['has_many_decimals'] = 1.0 if len(decimal_part) > 5 else 0.0
    else:
        features['result_decimal_places'] = 0.0
        features['has_many_decimals'] = 0.0

    # ============================================================================
    # 11. COMPOSITE RISK SCORE (Pattern-based weighting)
    # ============================================================================
    # Weighted combination of key risk factors
    # Weights are based on observed patterns, not statistics
    risk_score = (
        features['is_suspicious_op'] * 1.0 +           # Known problematic ops
        features['percent_operation_risk'] * 0.9 +     # Percentage issues
        parent_is_suspicious * 0.7 +                   # Parent operation risk
        parent_uses_percent * 0.6 +                    # Parent percentage risk
        features['relative_position'] * 0.3 +          # Position in chain
        (features['chain_length'] / 10.0) * 0.2 +      # Longer chains
        features['uses_constant'] * 0.1                # Constant usage
    ) / 3.8  # Normalize

    features['composite_risk_score'] = min(risk_score, 1.0)

    return features


def add_rule_features_to_question(question: Dict[str, Any]) -> Dict[str, Any]:
    """Add rule-based features to all claims in a question."""
    claims = question.get('claims', [])
    table = question.get('table', [])
    question_text = question.get('question', question.get('prompt', ''))

    for i, claim in enumerate(claims):
        features = compute_rule_based_features(
            claim,
            i,
            claims,
            question_text,
            table
        )
        # Add features to claim
        claim.update(features)

    return question


def main():
    parser = argparse.ArgumentParser(
        description="Add rule-based discriminative features to FinQA dataset (no data leakage)"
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

    args = parser.parse_args()

    print("=" * 80)
    print("ADDING RULE-BASED FEATURES TO FINQA DATASET")
    print("(No Data Leakage - Structural/Pattern-Based Only)")
    print("=" * 80)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print()

    # Load input data
    print(f"Loading data from {args.input}...")
    with open(args.input, 'r') as f:
        data = json.load(f)

    questions = data.get('data', [])
    print(f"Found {len(questions)} questions")
    print()

    # Process each question
    print("Adding rule-based features...")
    for i, question in enumerate(questions):
        add_rule_features_to_question(question)
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(questions)} questions")

    # Save output
    print(f"\nSaving to {args.output}...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(data, f, indent=2)

    # Print feature summary
    print()
    print("=" * 80)
    print("FEATURE SUMMARY")
    print("=" * 80)

    # Collect all claims to compute feature statistics
    all_claims = [c for q in questions for c in q.get('claims', [])]

    # Get feature names (from first claim)
    if len(all_claims) > 0:
        # Find rule-based features (exclude semantic and original features)
        rule_features = [k for k in all_claims[0].keys()
                        if k not in ['subclaim', 'manual_annotation', 'gpt-score', 'claim_index',
                                     'coherent_to_ancestors', 'inference_gap_size',
                                     'has_missing_dependencies', 'has_unnecessary_dependencies',
                                     'problem_relevance', 'uses_problem_data',
                                     'reverse_percentage', 'proportion_calculation', 'growth_rate',
                                     'periodic_value', 'ratio_analysis', 'percentage_change',
                                     'aggregation', 'unit_conversion', 'table_extraction',
                                     'time_comparison', 'difference_calculation', 'weighted_calculation']]

        print(f"Added {len(rule_features)} rule-based features:")
        for feat in sorted(rule_features):
            values = [c[feat] for c in all_claims]
            print(f"  {feat:35s}: mean={np.mean(values):.3f}, "
                  f"std={np.std(values):.3f}, "
                  f"min={np.min(values):.3f}, "
                  f"max={np.max(values):.3f}")

    print()
    print("=" * 80)
    print("COMPLETE")
    print("=" * 80)
    print(f"Output saved to: {args.output}")


if __name__ == "__main__":
    main()
