#!/usr/bin/env python3.10
"""
Quick test to verify debug_mode is loading from JSON config
"""
import sys
import os
sys.path.append(os.path.dirname(__file__))

from src.optimization.optimization_config import SearchConfig

# Load config
config = SearchConfig.from_json('configs/hyperparam_search_math_frequency_only.json')

# Print debug_mode status
print(f"✓ Config loaded successfully")
print(f"  debug_mode = {config.debug_mode}")
print(f"  exclude_perfect_coverage = {config.exclude_perfect_coverage}")
print(f"  n_folds = {config.n_folds}")
print(f"  alphas = {config.alphas}")

# Print full summary
print("\n" + config.summary())
