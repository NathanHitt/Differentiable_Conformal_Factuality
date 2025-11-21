#!/usr/bin/env python3
"""
Regenerate ablation plots from existing results (without rerunning the full ablation).
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
from experiments.ablation_math_baselines import plot_ablation_results

# Load existing results
results_file = Path("results/ablation/math_baselines/ablation_results.json")
output_dir = "results/ablation/math_baselines"

print("Loading results from:", results_file)
with open(results_file, 'r') as f:
    results = json.load(f)

print("Regenerating plots...")
plot_ablation_results(results, output_dir)

print("\nDone! Plots saved to:", output_dir)
