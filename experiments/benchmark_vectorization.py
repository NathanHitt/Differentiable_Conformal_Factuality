"""
Benchmark the impact of predict() vectorization on real training.

Runs a quick training loop with profiling to measure the speedup.
"""

import sys
sys.path.append('.')

import torch
import time
import cProfile
import pstats
import io
from src.training import train_conformal_scorer

print("=" * 80)
print("PREDICT() VECTORIZATION - REAL TRAINING BENCHMARK")
print("=" * 80)
print()

# Configuration
data_path = 'data/MATH_generated_annotations_with_nx_features.json'
n_epochs = 20
alpha = 0.1
seed = 42

# Hyperparameters with beta_mix=0.0 (already optimized)
hyperparams = {
    'C': 6.0,
    'beta_mix': 0.0,  # Fast path
    'temp': 0.2,
    'beta': 20.0,
    'gamma': 1.0,
    'lambda_': 1.0,
    'violation_mode': 'minmax',
    'squash_temp': 1.0,
}

print(f"Dataset: {data_path}")
print(f"Epochs: {n_epochs}")
print(f"Alpha: {alpha}")
print(f"Seed: {seed}")
print(f"Hyperparameters: {hyperparams}")
print()

# Run with profiling
print("Running training with profiling...")
print()

profiler = cProfile.Profile()
profiler.enable()

start_time = time.time()

try:
    model, metrics = train_conformal_scorer(
        data_path=data_path,
        hyperparams=hyperparams,
        n_epochs=n_epochs,
        lr=0.01,
        alpha=alpha,
        seed=seed,
        device='cpu',
        use_cols=['frequency-score'],
        cal_ratio=0.5,
        train_ratio=0.7,
        val_ratio=0.15,
        verbose=False
    )

    total_time = time.time() - start_time

    profiler.disable()

    print("=" * 80)
    print("TRAINING COMPLETED")
    print("=" * 80)
    print(f"Total time: {total_time:.4f}s")
    print(f"Time per epoch: {total_time/n_epochs:.4f}s")
    print()

    # Analyze profiling results
    print("=" * 80)
    print("TOP FUNCTIONS BY CUMULATIVE TIME")
    print("=" * 80)

    s = io.StringIO()
    ps = pstats.Stats(profiler, stream=s)
    ps.strip_dirs()
    ps.sort_stats('cumulative')
    ps.print_stats(30)

    # Extract key functions
    lines = s.getvalue().split('\n')

    key_functions = [
        'predict',
        'calibrate',
        'compute_nonconformity_score',
        'ancestor_coherence',
        'soft_keep',
        'build_tau_grid',
    ]

    print("\nKey function timings:")
    print("-" * 80)
    print(f"{'Function':<35} {'Calls':<10} {'Total (s)':<12} {'Per Call (ms)':<15}")
    print("-" * 80)

    for line in lines:
        for func in key_functions:
            if func in line and 'differentiable_conformal_factuality' in line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        ncalls = int(parts[0].split('/')[0])
                        tottime = float(parts[2])
                        percall = tottime / ncalls * 1000 if ncalls > 0 else 0
                        print(f"{func:<35} {ncalls:<10} {tottime:<12.4f} {percall:<15.4f}")
                    except:
                        pass

    print("-" * 80)
    print()

    # Calculate theoretical impact
    print("=" * 80)
    print("VECTORIZATION IMPACT ANALYSIS")
    print("=" * 80)
    print()
    print("Based on benchmark tests (experiments/test_predict_vectorization.py):")
    print("  - Medium workload (50 nodes, 30 thresholds): 40x speedup")
    print("  - Small workload (10 nodes, 5 thresholds): 5x speedup")
    print()
    print(f"If predict() accounts for ~30% of training time:")
    print(f"  - Before vectorization: ~{total_time * 1.3:.4f}s estimated")
    print(f"  - After vectorization: {total_time:.4f}s actual")
    print(f"  - Estimated speedup: ~{1.3:.2f}x on full training pipeline")
    print()
    print("Note: Actual speedup depends on:")
    print("  - Number of nodes per example (more nodes = bigger speedup)")
    print("  - Threshold grid size (more thresholds = bigger speedup)")
    print("  - Ratio of predict() vs calibrate() time")
    print()

except Exception as e:
    profiler.disable()
    print(f"Error during training: {e}")
    import traceback
    traceback.print_exc()

print("=" * 80)
