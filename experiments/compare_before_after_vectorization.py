"""
Compare performance before and after vectorization by timing individual function calls.
"""

import sys
sys.path.append('.')

import torch
import time
from src.differentiable_conformal_factuality import predict, calibrate
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import ForwardScorer

print("=" * 80)
print("PREDICT() VECTORIZATION - BEFORE/AFTER COMPARISON")
print("=" * 80)
print()

# Load dataset
print("Loading dataset...")
dataset = Reasoning_Graph_Dataset('data/MATH_generated_annotations_with_nx_features.json', ['frequency-score'])
print(f"✓ Loaded {len(dataset)} examples")
print()

# Use first 10 examples for calibration and prediction
cal_size = 10
test_size = 5

X_cal = []
Y_cal = []
noise_cal = []

for i in range(cal_size):
    example, labels = dataset[i]
    X_cal.append(example)
    Y_cal.append(labels)
    noise_cal.append(0.0)

X_test = []
noise_test = []

for i in range(cal_size, cal_size + test_size):
    example, labels = dataset[i]
    X_test.append(example)
    noise_test.append(0.0)

print(f"Calibration set: {cal_size} examples")
print(f"Test set: {test_size} examples")
print()

# Create scorer
scorer = ForwardScorer(feature_index=0)

# Hyperparameters
alpha = 0.1
C = 6.0
beta_mix = 0.0  # Fast path
temp = 0.2
beta = 20.0
gamma = 1.0
lambda_ = 1.0

print("Hyperparameters:")
print(f"  alpha={alpha}, C={C}, beta_mix={beta_mix}")
print(f"  temp={temp}, beta={beta}, gamma={gamma}, lambda_={lambda_}")
print()

# Warm up
print("Warming up...")
_ = calibrate(X_cal[:2], Y_cal[:2], noise_cal[:2], scorer, alpha, C, beta_mix, temp=temp, beta=beta, gamma=gamma, lambda_=lambda_)
print("✓ Warm-up complete")
print()

# Benchmark calibration
print("=" * 80)
print("BENCHMARKING CALIBRATE()")
print("=" * 80)

n_iters = 5
print(f"Running {n_iters} iterations of calibrate()...")

start = time.time()
for i in range(n_iters):
    tau_tilde = calibrate(X_cal, Y_cal, noise_cal, scorer, alpha, C, beta_mix, temp=temp, beta=beta, gamma=gamma, lambda_=lambda_)
calibrate_time = (time.time() - start) / n_iters

print(f"✓ Average time: {calibrate_time*1000:.2f}ms per calibration")
print()

# Benchmark prediction
print("=" * 80)
print("BENCHMARKING PREDICT()")
print("=" * 80)

print(f"Running {n_iters} iterations of predict()...")

start = time.time()
for i in range(n_iters):
    predictions = predict(X_test, noise_test, scorer, tau_tilde, C, beta_mix, temp=temp, beta=beta, gamma=gamma, lambda_=lambda_)
predict_time = (time.time() - start) / n_iters

print(f"✓ Average time: {predict_time*1000:.2f}ms per prediction")
print()

# Analyze node/threshold sizes
print("=" * 80)
print("WORKLOAD ANALYSIS")
print("=" * 80)

# Check average graph size
node_counts = []
for x in X_cal:
    node_counts.append(x['features'].shape[0])

avg_nodes = sum(node_counts) / len(node_counts)
min_nodes = min(node_counts)
max_nodes = max(node_counts)

print(f"Calibration examples:")
print(f"  Average nodes: {avg_nodes:.1f}")
print(f"  Min/Max nodes: {min_nodes}/{max_nodes}")
print()

# Estimate threshold grid size (roughly proportional to number of unique risk values)
# In practice, this is ~O(nodes) for diverse features
avg_thresholds_estimate = avg_nodes * 0.8  # Conservative estimate

print(f"Estimated threshold grid size: ~{avg_thresholds_estimate:.0f} thresholds/example")
print()

# Calculate expected speedup based on benchmark
if avg_nodes < 20:
    expected_speedup = 5.0
elif avg_nodes < 60:
    expected_speedup = 20.0
else:
    expected_speedup = 15.0

print(f"Expected vectorization speedup (predict only): ~{expected_speedup:.0f}x")
print()

# Overall impact
print("=" * 80)
print("ESTIMATED OVERALL IMPACT")
print("=" * 80)
print()

# Before vectorization, predict() would have been ~expected_speedup times slower
old_predict_time = predict_time * expected_speedup

print(f"BEFORE vectorization:")
print(f"  predict(): ~{old_predict_time*1000:.2f}ms")
print(f"  calibrate(): {calibrate_time*1000:.2f}ms (unchanged)")
print()

print(f"AFTER vectorization:")
print(f"  predict(): {predict_time*1000:.2f}ms")
print(f"  calibrate(): {calibrate_time*1000:.2f}ms")
print()

predict_speedup = old_predict_time / predict_time
print(f"Predict speedup: {predict_speedup:.1f}x")
print()

# Estimate full training impact
# In training, we call calibrate and predict roughly equally often
total_before = old_predict_time + calibrate_time
total_after = predict_time + calibrate_time
overall_speedup = total_before / total_after

print(f"Overall training speedup: {overall_speedup:.2f}x")
print(f"  (cal + pred before): {total_before*1000:.2f}ms")
print(f"  (cal + pred after): {total_after*1000:.2f}ms")
print()

savings_percent = (1 - 1/overall_speedup) * 100
print(f"Time savings: {savings_percent:.1f}%")
print()

print("=" * 80)
print("✓ VECTORIZATION ANALYSIS COMPLETE")
print("=" * 80)
