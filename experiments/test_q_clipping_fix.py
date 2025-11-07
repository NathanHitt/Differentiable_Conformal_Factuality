"""
Test if q-clipping fix improves training at low alpha.

Trains a model at alpha=0.03 with optimal hyperparameters for 150 epochs,
then evaluates using the hard pipeline to measure actual performance.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer, HardEvaluator

# Load dataset
dataset_path = 'data/MATH_generated_annotations_with_nx_features.json'
config_path = 'config/optimization/hyperparam_search_math_all_graph.json'

print("Loading dataset...")
with open(config_path, 'r') as f:
    config = json.load(f)

feature_cols = config.get('feature_cols', [])
dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
print(f"✓ Loaded {len(dataset)} examples")

# Load optimal hyperparameters for alpha=0.03
results_path = 'results/math/optimization_results_all_graph.json'
with open(results_path, 'r') as f:
    opt_results = json.load(f)

alpha = 0.03
hp = opt_results['results']['0.03']['hyperparams'].copy()

# Add defaults
hp.setdefault('C', 6.0)
hp.setdefault('beta_mix', 0.0)
hp.setdefault('margin', 20.0)
hp.setdefault('cal_ratio', 0.5)

print(f"\nTesting alpha={alpha}")
print(f"Hyperparameters:")
print(f"  temp={hp['temp']}, beta={hp['beta']}, gamma={hp['gamma']}")
print(f"  lambda={hp['lambda_']}, violation_mode={hp['violation_mode']}")
print(f"  lr={hp['lr']}")

# Setup
torch.manual_seed(42)
np.random.seed(42)

sample_x, sample_y = dataset[0]
input_dim = sample_x['features'].shape[1]

# Split data
n = len(dataset)
indices = np.arange(n)
np.random.shuffle(indices)

n_train = int(0.6 * n)
n_val = int(0.2 * n)

train_idx = indices[:n_train].tolist()
val_idx = indices[n_train:n_train+n_val].tolist()
test_idx = indices[n_train+n_val:].tolist()

noise_dict = {i: np.random.uniform(-1, 1) for i in range(n)}

# Create model and trainer
print(f"\nTraining model for 150 epochs...")
model = LogisticClaimScorer(input_dim=input_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
trainer = Trainer(model, optimizer, scheduler, hp)

device = torch.device('cpu')

# Train
best_state, best_metrics = trainer.fit(
    dataset, train_idx, val_idx, noise_dict,
    n_epochs=150, alpha=alpha, cal_ratio=hp['cal_ratio'],
    device=device, patience=20
)

if best_state is not None:
    model.load_state_dict(best_state)
    print(f"✓ Training completed")
    print(f"  Best validation loss: {best_metrics:.4f}")
else:
    print("✗ Training failed (no best state)")
    sys.exit(1)

# Evaluate using 20-fold cross-validation
print(f"\nEvaluating with 20-fold cross-validation...")

n_folds = 20
all_learned_coverage = []
all_learned_retention = []
all_learned_precision = []
all_baseline_coverage = []
all_baseline_retention = []
all_baseline_precision = []

# Use all available data (train + val + test) for CV
all_indices = train_idx + val_idx + test_idx
n_total = len(all_indices)
fold_size = n_total // n_folds

for fold in range(n_folds):
    print(f"  Fold {fold+1}/{n_folds}...", end='\r')

    # Create fold split
    test_start = fold * fold_size
    test_end = (fold + 1) * fold_size if fold < n_folds - 1 else n_total

    fold_test_idx = all_indices[test_start:test_end]
    fold_cal_idx = all_indices[:test_start] + all_indices[test_end:]

    # Re-train model for this fold
    fold_model = LogisticClaimScorer(input_dim=input_dim)
    fold_optimizer = torch.optim.Adam(fold_model.parameters(), lr=hp['lr'])
    fold_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(fold_optimizer, mode='max', factor=0.5, patience=5)
    fold_trainer = Trainer(fold_model, fold_optimizer, fold_scheduler, hp)

    # Use 80% of cal for training, 20% for validation
    fold_n_train = int(0.8 * len(fold_cal_idx))
    fold_train_idx = fold_cal_idx[:fold_n_train]
    fold_val_idx = fold_cal_idx[fold_n_train:]

    fold_best_state, _ = fold_trainer.fit(
        dataset, fold_train_idx, fold_val_idx, noise_dict,
        n_epochs=150, alpha=alpha, cal_ratio=hp['cal_ratio'],
        device=device, patience=20
    )

    if fold_best_state is not None:
        fold_model.load_state_dict(fold_best_state)

    # Evaluate learned model on this fold
    evaluator = HardEvaluator(dataset, noise_dict, hp.get('beta_mix', 0.0))

    learned_metrics = evaluator.evaluate(
        fold_val_idx,
        fold_test_idx,
        alpha,
        model=fold_model,
        score_type="frequency-score",
        n_trials=1
    )

    # Evaluate baseline on this fold
    baseline_metrics = evaluator.evaluate(
        fold_val_idx,
        fold_test_idx,
        alpha,
        model=None,
        score_type="frequency-score",
        n_trials=1
    )

    all_learned_coverage.append(learned_metrics['hard_coverage'])
    all_learned_retention.append(learned_metrics['hard_avg_claims_retained'])
    all_learned_precision.append(learned_metrics['hard_precision'])

    all_baseline_coverage.append(baseline_metrics['hard_coverage'])
    all_baseline_retention.append(baseline_metrics['hard_avg_claims_retained'])
    all_baseline_precision.append(baseline_metrics['hard_precision'])

print(f"  ✓ Completed {n_folds} folds")

# Compute statistics
learned_coverage_mean = np.mean(all_learned_coverage)
learned_retention_mean = np.mean(all_learned_retention)
learned_precision_mean = np.mean(all_learned_precision)

baseline_coverage_mean = np.mean(all_baseline_coverage)
baseline_retention_mean = np.mean(all_baseline_retention)
baseline_precision_mean = np.mean(all_baseline_precision)

print(f"\nLEARNED MODEL (mean ± std over {n_folds} folds):")
print(f"  Coverage: {learned_coverage_mean:.4f} ± {np.std(all_learned_coverage):.4f}")
print(f"  Avg claims retained: {learned_retention_mean:.4f} ± {np.std(all_learned_retention):.4f}")
print(f"  Precision: {learned_precision_mean:.4f} ± {np.std(all_learned_precision):.4f}")

print(f"\nBASELINE (mean ± std over {n_folds} folds):")
print(f"  Coverage: {baseline_coverage_mean:.4f} ± {np.std(all_baseline_coverage):.4f}")
print(f"  Avg claims retained: {baseline_retention_mean:.4f} ± {np.std(all_baseline_retention):.4f}")
print(f"  Precision: {baseline_precision_mean:.4f} ± {np.std(all_baseline_precision):.4f}")

hard_metrics = {
    'hard_coverage': learned_coverage_mean,
    'hard_avg_claims_retained': learned_retention_mean,
    'hard_precision': learned_precision_mean
}

baseline_metrics = {
    'hard_coverage': baseline_coverage_mean,
    'hard_avg_claims_retained': baseline_retention_mean,
    'hard_precision': baseline_precision_mean
}

# Save results
output = {
    'alpha': alpha,
    'hyperparameters': hp,
    'learned': hard_metrics,
    'baseline': baseline_metrics,
    'improvement': {
        'coverage': hard_metrics['hard_coverage'] - baseline_metrics['hard_coverage'],
        'avg_claims_retained': hard_metrics['hard_avg_claims_retained'] - baseline_metrics['hard_avg_claims_retained'],
        'precision': hard_metrics['hard_precision'] - baseline_metrics['hard_precision']
    }
}

output_path = 'results/q_clipping_test_results.json'
with open(output_path, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Results saved to {output_path}")

print(f"\nIMPROVEMENT OVER BASELINE:")
print(f"  Coverage: {output['improvement']['coverage']:+.4f}")
print(f"  Avg claims retained: {output['improvement']['avg_claims_retained']:+.4f}")
print(f"  Precision: {output['improvement']['precision']:+.4f}")

if hard_metrics['hard_avg_claims_retained'] > 0.5:
    print(f"\n✓ SUCCESS: Model retains {hard_metrics['hard_avg_claims_retained']:.2f} claims (> 0.5)")
else:
    print(f"\n✗ COLLAPSE: Model only retains {hard_metrics['hard_avg_claims_retained']:.2f} claims")
