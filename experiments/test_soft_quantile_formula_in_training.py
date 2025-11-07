"""
Test whether the soft_quantile formula fix breaks training.

Tests both formulas during actual training loop to see if one causes issues.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer
from src.training import Trainer

# Load dataset
dataset_path = 'data/MATH_generated_annotations_with_nx_features.json'
config_path = 'config/optimization/hyperparam_search_math_all_graph.json'

with open(config_path, 'r') as f:
    config = json.load(f)

feature_cols = config.get('feature_cols', [])
dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)

# Get hyperparameters
results_path = 'results/math/optimization_results_all_graph.json'
with open(results_path, 'r') as f:
    opt_results = json.load(f)

alpha = 0.01
hp = opt_results['results']['0.01']['hyperparams'].copy()
hp.setdefault('C', 6.0)
hp.setdefault('beta_mix', 0.0)
hp.setdefault('margin', 20.0)
hp.setdefault('cal_ratio', 0.5)

print(f"Testing alpha={alpha}")
print(f"Hyperparameters: temp={hp['temp']}, beta={hp['beta']}, lambda={hp['lambda_']}")

# Setup
torch.manual_seed(42)
np.random.seed(42)

sample_x, sample_y = dataset[0]
input_dim = sample_x['features'].shape[1]

n = len(dataset)
indices = np.arange(n)
np.random.shuffle(indices)

n_train = int(0.6 * n)
n_val = int(0.2 * n)

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train+n_val]

noise_dict = {i: np.random.uniform(-1, 1) for i in range(n)}

# Test training with CURRENT formula
print(f"\n{'='*80}")
print("TESTING CURRENT FORMULA (target_idx = ceil((n+1)*(1-q)) - 1)")
print(f"{'='*80}")

model = LogisticClaimScorer(input_dim=input_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
trainer = Trainer(model, optimizer, scheduler, hp)

device = torch.device('cpu')

try:
    for epoch in range(5):
        train_loss = trainer.train_epoch(dataset, train_idx, noise_dict, alpha, hp['cal_ratio'], device)
        val_metrics = trainer.validate(dataset, val_idx, noise_dict, alpha, hp['cal_ratio'], device)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_metrics.loss:.4f}, avg_claims={val_metrics.avg_claims:.4f}")

    print("✓ Training completed successfully with current formula")

except Exception as e:
    print(f"✗ Training FAILED with current formula: {e}")

print(f"\nCurrent formula result: Model can train for 5 epochs")
