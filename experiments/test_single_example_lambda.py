"""
Test Lambda Values on a Single Example

Use the example we found earlier with mixed labels (different frequency vs manual annotations)
to test if higher lambda values can prevent coverage collapse at alpha=0.01.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import torch
import torch.nn as nn
import torch.optim as optim
from src.differentiable_conformal_factuality import calibrate, predict
from src.models import LogisticClaimScorer
from src.debugger import FactualityDebugger

# Load the mixed label example
with open('data/mixed_label_indices.txt', 'r') as f:
    mixed_indices = [int(line.strip()) for line in f if line.strip()]

print(f"Found {len(mixed_indices)} mixed label examples")

# Load MATH dataset
with open('data/MATH_generated_annotations.json', 'r') as f:
    dataset = json.load(f)

data = dataset['data']

# Use first mixed label example
example_idx = mixed_indices[0]
example = data[example_idx]

print(f"\n{'='*80}")
print(f"Using example {example_idx}")
print(f"{'='*80}\n")

# Extract features and labels
def extract_features_labels(ex):
    """Extract frequency-score features and manual labels."""
    import networkx as nx
    import numpy as np

    claims = ex['claims']

    # Features: frequency-score for each claim
    features = [claim['frequency-score'] for claim in claims]

    # Labels: manual annotations (0 or 1)
    labels = [claim.get('label', 0) for claim in claims]

    # Graph structure - convert to parent→child
    adj_child_to_parent = np.array(ex['dep_graph'])
    adj = adj_child_to_parent.T  # parent→child

    # Compute ancestors matrix using NetworkX (same as Reasoning_Graph_Dataset)
    n = len(claims)
    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)

    ancestor_matrix = np.zeros((n, n), dtype=int)
    for j in G.nodes():
        for i in nx.ancestors(G, j):
            ancestor_matrix[i, j] = 1

    ancestors = torch.tensor(ancestor_matrix, dtype=torch.bool)

    return features, labels, torch.tensor(adj, dtype=torch.float32), ancestors

features, labels, adj, ancestors = extract_features_labels(example)

print(f"Number of claims: {len(features)}")
print(f"Features (frequency-score): {features}")
print(f"Labels (manual): {labels}")
print(f"True claims: {sum(labels)}/{len(labels)}")
print()

# Prepare data in format expected by our functions
def make_example_dict(features, adj, ancestors):
    """Create example dict for calibration/prediction."""
    return {
        'features': torch.tensor(features, dtype=torch.float32).unsqueeze(1),  # [n, 1]
        'adj': torch.tensor(adj, dtype=torch.float32),
        'ancestors': ancestors
    }

X = make_example_dict(features, adj, ancestors)
Y = torch.tensor(labels, dtype=torch.float32)

# Create scorer
input_dim = 1  # frequency-score only
scorer = LogisticClaimScorer(input_dim)

# Initialize with some learned weights (simulate training)
# We'll actually train it on this single example
print("Training scorer on this example...")
optimizer = optim.Adam(scorer.parameters(), lr=0.01)

# Simple training loop
for epoch in range(50):
    optimizer.zero_grad()

    # Get scores
    scores = scorer.forward(X['features'])

    # Simple loss: binary cross-entropy on scores vs labels
    # We want scores to be low for true claims (low risk)
    loss = nn.BCEWithLogitsLoss()(scores.squeeze(), Y)

    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss = {loss.item():.4f}")

print(f"\nTrained scores:")
with torch.no_grad():
    trained_scores = scorer.forward(X['features']).squeeze()
    for i, (score, label) in enumerate(zip(trained_scores, labels)):
        status = "✓ TRUE" if label == 1 else "✗ FALSE"
        print(f"  Claim {i}: score = {score.item():.4f} ({status})")

print()

# Now test different lambda values
alpha = 0.01
noise = 0.5  # Fixed noise value

lambda_values = [0.8, 1.0, 2.0, 5.0, 10.0, 20.0]

print(f"\n{'='*80}")
print(f"TESTING LAMBDA VALUES (α = {alpha})")
print(f"{'='*80}\n")

for lambda_ in lambda_values:
    print(f"\n{'─'*80}")
    print(f"λ = {lambda_}")
    print(f"{'─'*80}\n")

    # Create debugger for this run
    debugger = FactualityDebugger(enabled=True)

    try:
        # Calibrate with this lambda
        tau = calibrate(
            [X], [Y], [noise], scorer, alpha,
            C=6.0,
            beta_mix=0.5,
            margin=1000.0,
            temp=0.1,
            beta=1.0,
            gamma=1.0,
            lambda_=lambda_,
            violation_mode='exponential',
            squash_temp=0.8,
            regularization_strength=1e-4,
            debugger=debugger
        )

        print(f"\n{'─'*40}")
        print(f"Calibrated threshold: τ = {tau.item():.4f}")
        print(f"{'─'*40}\n")

        # Predict on same example
        probs = predict(
            [X], [noise], scorer, tau,
            C=6.0,
            beta_mix=0.5,
            margin=1000.0,
            temp=0.1,
            beta=1.0,
            gamma=1.0,
            debugger=debugger
        )

        # Analyze results
        prob_tensor = probs[0]

        print(f"\n{'─'*40}")
        print(f"Prediction Results:")
        print(f"{'─'*40}")

        for i, (p, label) in enumerate(zip(prob_tensor, labels)):
            status = "✓ TRUE" if label == 1 else "✗ FALSE"
            print(f"  Claim {i}: p(keep) = {p.item():.4f} ({status})")

        # Metrics
        total_retained = prob_tensor.sum().item()
        true_retained = (prob_tensor * Y).sum().item()
        coverage = 1.0 if total_retained > 0.5 else 0.0

        print(f"\nMetrics:")
        print(f"  Total retained: {total_retained:.2f} / {len(labels)}")
        print(f"  True retained: {true_retained:.2f} / {sum(labels)}")
        print(f"  Coverage: {coverage:.2f}")

        # Check if collapsed
        if prob_tensor.max().item() < 0.1:
            print(f"\n  ❌ COLLAPSED: All probabilities near zero!")
        else:
            print(f"\n  ✅ WORKING: Non-zero retention!")
            print(f"     Best lambda so far: {lambda_}")

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*80}")
print("DONE")
print(f"{'='*80}\n")
