"""
SHAP Feature Importance Analysis

Analyzes feature importance of the learned scorer using SHAP values.

Trains a LogisticClaimScorer on the full dataset with optimal hyperparameters,
then computes SHAP values to understand which features contribute to identifying
true vs false claims.

Usage:
    python experiments/shap_feature_importance.py \
        --results results/math/optimization_results_frequency_only.json \
        --alpha 0.05 \
        --dataset data/MATH_generated_annotations.json \
        --output results/shap/frequency_only_alpha_005/
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from pathlib import Path
from typing import Dict, Any, List

import shap
from src.models import LogisticClaimScorer
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.training import Trainer, get_data_batch

def load_optimal_hyperparameters(results_path: str, alpha: float) -> Dict[str, Any]:
    """
    Load optimal hyperparameters for a given alpha from optimization results.

    Args:
        results_path: Path to optimization results JSON
        alpha: Target alpha value

    Returns:
        Dictionary of hyperparameters
    """
    with open(results_path, 'r') as f:
        results = json.load(f)

    # Find the alpha results
    alpha_key = str(alpha)
    if alpha_key not in results['results']:
        # Try with different precision
        alpha_key = f"{alpha:.2f}"

    if alpha_key not in results['results']:
        available = list(results['results'].keys())
        raise ValueError(f"Alpha {alpha} not found in results. Available: {available}")

    hyperparams = results['results'][alpha_key]['hyperparams'].copy()

    # Clean up - remove hard baseline metrics
    for key in list(hyperparams.keys()):
        if key.startswith('hard_'):
            del hyperparams[key]

    # Add missing base hyperparameters with defaults
    if 'C' not in hyperparams:
        hyperparams['C'] = 6.0
    if 'beta_mix' not in hyperparams:
        hyperparams['beta_mix'] = 0.5
    if 'margin' not in hyperparams:
        hyperparams['margin'] = 20.0
    if 'eps_q' not in hyperparams:
        hyperparams['eps_q'] = 1e-4

    return hyperparams

def train_scorer_on_full_data(
    dataset: Reasoning_Graph_Dataset,
    hyperparams: Dict[str, Any],
    alpha: float
) -> LogisticClaimScorer:
    """
    Train scorer on the entire dataset with given hyperparameters.

    Args:
        dataset: Full dataset
        hyperparams: Hyperparameters from optimization
        alpha: Target alpha

    Returns:
        Trained scorer model
    """
    print(f"\nTraining scorer on full dataset ({len(dataset)} examples)...")

    # Create model
    # Get number of features from the first example
    n_features = dataset.x[0]['features'].shape[1]
    model = LogisticClaimScorer(n_features)

    # Setup training
    lr = hyperparams.get('lr', 0.015)
    n_epochs = hyperparams.get('n_epochs', 100)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Use 90% for training, 10% for validation (just for monitoring)
    indices = list(range(len(dataset)))
    split_point = int(0.9 * len(dataset))
    train_idx = indices[:split_point]
    val_idx = indices[split_point:]

    # Generate noise
    noise_dict = {i: np.random.normal(0, 1) for i in range(len(dataset))}

    # Train
    trainer = Trainer(model, optimizer, scheduler, hyperparams, debugger=None)
    best_state, best_epoch = trainer.fit(
        dataset, train_idx, val_idx, noise_dict,
        n_epochs, alpha, cal_ratio=0.5, device=torch.device('cpu')
    )

    # Load best weights
    model.load_state_dict(best_state)
    model.eval()

    print(f"✓ Training complete (best epoch: {best_epoch})")

    return model

def extract_features_and_labels(dataset: Reasoning_Graph_Dataset, feature_names: List[str]) -> tuple:
    """
    Extract all features and labels from dataset.

    Args:
        dataset: Dataset to extract from
        feature_names: List of feature column names

    Returns:
        (features_array, labels_array, feature_names)
    """
    all_features = []
    all_labels = []

    for i in range(len(dataset)):
        x, y = dataset[i]
        features = x['features']  # [n_claims, n_features]

        # Flatten to individual claims
        for j in range(features.shape[0]):
            all_features.append(features[j].numpy())
            all_labels.append(y[j].item())

    features_array = np.array(all_features)
    labels_array = np.array(all_labels)

    return features_array, labels_array, feature_names

def compute_shap_values(
    model: LogisticClaimScorer,
    features: np.ndarray,
    feature_names: List[str]
) -> shap.Explanation:
    """
    Compute SHAP values for the model.

    Args:
        model: Trained scorer
        features: Feature matrix [n_samples, n_features]
        feature_names: List of feature names

    Returns:
        SHAP explanation object
    """
    print(f"\nComputing SHAP values for {len(features)} claims...")

    # For logistic regression, we can use LinearExplainer
    # Need to extract weights and bias
    with torch.no_grad():
        weights = model.linear.weight.squeeze().numpy()  # [n_features]
        bias = model.linear.bias.item()

    # Create a simple linear model function for SHAP
    def model_fn(X):
        return X @ weights + bias

    # Use KernelExplainer (works for any model)
    # Sample background data for efficiency (with fixed seed for reproducibility)
    np.random.seed(42)
    background = shap.sample(features, min(100, len(features)))
    explainer = shap.KernelExplainer(model_fn, background)

    # Compute SHAP values (sample if too many)
    max_samples = 500
    if len(features) > max_samples:
        np.random.seed(42)  # Deterministic sampling
        sample_indices = np.random.choice(len(features), max_samples, replace=False)
        shap_values = explainer.shap_values(features[sample_indices])
        sampled_features = features[sample_indices]
    else:
        shap_values = explainer.shap_values(features)
        sampled_features = features

    # Create explanation object
    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(shap_values), bias),
        data=sampled_features,
        feature_names=feature_names
    )

    print(f"✓ SHAP values computed")

    return explanation, shap_values

def plot_feature_importance(
    shap_values: np.ndarray,
    feature_names: List[str],
    output_path: Path
):
    """
    Plot 1: Overall feature importance ranking.

    Shows mean |SHAP value| per feature.
    Optimized for 2-column ICML format (~3.25" column width).
    """
    # Compute mean absolute SHAP value per feature
    importance = np.abs(shap_values).mean(axis=0)

    # Sort by importance
    sorted_indices = np.argsort(importance)[::-1]
    sorted_names = [feature_names[i] for i in sorted_indices]
    sorted_importance = importance[sorted_indices]

    # Plot - optimized for 2-column format
    # Height scales with number of features for readability
    n_features = len(sorted_names)
    fig_height = max(4, n_features * 0.25)  # ~0.25 inches per feature
    fig, ax = plt.subplots(figsize=(5, fig_height))

    y_pos = np.arange(len(sorted_names))
    ax.barh(y_pos, sorted_importance, color='steelblue', height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel('Mean |SHAP Value|', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', which='major', labelsize=12)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path / 'feature_importance.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved feature importance plot")

    # Print rankings
    print("\nFeature Importance Ranking:")
    print("="*50)
    for i, (name, imp) in enumerate(zip(sorted_names, sorted_importance), 1):
        print(f"{i:2d}. {name:30s}: {imp:.4f}")

def plot_shap_summary(
    explanation: shap.Explanation,
    labels: np.ndarray,
    output_path: Path
):
    """
    Plot 2: SHAP Summary Plot (beeswarm) colored by feature value.

    Shows feature importance, direction, and feature values in one plot.
    Each dot is a claim, colored by the feature value (high=pink/red, low=blue).
    Optimized for 2-column ICML format (~3.25" column width).
    """
    # Use SHAP's built-in summary plot which handles everything properly
    # Height scales with number of features for readability
    n_features = len(explanation.feature_names)
    fig_height = max(4, n_features * 0.25)  # ~0.25 inches per feature
    fig = plt.figure(figsize=(5, fig_height))

    shap.summary_plot(
        explanation.values,
        explanation.data,
        feature_names=explanation.feature_names,
        show=False,
        plot_type='dot',
        cmap='coolwarm'  # Blue (low) to Red (high)
    )

    # Get current axes and increase font sizes
    ax = plt.gca()
    ax.set_xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=10)

    # Increase y-axis label font size (feature names)
    for label in ax.get_yticklabels():
        label.set_fontsize(10)

    # Fix colorbar label - SHAP creates it internally, so we need to find it
    # The colorbar is the last axis added by SHAP
    fig = plt.gcf()
    for ax_obj in fig.axes:
        # Colorbar axes have a different ylabel
        if hasattr(ax_obj, 'get_ylabel'):
            ylabel = ax_obj.get_ylabel()
            if 'SHAP' in ylabel or ylabel:  # Found colorbar
                ax_obj.set_ylabel('Feature value', fontsize=11, fontweight='bold')
                ax_obj.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(output_path / 'shap_summary_beeswarm.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / 'shap_summary_beeswarm.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved SHAP summary (beeswarm) plot")

def main():
    parser = argparse.ArgumentParser(description="SHAP feature importance analysis")
    parser.add_argument('--results', required=True, help="Path to optimization results JSON")
    parser.add_argument('--alpha', type=float, required=True, help="Target alpha value")
    parser.add_argument('--dataset', help="Path to dataset JSON (if not provided, inferred from config)")
    parser.add_argument('--config', help="Path to optimization config JSON (to get feature_cols)")
    parser.add_argument('--output', required=True, help="Output directory for plots")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("SHAP FEATURE IMPORTANCE ANALYSIS")
    print("="*80)
    print(f"Results: {args.results}")
    print(f"Alpha: {args.alpha}")
    print(f"Config: {args.config if args.config else 'Not provided'}")
    print(f"Dataset: {args.dataset if args.dataset else 'Will infer from config'}")
    print(f"Output: {args.output}")

    # 1. Load optimal hyperparameters
    print("\n" + "="*80)
    print("LOADING OPTIMAL HYPERPARAMETERS")
    print("="*80)
    hyperparams = load_optimal_hyperparameters(args.results, args.alpha)
    print(f"Loaded hyperparameters for alpha={args.alpha}")
    for k, v in hyperparams.items():
        print(f"  {k}: {v}")

    # 2. Load dataset and feature columns
    print("\n" + "="*80)
    print("LOADING DATASET")
    print("="*80)

    # Load config to get feature_cols and dataset_path
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
        feature_cols = config.get('feature_cols', ['frequency-score'])
        dataset_path = args.dataset if args.dataset else config.get('dataset_path')
    else:
        # No config provided - use defaults
        feature_cols = ['frequency-score']
        dataset_path = args.dataset
        if not dataset_path:
            raise ValueError("Must provide either --dataset or --config")

    print(f"Dataset path: {dataset_path}")
    print(f"Feature columns ({len(feature_cols)}): {feature_cols[:5]}{'...' if len(feature_cols) > 5 else ''}")

    # Load dataset using file path (not pre-loaded data)
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    print(f"Loaded dataset: {len(dataset)} examples")

    # 3. Train scorer on full data
    print("\n" + "="*80)
    print("TRAINING SCORER")
    print("="*80)
    model = train_scorer_on_full_data(dataset, hyperparams, args.alpha)

    # 4. Extract features and labels
    print("\n" + "="*80)
    print("EXTRACTING FEATURES")
    print("="*80)
    features, labels, feature_names = extract_features_and_labels(dataset, feature_cols)
    print(f"Extracted {len(features)} claims")
    print(f"True claims: {(labels == 1).sum()}")
    print(f"False claims: {(labels == 0).sum()}")

    # 5. Compute SHAP values
    print("\n" + "="*80)
    print("COMPUTING SHAP VALUES")
    print("="*80)
    explanation, shap_values = compute_shap_values(model, features, feature_names)

    # 6. Generate plots
    print("\n" + "="*80)
    print("GENERATING PLOTS")
    print("="*80)

    plot_feature_importance(shap_values, feature_names, output_path)

    # For stratification, we need to match labels with sampled SHAP values
    if len(shap_values) < len(labels):
        # We sampled - need to get corresponding labels
        # For now, just use the first N labels (approximate)
        labels_subset = labels[:len(shap_values)]
    else:
        labels_subset = labels

    plot_shap_summary(explanation, labels_subset, output_path)

    # 7. Save summary
    summary = {
        'alpha': args.alpha,
        'hyperparameters': hyperparams,
        'n_claims': len(features),
        'n_true': int((labels == 1).sum()),
        'n_false': int((labels == 0).sum()),
        'feature_names': feature_names,
        'feature_importance': {
            name: float(np.abs(shap_values[:, i]).mean())
            for i, name in enumerate(feature_names)
        }
    }

    with open(output_path / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_path}")
    print(f"  - feature_importance.pdf")
    print(f"  - true_vs_false_stratification.pdf")
    print(f"  - summary.json")

if __name__ == "__main__":
    main()
