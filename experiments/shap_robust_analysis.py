"""
Robust SHAP Feature Importance Analysis

Averages SHAP values across:
1. Multiple alphas (0.04-0.1) - shows robustness across coverage levels
2. Multiple train/val splits - shows robustness across data splits

Produces:
- Mean SHAP values with error bars
- Beeswarm plot with confidence intervals
"""

import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, List, Tuple
import matplotlib.pyplot as plt
import shap
from tqdm import tqdm

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.models import LogisticClaimScorer


def load_optimal_hyperparameters(results_path: str, alpha: float) -> Dict[str, Any]:
    """Load optimal hyperparameters for a given alpha."""
    with open(results_path, 'r') as f:
        results = json.load(f)

    # Find the alpha key
    alpha_key = None
    for key in results['results'].keys():
        if abs(float(key) - alpha) < 1e-6:
            alpha_key = key
            break

    if alpha_key is None:
        raise ValueError(f"Alpha {alpha} not found in results")

    hyperparams = results['results'][alpha_key]['hyperparams'].copy()

    # Add missing base hyperparameters with defaults
    if 'C' not in hyperparams:
        hyperparams['C'] = 6.0
    if 'beta_mix' not in hyperparams:
        hyperparams['beta_mix'] = 0.5
    if 'margin' not in hyperparams:
        hyperparams['margin'] = 1000.0
    if 'eps_q' not in hyperparams:
        hyperparams['eps_q'] = 0.0001

    return hyperparams


def train_scorer_single_split(
    dataset: Reasoning_Graph_Dataset,
    hyperparams: Dict[str, Any],
    alpha: float,
    seed: int
) -> nn.Module:
    """
    Train scorer on a single train/val split.

    Args:
        dataset: Full dataset
        hyperparams: Model hyperparameters
        alpha: Target alpha
        seed: Random seed for split

    Returns:
        Trained model
    """
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create train/val split (80/20)
    n = len(dataset)
    indices = np.random.permutation(n)
    train_size = int(0.8 * n)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    # Create subset datasets
    from torch.utils.data import Subset
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    # Extract input dimension
    x_sample, _ = dataset[0]
    input_dim = x_sample['features'].shape[1]

    # Create model
    model = LogisticClaimScorer(input_dim)

    # Training parameters
    lr = hyperparams.get('lr', 0.01)
    C = hyperparams.get('C', 6.0)
    epochs = 100

    # Simple training loop (similar to your training.py)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    best_loss = float('inf')
    best_state = None
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        total_loss = 0.0

        for batch in train_dataset:
            if isinstance(batch, tuple):
                x, y = batch
            else:
                x, y = dataset[batch]

            features = x['features']  # [n_claims, n_features]
            labels = y  # [n_claims]

            # Forward pass
            logits = model(features).view(-1)  # [n_claims] - use view instead of squeeze
            loss = criterion(logits, labels.float())

            # L2 regularization
            l2_reg = sum(p.pow(2).sum() for p in model.parameters())
            loss = loss + (1.0 / (2.0 * C)) * l2_reg

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dataset:
                if isinstance(batch, tuple):
                    x, y = batch
                else:
                    x, y = dataset[batch]

                features = x['features']
                labels = y
                logits = model(features).view(-1)
                loss = criterion(logits, labels.float())
                val_loss += loss.item()

        val_loss /= len(val_dataset)
        model.train()

        # Early stopping
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Load best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model


def extract_features_and_labels(dataset: Reasoning_Graph_Dataset, feature_names: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract all features and labels from dataset."""
    all_features = []
    all_labels = []

    for i in range(len(dataset)):
        x, y = dataset[i]
        features = x['features']  # [n_claims, n_features]
        labels = y  # [n_claims]

        all_features.append(features.numpy())
        all_labels.append(labels.numpy())

    features = np.vstack(all_features)  # [total_claims, n_features]
    labels = np.concatenate(all_labels)  # [total_claims]

    return features, labels, feature_names


def compute_shap_values_for_model(
    model: nn.Module,
    features: np.ndarray,
    feature_names: List[str],
    seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute SHAP values for a single model.

    Returns:
        (shap_values, feature_values): Both [n_samples, n_features]
    """
    # Set seed for reproducibility
    np.random.seed(seed)

    # Extract weights and bias
    with torch.no_grad():
        weights = model.linear.weight.squeeze().numpy()  # [n_features]
        bias = model.linear.bias.item()

    # Create linear model function
    def model_fn(X):
        return X @ weights + bias

    # Sample background data for efficiency
    background = shap.sample(features, min(100, len(features)))
    explainer = shap.KernelExplainer(model_fn, background)

    # Compute SHAP values (sample if too many)
    max_samples = 500
    if len(features) > max_samples:
        sample_indices = np.random.choice(len(features), max_samples, replace=False)
        shap_values = explainer.shap_values(features[sample_indices])
        sampled_features = features[sample_indices]
    else:
        shap_values = explainer.shap_values(features)
        sampled_features = features

    return shap_values, sampled_features


def aggregate_shap_across_splits_and_alphas(
    results_path: str,
    config_path: str,
    dataset_path: str,
    alphas: List[float],
    n_splits: int,
    output_path: Path
):
    """
    Main aggregation function.

    For each alpha:
        For each split:
            Train model
            Compute SHAP values

    Aggregate all SHAP values and compute mean + std.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("ROBUST SHAP ANALYSIS")
    print("="*80)
    print(f"Alphas: {alphas}")
    print(f"Splits per alpha: {n_splits}")
    print(f"Total models: {len(alphas) * n_splits}")
    print(f"Dataset: {dataset_path}")
    print(f"Output: {output_path}")
    print()

    # Load config to get feature columns
    with open(config_path, 'r') as f:
        config = json.load(f)
    feature_cols = config.get('feature_cols', [])

    # Load dataset
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    print(f"Loaded dataset: {len(dataset)} examples\n")

    # Extract features once (same across all models)
    features, labels, feature_names = extract_features_and_labels(dataset, feature_cols)
    print(f"Total claims: {len(features)}")
    print(f"Features: {len(feature_names)}\n")

    # Storage for all SHAP values and feature values
    all_shap_values = []  # List of [n_samples, n_features]
    all_feature_values = []  # List of [n_samples, n_features]

    # Progress bar
    total_iterations = len(alphas) * n_splits
    pbar = tqdm(total=total_iterations, desc="Computing SHAP values")

    for alpha_idx, alpha in enumerate(alphas):
        # Load optimal hyperparameters for this alpha
        try:
            hyperparams = load_optimal_hyperparameters(results_path, alpha)
        except ValueError as e:
            print(f"Warning: {e}, skipping alpha={alpha}")
            pbar.update(n_splits)
            continue

        for split_idx in range(n_splits):
            # Unique seed for this alpha-split combination
            seed = alpha_idx * 1000 + split_idx

            # Train model on this split
            model = train_scorer_single_split(dataset, hyperparams, alpha, seed)

            # Compute SHAP values and get corresponding feature values
            shap_values, feature_vals = compute_shap_values_for_model(model, features, feature_names, seed)
            all_shap_values.append(shap_values)
            all_feature_values.append(feature_vals)

            pbar.update(1)

    pbar.close()

    # Aggregate SHAP values
    print("\n" + "="*80)
    print("AGGREGATING SHAP VALUES")
    print("="*80)

    # Stack all SHAP values: [n_models, n_samples, n_features]
    # Note: different models might have different n_samples due to sampling
    # We need to aggregate per-feature across models

    # Convert to per-feature aggregation
    n_features = len(feature_names)
    feature_shap_values = [[] for _ in range(n_features)]
    raw_feature_values = [[] for _ in range(n_features)]

    for shap_vals, feat_vals in zip(all_shap_values, all_feature_values):
        for feat_idx in range(n_features):
            feature_shap_values[feat_idx].extend(shap_vals[:, feat_idx])
            raw_feature_values[feat_idx].extend(feat_vals[:, feat_idx])

    # Compute mean and std per feature
    mean_shap = np.array([np.abs(vals).mean() for vals in feature_shap_values])
    std_shap = np.array([np.abs(vals).std() for vals in feature_shap_values])

    # For beeswarm: we need individual SHAP values and feature values
    # Take a representative sample from aggregated values
    sampled_shap = []
    sampled_features = []
    sample_size = 500
    for feat_idx in range(n_features):
        shap_vals = np.array(feature_shap_values[feat_idx])
        feat_vals = np.array(raw_feature_values[feat_idx])

        if len(shap_vals) > sample_size:
            np.random.seed(42)  # Consistent sampling
            indices = np.random.choice(len(shap_vals), sample_size, replace=False)
            sampled_shap.append(shap_vals[indices])
            sampled_features.append(feat_vals[indices])
        else:
            sampled_shap.append(shap_vals)
            sampled_features.append(feat_vals)

    # Pad to same length for array creation
    max_len = max(len(s) for s in sampled_shap)
    sampled_shap_padded = np.zeros((max_len, n_features))
    sampled_features_padded = np.zeros((max_len, n_features))

    for feat_idx in range(n_features):
        shap_vals = sampled_shap[feat_idx]
        feat_vals = sampled_features[feat_idx]
        sampled_shap_padded[:len(shap_vals), feat_idx] = shap_vals
        sampled_features_padded[:len(feat_vals), feat_idx] = feat_vals

    print(f"✓ Aggregated SHAP values from {len(all_shap_values)} models")
    print(f"✓ Mean importance computed with {max_len} samples per feature")

    # Plot results
    print("\n" + "="*80)
    print("GENERATING PLOTS")
    print("="*80)

    plot_feature_importance_with_error(mean_shap, std_shap, feature_names, output_path)
    plot_beeswarm_aggregated(sampled_shap_padded, sampled_features_padded, feature_names, output_path)

    # Save summary
    summary = {
        'alphas': alphas,
        'n_splits': n_splits,
        'n_models': len(all_shap_values),
        'n_claims': len(features),
        'feature_names': feature_names,
        'mean_importance': {name: float(mean_shap[i]) for i, name in enumerate(feature_names)},
        'std_importance': {name: float(std_shap[i]) for i, name in enumerate(feature_names)}
    }

    with open(output_path / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ Saved summary to {output_path / 'summary.json'}")

    # Save all plotting data as JSON for replotting without retraining
    plot_data = {
        'metadata': {
            'alphas': alphas,
            'n_splits': n_splits,
            'n_models': len(all_shap_values),
            'n_claims': len(features),
        },
        'feature_names': feature_names,
        'mean_importance': mean_shap.tolist(),
        'std_importance': std_shap.tolist(),
        'sampled_shap_values': sampled_shap_padded.tolist(),
        'sampled_feature_values': sampled_features_padded.tolist()
    }

    with open(output_path / 'plot_data.json', 'w') as f:
        json.dump(plot_data, f)

    print(f"✓ Saved plot data to {output_path / 'plot_data.json'}")

    # Print rankings
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE RANKING")
    print("="*80)
    sorted_indices = np.argsort(mean_shap)[::-1]
    for i, idx in enumerate(sorted_indices[:15], 1):
        print(f"{i:2d}. {feature_names[idx]:30s}: {mean_shap[idx]:.4f} ± {std_shap[idx]:.4f}")


def plot_feature_importance_with_error(
    mean_importance: np.ndarray,
    std_importance: np.ndarray,
    feature_names: List[str],
    output_path: Path
):
    """
    Plot feature importance with error bars.
    Optimized for 2-column ICML format (~3.25" column width).
    Feature names placed at end of bars to avoid compression.
    """
    # Sort by importance
    sorted_indices = np.argsort(mean_importance)[::-1]
    sorted_names = [feature_names[i] for i in sorted_indices]
    sorted_means = mean_importance[sorted_indices]
    sorted_stds = std_importance[sorted_indices]

    # Plot - optimized for 2-column format
    # More compact height since labels are on bars
    n_features = len(sorted_names)
    fig_height = max(5, n_features * 0.22)  # Slightly less per feature
    fig, ax = plt.subplots(figsize=(5, fig_height))

    y_pos = np.arange(len(sorted_names))
    bars = ax.barh(y_pos, sorted_means, xerr=sorted_stds, color='steelblue', alpha=0.7,
            capsize=2, height=0.7, ecolor='darkblue', error_kw={'linewidth': 1.2})

    # Remove y-axis tick labels (we'll put names on bars)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(['' for _ in sorted_names])
    ax.invert_yaxis()

    # Add feature names at the end of each bar
    max_val = max(sorted_means + sorted_stds) if len(sorted_stds) > 0 else max(sorted_means)
    for i, (name, mean_val, std_val) in enumerate(zip(sorted_names, sorted_means, sorted_stds)):
        # Place text just after the error bar
        text_x = mean_val + std_val + max_val * 0.02
        ax.text(text_x, i, name, va='center', ha='left', fontsize=9)

    # Extend x-axis to make room for labels
    ax.set_xlim(0, max_val * 1.6)

    ax.set_xlabel('Mean |SHAP Value|', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', which='major', labelsize=11)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path / 'feature_importance_robust.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / 'feature_importance_robust.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved feature importance plot with error bars")


def load_and_plot_from_json(plot_data_path: str, output_path: Path):
    """
    Load plot data from JSON and regenerate plots without retraining.

    Args:
        plot_data_path: Path to plot_data.json
        output_path: Where to save regenerated plots
    """
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("LOADING PLOT DATA FROM JSON")
    print("="*80)
    print(f"Loading: {plot_data_path}")

    with open(plot_data_path, 'r') as f:
        plot_data = json.load(f)

    # Extract data
    feature_names = plot_data['feature_names']
    mean_importance = np.array(plot_data['mean_importance'])
    std_importance = np.array(plot_data['std_importance'])
    sampled_shap_values = np.array(plot_data['sampled_shap_values'])
    sampled_feature_values = np.array(plot_data['sampled_feature_values'])

    # Print metadata
    metadata = plot_data['metadata']
    print(f"Alphas: {metadata['alphas']}")
    print(f"Splits: {metadata['n_splits']}")
    print(f"Models: {metadata['n_models']}")
    print(f"Features: {len(feature_names)}")

    # Generate plots
    print("\n" + "="*80)
    print("GENERATING PLOTS")
    print("="*80)

    plot_feature_importance_with_error(mean_importance, std_importance, feature_names, output_path)
    plot_beeswarm_aggregated(sampled_shap_values, sampled_feature_values, feature_names, output_path)

    print(f"\n✓ Plots saved to {output_path}")


def plot_beeswarm_aggregated(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    feature_names: List[str],
    output_path: Path
):
    """
    Plot beeswarm using aggregated SHAP values, colored by feature values.

    For beeswarm with error representation, we use the sampled SHAP values
    which naturally show variance through the spread of points.
    Wider format with feature key in bottom right.

    Args:
        shap_values: [n_samples, n_features] SHAP values
        feature_values: [n_samples, n_features] raw feature values
        feature_names: List of feature names
        output_path: Where to save plots
    """
    # Sort features by mean absolute SHAP value
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    sorted_indices = np.argsort(mean_abs_shap)

    # Half width for 2-column format, compact height
    n_features = len(feature_names)
    fig_height = max(5, n_features * 0.18)  # Compact vertical spacing
    fig, ax = plt.subplots(figsize=(5.5, fig_height))  # 10% wider for column format

    # Plot each feature
    for i, feat_idx in enumerate(sorted_indices):
        shap_vals = shap_values[:, feat_idx]
        feat_vals = feature_values[:, feat_idx]

        # Remove zeros (from padding) - must remove from both arrays
        non_zero_mask = shap_vals != 0
        shap_vals = shap_vals[non_zero_mask]
        feat_vals = feat_vals[non_zero_mask]

        if len(shap_vals) == 0:
            continue

        # Add jitter for visualization
        np.random.seed(42)
        y_pos = np.ones_like(shap_vals) * i
        y_pos += np.random.randn(len(y_pos)) * 0.15  # Slightly less jitter

        # Color by FEATURE VALUE (normalized per feature)
        # Normalize to [0, 1] for colormap
        if feat_vals.max() > feat_vals.min():
            colors = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min())
        else:
            colors = np.ones_like(feat_vals) * 0.5  # Neutral color if all values are the same

        scatter = ax.scatter(shap_vals, y_pos, c=colors, cmap='coolwarm',
                            alpha=0.6, s=12, edgecolors='none', vmin=0, vmax=1)

    # Remove y-axis tick labels (we'll add overlayed names instead)
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(['' for _ in feature_names])

    ax.set_xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', which='major', labelsize=10, direction='in')
    ax.tick_params(axis='y', which='major', direction='in')
    ax.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # Add colorbar with correct label
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Feature value', fontsize=11, fontweight='bold', rotation=270, labelpad=20)
    cbar.ax.tick_params(labelsize=9)

    # Add feature names aligned with their corresponding y-axis ticks
    # Names are semi-translucent for readability while not obscuring data
    sorted_names = [feature_names[i] for i in sorted_indices]
    for i, name in enumerate(sorted_names):
        ax.text(0.02, i, name, transform=ax.get_yaxis_transform(),
                fontsize=7, verticalalignment='center', horizontalalignment='left',
                fontfamily='monospace', alpha=0.75,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.4,
                         edgecolor='none'))

    # Add padding at bottom and top to prevent labels from overlapping axes
    ax.set_ylim(-0.8, len(feature_names) - 0.2)

    plt.tight_layout()
    plt.savefig(output_path / 'shap_beeswarm_robust.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / 'shap_beeswarm_robust.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved robust beeswarm plot")


def main():
    parser = argparse.ArgumentParser(description="Robust SHAP analysis across alphas and splits")
    parser.add_argument('--results', help="Path to optimization results JSON")
    parser.add_argument('--config', help="Path to config JSON")
    parser.add_argument('--dataset', help="Path to dataset JSON (if not provided, inferred from config)")
    parser.add_argument('--alphas', nargs='+', type=float, default=[0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1],
                        help="List of alpha values to aggregate over")
    parser.add_argument('--n-splits', type=int, default=5, help="Number of train/val splits per alpha")
    parser.add_argument('--output', required=True, help="Output directory")
    parser.add_argument('--plot-only', help="Path to plot_data.json to regenerate plots without retraining")

    args = parser.parse_args()

    output_path = Path(args.output)

    # If --plot-only is provided, just load and plot from JSON
    if args.plot_only:
        load_and_plot_from_json(args.plot_only, output_path)
        return

    # Otherwise, need results and config for full run
    if not args.results or not args.config:
        parser.error("--results and --config are required unless using --plot-only")

    # Infer dataset path if not provided
    if args.dataset is None:
        with open(args.config, 'r') as f:
            config = json.load(f)
        args.dataset = config.get('dataset_path')
        if args.dataset is None:
            raise ValueError("Dataset path not found in config and not provided via --dataset")

    aggregate_shap_across_splits_and_alphas(
        results_path=args.results,
        config_path=args.config,
        dataset_path=args.dataset,
        alphas=args.alphas,
        n_splits=args.n_splits,
        output_path=output_path
    )


if __name__ == '__main__':
    main()
