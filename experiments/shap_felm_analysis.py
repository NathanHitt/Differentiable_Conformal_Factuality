"""
FELM SHAP Feature Importance Analysis

Handles two different feature sets:
- 7 features (alphas 0.01-0.08): Core graph-based features
- 20 features (alphas 0.09-0.10): Extended features including domain indicators

Produces:
- Separate SHAP analyses for each feature set
- Combined summary with comparable features highlighted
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


# Feature sets
FEATURES_7 = [
    "frequency-score",
    "coherent_to_ancestors",
    "inference_gap_size",
    "has_missing_dependencies",
    "nx_pagerank",
    "nx_reachability",
    "nx_out_degree"
]

FEATURES_20 = [
    "frequency-score",
    "claim_index",
    "coherent_to_ancestors",
    "inference_gap_size",
    "has_missing_dependencies",
    "has_unnecessary_dependencies",
    "problem_relevance",
    "uses_problem_data",
    "domain_science",
    "domain_reasoning",
    "nx_in_degree",
    "nx_out_degree",
    "nx_pagerank",
    "nx_betweenness",
    "nx_closeness",
    "nx_clustering",
    "nx_is_source",
    "nx_is_sink",
    "nx_reachability",
    "nx_depth_from_sources"
]

# Common features across both sets (for comparison)
COMMON_FEATURES = [
    "frequency-score",
    "coherent_to_ancestors",
    "inference_gap_size",
    "has_missing_dependencies",
    "nx_pagerank",
    "nx_reachability",
    "nx_out_degree"
]


def load_optimal_hyperparameters(results_path: str, alpha: float) -> Dict[str, Any]:
    """Load optimal hyperparameters for a given alpha from felm_best_optimization_results.json."""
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

    # Simple training loop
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

            features = x['features']
            labels = y

            # Forward pass
            logits = model(features).view(-1)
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
        features = x['features']
        labels = y

        all_features.append(features.numpy())
        all_labels.append(labels.numpy())

    features = np.vstack(all_features)
    labels = np.concatenate(all_labels)

    return features, labels, feature_names


def compute_shap_values_for_model(
    model: nn.Module,
    features: np.ndarray,
    feature_names: List[str],
    seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute SHAP values for a single model.
    """
    np.random.seed(seed)

    # Extract weights and bias
    with torch.no_grad():
        weights = model.linear.weight.squeeze().numpy()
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


def run_shap_analysis_for_feature_set(
    results_path: str,
    dataset_path: str,
    feature_cols: List[str],
    alphas: List[float],
    n_splits: int,
    output_path: Path,
    feature_set_name: str
):
    """
    Run SHAP analysis for a specific feature set.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print(f"SHAP ANALYSIS: {feature_set_name}")
    print("="*80)
    print(f"Alphas: {alphas}")
    print(f"Features: {len(feature_cols)}")
    print(f"Splits per alpha: {n_splits}")
    print(f"Total models: {len(alphas) * n_splits}")
    print()

    # Load dataset with this feature set
    dataset = Reasoning_Graph_Dataset(dataset_path, feature_cols)
    print(f"Loaded dataset: {len(dataset)} examples\n")

    # Extract features once
    features, labels, feature_names = extract_features_and_labels(dataset, feature_cols)
    print(f"Total claims: {len(features)}")
    print(f"Features: {len(feature_names)}\n")

    # Storage for all SHAP values
    all_shap_values = []
    all_feature_values = []

    # Progress bar
    total_iterations = len(alphas) * n_splits
    pbar = tqdm(total=total_iterations, desc=f"Computing SHAP ({feature_set_name})")

    for alpha_idx, alpha in enumerate(alphas):
        try:
            hyperparams = load_optimal_hyperparameters(results_path, alpha)
        except ValueError as e:
            print(f"Warning: {e}, skipping alpha={alpha}")
            pbar.update(n_splits)
            continue

        for split_idx in range(n_splits):
            seed = alpha_idx * 1000 + split_idx

            # Train model on this split
            model = train_scorer_single_split(dataset, hyperparams, alpha, seed)

            # Compute SHAP values
            shap_values, feature_vals = compute_shap_values_for_model(model, features, feature_names, seed)
            all_shap_values.append(shap_values)
            all_feature_values.append(feature_vals)

            pbar.update(1)

    pbar.close()

    # Aggregate SHAP values
    print("\n" + "="*80)
    print("AGGREGATING SHAP VALUES")
    print("="*80)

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

    # For beeswarm: sample from aggregated values
    sampled_shap = []
    sampled_features = []
    sample_size = 500
    for feat_idx in range(n_features):
        shap_vals = np.array(feature_shap_values[feat_idx])
        feat_vals = np.array(raw_feature_values[feat_idx])

        if len(shap_vals) > sample_size:
            np.random.seed(42)
            indices = np.random.choice(len(shap_vals), sample_size, replace=False)
            sampled_shap.append(shap_vals[indices])
            sampled_features.append(feat_vals[indices])
        else:
            sampled_shap.append(shap_vals)
            sampled_features.append(feat_vals)

    # Pad to same length
    max_len = max(len(s) for s in sampled_shap)
    sampled_shap_padded = np.zeros((max_len, n_features))
    sampled_features_padded = np.zeros((max_len, n_features))

    for feat_idx in range(n_features):
        shap_vals = sampled_shap[feat_idx]
        feat_vals = sampled_features[feat_idx]
        sampled_shap_padded[:len(shap_vals), feat_idx] = shap_vals
        sampled_features_padded[:len(feat_vals), feat_idx] = feat_vals

    print(f"Aggregated SHAP values from {len(all_shap_values)} models")

    # Plot results
    print("\n" + "="*80)
    print("GENERATING PLOTS")
    print("="*80)

    plot_feature_importance_with_error(mean_shap, std_shap, feature_names, output_path, feature_set_name)
    plot_beeswarm_aggregated(sampled_shap_padded, sampled_features_padded, feature_names, output_path, feature_set_name)

    # Save summary
    summary = {
        'feature_set': feature_set_name,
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

    # Save plot data for replotting
    plot_data = {
        'metadata': {
            'feature_set': feature_set_name,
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

    # Print rankings
    print("\n" + "="*80)
    print(f"FEATURE IMPORTANCE RANKING ({feature_set_name})")
    print("="*80)
    sorted_indices = np.argsort(mean_shap)[::-1]
    for i, idx in enumerate(sorted_indices, 1):
        print(f"{i:2d}. {feature_names[idx]:30s}: {mean_shap[idx]:.4f} +/- {std_shap[idx]:.4f}")

    return summary


def plot_feature_importance_with_error(
    mean_importance: np.ndarray,
    std_importance: np.ndarray,
    feature_names: List[str],
    output_path: Path,
    feature_set_name: str
):
    """Plot feature importance with error bars."""
    # Sort by importance
    sorted_indices = np.argsort(mean_importance)[::-1]
    sorted_names = [feature_names[i] for i in sorted_indices]
    sorted_means = mean_importance[sorted_indices]
    sorted_stds = std_importance[sorted_indices]

    # Plot
    n_features = len(sorted_names)
    fig_height = max(5, n_features * 0.22)
    fig, ax = plt.subplots(figsize=(5, fig_height))

    y_pos = np.arange(len(sorted_names))
    bars = ax.barh(y_pos, sorted_means, xerr=sorted_stds, color='steelblue', alpha=0.7,
            capsize=2, height=0.7, ecolor='darkblue', error_kw={'linewidth': 1.2})

    ax.set_yticks(y_pos)
    ax.set_yticklabels(['' for _ in sorted_names])
    ax.invert_yaxis()

    # Add feature names at the end of each bar
    max_val = max(sorted_means + sorted_stds) if len(sorted_stds) > 0 else max(sorted_means)
    for i, (name, mean_val, std_val) in enumerate(zip(sorted_names, sorted_means, sorted_stds)):
        text_x = mean_val + std_val + max_val * 0.02
        ax.text(text_x, i, name, va='center', ha='left', fontsize=9)

    ax.set_xlim(0, max_val * 1.6)
    ax.set_xlabel('Mean |SHAP Value|', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', which='major', labelsize=11)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path / f'feature_importance_{feature_set_name}.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / f'feature_importance_{feature_set_name}.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved feature importance plot: {feature_set_name}")


def plot_beeswarm_aggregated(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    feature_names: List[str],
    output_path: Path,
    feature_set_name: str
):
    """Plot beeswarm using aggregated SHAP values."""
    # Sort features by mean absolute SHAP value
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    sorted_indices = np.argsort(mean_abs_shap)

    n_features = len(feature_names)
    fig_height = max(5, n_features * 0.18)
    fig, ax = plt.subplots(figsize=(5.5, fig_height))

    # Plot each feature
    for i, feat_idx in enumerate(sorted_indices):
        shap_vals = shap_values[:, feat_idx]
        feat_vals = feature_values[:, feat_idx]

        # Remove zeros (from padding)
        non_zero_mask = shap_vals != 0
        shap_vals = shap_vals[non_zero_mask]
        feat_vals = feat_vals[non_zero_mask]

        if len(shap_vals) == 0:
            continue

        # Add jitter
        np.random.seed(42)
        y_pos = np.ones_like(shap_vals) * i
        y_pos += np.random.randn(len(y_pos)) * 0.15

        # Color by feature value
        if feat_vals.max() > feat_vals.min():
            colors = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min())
        else:
            colors = np.ones_like(feat_vals) * 0.5

        scatter = ax.scatter(shap_vals, y_pos, c=colors, cmap='coolwarm',
                            alpha=0.6, s=12, edgecolors='none', vmin=0, vmax=1)

    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(['' for _ in feature_names])

    ax.set_xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', which='major', labelsize=10, direction='in')
    ax.tick_params(axis='y', which='major', direction='in')
    ax.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Feature value', fontsize=11, fontweight='bold', rotation=270, labelpad=20)
    cbar.ax.tick_params(labelsize=9)

    # Add feature names
    sorted_names = [feature_names[i] for i in sorted_indices]
    for i, name in enumerate(sorted_names):
        ax.text(0.02, i, name, transform=ax.get_yaxis_transform(),
                fontsize=7, verticalalignment='center', horizontalalignment='left',
                fontfamily='monospace', alpha=0.75,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.4,
                         edgecolor='none'))

    ax.set_ylim(-0.8, len(feature_names) - 0.2)

    plt.tight_layout()
    plt.savefig(output_path / f'shap_beeswarm_{feature_set_name}.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / f'shap_beeswarm_{feature_set_name}.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved beeswarm plot: {feature_set_name}")


def create_combined_summary(output_path: Path, summary_7: Dict, summary_20: Dict):
    """Create a combined summary comparing the two feature sets."""
    combined = {
        'description': 'FELM SHAP Analysis - Combined Summary',
        'feature_sets': {
            '7_features': {
                'alphas': summary_7['alphas'],
                'n_models': summary_7['n_models'],
                'features': summary_7['feature_names'],
                'importance': summary_7['mean_importance']
            },
            '20_features': {
                'alphas': summary_20['alphas'],
                'n_models': summary_20['n_models'],
                'features': summary_20['feature_names'],
                'importance': summary_20['mean_importance']
            }
        },
        'common_features_comparison': {}
    }

    # Compare common features
    for feat in COMMON_FEATURES:
        combined['common_features_comparison'][feat] = {
            '7_feature_importance': summary_7['mean_importance'].get(feat, 0),
            '20_feature_importance': summary_20['mean_importance'].get(feat, 0)
        }

    with open(output_path / 'combined_summary.json', 'w') as f:
        json.dump(combined, f, indent=2)

    print(f"\nSaved combined summary to {output_path / 'combined_summary.json'}")

    # Print comparison table
    print("\n" + "="*80)
    print("COMMON FEATURES COMPARISON (7 vs 20 feature models)")
    print("="*80)
    print(f"{'Feature':<35} {'7-feat':<12} {'20-feat':<12}")
    print("-"*60)
    for feat in COMMON_FEATURES:
        imp_7 = summary_7['mean_importance'].get(feat, 0)
        imp_20 = summary_20['mean_importance'].get(feat, 0)
        print(f"{feat:<35} {imp_7:<12.4f} {imp_20:<12.4f}")


def plot_combined_comparison(output_path: Path, summary_7: Dict, summary_20: Dict):
    """Create a side-by-side comparison plot for common features."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))

    # 7-feature plot
    ax1 = axes[0]
    features_7 = summary_7['feature_names']
    importance_7 = [summary_7['mean_importance'][f] for f in features_7]
    std_7 = [summary_7['std_importance'][f] for f in features_7]

    sorted_idx = np.argsort(importance_7)[::-1]
    sorted_features = [features_7[i] for i in sorted_idx]
    sorted_importance = [importance_7[i] for i in sorted_idx]
    sorted_std = [std_7[i] for i in sorted_idx]

    y_pos = np.arange(len(sorted_features))
    ax1.barh(y_pos, sorted_importance, xerr=sorted_std, color='steelblue', alpha=0.7,
             capsize=2, height=0.7, ecolor='darkblue')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sorted_features, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel('Mean |SHAP Value|', fontsize=10)
    ax1.set_title('7 Features (alpha 0.01-0.08)', fontsize=11, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3, linestyle='--')

    # 20-feature plot (top 10)
    ax2 = axes[1]
    features_20 = summary_20['feature_names']
    importance_20 = [summary_20['mean_importance'][f] for f in features_20]
    std_20 = [summary_20['std_importance'][f] for f in features_20]

    sorted_idx = np.argsort(importance_20)[::-1][:10]  # Top 10
    sorted_features = [features_20[i] for i in sorted_idx]
    sorted_importance = [importance_20[i] for i in sorted_idx]
    sorted_std = [std_20[i] for i in sorted_idx]

    y_pos = np.arange(len(sorted_features))
    ax2.barh(y_pos, sorted_importance, xerr=sorted_std, color='coral', alpha=0.7,
             capsize=2, height=0.7, ecolor='darkred')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sorted_features, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel('Mean |SHAP Value|', fontsize=10)
    ax2.set_title('20 Features - Top 10 (alpha 0.09-0.10)', fontsize=11, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path / 'combined_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / 'combined_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved combined comparison plot")


def main():
    parser = argparse.ArgumentParser(description="FELM SHAP analysis with separate feature sets")
    parser.add_argument('--results', default='results/felm_best_optimization_results.json',
                        help="Path to FELM optimization results JSON")
    parser.add_argument('--dataset', default='data/felm_no_writing_with_nx_features.json',
                        help="Path to FELM dataset")
    parser.add_argument('--n-splits', type=int, default=5,
                        help="Number of train/val splits per alpha")
    parser.add_argument('--output', default='results/felm_shap',
                        help="Output directory")
    parser.add_argument('--feature-set', choices=['7', '20', 'both'], default='both',
                        help="Which feature set to analyze")
    parser.add_argument('--plot-only', action='store_true',
                        help="Regenerate plots from existing plot_data.json files")

    args = parser.parse_args()
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    # If plot-only, load and replot
    if args.plot_only:
        print("Regenerating plots from existing data...")
        # TODO: implement plot-only mode if needed
        return

    summary_7 = None
    summary_20 = None

    # 7-feature analysis (alphas 0.01-0.08)
    if args.feature_set in ['7', 'both']:
        alphas_7 = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
        output_7 = output_path / '7_features'
        summary_7 = run_shap_analysis_for_feature_set(
            results_path=args.results,
            dataset_path=args.dataset,
            feature_cols=FEATURES_7,
            alphas=alphas_7,
            n_splits=args.n_splits,
            output_path=output_7,
            feature_set_name='7_features'
        )

    # 20-feature analysis (alphas 0.09-0.10)
    if args.feature_set in ['20', 'both']:
        alphas_20 = [0.09, 0.1]
        output_20 = output_path / '20_features'
        summary_20 = run_shap_analysis_for_feature_set(
            results_path=args.results,
            dataset_path=args.dataset,
            feature_cols=FEATURES_20,
            alphas=alphas_20,
            n_splits=args.n_splits,
            output_path=output_20,
            feature_set_name='20_features'
        )

    # Create combined summary if both were run
    if summary_7 is not None and summary_20 is not None:
        create_combined_summary(output_path, summary_7, summary_20)
        plot_combined_comparison(output_path, summary_7, summary_20)

    print("\n" + "="*80)
    print("FELM SHAP ANALYSIS COMPLETE")
    print("="*80)
    print(f"Output directory: {output_path}")


if __name__ == '__main__':
    main()
