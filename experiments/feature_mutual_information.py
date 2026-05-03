"""
Feature mutual information analysis: MATH vs FELM.

Computes:
1. MI(feature, label) — how informative each feature is about TRUE/FALSE
2. MI(feature, frequency-score) — redundancy with the baseline scorer
3. "Orthogonal information" = MI(feature, label) - MI(feature, freq-score)
4. Pairwise MI heatmap between features

Usage:
    python experiments/feature_mutual_information.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import KBinsDiscretizer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_claim_dataframe(dataset_path, feature_cols):
    """Load dataset and flatten claims into a DataFrame with features + label."""
    with open(dataset_path) as f:
        data = json.load(f)

    rows = []
    for ex in data['data']:
        for claim in ex['claims']:
            anno = claim.get('manual_annotation', None)
            if anno is None or str(anno) == '?':
                continue
            row = {'label': int(anno)}
            for feat in feature_cols:
                val = claim.get(feat, None)
                if val is None:
                    row[feat] = 0.0
                else:
                    row[feat] = float(val)
            rows.append(row)

    return pd.DataFrame(rows)


def compute_mi_with_label(df, feature_cols):
    """Compute MI(feature, label) for each feature."""
    X = df[feature_cols].values
    y = df['label'].values

    # mutual_info_classif handles continuous features automatically
    mi = mutual_info_classif(X, y, discrete_features=False, random_state=42, n_neighbors=5)
    return dict(zip(feature_cols, mi))


def compute_mi_with_frequency(df, feature_cols):
    """Compute MI(feature, frequency-score) for each non-frequency feature."""
    if 'frequency-score' not in df.columns:
        return {}

    freq = df['frequency-score'].values
    other_cols = [c for c in feature_cols if c != 'frequency-score']

    if not other_cols:
        return {}

    X = df[other_cols].values
    # MI regression: how much does each feature tell us about frequency score?
    mi = mutual_info_regression(X, freq, discrete_features=False, random_state=42, n_neighbors=5)
    return dict(zip(other_cols, mi))


def compute_pairwise_mi(df, feature_cols, n_bins=10):
    """Compute pairwise MI between all features (discretized)."""
    # Discretize features for MI estimation
    X = df[feature_cols].values
    kbd = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile',
                           subsample=None)
    try:
        X_disc = kbd.fit_transform(X)
    except ValueError:
        # Some features may be constant — use uniform strategy as fallback
        kbd = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform',
                               subsample=None)
        X_disc = kbd.fit_transform(X)

    n_feat = len(feature_cols)
    mi_matrix = np.zeros((n_feat, n_feat))

    for i in range(n_feat):
        for j in range(i, n_feat):
            if i == j:
                mi_matrix[i, j] = mutual_info_classif(
                    X_disc[:, i:i+1], X_disc[:, j].astype(int),
                    discrete_features=True, random_state=42
                )[0]
            else:
                mi_val = mutual_info_classif(
                    X_disc[:, i:i+1], X_disc[:, j].astype(int),
                    discrete_features=True, random_state=42
                )[0]
                mi_matrix[i, j] = mi_val
                mi_matrix[j, i] = mi_val

    return pd.DataFrame(mi_matrix, index=feature_cols, columns=feature_cols)


def analyze_dataset(name, dataset_path, feature_cols):
    """Run full MI analysis for one dataset."""
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    df = load_claim_dataframe(dataset_path, feature_cols)
    n_true = (df['label'] == 1).sum()
    n_false = (df['label'] == 0).sum()
    print(f"Claims: {len(df)} ({n_true} TRUE, {n_false} FALSE, {n_false/len(df):.1%} FALSE)")

    # 1. MI with label
    mi_label = compute_mi_with_label(df, feature_cols)
    print(f"\nMI(feature, label):")
    print(f"{'Feature':<30} {'MI':>8}")
    print("-" * 40)
    for feat, mi in sorted(mi_label.items(), key=lambda x: -x[1]):
        print(f"  {feat:<28} {mi:>8.4f}")

    # 2. MI with frequency score
    mi_freq = compute_mi_with_frequency(df, feature_cols)
    print(f"\nMI(feature, frequency-score):")
    print(f"{'Feature':<30} {'MI w/ freq':>10} {'MI w/ label':>12} {'Ratio':>8}")
    print("-" * 64)
    for feat, mi_f in sorted(mi_freq.items(), key=lambda x: -x[1]):
        mi_l = mi_label.get(feat, 0)
        ratio = mi_f / mi_l if mi_l > 0.001 else float('inf')
        print(f"  {feat:<28} {mi_f:>10.4f} {mi_l:>12.4f} {ratio:>8.2f}")

    # 3. Pairwise MI
    pairwise = compute_pairwise_mi(df, feature_cols)

    return {
        'df': df,
        'mi_label': mi_label,
        'mi_freq': mi_freq,
        'pairwise': pairwise,
        'feature_cols': feature_cols
    }


def comparative_analysis(math_results, felm_results):
    """Compare MI profiles between MATH and FELM."""
    print(f"\n{'='*70}")
    print(f"  COMPARATIVE ANALYSIS")
    print(f"{'='*70}")

    # Find common features
    math_feats = set(math_results['mi_label'].keys())
    felm_feats = set(felm_results['mi_label'].keys())
    common = sorted(math_feats & felm_feats)

    print(f"\nCommon features: {len(common)}")
    print(f"MATH-only features: {sorted(math_feats - felm_feats)}")
    print(f"FELM-only features: {sorted(felm_feats - math_feats)}")

    # Compare MI with label
    print(f"\n--- MI(feature, label) comparison ---")
    print(f"{'Feature':<30} {'MATH MI':>10} {'FELM MI':>10} {'Ratio F/M':>10}")
    print("-" * 62)
    for feat in common:
        m_mi = math_results['mi_label'].get(feat, 0)
        f_mi = felm_results['mi_label'].get(feat, 0)
        ratio = f_mi / m_mi if m_mi > 0.001 else float('inf')
        print(f"  {feat:<28} {m_mi:>10.4f} {f_mi:>10.4f} {ratio:>10.2f}")

    # Compare MI with frequency score
    common_non_freq = [f for f in common if f != 'frequency-score']
    print(f"\n--- MI(feature, frequency-score) comparison ---")
    print(f"{'Feature':<30} {'MATH':>10} {'FELM':>10} {'Ratio F/M':>10}")
    print("-" * 62)
    for feat in common_non_freq:
        m_mi = math_results['mi_freq'].get(feat, 0)
        f_mi = felm_results['mi_freq'].get(feat, 0)
        ratio = f_mi / m_mi if m_mi > 0.001 else float('inf')
        print(f"  {feat:<28} {m_mi:>10.4f} {f_mi:>10.4f} {ratio:>10.2f}")

    # Compute "orthogonal information" = MI(feat, label) that is NOT captured by freq score
    print(f"\n--- Orthogonal information (MI w/ label NOT redundant w/ freq) ---")
    print(f"{'Feature':<30} {'MATH orth':>10} {'FELM orth':>10}")
    print("-" * 52)

    math_total_orth = 0
    felm_total_orth = 0
    for feat in common_non_freq:
        m_label = math_results['mi_label'].get(feat, 0)
        m_freq = math_results['mi_freq'].get(feat, 0)
        f_label = felm_results['mi_label'].get(feat, 0)
        f_freq = felm_results['mi_freq'].get(feat, 0)

        # Orthogonal info: label MI minus frequency redundancy
        # Capped at 0 (can't be negative information)
        m_orth = max(0, m_label - m_freq)
        f_orth = max(0, f_label - f_freq)
        math_total_orth += m_orth
        felm_total_orth += f_orth

        print(f"  {feat:<28} {m_orth:>10.4f} {f_orth:>10.4f}")

    print(f"  {'TOTAL':<28} {math_total_orth:>10.4f} {felm_total_orth:>10.4f}")
    print(f"\n  Frequency MI(label): MATH={math_results['mi_label'].get('frequency-score',0):.4f}, "
          f"FELM={felm_results['mi_label'].get('frequency-score',0):.4f}")
    print(f"  Orthogonal features MI: MATH={math_total_orth:.4f}, FELM={felm_total_orth:.4f}")

    freq_mi_math = math_results['mi_label'].get('frequency-score', 0)
    freq_mi_felm = felm_results['mi_label'].get('frequency-score', 0)
    print(f"\n  On MATH: freq captures {freq_mi_math:.4f} nats, other features add {math_total_orth:.4f} nats "
          f"({math_total_orth/(freq_mi_math+0.0001):.0%} uplift)")
    print(f"  On FELM: freq captures {freq_mi_felm:.4f} nats, other features add {felm_total_orth:.4f} nats "
          f"({felm_total_orth/(freq_mi_felm+0.0001):.0%} uplift)")

    # Redundancy analysis: mean pairwise MI with frequency score
    print(f"\n--- Feature redundancy with frequency score ---")
    math_freq_mi = math_results['mi_freq']
    felm_freq_mi = felm_results['mi_freq']
    m_mean_red = np.mean(list(math_freq_mi.values())) if math_freq_mi else 0
    f_mean_red = np.mean(list(felm_freq_mi.values())) if felm_freq_mi else 0
    print(f"  Mean MI(feature, freq-score): MATH={m_mean_red:.4f}, FELM={f_mean_red:.4f}")

    return common


def plot_comparison(math_results, felm_results, common_features, output_dir):
    """Generate comparison plots."""
    os.makedirs(output_dir, exist_ok=True)

    common_non_freq = [f for f in common_features if f != 'frequency-score']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Plot 1: MI with label comparison
    ax = axes[0]
    x = np.arange(len(common_features))
    width = 0.35
    math_vals = [math_results['mi_label'].get(f, 0) for f in common_features]
    felm_vals = [felm_results['mi_label'].get(f, 0) for f in common_features]
    ax.barh(x - width/2, math_vals, width, label='MATH', color='steelblue', alpha=0.8)
    ax.barh(x + width/2, felm_vals, width, label='FELM', color='coral', alpha=0.8)
    ax.set_yticks(x)
    ax.set_yticklabels(common_features, fontsize=7)
    ax.set_xlabel('MI(feature, label)')
    ax.set_title('Feature Informativeness')
    ax.legend()
    ax.invert_yaxis()

    # Plot 2: MI with frequency (redundancy)
    ax = axes[1]
    x2 = np.arange(len(common_non_freq))
    math_freq = [math_results['mi_freq'].get(f, 0) for f in common_non_freq]
    felm_freq = [felm_results['mi_freq'].get(f, 0) for f in common_non_freq]
    ax.barh(x2 - width/2, math_freq, width, label='MATH', color='steelblue', alpha=0.8)
    ax.barh(x2 + width/2, felm_freq, width, label='FELM', color='coral', alpha=0.8)
    ax.set_yticks(x2)
    ax.set_yticklabels(common_non_freq, fontsize=7)
    ax.set_xlabel('MI(feature, frequency-score)')
    ax.set_title('Redundancy with Frequency')
    ax.legend()
    ax.invert_yaxis()

    # Plot 3: Orthogonal information
    ax = axes[2]
    math_orth = []
    felm_orth = []
    for f in common_non_freq:
        m_l = math_results['mi_label'].get(f, 0)
        m_f = math_results['mi_freq'].get(f, 0)
        f_l = felm_results['mi_label'].get(f, 0)
        f_f = felm_results['mi_freq'].get(f, 0)
        math_orth.append(max(0, m_l - m_f))
        felm_orth.append(max(0, f_l - f_f))

    ax.barh(x2 - width/2, math_orth, width, label='MATH', color='steelblue', alpha=0.8)
    ax.barh(x2 + width/2, felm_orth, width, label='FELM', color='coral', alpha=0.8)
    ax.set_yticks(x2)
    ax.set_yticklabels(common_non_freq, fontsize=7)
    ax.set_xlabel('Orthogonal MI (label MI − freq redundancy)')
    ax.set_title('Information Beyond Frequency')
    ax.legend()
    ax.invert_yaxis()

    plt.tight_layout()
    path = os.path.join(output_dir, "feature_mi_comparison.pdf")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {path}")
    plt.close()


def main():
    output_dir = "results/analysis"

    # Features used in the paper for each dataset
    # MATH: 30 features from final_comparison.json
    math_features = [
        'frequency-score', 'claim_index', 'coherent_to_ancestors',
        'inference_gap_size', 'has_missing_dependencies',
        'has_unnecessary_dependencies', 'problem_relevance', 'uses_problem_data',
        'nx_in_degree', 'nx_out_degree', 'nx_pagerank', 'nx_betweenness',
        'nx_closeness', 'nx_clustering', 'nx_is_source', 'nx_is_sink',
        'nx_reachability', 'nx_depth_from_sources'
    ]

    # FELM: 10 features from final_comparison_felm.json
    felm_features = [
        'frequency-score', 'coherent_to_ancestors',
        'inference_gap_size', 'has_missing_dependencies',
        'has_unnecessary_dependencies', 'uses_problem_data',
        'nx_pagerank', 'nx_closeness', 'nx_is_sink', 'nx_reachability'
    ]

    print("=" * 70)
    print("FEATURE MUTUAL INFORMATION ANALYSIS: MATH vs FELM")
    print("=" * 70)

    math_results = analyze_dataset(
        "MATH (202 examples)",
        "data/MATH_generated_annotations_with_nx_features.json",
        math_features
    )

    felm_results = analyze_dataset(
        "FELM (710 examples)",
        "data/felm_no_writing_with_nx_features.json",
        felm_features
    )

    common = comparative_analysis(math_results, felm_results)
    plot_comparison(math_results, felm_results, common, output_dir)

    # Save summary
    summary = {
        'math': {
            'mi_label': {k: float(v) for k, v in math_results['mi_label'].items()},
            'mi_freq': {k: float(v) for k, v in math_results['mi_freq'].items()},
        },
        'felm': {
            'mi_label': {k: float(v) for k, v in felm_results['mi_label'].items()},
            'mi_freq': {k: float(v) for k, v in felm_results['mi_freq'].items()},
        }
    }
    summary_path = os.path.join(output_dir, "feature_mi_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")


if __name__ == '__main__':
    main()
