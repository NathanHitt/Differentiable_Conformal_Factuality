"""
Aggregate hyperparameter sensitivity sweep results into a LaTeX table and figure.

Reads the 5 sweep CSVs (Tp, Ts, B, lambda, gamma) and produces:
1. A compact LaTeX table with retention/coverage averaged across all alphas per param value
2. A 5-panel bar chart showing avg retention ± std vs param value

Usage:
    python experiments/aggregate_temp_sensitivity.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Paths
TP_CSV = 'results/ablation/temp_sweep_Tp/math/alpha_sweep_all_results.csv'
TS_CSV = 'results/ablation/temp_sweep_Ts/math/alpha_sweep_all_results.csv'
BB_CSV = 'results/ablation/temp_sweep_B/math/alpha_sweep_all_results.csv'
LAM_CSV = 'results/ablation/temp_sweep_lambda/math/alpha_sweep_all_results.csv'
GAM_CSV = 'results/ablation/temp_sweep_gamma/math/alpha_sweep_all_results.csv'
OUTPUT_DIR = 'results/ablation/temperature_sensitivity'

os.makedirs(OUTPUT_DIR, exist_ok=True)


def compute_alpha_averages(df, param_col):
    """For each param value, compute the mean and std of retention/coverage averaged across alphas."""
    rows = []
    for val in sorted(df[param_col].unique()):
        sub = df[df[param_col] == val]
        ret_means = sub['hard_avg_claims_retained_mean'].values
        cov_means = sub['hard_coverage_mean'].values
        rows.append({
            'value': val,
            'ret_avg': np.mean(ret_means),
            'ret_std': np.std(ret_means),
            'cov_avg': np.mean(cov_means),
            'cov_std': np.std(cov_means),
        })
    return pd.DataFrame(rows)


# Each sweep: (name, csv_path, column_name, latex_symbol, description)
SWEEPS = [
    ('Tp',     TP_CSV,  'temp',        r'$T_p$',       'sigmoid temp.'),
    ('Ts',     TS_CSV,  'squash_temp', r'$\tau_s$',    'squash temp.'),
    ('B',      BB_CSV,  'beta',        r'$\beta$',     'softmax sharpness'),
    ('lambda', LAM_CSV, 'lambda_',     r'$\lambda$',   'coverage penalty'),
    ('gamma',  GAM_CSV, 'gamma',       r'$\gamma$',    'violation exponent'),
]


def print_latex_table(data_dict):
    """Print a compact LaTeX table averaged across all alphas for all 5 parameters."""

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Hyperparameter sensitivity on MATH (202 examples, 20-fold CV). "
                 r"Each parameter is swept independently while all others are held at their "
                 r"per-$\alpha$ optimized values. Values show mean $\pm$ std "
                 r"averaged across all 8 $\alpha$ levels.}")
    lines.append(r"\label{tab:hyperparam_sensitivity}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{cc|cc}")
    lines.append(r"\toprule")
    lines.append(r"Parameter & Value & Retention & Coverage \\")
    lines.append(r"\midrule")

    for i, (name, csv_path, col, latex_sym, desc) in enumerate(SWEEPS):
        df = data_dict[name]

        # Handle degenerate rows (beta with 0 retention)
        df_clean = df[df['hard_avg_claims_retained_mean'] > 0]
        avg = compute_alpha_averages(df_clean, col)

        degen_vals = sorted(df[df['hard_avg_claims_retained_mean'] == 0][col].unique())

        for _, row in avg.iterrows():
            val_str = str(int(row['value'])) if row['value'] == int(row['value']) else str(row['value'])
            lines.append(f"{latex_sym} & {val_str} & {row['ret_avg']:.2f} $\\pm$ {row['ret_std']:.2f} & "
                         f"{row['cov_avg']:.3f} $\\pm$ {row['cov_std']:.3f} \\\\")

        if degen_vals:
            degen_str = ', '.join([str(int(v)) if v == int(v) else str(v) for v in degen_vals])
            lines.append(f"{latex_sym} & \\{{{degen_str}\\}} & \\multicolumn{{2}}{{c}}{{degenerate (all claims rejected)}} \\\\")

        if i < len(SWEEPS) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)
    print(table_str)

    with open(os.path.join(OUTPUT_DIR, 'hyperparam_sensitivity_table.tex'), 'w') as f:
        f.write(table_str)
    print(f"\nTable saved to {OUTPUT_DIR}/hyperparam_sensitivity_table.tex")


def make_figure(data_dict):
    """Create a 5-panel figure showing avg retention across alphas vs each parameter."""

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.5))
    bar_color = '#4C72B0'
    bar_alpha = 0.8
    labels = 'abcde'

    for idx, (name, csv_path, col, latex_sym, desc) in enumerate(SWEEPS):
        df = data_dict[name]
        ax = axes[idx]

        df_clean = df[df['hard_avg_claims_retained_mean'] > 0]
        avg = compute_alpha_averages(df_clean, col)
        degen_vals = sorted(df[df['hard_avg_claims_retained_mean'] == 0][col].unique())

        x = range(len(avg))
        ax.bar(x, avg['ret_avg'], yerr=avg['ret_std'], capsize=3,
               color=bar_color, alpha=bar_alpha, edgecolor='white', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in avg['value']], fontsize=7, rotation=45 if len(avg) > 5 else 0)
        ax.set_xlabel(latex_sym)
        if idx == 0:
            ax.set_ylabel('Avg Claims Retained')
        ax.set_title(f'({labels[idx]}) {latex_sym} ({desc})')

        if degen_vals:
            degen_str = ', '.join([str(int(v)) if v == int(v) else str(v) for v in degen_vals])
            ax.annotate(f'{latex_sym} $\\in$ \\{{{degen_str}\\}}: degen.',
                        xy=(0.98, 0.02), xycoords='axes fraction',
                        ha='right', va='bottom', fontsize=6, fontstyle='italic', color='gray')

    plt.tight_layout()

    for ext in ['pdf', 'png']:
        path = os.path.join(OUTPUT_DIR, f'hyperparam_sensitivity.{ext}')
        fig.savefig(path, dpi=200, bbox_inches='tight')
    print(f"Figure saved to {OUTPUT_DIR}/hyperparam_sensitivity.pdf and .png")
    plt.close()


def print_summary_json(data_dict):
    """Save a JSON summary with all parameter averages."""
    summary = {}
    for name, csv_path, col, latex_sym, desc in SWEEPS:
        df = data_dict[name]
        df_clean = df[df['hard_avg_claims_retained_mean'] > 0]
        avg = compute_alpha_averages(df_clean, col)
        degen_vals = sorted(df[df['hard_avg_claims_retained_mean'] == 0][col].unique())

        param_results = []
        for _, row in avg.iterrows():
            param_results.append({
                'value': row['value'],
                'retention_mean': round(row['ret_avg'], 2),
                'retention_std': round(row['ret_std'], 2),
                'coverage_mean': round(row['cov_avg'], 3),
                'coverage_std': round(row['cov_std'], 3),
            })
        summary[name] = {
            'column': col,
            'latex': latex_sym,
            'description': desc,
            'results': param_results,
            'degenerate_values': [float(v) for v in degen_vals],
        }

    path = os.path.join(OUTPUT_DIR, 'hyperparam_sensitivity_summary.json')
    with open(path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"JSON summary saved to {path}")
    return summary


def main():
    print("=" * 70)
    print("HYPERPARAMETER SENSITIVITY AGGREGATION (ALL 5 PARAMETERS)")
    print("=" * 70)

    data_dict = {}
    for name, csv_path, col, latex_sym, desc in SWEEPS:
        df = pd.read_csv(csv_path)
        data_dict[name] = df
        print(f"  {name:>8s}: {len(df):3d} rows, param col = {col}, values = {sorted(df[col].unique())}")

    alphas = sorted(data_dict['Tp']['alpha'].unique())
    print(f"\nAlphas: {alphas}")

    # Summary stats
    print("\n--- Retention Spread per Parameter ---")
    for name, csv_path, col, latex_sym, desc in SWEEPS:
        df = data_dict[name]
        spreads = []
        for alpha in df['alpha'].unique():
            sub = df[df['alpha'] == alpha]
            rets = sub['hard_avg_claims_retained_mean']
            if rets.max() > 0:
                spreads.append(rets.max() - rets.min())
        print(f"  {name:>8s}: mean spread = {np.mean(spreads):.3f}, max = {np.max(spreads):.3f}")

    print("\n--- LaTeX Table ---")
    print_latex_table(data_dict)

    print("\n--- JSON Summary ---")
    summary = print_summary_json(data_dict)

    # Print readable table to console
    print("\n--- Readable Summary ---")
    print(f"{'Parameter':<12} {'Value':<8} {'Retention':>20} {'Coverage':>20}")
    print("-" * 65)
    for name, csv_path, col, latex_sym, desc in SWEEPS:
        info = summary[name]
        for r in info['results']:
            val_str = str(int(r['value'])) if r['value'] == int(r['value']) else str(r['value'])
            print(f"{name:<12} {val_str:<8} {r['retention_mean']:>6.2f} +/- {r['retention_std']:<6.2f}  "
                  f"{r['coverage_mean']:>6.3f} +/- {r['coverage_std']:<6.3f}")
        for dv in info['degenerate_values']:
            val_str = str(int(dv)) if dv == int(dv) else str(dv)
            print(f"{name:<12} {val_str:<8} {'degenerate (all claims rejected)':>40}")
        print()

    print("\n--- Figure ---")
    make_figure(data_dict)

    print("\nDone!")


if __name__ == '__main__':
    main()
