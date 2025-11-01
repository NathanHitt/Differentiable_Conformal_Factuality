"""
Convergence Runner

Orchestrates convergence ablation experiments showing that the differentiable
algorithm converges to the hard baseline as smoothness parameters approach their limits.
"""

import json
import sys
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from tqdm import tqdm
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.reasonining_graph_dataset import Reasoning_Graph_Dataset
from src.utilities import set_seed, split_dataset, get_data_batch
from src.convergence_ablation.convergence_method import ConvergenceMethod, ConvergenceState
from src.convergence_ablation import distance_metrics as dm


@dataclass
class ExperimentConfig:
    """Configuration for a single convergence experiment."""
    name: str
    description: str
    parameter: str
    values: List[float]
    fixed_params: Dict[str, Any]
    metrics: List[str]
    enabled: bool = True


class ConvergenceRunner:
    """
    Orchestrates convergence ablation experiments.

    Usage:
        config = load_config('config/convergence_experiments.json')
        runner = ConvergenceRunner(config)
        runner.run_all_experiments()
        runner.save_results()
        runner.create_plots()
    """

    def __init__(self, config_path: str):
        """
        Initialize convergence runner.

        Args:
            config_path: Path to JSON configuration file
        """
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        # Load dataset
        print(f"Loading dataset: {self.config['dataset_path']}")
        self.dataset = Reasoning_Graph_Dataset(
            self.config['dataset_path'],
            self.config.get('feature_cols', ['frequency-score'])
        )
        print(f"✓ Dataset loaded: {len(self.dataset)} examples\n")

        # Storage for results
        self.experiment_results: Dict[str, Dict] = {}

    def run_all_experiments(self):
        """Run all enabled convergence experiments."""
        experiments = self.config.get('experiments', {})

        print(f"{'=' * 80}")
        print(f"CONVERGENCE ABLATION ANALYSIS")
        print(f"{'=' * 80}\n")

        for exp_name, exp_config_dict in experiments.items():
            if not exp_config_dict.get('enabled', True):
                print(f"[SKIPPED] {exp_name}")
                continue

            print(f"\n{'=' * 80}")
            print(f"EXPERIMENT: {exp_name}")
            print(f"Description: {exp_config_dict['description']}")
            print(f"{'=' * 80}\n")

            # Parse experiment config
            exp_config = ExperimentConfig(
                name=exp_name,
                description=exp_config_dict['description'],
                parameter=exp_config_dict['parameter'],
                values=exp_config_dict['values'],
                fixed_params=exp_config_dict.get('fixed_params', {}),
                metrics=exp_config_dict.get('metrics', []),
                enabled=exp_config_dict.get('enabled', True)
            )

            # Run experiment
            results = self.run_single_experiment(exp_config)
            self.experiment_results[exp_name] = results

        print(f"\n{'=' * 80}")
        print(f"ALL EXPERIMENTS COMPLETE")
        print(f"{'=' * 80}\n")

    def run_single_experiment(self, exp_config: ExperimentConfig) -> Dict:
        """
        Run a single convergence experiment.

        Args:
            exp_config: Experiment configuration

        Returns:
            Dict with results aggregated across all alphas and trials
        """
        alphas = self.config['evaluation']['alphas']
        n_trials = self.config['evaluation']['n_trials_per_config']
        base_seed = self.config['evaluation']['base_seed']

        results = {
            'config': asdict(exp_config),
            'alphas': {},
            'aggregated_metrics': {}
        }

        for alpha in alphas:
            print(f"\n  Alpha = {alpha}")
            print(f"  {'-' * 70}")

            alpha_results = self._run_alpha_sweep(
                exp_config, alpha, n_trials, base_seed
            )

            results['alphas'][str(alpha)] = alpha_results

        # Aggregate across alphas
        results['aggregated_metrics'] = self._aggregate_alpha_results(results['alphas'])

        return results

    def _run_alpha_sweep(
        self,
        exp_config: ExperimentConfig,
        alpha: float,
        n_trials: int,
        base_seed: int
    ) -> Dict:
        """
        Run convergence sweep for one alpha across multiple trials.

        Args:
            exp_config: Experiment configuration
            alpha: Miscoverage level
            n_trials: Number of random trials
            base_seed: Base random seed

        Returns:
            Dict with trial results and aggregated statistics
        """
        trial_results = []

        for trial in tqdm(range(n_trials), desc=f"    Trials", leave=False):
            seed = base_seed + trial
            set_seed(seed)

            # Split dataset
            train_ratio = self.config['evaluation']['dataset_split']['train_ratio']
            cal_ratio = self.config['evaluation']['dataset_split']['cal_ratio']
            test_ratio = self.config['evaluation']['dataset_split']['test_ratio']

            train_idx, val_idx, test_idx = split_dataset(
                self.dataset, train_ratio, test_ratio, seed
            )

            # Further split train into train/cal
            n_train = len(train_idx)
            n_cal = int(n_train * cal_ratio)
            cal_idx = train_idx[:n_cal]
            actual_train_idx = train_idx[n_cal:]

            # Prepare data
            noise_dict = {i: np.random.normal(0, 1) for i in range(len(self.dataset))}

            X_cal, Y_cal, noise_cal = get_data_batch(self.dataset, cal_idx, noise_dict)
            X_train, Y_train, noise_train = get_data_batch(self.dataset, actual_train_idx, noise_dict)
            X_test, Y_test, noise_test = get_data_batch(self.dataset, test_idx, noise_dict)

            # Run convergence sweep
            trial_result = self._run_single_trial(
                exp_config, alpha,
                X_cal, Y_cal, noise_cal,
                X_train, Y_train, noise_train,
                X_test, Y_test, noise_test,
                cal_idx, actual_train_idx, test_idx,
                noise_dict
            )

            trial_results.append(trial_result)

        # Aggregate across trials
        aggregated = self._aggregate_trials(trial_results, exp_config.metrics)

        return {
            'n_trials': n_trials,
            'trials': trial_results if self.config.get('output', {}).get('save_trials', False) else [],
            'aggregated': aggregated
        }

    def _run_single_trial(
        self,
        exp_config: ExperimentConfig,
        alpha: float,
        X_cal, Y_cal, noise_cal,
        X_train, Y_train, noise_train,
        X_test, Y_test, noise_test,
        cal_idx, train_idx, test_idx,
        noise_dict
    ) -> Dict:
        """
        Run convergence sweep for a single trial.

        Returns:
            Dict with convergence metrics for this trial
        """
        # Create methods
        from src.ablation.methods import DifferentiableCoherent, HardBaseline

        # For convergence testing: separate training and calibration hyperparameters
        # Training hyperparameters are FIXED (for consistent model training)
        # Calibration hyperparameters will be updated during parameter sweep
        training_hyperparams = exp_config.fixed_params.copy()
        # Start with fixed params, will be updated by _set_parameter
        calibration_hyperparams = exp_config.fixed_params.copy()

        # Create base method with separate hyperparameters
        base_config = {
            'feature_cols': self.config.get('feature_cols', ['frequency-score']),
            'dataset_path': self.config['dataset_path'],
            'hyperparams': exp_config.fixed_params,  # For backward compatibility
            'training_hyperparams': training_hyperparams,
            'calibration_hyperparams': calibration_hyperparams
        }

        # Add hyperparams_path if using pretrained model
        if self.config.get('use_pretrained', False):
            base_config['hyperparams_path'] = self.config.get('hyperparams_path')

        diff_method = DifferentiableCoherent(base_config)
        diff_method.dataset = self.dataset

        # Hard baseline uses beta_mix from config (matches the setting being tested)
        hard_beta_mix = exp_config.fixed_params.get('beta_mix', 0.5)
        hard_method = HardBaseline({
            'C': 6.0,
            'feature_cols': self.config.get('feature_cols', ['frequency-score']),
            'dataset_path': self.config['dataset_path'],
            'hyperparams': {'beta_mix': hard_beta_mix}
        })
        hard_method.dataset = self.dataset

        # Wrap in convergence tracker
        conv_method = ConvergenceMethod(
            base_method=diff_method,
            hard_baseline=hard_method,
            config=base_config
        )

        # Run convergence sweep
        conv_states = conv_method.run_convergence_sweep(
            X_cal, Y_cal, noise_cal,
            X_test, Y_test, noise_test,
            alpha,
            parameter=exp_config.parameter,
            values=exp_config.values,
            X_train=X_train,
            Y_train=Y_train,
            noise_train=noise_train,
            cal_indices=cal_idx,
            test_indices=test_idx,
            noise_dict=noise_dict
        )

        # Run hard baseline
        hard_state = conv_method.run_hard_baseline(
            X_cal, Y_cal, noise_cal,
            X_test, Y_test, noise_test,
            alpha,
            cal_indices=cal_idx,
            test_indices=test_idx,
            noise_dict=noise_dict
        )

        # Compute convergence metrics
        metrics = conv_method.compute_convergence_metrics(
            dataset=self.dataset,
            test_indices=test_idx,
            Y_test=Y_test
        )

        # Add parameter values to metrics
        metrics['parameter_values'] = exp_config.values
        metrics['hard_threshold'] = hard_state.threshold
        metrics['soft_thresholds'] = [state.threshold for state in conv_states]

        return metrics

    def _aggregate_trials(self, trial_results: List[Dict], metrics: List[str]) -> Dict:
        """
        Aggregate metrics across multiple trials.

        Returns:
            Dict with mean and std for each metric
        """
        aggregated = {}

        # Get all metric names from first trial
        if not trial_results:
            return aggregated

        first_trial = trial_results[0]

        for metric_name in first_trial.keys():
            if metric_name in ['parameter_values', 'hard_threshold', 'soft_thresholds']:
                # These are lists/scalars, handle specially
                if metric_name == 'parameter_values':
                    aggregated[metric_name] = first_trial[metric_name]
                elif metric_name == 'hard_threshold':
                    values = [t[metric_name] for t in trial_results]
                    aggregated[f'{metric_name}_mean'] = np.mean(values)
                    aggregated[f'{metric_name}_std'] = np.std(values)
                elif metric_name == 'soft_thresholds':
                    # Transpose: list of trials -> list of parameter values
                    n_params = len(first_trial[metric_name])
                    thresholds_by_param = [
                        [t[metric_name][i] for t in trial_results]
                        for i in range(n_params)
                    ]
                    aggregated[f'{metric_name}_mean'] = [np.mean(vals) for vals in thresholds_by_param]
                    aggregated[f'{metric_name}_std'] = [np.std(vals) for vals in thresholds_by_param]
            elif isinstance(first_trial[metric_name], list):
                # List metrics (one value per parameter value)
                n_params = len(first_trial[metric_name])
                metrics_by_param = [
                    [t[metric_name][i] for t in trial_results]
                    for i in range(n_params)
                ]
                aggregated[f'{metric_name}_mean'] = [np.mean(vals) for vals in metrics_by_param]
                aggregated[f'{metric_name}_std'] = [np.std(vals) for vals in metrics_by_param]
            else:
                # Scalar metrics
                values = [t[metric_name] for t in trial_results if metric_name in t]
                if values:
                    aggregated[f'{metric_name}_mean'] = np.mean(values)
                    aggregated[f'{metric_name}_std'] = np.std(values)

        return aggregated

    def _aggregate_alpha_results(self, alpha_results: Dict) -> Dict:
        """
        Aggregate results across different alpha values.

        Returns:
            Dict with alpha-averaged statistics
        """
        # For now, just return a summary
        # You can expand this to compute cross-alpha statistics if needed
        return {
            'n_alphas': len(alpha_results),
            'alphas_tested': list(alpha_results.keys())
        }

    def save_results(self, output_dir: Optional[str] = None):
        """
        Save results to JSON files.

        Args:
            output_dir: Override output directory from config
        """
        if output_dir is None:
            output_dir = self.config.get('output', {}).get('save_dir', './results/convergence')

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save full results
        results_file = output_path / 'convergence_results.json'
        with open(results_file, 'w') as f:
            json.dump(self.experiment_results, f, indent=2, default=str)

        print(f"\n✓ Results saved to: {results_file}")

        # Save summary CSV for each experiment
        for exp_name, exp_results in self.experiment_results.items():
            summary_data = []

            for alpha_str, alpha_data in exp_results.get('alphas', {}).items():
                agg = alpha_data.get('aggregated', {})

                if 'parameter_values' in agg:
                    param_values = agg['parameter_values']
                    n_params = len(param_values)

                    for i in range(n_params):
                        row = {
                            'alpha': float(alpha_str),
                            'parameter_value': param_values[i]
                        }

                        # Add all metrics
                        for key, val in agg.items():
                            if key.endswith('_mean') and isinstance(val, list) and len(val) == n_params:
                                metric_name = key.replace('_mean', '')
                                row[metric_name] = val[i]
                                # Add std if available
                                std_key = f'{metric_name}_std'
                                if std_key in agg:
                                    row[f'{metric_name}_std'] = agg[std_key][i]

                        summary_data.append(row)

            if summary_data:
                df = pd.DataFrame(summary_data)
                csv_file = output_path / f'{exp_name}_summary.csv'
                df.to_csv(csv_file, index=False)
                print(f"✓ Summary saved to: {csv_file}")

    def create_plots(self):
        """Generate convergence plots and statistical analysis."""
        from src.convergence_ablation import convergence_plots

        output_dir = self.config.get('output', {}).get('save_dir', './results/convergence')
        output_path = Path(output_dir)
        plot_formats = self.config.get('output', {}).get('plot_formats', ['pdf'])

        print(f"\n{'=' * 80}")
        print(f"GENERATING CONVERGENCE PLOTS & STATISTICS")
        print(f"{'=' * 80}\n")

        for exp_name, exp_results in self.experiment_results.items():
            print(f"  Processing: {exp_name}")

            # Compute statistical analysis
            stats_file = output_path / f'{exp_name}_statistics.json'
            stats_results = convergence_plots.compute_convergence_statistics(
                exp_results, stats_file
            )
            print(f"    ✓ Statistics: {stats_file}")

            # Print key statistics
            for alpha_str, alpha_stats in stats_results.items():
                significant_metrics = [
                    m for m, s in alpha_stats.items()
                    if s.get('significant', False) and s.get('is_converging', False)
                ]
                if significant_metrics:
                    print(f"      α={alpha_str}: {len(significant_metrics)} metrics show significant convergence")

            # Generate plots in each requested format
            for fmt in plot_formats:
                output_file = output_path / f'{exp_name}_convergence.{fmt}'
                convergence_plots.plot_convergence_curves(
                    exp_results,
                    output_file,
                    title=exp_results['config']['description']
                )
                print(f"    ✓ Plot ({fmt}): {output_file}")

        print(f"\n✓ All outputs saved to: {output_path}")


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python convergence_runner.py <config.json>")
        sys.exit(1)

    config_path = sys.argv[1]

    runner = ConvergenceRunner(config_path)
    runner.run_all_experiments()
    runner.save_results()
    runner.create_plots()


if __name__ == "__main__":
    main()
