"""
Configuration for Hyperparameter Optimization

This module provides configuration dataclasses for hyperparameter search.
Configurations can be loaded from JSON files for easy modification without
touching code.

Usage:
    # Load from JSON
    config = SearchConfig.from_json('configs/hyperparam_search.json')

    # Create programmatically
    config = SearchConfig(
        alphas=[0.03, 0.05, 0.1],
        dataset_path='data/dataset.json',
        ...
    )
"""

import json
from dataclasses import dataclass, field
from typing import List, Dict, Any
from pathlib import Path


# Default feature columns used across the codebase
DEFAULT_FEATURE_COLS = [
    "frequency-score", "claim_index", "relevance_to_prompt",
    "supported_by_context", "coherence_with_ancestors",
    "arithmetic_validity", "unit_consistency", "table_grounding",
    "overall_risk", "numeral_grounding_ambiguity", "forbidden_op_flag",
    "div_by_zero_flag", "percent_format_mismatch", "unit_conversion_count",
    "contradiction_adjacent_count", "self_consistency_frequency",
    "question_is_ambiguous"
]


@dataclass
class SearchConfig:
    """
    Configuration for hyperparameter search.

    Attributes:
        alphas: List of miscoverage levels to test (e.g., [0.03, 0.05, 0.1])
        dataset_path: Path to dataset JSON file
        feature_cols: List of feature column names to use
        base_hyperparams: Fixed hyperparameters (not searched)
        search_space: Dictionary of hyperparameters to search with their possible values
        training_config: Base training configuration (n_epochs, seed, etc.)
        n_folds: Number of folds (different seeds) to average over for each config
        base_seed: Starting seed for fold generation (fold i uses base_seed + i)
        evaluate_baseline: Whether to evaluate hard baseline for comparison
        baseline_n_trials: Number of trials for baseline evaluation
        n_workers: Number of parallel workers (1 = sequential, >1 = parallel)
        save_models: Whether to save trained models to disk
        output_dir: Directory to save results
    """

    # Alpha levels to test
    alphas: List[float]

    # Dataset
    dataset_path: str
    feature_cols: List[str] = field(default_factory=lambda: DEFAULT_FEATURE_COLS)

    # Base hyperparameters (fixed across search)
    base_hyperparams: Dict[str, Any] = field(default_factory=dict)

    # Search space (hyperparameters to tune)
    search_space: Dict[str, List[Any]] = field(default_factory=dict)

    # Per-alpha search space overrides (optional)
    # Keys are alpha values as strings (e.g., "0.01", "0.05")
    # Values are dicts that override specific keys in search_space for that alpha
    per_alpha_search_space: Dict[str, Dict[str, List[Any]]] = field(default_factory=dict)

    # Training configuration
    training_config: Dict[str, Any] = field(default_factory=dict)

    # Cross-validation / fold settings
    n_folds: int = 1  # Number of folds to average over (1 = single fold, no CV)
    base_seed: int = 42  # Starting seed for fold generation

    # Conservative alpha margin for training
    alpha_margin: float = 0.01  # Absolute margin: train at alpha - margin (e.g., 0.01)
    alpha_margin_pct: float = 0.0  # Percentage margin: train at alpha * (1 - pct) (e.g., 0.1 = 10% margin)
    # Note: If both specified, percentage takes precedence. Use one or the other.

    # Baseline evaluation
    evaluate_baseline: bool = True
    baseline_n_trials: int = 100

    # Execution settings
    n_workers: int = 1
    save_models: bool = False
    output_dir: str = "./results"
    output_filename: str = "optimization_results"  # Base filename for saved results (without extension)
    debug_mode: bool = False  # Enable detailed debugging output for top models
    exclude_perfect_coverage: bool = False  # Exclude models with coverage=1.0 (reject all claims)

    def __post_init__(self):
        """Validate configuration after initialization."""
        if not self.alphas:
            raise ValueError("alphas list cannot be empty")

        if not self.dataset_path:
            raise ValueError("dataset_path must be specified")

        if self.n_workers < 1:
            raise ValueError("n_workers must be >= 1")

        # Ensure output directory exists
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_json(cls, path: str) -> 'SearchConfig':
        """
        Load configuration from JSON file.

        Args:
            path: Path to JSON configuration file

        Returns:
            SearchConfig instance

        Example JSON:
            {
              "alphas": [0.03, 0.05, 0.1],
              "dataset_path": "data/dataset.json",
              "base_hyperparams": {
                "C": 6.0,
                "beta_mix": 1.0
              },
              "search_space": {
                "temp": [0.1, 0.2],
                "beta": [20, 40, 60],
                "lr": [0.01, 0.02]
              },
              "training_config": {
                "n_epochs": 100,
                "seed": 42
              }
            }
        """
        with open(path) as f:
            data = json.load(f)

        # Handle feature_cols - use default if not specified
        if 'feature_cols' not in data:
            data['feature_cols'] = DEFAULT_FEATURE_COLS

        return cls(**data)

    def to_json(self, path: str):
        """
        Save configuration to JSON file.

        Args:
            path: Path to save JSON file
        """
        data = {
            'alphas': self.alphas,
            'dataset_path': self.dataset_path,
            'feature_cols': self.feature_cols,
            'base_hyperparams': self.base_hyperparams,
            'search_space': self.search_space,
            'training_config': self.training_config,
            'evaluate_baseline': self.evaluate_baseline,
            'baseline_n_trials': self.baseline_n_trials,
            'n_workers': self.n_workers,
            'save_models': self.save_models,
            'output_dir': self.output_dir,
            'output_filename': self.output_filename,
            'debug_mode': self.debug_mode,
            'exclude_perfect_coverage': self.exclude_perfect_coverage
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def get_dataset_name(self) -> str:
        """
        Extract dataset name from path.

        Returns:
            'finqa' or 'math' based on dataset path
        """
        path_lower = self.dataset_path.lower()
        if 'finqa' in path_lower:
            return 'finqa'
        elif 'math' in path_lower:
            return 'math'
        else:
            return 'dataset'

    def get_search_space_for_alpha(self, alpha: float) -> Dict[str, List[Any]]:
        """
        Get the search space for a specific alpha, merging per-alpha overrides.

        Args:
            alpha: The alpha value

        Returns:
            Search space dict with per-alpha overrides applied
        """
        # Start with base search space
        space = dict(self.search_space)

        # Apply per-alpha overrides if they exist
        alpha_key = str(alpha)
        if alpha_key in self.per_alpha_search_space:
            for key, values in self.per_alpha_search_space[alpha_key].items():
                space[key] = values

        return space

    def get_n_combinations(self, alpha: float = None) -> int:
        """
        Calculate total number of hyperparameter combinations.

        Args:
            alpha: Optional alpha to get combinations for (uses per-alpha space if available)

        Returns:
            Number of combinations to test per alpha
        """
        if alpha is not None:
            space = self.get_search_space_for_alpha(alpha)
        else:
            space = self.search_space

        n = 1
        for values in space.values():
            n *= len(values)
        return n

    def quick_mode(self):
        """
        Modify config for quick testing (fewer alphas and trials).

        This modifies the config in-place.
        """
        # Use only first 2 alphas
        if len(self.alphas) > 2:
            self.alphas = self.alphas[:2]

        # Reduce baseline trials
        self.baseline_n_trials = min(20, self.baseline_n_trials)

        # Reduce epochs
        if 'n_epochs' in self.training_config:
            self.training_config['n_epochs'] = min(50, self.training_config['n_epochs'])

    def summary(self) -> str:
        """
        Generate a summary string of the configuration.

        Returns:
            Formatted summary string
        """
        lines = [
            "=" * 80,
            "HYPERPARAMETER SEARCH CONFIGURATION",
            "=" * 80,
            f"Dataset: {self.dataset_path}",
            f"Alpha levels: {self.alphas}",
            f"Hyperparameter combinations per alpha: {self.get_n_combinations()} (base)",
            f"Total trials: {sum(self.get_n_combinations(a) for a in self.alphas) * self.n_folds}",
            "",
            "Base Hyperparameters (fixed):",
        ]

        for key, value in self.base_hyperparams.items():
            lines.append(f"  {key}: {value}")

        lines.append("\nSearch Space (base):")
        for key, values in self.search_space.items():
            lines.append(f"  {key}: {values} ({len(values)} values)")

        if self.per_alpha_search_space:
            lines.append("\nPer-Alpha Overrides:")
            for alpha_key, overrides in self.per_alpha_search_space.items():
                n_combos = self.get_n_combinations(float(alpha_key))
                lines.append(f"  α={alpha_key} ({n_combos} combos):")
                for key, values in overrides.items():
                    lines.append(f"    {key}: {values}")

        lines.append(f"\nTraining Configuration:")
        for key, value in self.training_config.items():
            lines.append(f"  {key}: {value}")

        lines.append(f"\nCross-Validation:")
        lines.append(f"  Folds per config: {self.n_folds} ({'averaging across seeds' if self.n_folds > 1 else 'single seed'})")
        if self.n_folds > 1:
            lines.append(f"  Base seed: {self.base_seed} (seeds: {self.base_seed}-{self.base_seed + self.n_folds - 1})")

        # Alpha margin logging
        if self.alpha_margin_pct > 0:
            lines.append(f"  Alpha margin: {self.alpha_margin_pct*100:.1f}% (percentage-based, training at α×{1-self.alpha_margin_pct:.2f})")
        elif self.alpha_margin > 0:
            lines.append(f"  Alpha margin: {self.alpha_margin:.3f} (absolute, training at α-{self.alpha_margin:.3f})")
        else:
            lines.append(f"  Alpha margin: none (training at nominal α)")

        lines.append(f"\nExecution:")
        lines.append(f"  Workers: {self.n_workers} ({'parallel' if self.n_workers > 1 else 'sequential'})")
        lines.append(f"  Evaluate baseline: {self.evaluate_baseline}")
        if self.evaluate_baseline:
            lines.append(f"  Baseline trials: {self.baseline_n_trials}")
        lines.append(f"  Save models: {self.save_models}")
        lines.append(f"  Debug mode: {self.debug_mode}")
        lines.append(f"  Exclude perfect coverage: {self.exclude_perfect_coverage}")
        lines.append(f"  Output directory: {self.output_dir}")
        lines.append("=" * 80)

        return "\n".join(lines)
