"""
Evaluation Configuration

Loads configuration from evaluation_config.json and provides helper functions
for accessing settings. Dataset paths are passed as arguments rather than hardcoded.
"""

import json
from pathlib import Path
from typing import Dict, List, Any


class EvaluationConfig:
    """
    Configuration manager for evaluation scripts.

    Loads settings from evaluation_config.json and provides convenient access methods.
    Dataset paths are NOT hardcoded - they should be passed as command-line arguments.

    Usage:
        config = EvaluationConfig()
        alphas = config.get_alphas()
        hyperparams = config.get_hyperparams('evaluation')
    """

    def __init__(self, config_path: str = None):
        """
        Load configuration from JSON file.

        Args:
            config_path: Path to config JSON file. If None, uses default location.
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config/evaluation_config.json"
        else:
            config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as f:
            self.config = json.load(f)

        # Set up plots directory
        self.plots_dir = Path(__file__).parent / "plots"
        self.plots_dir.mkdir(exist_ok=True)

    def get_dataset(self) -> str:
        """Get dataset path."""
        return self.config['dataset']

    def get_alphas(self) -> List[float]:
        """Get list of alpha values for evaluation."""
        return self.config['alphas']

    def get_hyperparams(self, mode: str = 'evaluation', alpha: float = None) -> Dict[str, Any]:
        """
        Get hyperparameters for specific mode and/or alpha level.

        Args:
            mode: 'evaluation' or 'training' (legacy, will use 'global' if new format)
            alpha: If provided and per_alpha mode enabled, returns alpha-specific hyperparams

        Returns:
            Dictionary of hyperparameters
        """
        # Check if using new format
        if 'mode' in self.config['hyperparams']:
            hyperparam_mode = self.config['hyperparams']['mode']

            # Per-alpha mode
            if hyperparam_mode == 'per_alpha' and alpha is not None:
                alpha_key = str(alpha)
                if alpha_key in self.config['hyperparams']['per_alpha']:
                    # Merge with global (per_alpha overrides global)
                    base = self.config['hyperparams']['global'].copy()
                    base.update(self.config['hyperparams']['per_alpha'][alpha_key])
                    return base
                else:
                    # Fallback to global if alpha not found
                    return self.config['hyperparams']['global'].copy()

            # Global mode
            else:
                return self.config['hyperparams']['global'].copy()

        # Legacy format support (old 'evaluation'/'training' modes)
        else:
            if mode not in self.config['hyperparams']:
                raise ValueError(f"Unknown mode: {mode}. Available: {list(self.config['hyperparams'].keys())}")
            return self.config['hyperparams'][mode].copy()

    def get_training_config(self) -> Dict[str, Any]:
        """Get training configuration (n_trials, n_epochs, etc.)."""
        return self.config['training'].copy()

    def get_prediction_config(self) -> Dict[str, Any]:
        """Get prediction configuration (prob_thresh, etc.)."""
        return self.config['prediction'].copy()

    def get_alpha_margin(self) -> float:
        """Get alpha margin for conservative training evaluation."""
        return self.config.get('alpha_margin', 0.0)

    def get_plotting_config(self) -> Dict[str, Any]:
        """Get plotting configuration (dpi, format, style)."""
        return self.config['plotting'].copy()

    def get_random_seed(self) -> int:
        """Get random seed."""
        return self.config['random_seed']

    @property
    def n_trials(self) -> int:
        """Number of training trials."""
        return self.config['training']['n_trials']

    @property
    def n_epochs(self) -> int:
        """Number of training epochs."""
        return self.config['training']['n_epochs']

    @property
    def learning_rate(self) -> float:
        """Learning rate for training."""
        return self.config['training']['learning_rate']

    @property
    def prob_thresh(self) -> float:
        """Probability threshold for binarizing soft predictions."""
        return self.config['prediction']['prob_thresh']

    @property
    def random_seed(self) -> int:
        """Random seed."""
        return self.config['random_seed']

    def validate(self):
        """Validate configuration settings."""
        # Validate alphas
        alphas = self.get_alphas()
        if not all(0 < a < 1 for a in alphas):
            raise ValueError("All alphas must be in range (0, 1)")

        # Check plots directory
        if not self.plots_dir.exists():
            print(f"WARNING: Plots directory not found at {self.plots_dir}")
            print(f"Creating plots directory...")
            self.plots_dir.mkdir(parents=True, exist_ok=True)

        print("✓ Configuration validated")

    def set_per_alpha_hyperparams(self, alpha: float, hyperparams: Dict[str, Any]):
        """
        Set hyperparameters for a specific alpha level.

        Args:
            alpha: Alpha level
            hyperparams: Dictionary of hyperparameters
        """
        if 'mode' not in self.config['hyperparams']:
            raise ValueError("Config must use new format with 'mode' field")

        alpha_key = str(alpha)
        self.config['hyperparams']['per_alpha'][alpha_key] = hyperparams

    def enable_per_alpha_mode(self):
        """Enable per-alpha hyperparameter mode."""
        if 'mode' not in self.config['hyperparams']:
            raise ValueError("Config must use new format with 'mode' field")
        self.config['hyperparams']['mode'] = 'per_alpha'

    def save(self, path: str = None):
        """
        Save configuration back to JSON file.

        Args:
            path: Path to save to. If None, uses original config path.
        """
        if path is None:
            path = Path(__file__).parent.parent / "config/evaluation_config.json"
        else:
            path = Path(path)

        with open(path, 'w') as f:
            json.dump(self.config, f, indent=2)

        print(f"✓ Configuration saved to {path}")

    def summary(self):
        """Print configuration summary."""
        print("\n" + "="*80)
        print("EVALUATION CONFIGURATION SUMMARY")
        print("="*80)
        print(f"\nAlpha levels: {self.get_alphas()}")
        print(f"Training trials: {self.n_trials}")
        print(f"Training epochs: {self.n_epochs}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Random seed: {self.random_seed}")
        print(f"Plots directory: {self.plots_dir}")

        # Check hyperparameter mode
        if 'mode' in self.config['hyperparams']:
            mode = self.config['hyperparams']['mode']
            print(f"\nHyperparameter mode: {mode}")

            if mode == 'per_alpha':
                print(f"Per-alpha configurations available: {len(self.config['hyperparams']['per_alpha'])}")
                if self.config['hyperparams']['per_alpha']:
                    print(f"  Alphas: {list(self.config['hyperparams']['per_alpha'].keys())}")

            print(f"\nGlobal hyperparameters:")
            for key, value in self.config['hyperparams']['global'].items():
                print(f"  {key:12s} = {value}")
        else:
            # Legacy format
            print(f"\nEvaluation hyperparameters:")
            for key, value in self.get_hyperparams('evaluation').items():
                print(f"  {key:12s} = {value}")

            print(f"\nTraining hyperparameters:")
            for key, value in self.get_hyperparams('training').items():
                print(f"  {key:12s} = {value}")

        print("="*80)


# Global config instance (lazy loaded)
_config = None


def get_config(config_path: str = None) -> EvaluationConfig:
    """
    Get global configuration instance (singleton pattern).

    Args:
        config_path: Optional path to config file. Only used on first call.

    Returns:
        EvaluationConfig instance
    """
    global _config
    if _config is None:
        _config = EvaluationConfig(config_path)
    return _config


if __name__ == "__main__":
    # Test configuration loading
    config = get_config()
    config.validate()
    config.summary()

    # Test access methods
    print("\nTest access methods:")
    print(f"Alphas: {config.get_alphas()}")
    print(f"Evaluation hyperparams: {config.get_hyperparams('evaluation')}")
    print(f"Training config: {config.get_training_config()}")
    print(f"Prob thresh: {config.prob_thresh}")
