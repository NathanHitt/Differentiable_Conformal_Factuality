"""
Convergence Method Wrapper

Wraps any differentiable method to track convergence to hard baseline.
Stores intermediate states at different smoothness parameter values.
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.ablation.base_method import BaseMethod
from src.hard.non_conformity import r_score, highest_risk_graph


@dataclass
class ConvergenceState:
    """Stores state at one parameter value during convergence."""
    parameter_name: str
    parameter_value: float
    threshold: float
    predictions: List[torch.Tensor] = field(default_factory=list)
    calibration_metrics: Dict[str, float] = field(default_factory=dict)
    prediction_metrics: Dict[str, float] = field(default_factory=dict)


class ConvergenceMethod(BaseMethod):
    """
    Wrapper for tracking convergence of differentiable methods to hard baseline.

    Usage:
        # Wrap an existing method
        diff_method = DifferentiableCoherent(config)
        conv_method = ConvergenceMethod(
            base_method=diff_method,
            hard_baseline=hard_method,
            track_parameters=['temp', 'beta']
        )

        # Run convergence sweep
        states = conv_method.run_convergence_sweep(
            X_cal, Y_cal, noise_cal, alpha,
            parameter='temp',
            values=[1.0, 0.5, 0.2, 0.1, 0.01]
        )
    """

    def __init__(
        self,
        base_method: BaseMethod,
        hard_baseline: BaseMethod,
        config: Dict[str, Any],
        track_parameters: Optional[List[str]] = None
    ):
        """
        Initialize convergence wrapper.

        Args:
            base_method: The differentiable method to track
            hard_baseline: The hard conformal baseline for comparison
            config: Configuration dict
            track_parameters: List of parameter names to track (e.g., ['temp', 'beta'])
        """
        super().__init__(config)
        self.base_method = base_method
        self.hard_baseline = hard_baseline
        self.track_parameters = track_parameters or ['temp', 'beta', 'squash_temp']

        # Storage for convergence tracking
        self.convergence_states: List[ConvergenceState] = []
        self.hard_state: Optional[ConvergenceState] = None

    def calibrate(
        self,
        X_cal: List[Dict],
        Y_cal: List[torch.Tensor],
        noise_cal: List[float],
        alpha: float,
        X_train: Optional[List[Dict]] = None,
        Y_train: Optional[List[torch.Tensor]] = None,
        noise_train: Optional[List[float]] = None,
        cal_indices: Optional[List[int]] = None,
        noise_dict: Optional[Dict[int, float]] = None
    ) -> float:
        """
        Calibrate using the base method.

        This is used during normal evaluation. For convergence sweeps,
        use run_convergence_sweep() instead.
        """
        return self.base_method.calibrate(
            X_cal, Y_cal, noise_cal, alpha,
            X_train=X_train, Y_train=Y_train, noise_train=noise_train,
            cal_indices=cal_indices, noise_dict=noise_dict
        )

    def predict(
        self,
        X_test: List[Dict],
        noise_test: List[float],
        threshold: float,
        alpha: Optional[float] = None,
        test_indices: Optional[List[int]] = None
    ) -> List[torch.Tensor]:
        """
        Predict using the base method.

        This is used during normal evaluation. For convergence sweeps,
        use run_convergence_sweep() instead.
        """
        return self.base_method.predict(
            X_test, noise_test, threshold, alpha=alpha, test_indices=test_indices
        )

    def run_convergence_sweep(
        self,
        X_cal: List[Dict],
        Y_cal: List[torch.Tensor],
        noise_cal: List[float],
        X_test: List[Dict],
        Y_test: List[torch.Tensor],
        noise_test: List[float],
        alpha: float,
        parameter: str,
        values: List[float],
        X_train: Optional[List[Dict]] = None,
        Y_train: Optional[List[torch.Tensor]] = None,
        noise_train: Optional[List[float]] = None,
        cal_indices: Optional[List[int]] = None,
        test_indices: Optional[List[int]] = None,
        noise_dict: Optional[Dict[int, float]] = None
    ) -> List[ConvergenceState]:
        """
        Run calibration and prediction with varying parameter values.

        Args:
            X_cal, Y_cal, noise_cal: Calibration data
            X_test, Y_test, noise_test: Test data
            alpha: Miscoverage level
            parameter: Which parameter to vary (e.g., 'temp', 'beta')
            values: List of parameter values to try
            (other args passed through to calibrate/predict)

        Returns:
            List of ConvergenceState objects, one per parameter value
        """
        states = []

        # Save original config
        original_config = self.base_method.config.copy() if hasattr(self.base_method, 'config') else {}

        for value in tqdm(values, desc=f"      {parameter} values", leave=False):
            # Update parameter in base method
            self._set_parameter(parameter, value)

            # Run calibration
            threshold = self.base_method.calibrate(
                X_cal, Y_cal, noise_cal, alpha,
                X_train=X_train, Y_train=Y_train, noise_train=noise_train,
                cal_indices=cal_indices, noise_dict=noise_dict
            )

            # Run prediction
            predictions = self.base_method.predict(
                X_test, noise_test, threshold, alpha=alpha, test_indices=test_indices
            )

            # Create state
            state = ConvergenceState(
                parameter_name=parameter,
                parameter_value=value,
                threshold=threshold,
                predictions=predictions
            )

            states.append(state)

        # Restore original config
        if hasattr(self.base_method, 'config'):
            self.base_method.config = original_config

        self.convergence_states = states
        return states

    def run_hard_baseline(
        self,
        X_cal: List[Dict],
        Y_cal: List[torch.Tensor],
        noise_cal: List[float],
        X_test: List[Dict],
        Y_test: List[torch.Tensor],
        noise_test: List[float],
        alpha: float,
        cal_indices: Optional[List[int]] = None,
        test_indices: Optional[List[int]] = None,
        noise_dict: Optional[Dict[int, float]] = None
    ) -> ConvergenceState:
        """
        Run hard conformal baseline for comparison.

        Returns:
            ConvergenceState with hard baseline results
        """
        # Run calibration
        threshold = self.hard_baseline.calibrate(
            X_cal, Y_cal, noise_cal, alpha,
            cal_indices=cal_indices, noise_dict=noise_dict
        )

        # Run prediction
        predictions = self.hard_baseline.predict(
            X_test, noise_test, threshold, alpha=alpha, test_indices=test_indices
        )

        # Create state
        state = ConvergenceState(
            parameter_name='hard',
            parameter_value=float('inf'),  # Represents limit
            threshold=threshold,
            predictions=predictions
        )

        self.hard_state = state
        return state

    def compute_convergence_metrics(
        self,
        dataset=None,
        test_indices: Optional[List[int]] = None,
        Y_test: Optional[List[torch.Tensor]] = None
    ) -> Dict[str, List[float]]:
        """
        Compute distance metrics between soft states and hard baseline.

        Returns:
            Dict mapping metric names to lists of values (one per convergence state)
        """
        if self.hard_state is None:
            raise ValueError("Must run hard baseline first using run_hard_baseline()")

        metrics = {
            'threshold_distance': [],
            'prediction_hamming_distance': [],
            'prediction_jaccard_similarity': [],
            'L1_prediction_distance': []
        }

        for state in self.convergence_states:
            # Threshold distance
            metrics['threshold_distance'].append(
                abs(state.threshold - self.hard_state.threshold)
            )

            # Prediction metrics (averaged over all test examples)
            hamming_dists = []
            jaccard_sims = []
            l1_dists = []

            for pred_soft, pred_hard in zip(state.predictions, self.hard_state.predictions):
                # Hamming distance
                binary_soft = (pred_soft > 0.5).float()
                hamming_dists.append(
                    (binary_soft != pred_hard.float()).sum().item() / len(pred_soft)
                )

                # Jaccard similarity
                intersection = (binary_soft * pred_hard.float()).sum().item()
                union = ((binary_soft + pred_hard.float()) > 0).sum().item()
                jaccard_sims.append(intersection / union if union > 0 else 0.0)

                # L1 distance
                l1_dists.append(
                    (pred_soft - pred_hard.float()).abs().sum().item()
                )

            metrics['prediction_hamming_distance'].append(np.mean(hamming_dists))
            metrics['prediction_jaccard_similarity'].append(np.mean(jaccard_sims))
            metrics['L1_prediction_distance'].append(np.mean(l1_dists))

        return metrics

    def _set_parameter(self, param_name: str, value: float):
        """
        Set a parameter value in the base method.

        IMPORTANT: For convergence testing, we update CALIBRATION hyperparameters only,
        not training hyperparameters. This ensures the model is trained once with fixed
        hyperparameters, and only the conformal calibration step varies.
        """
        # Priority 1: Update calibration_hyperparams if available (convergence mode)
        if hasattr(self.base_method, 'calibration_hyperparams') and isinstance(self.base_method.calibration_hyperparams, dict):
            self.base_method.calibration_hyperparams[param_name] = value
        # Priority 2: Update base_hyperparams (backward compatibility)
        elif hasattr(self.base_method, 'base_hyperparams') and isinstance(self.base_method.base_hyperparams, dict):
            self.base_method.base_hyperparams[param_name] = value
        # Priority 3: Check other locations
        elif hasattr(self.base_method, param_name):
            setattr(self.base_method, param_name, value)
        elif hasattr(self.base_method, 'config') and isinstance(self.base_method.config, dict):
            self.base_method.config[param_name] = value
        elif hasattr(self.base_method, 'hyperparams') and isinstance(self.base_method.hyperparams, dict):
            self.base_method.hyperparams[param_name] = value
        else:
            raise ValueError(f"Could not find parameter '{param_name}' in base method")
