"""
Convergence Ablation Framework

Tools for analyzing convergence of differentiable conformal factuality
to the hard baseline as smoothness parameters approach their limits.
"""

from .convergence_method import ConvergenceMethod, ConvergenceState
from .convergence_runner import ConvergenceRunner
from . import distance_metrics

__all__ = [
    'ConvergenceMethod',
    'ConvergenceState',
    'ConvergenceRunner',
    'distance_metrics'
]
