"""
Gradient flow analysis tools for proving differentiability of DCF.

This module provides tools to:
1. Trace gradient flow from loss back to π_θ
2. Compute Jacobians at each stage
3. Visualize computational graphs
4. Prove theoretical differentiability properties
"""

from .gradient_tracer import GradientFlowTracer
from .jacobian_analyzer import JacobianAnalyzer
from .visualization import visualize_computational_graph

__all__ = [
    'GradientFlowTracer',
    'JacobianAnalyzer',
    'visualize_computational_graph'
]
