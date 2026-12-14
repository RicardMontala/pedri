#!/usr/bin/env python
#
# PEDRI.
#
# Parameter Exploration through Distributed Runs and Iterative optimization.
#
# Last rev: 14/12/2026

__version__ = '0.2.0'

from .base_experiment import Experiment
from .optimizer import BaseOptimizer, BayesianOptimizer
from .solver import BaseSolver
from .parametrization import (
    BaseParametrization,
    BezierParametrization,
    NACA4Parametrization,
    CSTParametrization,
    BSplineParametrization,
)

__all__ = [
    "Experiment",
    "BaseOptimizer",
    "BayesianOptimizer",
    "BaseSolver",
    "NeuralFoilSolver",
    "SOD2DSolver",
    "BaseParametrization",
    "BezierParametrization",
    "NACA4Parametrization",
    "CSTParametrization",
    "BSplineParametrization",
]

def __getattr__(name):
    if name == "NeuralFoilSolver":
        from .solver import NeuralFoilSolver
        return NeuralFoilSolver

    if name == "SOD2DSolver":
        from .solver import SOD2DSolver
        return SOD2DSolver

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
