#!/usr/bin/env python
#
# PEDRI Solver Module.
#
# Solvers that evaluate candidate parameters (analytical functions, NeuralFoil and SOD2D).
#
# Last rev: 11/12/2026

from .base_solver import BaseSolver

__all__ = [
    "BaseSolver",
    "AnalyticalSolver",
    "NeuralFoilSolver",
    "SOD2DSolver",
]

def __getattr__(name):
    if name == "AnalyticalSolver":
        from .analytical_solver import AnalyticalSolver
        return AnalyticalSolver

    if name == "NeuralFoilSolver":
        from .neuralfoil_solver import NeuralFoilSolver
        return NeuralFoilSolver

    if name == "SOD2DSolver":
        from .sod2d_solver import SOD2DSolver
        return SOD2DSolver

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")