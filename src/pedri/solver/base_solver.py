#!/usr/bin/env python
#
# PEDRI Base Solver.
#
# Abstract base class that runs the evaluations and maps their outputs to objective values.
#
# Last rev: 14/12/2026

import inspect
from abc import ABC, abstractmethod
from typing import Callable
import numpy as np
import logging

logger = logging.getLogger(__name__)


class BaseSolver(ABC):
    r'''
    Abstract Base Class for all PEDRI solvers (CFD, surrogate models, analytical codes).
    '''

    def __init__(self, objective_fn: Callable[..., np.ndarray | float] | None = None):
        '''
        Build the solver.

        Args:
            objective_fn (Callable, optional): Function that converts the raw solver metrics into scalar objective values y. It receives the named metric arrays as keyword arguments: only the ones it names, e.g., ``fn(Cl, Cd)``, or all of them if it takes ``**kwargs``, e.g., ``fn(Cl, Cd, **kwargs)`` (default: ``None``).
        '''
        self.objective_fn = objective_fn


    @abstractmethod
    def run(self, X: np.ndarray) -> dict[str, np.ndarray]:
        '''
        Execute the simulation or surrogate for the candidate parameters X.

        Args:
            X (np.ndarray): Parameter matrix with shape (n_samples, n_parameters).

        Returns:
            dict[str, np.ndarray]: Variable names mapped to 1D output arrays of length n_samples, e.g., ``{"Cl": np.ndarray, "Cd": np.ndarray, "Cl_std": np.ndarray}``.
        '''

        pass


    def evaluate(self, X: np.ndarray, objective_fn: Callable[..., np.ndarray | float] | None = None,
            ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        '''
        Run the simulations and map the raw outputs to scalar objective values y.

        Args:
            X (np.ndarray): Parameter matrix with shape (n_samples, n_parameters).
            objective_fn (Callable, optional): Objective function used for this call instead of the default one (default: ``None``).

        Returns:
            tuple[np.ndarray, dict[str, np.ndarray]]: Scalar objective values with shape (n_samples,), and the complete raw outputs for logging and visualization.
        '''

        raw_metrics = self.run(X)

        fn = objective_fn or self.objective_fn
        if fn is None:
            raise ValueError("No objective_fn defined. Pass objective_fn to BaseSolver __init__ or to evaluate().")

        # Pass only the metrics the objective function names, unless it takes **kwargs, so that
        # fn(Cl, Cd) works and keeps working when a solver adds new metrics (e.g., valid)
        params  = inspect.signature(fn).parameters.values()
        metrics = raw_metrics
        if not any(param.kind == param.VAR_KEYWORD for param in params):
            names   = {param.name for param in params}
            metrics = {name: value for name, value in raw_metrics.items() if name in names}

        y = fn(**metrics)
        y_arr = np.asarray(y, dtype=np.float64)

        return y_arr, raw_metrics