#!/usr/bin/env python
#
# PEDRI Analytical Solver.
#
# Solver for analytical benchmark functions and synthetic test problems.
#
# Last rev: 11/12/2026

from typing import Callable, Any
import numpy as np

from .base_solver import BaseSolver


class AnalyticalSolver(BaseSolver):
    r'''
    Solver for analytical benchmark functions and synthetic test problems.

    Used when the evaluation function is already known and no surrogate or CFD evaluations
    are required.
    '''

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray], float | np.ndarray | dict[str, Any]],
        vectorized: bool = False,
        objective_fn: Callable[..., np.ndarray | float] | None = None,
        output_name: str = "y",
    ):
        '''
        Build the analytical solver.

        Args:
            eval_fn (Callable): Target function to evaluate. Accepts a 1D array [x1, x2, ...], or a 2D array with shape (n_samples, n_parameters) if vectorized=True. It may return a float, an array or a dictionary of outputs.
            vectorized (bool, optional): If True, eval_fn(X) receives the full 2D matrix X; if False, eval_fn is called row by row for each sample of X (default: ``False``).
            objective_fn (Callable, optional): Function that maps the raw outputs of eval_fn to the objective value y; its keyword arguments must match the output names. If None, the single output of eval_fn is used directly (default: ``None``).
            output_name (str, optional): Key used to store the raw outputs when eval_fn does not return a dictionary. With several outputs, "1", "2", ... are appended to it (default: ``"y"``).
        '''

        def default_obj(**kwargs):
            '''
            Default objective function when objective_fn is not provided.

            1. When eval_fn returns a single output, the objective is that output,
               so the optimizer maximizes eval_fn.
            2. When eval_fn returns more than one output, an explicit objective_fn
               must be defined.

            Args:
                **kwargs: Raw outputs of eval_fn by name.

            Returns:
                np.ndarray: Objective values.
            '''
            if output_name in kwargs:
                return kwargs[output_name]

            if len(kwargs) == 1:
                return next(iter(kwargs.values()))

            raise ValueError(
                "Multiple outputs were provided, but no objective_fn "
                f"was defined. Available outputs: {list(kwargs.keys())}"
            )

        # Default objective_fn: pass through raw function metric if no objective_fn is provided
        selected_obj = objective_fn or default_obj
        super().__init__(objective_fn=selected_obj)

        self.eval_fn = eval_fn
        self.vectorized = vectorized
        self.output_name = output_name


    def run(self, X: np.ndarray) -> dict[str, np.ndarray]:
        '''
        Evaluate the analytical function over the candidate sample matrix X.

        Args:
            X (np.ndarray): Parameter sets to evaluate with shape (n_samples, n_parameters).

        Returns:
            dict[str, np.ndarray]: Raw outputs of eval_fn for the parameters in X, one key per output with n_samples values each, e.g., ``{'y1': [...], 'y2': [...]}``.
        '''

        X_arr = np.asarray(X, dtype=np.float64)

        if self.vectorized:
            raw_out = self.eval_fn(X_arr)
        else:
            raw_out = [self.eval_fn(row) for row in X_arr]


        # Case 1: When the output of 'eval_fn' is already a dictionary.
        # It uses the keys of that dictionary.

        # Vectorized 'eval_fn': a single dictionary of arrays, e.g. {'y1': [...], 'y2': [...]}
        if isinstance(raw_out, dict):
            return {k: np.asarray(v, dtype=np.float64) for k, v in raw_out.items()}

        # Row-by-row 'eval_fn': a list with one dictionary per sample
        if len(raw_out) > 0 and isinstance(raw_out[0], dict):
            keys = raw_out[0].keys()
            return {
                k: np.array([item[k] for item in raw_out], dtype=np.float64)
                for k in keys
            }


        # Case 2: When 'eval_fn' returns directly an array of valuees per sample, or
        # multiple arrays of values per sample, without defining a dictionary.

        # Row-by-row 'eval_fn' with several outputs per sample: regroup the list of tuples
        # into one tuple of arrays, as returned by a vectorized 'eval_fn'
        if not self.vectorized and len(raw_out) > 0 and isinstance(raw_out[0], tuple):
            raw_out = tuple(zip(*raw_out))

        # if raw_out contains more than one ouput, it assigns "y1", "y2",... to each array of values.
        if isinstance(raw_out, tuple):
            return {
                f"{self.output_name}{i + 1}": np.asarray(y, dtype=np.float64)
                for i, y in enumerate(raw_out)
            }

        # if raw_out contains only one output, it assigns  "y" to those values.
        return {self.output_name: np.asarray(raw_out, dtype=np.float64)}