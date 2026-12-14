#!/usr/bin/env python
#
# PEDRI tests: Base Solver.
#
# Tests of how the solver passes its metrics to the objective function.
#
# Last rev: 14/12/2026

import numpy as np
import pytest

from pedri.solver.base_solver import BaseSolver


class _Solver(BaseSolver):
    # Solver with two metrics and an extra one, as NeuralFoilSolver with its validity flag
    def run(self, X):
        return {"Cl": X[:, 0], "Cd": X[:, 1], "valid": np.ones(X.shape[0], dtype=bool)}


X = np.array([[1., 0.1], [0.5, 0.05]])


def test_objective_without_kwargs():
    y, _ = _Solver(objective_fn=lambda Cl, Cd: Cl / Cd).evaluate(X)

    np.testing.assert_allclose(y, [10., 10.])


def test_objective_with_kwargs():
    def objective(Cl, **kwargs):
        assert set(kwargs) == {"Cd", "valid"}
        return Cl / kwargs["Cd"]

    y, _ = _Solver(objective_fn=objective).evaluate(X)

    np.testing.assert_allclose(y, [10., 10.])


def test_objective_missing_metric():
    with pytest.raises(TypeError):
        _Solver(objective_fn=lambda Cl, Cm: Cl).evaluate(X)
