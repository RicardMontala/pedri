#!/usr/bin/env python
#
# PEDRI tests: NeuralFoil Solver.
#
# Tests of the validity check of the NeuralFoil solver (skipped if NeuralFoil is not installed).
#
# Last rev: 14/12/2026

import numpy as np
import pytest

pytest.importorskip("neuralfoil")

from pedri.solver import NeuralFoilSolver
from pedri.parametrization import CSTParametrization
from pedri.parametrization.utils.naca4_utils import naca4_surface

X_COORDS = 0.5 * (1. - np.cos(np.linspace(0., np.pi, 81)))


def test_invalid_airfoil_skipped():
    cst   = CSTParametrization()
    valid = cst.fit(naca4_surface(X_COORDS, 2, 4, 12))
    n     = cst.n_coeffs

    # Upper and lower coefficients swapped: the upper surface is below the lower one
    invalid = np.concatenate([valid[n:], valid[:n]])
    X       = np.vstack([valid, invalid])

    solver  = NeuralFoilSolver(geom_parametrization=cst, objective_fn=lambda Cl, Cd, **kwargs: Cl / Cd)
    y, data = solver.evaluate(X)

    np.testing.assert_array_equal(data["valid"], [True, False])
    assert np.all(np.isfinite([data["Cl"][0], data["Cd"][0], y[0]]))
    assert np.all(np.isnan([data["Cl"][1], data["Cd"][1], data["Cm"][1], y[1]]))
