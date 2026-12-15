#!/usr/bin/env python
#
# PEDRI tests: Bezier Parametrization.
#
# Tests of the validity check of the Bezier parametrization.
#
# Last rev: 14/12/2026

import pathlib

import numpy as np
import pytest

from pedri.parametrization import BezierParametrization

NACA0012 = pathlib.Path(__file__).parents[1] / "examples/shape_optimization/Bezier_BO/naca0012.dat"


@pytest.fixture(scope="module")
def bezier():
    bezier = BezierParametrization(n_ctlPts_upper=3, n_ctlPts_lower=3)
    bezier.get_initial_parameters(np.loadtxt(NACA0012))
    return bezier


def test_reference_valid(bezier):
    assert bezier.is_valid(np.zeros(bezier.n_parameters))


def test_control_points_crossed(bezier):
    # The first two upper control points swap their x: the x ordering check fails
    ctl = bezier.reference_parameters.reshape(-1, 2)
    perturbation = np.zeros_like(ctl)
    perturbation[0, 0] = ctl[1, 0] - ctl[0, 0] - 0.05

    assert not bezier.is_valid(perturbation.ravel())


def test_sharp_leading_edge(bezier):
    # The LE control points move downstream: the nose becomes sharp and its curvature goes above the limit
    perturbation = np.zeros((bezier.n_parameters // 2, 2))
    perturbation[bezier.n_ctlPts_upper - 1, 0] = 0.1
    perturbation[bezier.n_ctlPts_upper, 0]     = 0.1

    assert not bezier.is_valid(perturbation.ravel())


def test_design_bounds_le(bezier):
    # The two control points closest to the LE only move downstream, up to bound_x_le
    bounds = bezier.get_design_bounds()

    assert bounds[f"Ax_{bezier.n_ctlPts_upper - 1}"] == (0., bezier.bound_x_le)
    assert bounds[f"Ax_{bezier.n_ctlPts_upper}"] == (0., bezier.bound_x_le)
