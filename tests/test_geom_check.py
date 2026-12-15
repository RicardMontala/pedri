#!/usr/bin/env python
#
# PEDRI tests: geometry checks.
#
# Tests of the Bezier validity checks in pedri.utils.geom_check.
#
# Last rev: 14/12/2026

import pathlib

import numpy as np

from pedri.parametrization import BezierParametrization
from pedri.parametrization.utils.naca4_utils import naca4_surface
from pedri.utils.geom_check import is_valid_airfoil

X_COORDS = 0.5 * (1. - np.cos(np.linspace(0., np.pi, 100)))
NACA0012 = pathlib.Path(__file__).parents[1] / "examples/shape_optimization/Bezier_BO/naca0012.dat"


def test_is_valid_airfoil_bezier():
    bezier = BezierParametrization()
    params = bezier.get_initial_parameters(np.loadtxt(NACA0012))

    assert is_valid_airfoil(bezier.reference_geometry, bezier.transform_ctlpts(params), bezier.n_ctlPts_upper, bezier.n_ctlPts_lower)


def test_is_valid_airfoil_negative_x():
    # The nose of a cambered NACA4 has x slightly below 0 and must not be rejected for that.
    # The control points are only used for the ordering check, so a simple ordered set is given
    xy   = naca4_surface(X_COORDS, 2, 4, 12)
    ctrl = np.array([[1., 0.], [0.5, 0.05], [0., 0.], [0.5, -0.05], [1., 0.]])

    assert xy[:, 0].min() < 0.
    assert is_valid_airfoil(xy, ctrl, 1, 1)
