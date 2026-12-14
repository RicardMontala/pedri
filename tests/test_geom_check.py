#!/usr/bin/env python
#
# PEDRI tests: geometry checks.
#
# Tests of the airfoil validity checks in pedri.utils.geom_check.
#
# Last rev: 14/12/2026

import pathlib

import numpy as np
import pytest

from pedri.parametrization import BezierParametrization
from pedri.parametrization.utils.naca4_utils import naca4_surface
from pedri.utils.geom_check import _check_thickness, is_valid_airfoil

X_COORDS = 0.5 * (1. - np.cos(np.linspace(0., np.pi, 100)))
NACA0012 = pathlib.Path(__file__).parents[1] / "examples/shape_optimization/Bezier_BO/naca0012.dat"


@pytest.mark.parametrize("m,p,t", [(0, 0, 12), (2, 4, 12), (6, 2, 18), (1, 9, 12), (2, 7, 9), (2, 8, 15)])
def test_check_thickness_naca(m, p, t):
    # Valid NACA4 airfoils, including cambered ones with an aft maximum camber (e.g., NACA 2709)
    assert _check_thickness(naca4_surface(X_COORDS, m, p, t))


def test_check_thickness_crossed():
    xy = naca4_surface(X_COORDS, 2, 4, 12)
    xy[:, 1] *= -1.   # upside down: the upper surface is below the lower one

    assert not _check_thickness(xy)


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
