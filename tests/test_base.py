#!/usr/bin/env python
#
# PEDRI tests: Base Parametrization.
#
# Tests of the generic geometry helpers of BaseParametrization.
#
# Last rev: 14/12/2026

import numpy as np
import pytest

from pedri.parametrization import BaseParametrization, NACA4Parametrization
from pedri.parametrization.utils.naca4_utils import naca4_surface

X_COORDS = 0.5 * (1. - np.cos(np.linspace(0., np.pi, 100)))


@pytest.mark.parametrize("m,p,t", [(0, 0, 12), (2, 4, 12), (6, 2, 18)])
def test_split_surfaces_le_is_origin(m, p, t):
    xy = naca4_surface(X_COORDS, m, p, t)
    upper, lower = BaseParametrization.split_surfaces(xy)

    # Both surfaces start at the LE (index 99 of the contour) and end at the TE
    assert len(upper) == len(lower) == 100
    np.testing.assert_allclose(upper[0], [0., 0.], atol=1e-12)
    np.testing.assert_allclose(lower[0], [0., 0.], atol=1e-12)
    np.testing.assert_allclose(upper[-1], [1., 0.], atol=1e-12)
    np.testing.assert_allclose(lower[-1], [1., 0.], atol=1e-12)


@pytest.mark.parametrize("m,p,t", [(0, 0, 12), (2, 4, 12), (6, 2, 18), (9, 1, 30)])
def test_check_thickness_valid_naca(m, p, t):
    assert BaseParametrization.check_thickness(naca4_surface(X_COORDS, m, p, t))


def test_check_thickness_crossed_airfoil():
    xy = naca4_surface(X_COORDS, 0, 0, 12)
    xy[:, 1] *= -1.   # upper surface below the lower one

    assert not BaseParametrization.check_thickness(xy)


def test_check_thickness_partly_crossed():
    # Upper surface of a NACA 0012 moved down by 0.06 (half its maximum thickness):
    # the surfaces cross near the LE and the TE but not around the maximum thickness
    xy = naca4_surface(X_COORDS, 0, 0, 12)
    upper, lower = BaseParametrization.split_surfaces(xy)
    shifted = np.vstack([upper[::-1] - [0., 0.06], lower[1:]])

    assert not BaseParametrization.check_thickness(shifted)


def test_is_valid_naca4_relative():
    naca = NACA4Parametrization(relative_mode=True)
    naca.get_initial_parameters('2412')

    assert naca.is_valid(np.zeros(3))


@pytest.mark.parametrize("m,p,t", [(0, 0, 12), (2, 4, 12), (6, 2, 18), (6, 7, 8)])
def test_check_curvature_naca(m, p, t):
    assert BaseParametrization.check_curvature(naca4_surface(X_COORDS, m, p, t))


def test_check_curvature_wavy():
    # NACA 0012 with a small wave on the upper surface: several inflection points
    xy = naca4_surface(X_COORDS, 0, 0, 12)
    upper, lower = BaseParametrization.split_surfaces(xy)
    upper[:, 1] += 0.005 * np.sin(6. * np.pi * upper[:, 0])

    assert BaseParametrization.check_thickness(np.vstack([upper[::-1], lower[1:]]))
    assert not BaseParametrization.check_curvature(np.vstack([upper[::-1], lower[1:]]))


def test_check_curvature_bump():
    # NACA 0012 with a narrow bump on the lower surface: curvature above the limit
    xy = naca4_surface(X_COORDS, 0, 0, 12)
    upper, lower = BaseParametrization.split_surfaces(xy)
    lower[:, 1] += 0.01 * np.exp(-((lower[:, 0] - 0.5) / 0.03)**2)
    xy = np.vstack([upper[::-1], lower[1:]])

    _, curvature = BaseParametrization.surface_curvature(lower)
    assert np.abs(curvature).max() > 8.
    assert not BaseParametrization.check_curvature(xy)
