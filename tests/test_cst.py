#!/usr/bin/env python
#
# PEDRI tests: CST Parametrization.
#
# Tests of the CST parametrization: fit, geometry, bounds and relative mode.
#
# Last rev: 14/12/2026

import pathlib

import numpy as np
import pytest

from pedri.parametrization import CSTParametrization
from pedri.parametrization.utils.naca4_utils import naca4_surface

X_COORDS = 0.5 * (1. - np.cos(np.linspace(0., np.pi, 81)))
FIT_TOL  = 2e-3   # maximum fit error of a NACA4 away from the nose (x > 0.05), in chords (about 1.6e-3 with 4 per surface)
NACA0012 = pathlib.Path(__file__).parents[1] / "examples/shape_optimization/Bezier_BO/naca0012.dat"


@pytest.fixture(scope="module")
def cst():
    return CSTParametrization()


def _max_error(param, xy_ref, params):
    # Largest y difference of both surfaces for x > 0.05, at the x of the reference airfoil
    upper_ref, lower_ref = param.split_surfaces(xy_ref)
    upper, lower         = param.split_surfaces(param.generate_geometry(params))
    errors = []
    for ref, new in ((upper_ref, upper), (lower_ref, lower)):
        mask = ref[:, 0] > 0.05
        errors.append(np.abs(np.interp(ref[mask, 0], new[:, 0], new[:, 1]) - ref[mask, 1]).max())

    return max(errors)


def test_geometry_shape_and_ends(cst):
    xy = cst.generate_geometry(np.ones(cst.n_parameters) * 0.1)

    assert xy.shape == (2 * cst.n_points - 1, 2)
    np.testing.assert_allclose(xy[0], [1., 0.], atol=1e-12)
    np.testing.assert_allclose(xy[cst.n_points - 1], [0., 0.], atol=1e-12)
    np.testing.assert_allclose(xy[-1], [1., 0.], atol=1e-12)


def test_wrong_number_of_parameters(cst):
    with pytest.raises(ValueError):
        cst.generate_geometry(np.zeros(cst.n_parameters - 1))


@pytest.mark.parametrize("m,p,t", [(0, 0, 12), (2, 4, 12), (6, 7, 18)])
def test_fit_naca4(cst, m, p, t):
    xy_ref = naca4_surface(X_COORDS, m, p, t)
    params = cst.fit(xy_ref)

    assert _max_error(cst, xy_ref, params) < FIT_TOL
    assert cst.is_valid(params)
    assert np.all((params >= cst.lower_bounds) & (params <= cst.upper_bounds))


def test_initial_parameters_any_start(cst):
    # The .dat file starts at the LE (not at the TE as in the Selig format)
    params = cst.get_initial_parameters(np.loadtxt(NACA0012))

    assert _max_error(cst, naca4_surface(X_COORDS, 0, 0, 12), params) < FIT_TOL


def test_bounds_absolute(cst):
    bounds = cst.get_design_bounds()

    assert list(bounds) == cst.names
    assert all(lo < hi for lo, hi in bounds.values())


def test_relative_mode():
    cst    = CSTParametrization(relative_mode=True)
    xy_ref = naca4_surface(X_COORDS, 2, 4, 12)

    # Bounds need the reference in relative mode
    with pytest.raises(RuntimeError):
        cst.get_design_bounds()

    params = cst.get_initial_parameters(xy_ref)
    bounds = np.array(list(cst.get_design_bounds().values()))

    # The relative box is the absolute box shifted by the reference
    np.testing.assert_allclose(bounds[:, 0] + params, cst.lower_bounds)
    np.testing.assert_allclose(bounds[:, 1] + params, cst.upper_bounds)
    np.testing.assert_allclose(cst.generate_perturbed_geometry(np.zeros(cst.n_parameters)), cst.reference_geometry)
