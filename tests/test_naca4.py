#!/usr/bin/env python
#
# PEDRI tests: NACA4 Parametrization.
#
# Tests of the validity check of the NACA 4-digit parametrization.
#
# Last rev: 14/12/2026

import numpy as np
import pytest

from pedri.parametrization import NACA4Parametrization


@pytest.fixture
def naca():
    naca = NACA4Parametrization(relative_mode=True)
    naca.get_initial_parameters('2412')
    return naca


@pytest.mark.parametrize("perturbation", [[0, -4, 0],   # p = 0 with camber
                                          [0, 0, -12],  # t = 0
                                          [0, 6, 0],    # p = 10, outside the chord
                                          [-3, 0, 0]])  # negative camber
def test_outside_naca_definition(naca, perturbation):
    assert not naca.is_valid(np.array(perturbation, dtype=float))


def test_reference_valid(naca):
    assert naca.is_valid(np.zeros(3))
