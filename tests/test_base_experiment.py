#!/usr/bin/env python
#
# PEDRI tests: Experiment.
#
# Tests of the replacement of non-finite objectives in the Experiment.
#
# Last rev: 14/12/2026

from types import SimpleNamespace

import numpy as np
import pytest

from pedri import Experiment


def _experiment(training_y=None):
    # Only the optimizer history is used by replace_invalid(), so a simple stand-in is enough
    return Experiment(optimizer=SimpleNamespace(training_y=training_y), solver=None)


def test_all_valid_unchanged():
    y = np.array([0.1, 0.3, 0.2])

    np.testing.assert_array_equal(_experiment().replace_invalid(y), y)


def test_worst_of_batch():
    y = np.array([0.1, np.nan, 0.3, np.inf])

    np.testing.assert_array_equal(_experiment().replace_invalid(y), [0.1, 0.1, 0.3, 0.1])


def test_worst_of_history():
    y = np.array([0.1, np.nan])

    np.testing.assert_array_equal(_experiment(np.array([[0.5], [-0.2]])).replace_invalid(y), [0.1, -0.2])


def test_no_finite_value():
    with pytest.raises(RuntimeError):
        _experiment().replace_invalid(np.array([np.nan, np.nan]))
