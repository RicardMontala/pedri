#!/usr/bin/env python
#
# PEDRI tests: Bayesian Optimizer.
#
# Tests of the seed of the Bayesian optimizer: reproducible suggestions and checkpoints.
#
# Last rev: 15/12/2026

import numpy as np
import torch

from pedri.optimizer import BayesianOptimizer

PBOUNDS = {"x1": (-5., 10.), "x2": (0., 15.)}


def _data():
    # Fixed training data, so that only the seed of the optimizer can make two runs differ
    rng = np.random.default_rng(0)
    X   = rng.uniform([-5., 0.], [10., 15.], (12, 2))
    y   = -((X[:, 1] - 0.13 * X[:, 0]**2 + 1.6 * X[:, 0] - 6.)**2 + 10. * np.cos(X[:, 0]))

    return X, y.reshape(-1, 1)


def _suggest(seed, parameter_types=None):
    optimizer = BayesianOptimizer(pbounds=PBOUNDS, parameter_types=parameter_types, seed=seed)
    optimizer.initialize(*_data())

    return optimizer.suggest(4)


def test_same_seed_same_suggestions():
    np.testing.assert_array_equal(_suggest(42), _suggest(42))


def test_same_seed_mixed_parameters():
    types = {"x1": "continuous", "x2": "discrete"}

    np.testing.assert_array_equal(_suggest(42, types), _suggest(42, types))


def test_global_generator_untouched():
    # The seed only applies inside the optimizer: the global torch generator continues as before
    torch.manual_seed(0)
    expected = torch.rand(3)

    torch.manual_seed(0)
    _suggest(42)

    torch.testing.assert_close(torch.rand(3), expected)


def test_seed_in_checkpoint(tmp_path):
    optimizer = BayesianOptimizer(pbounds=PBOUNDS, seed=42)
    optimizer.initialize(*_data())
    optimizer.save_checkpoint(path=str(tmp_path))

    restored = BayesianOptimizer.load_checkpoint(path=str(tmp_path))

    assert restored.seed == 42
    np.testing.assert_array_equal(restored.suggest(4), optimizer.suggest(4))
