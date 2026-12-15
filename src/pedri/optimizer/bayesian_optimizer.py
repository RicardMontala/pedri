#!/usr/bin/env python
#
# PEDRI Bayesian Optimizer.
#
# Bayesian optimization with a BoTorch Gaussian process and the qLogExpectedImprovement acquisition.
#
# Last rev: 15/12/2026

import os
import logging
import numpy as np
import torch

# https://botorch.org/
# https://github.com/meta-pytorch/botorch
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import (optimize_acqf,
                           optimize_acqf_mixed_alternating,)
from botorch.utils.sampling import manual_seed
from gpytorch.mlls import ExactMarginalLogLikelihood

from pedri.optimizer.base_optimizer import BaseOptimizer

logger = logging.getLogger(__name__)


class BayesianOptimizer(BaseOptimizer):
    r'''
    Bayesian Optimization using BoTorch SingleTaskGP and qLogExpectedImprovement.
    Discrete parameters are optimized as integers between their bounds.
    '''

    def __init__(
        self,
        pbounds: dict[str, tuple[float, float]],
        parameter_types: dict[str, str] | None = None,
        convergence_threshold: float = 0.1,
        convergence_patience: int = 5,
        max_iterations: int = 50,
        dtype: torch.dtype = torch.double,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ):
        '''
        Build the Bayesian optimizer.

        Args:
            pbounds (dict[str, tuple[float, float]]): Parameter names as keys and (min, max) bounds as values.
            parameter_types (dict[str, str], optional): Parameter names as keys and 'discrete' or 'continuous' as values. If None, all parameters are continuous (default: ``None``).
            convergence_threshold (float, optional): Relative change threshold (%) defining convergence (default: ``0.1``).
            convergence_patience (int, optional): Number of consecutive iterations below the threshold required to converge (default: ``5``).
            max_iterations (int, optional): Maximum allowable optimization iterations (default: ``50``).
            dtype (torch.dtype, optional): Data type of the torch tensors (default: ``torch.double``).
            device (str or torch.device, optional): Device where the Gaussian process is fitted (default: ``"cpu"``).
            seed (int, optional): Seed of the random steps of BoTorch (Monte Carlo sampler of the acquisition, random restarts of its optimization and of the GP fit), to reproduce runs. If None, every run differs (default: ``None``).
        '''
        super().__init__(
            pbounds=pbounds,
            parameter_types=parameter_types,
            convergence_threshold=convergence_threshold,
            convergence_patience=convergence_patience,
            max_iterations=max_iterations,
        )

        self.dtype = dtype
        self.device = torch.device(device)
        self.seed = seed

        # PyTorch Tensor Bounds: shape (2, n_parameters)
        # [[lower_1, lower_2, ...],
        #  [upper_1, upper_2, ...]]
        self.bounds = torch.tensor(
            [
                [pbounds[name][0] for name in pbounds],
                [pbounds[name][1] for name in pbounds],
            ],
            dtype=self.dtype,
            device=self.device,
        )

        self.model: SingleTaskGP | None = None

        # For 'discrete' parameters, construct candidate arrays
        # e.g., {1: [0..9], 3: [2..3]} means that parameters 1 and 3
        # are discrete with the corresponding candidate values
        self.discrete_dims = {}
        for idx, name in enumerate(self.parameter_names):
            if self.parameter_types[name] == "discrete":
                # Extract lower and upper bounds for this parameter
                min_val = int(self.bounds[0, idx].item())
                max_val = int(self.bounds[1, idx].item())
                
                # Map feature index -> list of allowed values
                self.discrete_dims[idx] = list(range(min_val, max_val + 1))


    def _fit_model(self) -> None:
        '''
        Fit the Gaussian Process regression model to the available
        (training_X, training_y) data.
        '''

        if self.training_X is None or self.training_y is None:
            return

        logger.info(f"Fitting GP with {self.training_X.shape[0]} samples...")

        train_X_t = torch.tensor(self.training_X, dtype=self.dtype, device=self.device)
        train_y_t = torch.tensor(self.training_y, dtype=self.dtype, device=self.device)

        self.model = SingleTaskGP(
            train_X=train_X_t,
            train_Y=train_y_t,
            input_transform=Normalize(d=self.n_parameters),
            outcome_transform=Standardize(m=1),
        )

        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        with manual_seed(self._step_seed()):
            fit_gpytorch_mll(mll)


    def suggest(self, n_samples: int) -> np.ndarray:
        '''
        Suggest new candidate parameter sets via qLogExpectedImprovement.

        Args:
            n_samples (int): Desired number of new parameter sets.

        Returns:
            np.ndarray: New parameter sets with shape (n_samples, n_parameters).
        '''
        
        if self.model is None or self.training_y is None:
            raise RuntimeError("The Bayesian model has not been initialized.")

        train_y_t = torch.tensor(self.training_y, dtype=self.dtype, device=self.device)

        # BoTorch draws its random numbers from the global torch generator: they are seeded
        # inside this block only, and the generator state is restored afterwards
        with manual_seed(self._step_seed()):
            acquisition = qLogExpectedImprovement(
                model=self.model,
                best_f=train_y_t.max(),
            )

            if len(self.discrete_dims) == 0:
                # All parameters are continuous
                candidates, acquisition_value = optimize_acqf(
                    acq_function=acquisition,
                    bounds=self.bounds,
                    q=n_samples,
                    num_restarts=10,
                    raw_samples=512,
                )

            else:
                # Mixed discrete/continuous parameters
                candidates, acquisition_value = optimize_acqf_mixed_alternating(
                    acq_function=acquisition,
                    bounds=self.bounds,
                    discrete_dims=self.discrete_dims,
                    q=n_samples,
                    num_restarts=10,
                    raw_samples=512,
                )

        return candidates.detach().cpu().numpy()


    def _step_seed(self) -> int | None:
        '''
        Seed of the current step: the optimizer seed plus the number of training samples, so that
        each iteration draws different random numbers and a run restarted from a checkpoint draws
        the same ones as the original run.

        Returns:
            int or None: Seed of the step, or None if the optimizer has no seed.
        '''

        # No seed: BoTorch draws fresh random numbers
        if self.seed is None:
            return None

        return self.seed + self.training_X.shape[0]


    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        '''
        Predict the objective values for the given input points with the Gaussian process.

        Args:
            X (np.ndarray): Input points with shape (n_points, n_parameters).

        Returns:
            tuple[np.ndarray, np.ndarray]: Predicted mean and standard deviation, each with shape (n_points,).
        '''

        if self.model is None:
            raise RuntimeError("The GP model has not been initialized.")

        X_tensor = torch.as_tensor(X, dtype=self.dtype, device=self.device)

        with torch.no_grad():
            posterior = self.model.posterior(X_tensor)
            mean = posterior.mean.squeeze(-1)
            std = posterior.variance.sqrt().squeeze(-1)

        return (
            mean.detach().cpu().numpy(),
            std.detach().cpu().numpy(),
        )


    def _get_extra_state(self) -> dict:
        '''
        Return the properties specific to this optimizer
        so that save_checkpoint() stores them.

        Returns:
            dict: Data type, device and seed.
        '''
        
        return {"dtype": self.dtype, "device": str(self.device), "seed": self.seed}


    @classmethod
    def _build_from_checkpoint(cls, checkpoint: dict) -> "BayesianOptimizer":
        '''
        Provide the specific class constructor for this optimizer so that
        the class can be properly restored by load_checkpoint().

        Args:
            checkpoint (dict): Checkpoint data as written by save_checkpoint().

        Returns:
            BayesianOptimizer: New optimizer instance.
        '''

        extra = checkpoint.get("extra_state", {})
        return cls(
            pbounds=checkpoint["pbounds"],
            parameter_types=checkpoint["parameter_types"],
            convergence_threshold=checkpoint["convergence_threshold"],
            convergence_patience=checkpoint["convergence_patience"],
            max_iterations=checkpoint["max_iterations"],
            dtype=extra.get("dtype", torch.double),
            device=extra.get("device", "cpu"),
            seed=extra.get("seed"),
        )