#!/usr/bin/env python
#
# PEDRI Base Parametrization.
#
# Abstract base class for the airfoil parametrization methods.
#
# Last rev: 11/12/2026

from abc import ABC, abstractmethod

import numpy as np


class BaseParametrization(ABC):
    r'''
    Base interface for airfoil parametrization methods.
    '''

    def __init__(self, n_points=200, relative_mode:bool=False):
        '''
        Build the parametrization.

        Args:
            n_points (int, optional): Number of points used to discretize the airfoil (default: ``200``).
            relative_mode (bool, optional): If True, the optimizer parameters are perturbations of the reference parameters; if False, they are the absolute parameters (default: ``False``).
        '''
        if n_points < 2:
            raise ValueError("n_points must be at least 2.")

        self.n_points = n_points
        self.reference_parameters = None
        self.relative_mode = relative_mode


    @abstractmethod
    def get_initial_parameters(self, target_airfoil=None):
        '''
        Determine the reference parameters from a target airfoil.

        Args:
            target_airfoil (optional): Description of the target airfoil; its type depends on the parametrization (default: ``None``).

        Returns:
            np.ndarray: Reference parameters.
        '''

        raise NotImplementedError


    @abstractmethod
    def generate_geometry(self, params):
        '''
        Generate the airfoil coordinates from absolute parameters.

        Args:
            params (np.ndarray): Absolute parameters with shape (n_parameters,).

        Returns:
            np.ndarray: Airfoil xy coordinates with shape (n_points, 2).
        '''

        raise NotImplementedError


    def generate_perturbed_geometry(self, params:np.ndarray) -> np.ndarray:
        '''
        Generate a new geometry from the candidate parameters coming from the optimizer.

        Args:
            params (np.ndarray): Candidate parameters with shape (n_parameters,). If relative_mode=True, they are perturbations of the reference parameters (X = X_ref + AX); otherwise, they are the absolute parameters.

        Returns:
            np.ndarray: Airfoil xy coordinates with shape (n_points, 2).
        '''

        params = np.asarray(params, dtype=float)

        if self.relative_mode:
            if self.reference_parameters is None:
                raise RuntimeError("Call get_initial_parameters() before generating geometry.")
            if params.shape != self.reference_parameters.shape:
                raise ValueError("Perturbations must have the same shape as reference_parameters.")

            params = self.reference_parameters + params

        return self.generate_geometry(params)
