#!/usr/bin/env python
#
# PEDRI Base Parametrization.
#
# Abstract base class for the airfoil parametrization methods.
#
# Last rev: 14/12/2026

from abc import ABC, abstractmethod

import numpy as np

# Chordwise range of the thickness check. The ends are excluded because there the
# thickness tends to 0 by construction (round LE and closed TE), so valid airfoils
# such as the NACA 0012 are not rejected.
THICKNESS_X_MIN = 1e-3
THICKNESS_X_MAX = 0.99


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


    def is_valid(self, params:np.ndarray) -> bool:
        '''
        Check that the airfoil generated from the candidate parameters physically exists:
        the upper surface is above the lower surface everywhere (see check_thickness()).
        It only looks at the coordinates, so it works for any parametrization, and it is
        meant to be called before asking the solver for Cl and Cd.

        Args:
            params (np.ndarray): Candidate parameters with shape (n_parameters,), as for generate_perturbed_geometry().

        Returns:
            bool: True if the airfoil has positive thickness, False otherwise.
        '''

        return self.check_thickness(self.generate_perturbed_geometry(params))


    @staticmethod
    def split_surfaces(xy:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        '''
        Split airfoil coordinates into the upper and lower surfaces, both ordered from LE to TE.

        The LE is the point closest to the origin, not the one with minimum x: in a cambered
        airfoil the upper surface moves slightly forward near the nose (x_u = x_c - y_t*sin(theta))
        and some of its points have x < 0, so argmin(x) would fall on the upper surface.

        Args:
            xy (np.ndarray): Airfoil coordinates with shape (N, 2), ordered TE -> upper -> LE -> lower -> TE, with the LE at (0, 0).

        Returns:
            tuple[np.ndarray, np.ndarray]: Upper and lower surface coordinates, both from LE to TE and both including the LE point.
        '''

        le_idx = int(np.argmin(xy[:, 0]**2 + xy[:, 1]**2))
        upper  = xy[:le_idx + 1][::-1]  # stored from TE to LE, so it is reversed
        lower  = xy[le_idx:]            # already from LE to TE

        return upper, lower


    @staticmethod
    def check_thickness(xy:np.ndarray, x_min:float=THICKNESS_X_MIN, x_max:float=THICKNESS_X_MAX) -> bool:
        '''
        Check that the upper surface is strictly above the lower surface between x_min and x_max.
        A reasonable minimum thickness (e.g., for spars) is a constraint of the objective function,
        not of geometric validity, so only a positive thickness is required here.

        Args:
            xy (np.ndarray): Airfoil coordinates with shape (N, 2), ordered TE -> upper -> LE -> lower -> TE, with the LE at (0, 0).
            x_min (float, optional): Smallest x checked (default: ``THICKNESS_X_MIN``).
            x_max (float, optional): Largest x checked (default: ``THICKNESS_X_MAX``).

        Returns:
            bool: True if the thickness is positive at every checked x, False otherwise.
        '''

        upper, lower = BaseParametrization.split_surfaces(xy)

        # np.interp needs increasing x. Near the LE of a cambered airfoil the points of
        # each surface are not quite sorted, so each surface is sorted first
        upper = upper[np.argsort(upper[:, 0])]
        lower = lower[np.argsort(lower[:, 0])]

        # Check points: the x of the upper surface, without the ends
        x_check = upper[:, 0]
        x_check = x_check[(x_check > x_min) & (x_check < x_max)]

        # Both surfaces evaluated at the same x (the lower surface may have other x)
        y_upper = np.interp(x_check, upper[:, 0], upper[:, 1])
        y_lower = np.interp(x_check, lower[:, 0], lower[:, 1])

        return bool(np.all(y_upper - y_lower > 0.))
