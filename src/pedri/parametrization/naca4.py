#!/usr/bin/env python
#
# PEDRI NACA 4-digit Parametrization.
#
# Airfoil parametrization using the NACA 4-digit series.
#
# Last rev: 14/12/2026

import logging

import numpy as np

from pedri.parametrization.base import BaseParametrization
from pedri.parametrization.utils.naca4_utils import (
    naca4_surface,
)
from pedri.parametrization.utils.generic_utils import (
    construct_spline,
    order_airfoil,
    distribute_points,
)

logger = logging.getLogger(__name__)


class NACA4Parametrization(BaseParametrization):
    r'''
    Airfoil parametrization using the NACA 4-digit parametrization.

    The free parameters are the following 3 parameters (e.g., NACA 2412):

    - m: maximum camber as a percentage of the chord (1st digit, e.g., 2%).
    - p: position of the maximum camber, in tenths of the chord (2nd digit, e.g., 40%).
    - t: maximum thickness as a percentage of the chord (last two digits, e.g., 12%).
    '''

    def __init__(
            self,
            n_points=100,
            relative_mode=False,
        ):
            '''
            Build the NACA 4-digit parametrization.

            Args:
                n_points (int, optional): Number of points along the chord, with a cosine distribution (default: ``100``).
                relative_mode (bool, optional): If True, the optimizer parameters are perturbations of the reference [m, p, t] (default: ``False``).
            '''
            super().__init__(n_points=n_points, relative_mode=relative_mode)

            self.n_parameters = 3

            self.reference_parameters = None
            self.reference_geometry = None
            self.reference_x = None


    def get_initial_parameters(self, target_airfoil:str) -> np.ndarray:
        '''
        From a string with the 4 digits of the initial NACA airfoil,
        return the parameters to be optimized. It also stores the reference geometry.

        Args:
            target_airfoil (str): Four digits describing the initial NACA airfoil, e.g., '2412'.

        Returns:
            np.ndarray: The 3 parameters describing the airfoil, [m, p, t].
        '''

        if len(target_airfoil) != 4 or not target_airfoil.isdigit():
            raise ValueError(
                "A 4-digit NACA airfoil must be defined using exactly "
                f"4 digits. Instead, '{target_airfoil}' was provided."
            )

        m = int(target_airfoil[0])
        p = int(target_airfoil[1])
        t = int(target_airfoil[2:4])

        self.reference_parameters = np.array([m, p, t])

        beta = np.linspace(0.0, np.pi, self.n_points)
        self.reference_x = 0.5 * (1.0 - np.cos(beta)) # Cosinus x-distribution [0, 1]

        self.reference_geometry = self.generate_geometry(self.reference_parameters)

        return self.reference_parameters.copy()


    def generate_geometry(self, params, x_coords=None):
        '''
        Generate the geometry from the NACA parameters.

        Args:
            params (np.ndarray): NACA 4-digit parameters [m, p, t].
            x_coords (np.ndarray, optional): Chordwise locations at which to evaluate the airfoil. If None, the reference x coordinates are used (default: ``None``).

        Returns:
            np.ndarray: Airfoil xy coordinates with shape (2*n_points - 1, 2).
        '''

        if params.size != self.n_parameters:
            raise ValueError(
                f"Expected {self.n_parameters} parameters, "
                f"got {params.size}."
            )

        if x_coords is None:
            if self.reference_x is None:
                raise RuntimeError(
                    "Call get_initial_parameters() first, or provide "
                    "x_coords explicitly."
                )
            x_coords = self.reference_x

        return naca4_surface(x_coords, params[0], params[1], params[2])


    def is_valid(self, params):
        '''
        Check that the candidate parameters define a NACA 4-digit airfoil and that the airfoil is
        acceptable (positive thickness and no waves, see BaseParametrization.is_valid()). Parameters
        outside the NACA definition make the sample invalid instead of stopping the run.

        Args:
            params (np.ndarray): Candidate parameters [m, p, t] (or their perturbations in relative mode), as for generate_perturbed_geometry().

        Returns:
            bool: True if the parameters define an acceptable NACA 4-digit airfoil, False otherwise.
        '''
        m, p, t = self.reference_parameters + params if self.relative_mode else params

        # The NACA definition needs non-negative camber (m >= 0), a camber position inside the
        # chord (0 <= p < 10, in tenths), a positive camber position for a cambered airfoil
        # (the camber line divides by p) and a positive thickness (see naca4_surface())
        if m < 0. or not 0. <= p < 10. or (m > 0. and p == 0.) or t <= 0.:
            return False

        return super().is_valid(params)
         
        
