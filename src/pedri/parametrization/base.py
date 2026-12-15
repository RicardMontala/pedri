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

# Chordwise range of the curvature check. The nose is excluded because its curvature is
# large by construction (about 63 for a NACA 0012), and so is the TE end.
CURVATURE_X_MIN = 0.05
CURVATURE_X_MAX = 0.99
# Maximum curvature allowed in that range. NACA4 airfoils of the bounds sweep reach about 4.1 and
# those of the NACA_BO example (t up to 50 %) about 8.5; the wavy optima found reached 11 to 13
CURVATURE_LIMIT = 8.
# Curvature below which a surface is taken as flat, so that the sign changes of its numerical
# noise are not counted as inflection points
CURVATURE_FLAT = 0.5
# Maximum number of inflection points on each surface. A NACA4 airfoil has none on the upper
# surface and at most 2 on the lower one; wavy airfoils have several
MAX_INFLECTIONS_UPPER = 0
MAX_INFLECTIONS_LOWER = 2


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
        Check that the airfoil generated from the candidate parameters is acceptable: it physically
        exists, i.e., the upper surface is above the lower surface everywhere (see check_thickness()),
        and it is not wavy (see check_curvature()). It only looks at the coordinates, so it works for
        any parametrization, and it is meant to be called before asking the solver for Cl and Cd.

        Args:
            params (np.ndarray): Candidate parameters with shape (n_parameters,), as for generate_perturbed_geometry().

        Returns:
            bool: True if the airfoil has positive thickness and is not wavy, False otherwise.
        '''

        xy = self.generate_perturbed_geometry(params)

        return self.check_thickness(xy) and self.check_curvature(xy)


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


    @staticmethod
    def surface_curvature(surface:np.ndarray, x_min:float=CURVATURE_X_MIN, x_max:float=CURVATURE_X_MAX) -> tuple[np.ndarray, np.ndarray]:
        '''
        Signed curvature of a surface y(x), y'' / (1 + y'^2)^(3/2), between x_min and x_max.
        Positive curvature bends upwards (e.g., the lower surface near the LE).

        Args:
            surface (np.ndarray): Surface coordinates with shape (N, 2), from LE to TE (see split_surfaces()).
            x_min (float, optional): Smallest x used (default: ``CURVATURE_X_MIN``).
            x_max (float, optional): Largest x used (default: ``CURVATURE_X_MAX``).

        Returns:
            tuple[np.ndarray, np.ndarray]: x and signed curvature at the points of the surface between x_min and x_max.
        '''

        surface = surface[np.argsort(surface[:, 0])]
        inside  = (surface[:, 0] > x_min) & (surface[:, 0] < x_max)
        x, y    = surface[inside, 0], surface[inside, 1]

        dydx   = np.gradient(y, x)
        d2ydx2 = np.gradient(dydx, x)

        return x, d2ydx2 / (1. + dydx**2)**1.5


    @staticmethod
    def check_curvature(xy:np.ndarray,
        curvature_limit:float=CURVATURE_LIMIT,
        max_inflections_upper:int=MAX_INFLECTIONS_UPPER,
        max_inflections_lower:int=MAX_INFLECTIONS_LOWER) -> bool:
        '''
        Check that the airfoil is not wavy: away from the nose (see CURVATURE_X_MIN and CURVATURE_X_MAX)
        the curvature of both surfaces is at most curvature_limit, and each surface has at most the
        given number of inflection points. Only the sign changes between points whose curvature is
        above CURVATURE_FLAT count as inflection points.

        Args:
            xy (np.ndarray): Airfoil coordinates with shape (N, 2), ordered TE -> upper -> LE -> lower -> TE, with the LE at (0, 0).
            curvature_limit (float, optional): Maximum curvature allowed (default: ``CURVATURE_LIMIT``).
            max_inflections_upper (int, optional): Maximum number of inflection points on the upper surface (default: ``MAX_INFLECTIONS_UPPER``).
            max_inflections_lower (int, optional): Maximum number of inflection points on the lower surface (default: ``MAX_INFLECTIONS_LOWER``).

        Returns:
            bool: True if the airfoil is not wavy, False otherwise.
        '''

        upper, lower = BaseParametrization.split_surfaces(xy)

        for surface, max_inflections in ((upper, max_inflections_upper), (lower, max_inflections_lower)):
            _, curvature = BaseParametrization.surface_curvature(surface)

            # Too large a curvature: sharp bumps
            if np.max(np.abs(curvature)) > curvature_limit:
                return False

            # Too many inflection points: waves
            signs = np.sign(curvature[np.abs(curvature) > CURVATURE_FLAT])
            if np.count_nonzero(np.diff(signs)) > max_inflections:
                return False

        return True
