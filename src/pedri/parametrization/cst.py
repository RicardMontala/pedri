#!/usr/bin/env python
#
# PEDRI CST Parametrization.
#
# Airfoil parametrization using the Class-Shape Transformation (CST) of Kulfan.
#
# Last rev: 15/12/2026

from math import comb

import numpy as np

from pedri.parametrization.base import BaseParametrization
from pedri.parametrization.utils.generic_utils import (
    bounds_from_naca4,
    construct_spline,
    order_airfoil,
)

# Bounds of the TE thickness (in chords) in Kulfan mode. The NACA4 sweep cannot give them, since
# all its airfoils have a closed TE. The upper value is the one used in pyLOM; the lower one is 0
# so that airfoils with a closed TE are inside the bounds
TE_THICKNESS_BOUNDS = (0., 0.01)


class CSTParametrization(BaseParametrization):
    r'''
    Airfoil parametrization using the Class-Shape Transformation (CST) of Kulfan.

    Each surface is y(x) = C(x)*S(x), with the class function C(x) = x^N1*(1 - x)^N2 and the
    shape function S(x) = sum_i A_i*K_i*x^i*(1 - x)^(n - i), a Bernstein polynomial of degree
    n = n_coeffs - 1. The TE is closed (y = 0 at x = 1).

    The free parameters are the Bernstein coefficients of both surfaces, ordered as
    [Aupper_0, ..., Aupper_<n>, Alower_0, ..., Alower_<n>].

    In Kulfan mode the parametrization is the "CST with LEM" of aerosandbox (get_kulfan_coordinates()),
    which adds two parameters at the end, [..., LE_weight, TE_thickness]:

    - The leading edge modification of Kulfan, LE_weight*x*(1 - x)^(n_coeffs + 0.5), added to both surfaces.
    - The TE thickness t, added as +x*t/2 to the upper surface and -x*t/2 to the lower one.

    With n_coeffs=8, N1=0.5 and N2=1 these are the parameters NeuralFoil works with.
    '''

    def __init__(self,
        n_coeffs:int=4,
        N1:float=0.5,
        N2:float=1.,
        n_points:int=100,
        relative_mode:bool=False,
        kulfan:bool=False):
        '''
        Build the CST parametrization. The design bounds are computed here from a sweep of
        NACA 4-digit airfoils (see bounds_from_naca4()).

        Args:
            n_coeffs (int, optional): Number of Bernstein coefficients per surface (default: ``4``).
            N1 (float, optional): Exponent of the class function at the LE; 0.5 gives a round LE (default: ``0.5``).
            N2 (float, optional): Exponent of the class function at the TE; 1 gives a sharp TE (default: ``1.``).
            n_points (int, optional): Number of points along the chord, with a cosine distribution (default: ``100``).
            relative_mode (bool, optional): If True, the optimizer parameters are perturbations of the reference coefficients (default: ``False``).
            kulfan (bool, optional): If True, add the LE weight and the TE thickness to the parameters (default: ``False``).
        '''
        super().__init__(n_points=n_points, relative_mode=relative_mode)

        self.n_coeffs     = n_coeffs
        self.N1           = N1
        self.N2           = N2
        self.kulfan       = kulfan
        self.n_parameters = 2 * n_coeffs + (2 if kulfan else 0)
        self.names        = [f"Aupper_{i}" for i in range(n_coeffs)] + [f"Alower_{i}" for i in range(n_coeffs)]
        if kulfan:
            self.names += ["LE_weight", "TE_thickness"]

        self.x_coords = 0.5 * (1. - np.cos(np.linspace(0., np.pi, n_points)))  # cosine distribution

        self.reference_parameters = None
        self.reference_geometry   = None

        self.lower_bounds, self.upper_bounds = bounds_from_naca4(self.fit)

        # The NACA4 sweep has a closed TE, so it gives no range for the TE thickness
        if kulfan:
            self.lower_bounds[-1], self.upper_bounds[-1] = TE_THICKNESS_BOUNDS


    # Methods
    def fit(self, xy:np.ndarray) -> np.ndarray:
        '''
        Find the CST coefficients that best match the given airfoil (least squares on each surface).
        Points with x slightly outside [0, 1] (e.g., the nose of a cambered NACA4) are moved to the ends.
        In Kulfan mode both surfaces are fitted together, since the LE weight and the TE thickness are
        shared, and, as in aerosandbox, a negative TE thickness is fitted again with a closed TE.

        Args:
            xy (np.ndarray): Airfoil coordinates with shape (N, 2), ordered TE -> upper -> LE -> lower -> TE, with the LE at (0, 0) and the TE at (1, 0).

        Returns:
            np.ndarray: CST coefficients with shape (n_parameters,).
        '''
        upper, lower = self.split_surfaces(xy)
        x_upper      = np.clip(upper[:, 0], 0., 1.)
        x_lower      = np.clip(lower[:, 0], 0., 1.)

        # Plain CST: each surface is fitted on its own
        if not self.kulfan:
            a_upper = np.linalg.lstsq(self._basis(x_upper), upper[:, 1], rcond=None)[0]
            a_lower = np.linalg.lstsq(self._basis(x_lower), lower[:, 1], rcond=None)[0]
            return np.concatenate([a_upper, a_lower])

        # Kulfan: one system for both surfaces, with the columns ordered as the parameters
        A = np.block([
            [self._basis(x_upper), np.zeros((len(x_upper), self.n_coeffs)), self._le_mode(x_upper)[:, None],  x_upper[:, None] / 2.],
            [np.zeros((len(x_lower), self.n_coeffs)), self._basis(x_lower), self._le_mode(x_lower)[:, None], -x_lower[:, None] / 2.],
        ])
        b = np.concatenate([upper[:, 1], lower[:, 1]])

        params = np.linalg.lstsq(A, b, rcond=None)[0]

        # A negative TE thickness means that the surfaces cross at the TE: fit again with a closed TE
        if params[-1] < 0.:
            params = np.append(np.linalg.lstsq(A[:, :-1], b, rcond=None)[0], 0.)

        return params


    def get_initial_parameters(self,
        target_airfoil:np.ndarray,
        split_points:np.ndarray|None=np.array([[0.2,1.0],[1.0,0.0],[0.2,-1.0]])) -> np.ndarray:
        '''
        From a list of xy points defining the airfoil geometry, fit the parametrization (see fit()).
        As in BezierParametrization, the points are first rebuilt with cubic splines (see construct_spline())
        and ordered TE -> upper -> LE -> lower -> TE (see order_airfoil()), so they may start anywhere
        along the contour. It also stores the reference parameters and geometry.

        Args:
            target_airfoil (np.ndarray): (x,y) points of the airfoil with shape (N, 2), ordered along the contour, usually the .dat file from airfoiltools.com, with the LE at (0, 0) and the TE at (1, 0).
            split_points (np.ndarray, optional): Coordinates of the n_split points, with shape (n_split, 2), at which the spline is split into separate segments. If None, a single spline is constructed using all the input points. The default points split the geometry into the upper surface, the leading-edge region and the lower surface (default: ``[[0.2,1.0],[1.0,0.0],[0.2,-1.0]]``).

        Returns:
            np.ndarray: Reference CST coefficients with shape (n_parameters,).
        '''
        xy = construct_spline(target_airfoil, n_points=self.n_points, split_points=split_points)
        xy = order_airfoil(xy)

        self.reference_parameters = self.fit(xy)
        self.reference_geometry   = self.generate_geometry(self.reference_parameters)

        return self.reference_parameters.copy()


    def get_design_bounds(self) -> dict[str, tuple[float, float]]:
        '''
        Return the design bounds from the NACA4 sweep. In relative mode the same box is shifted
        by the reference parameters, so that it bounds the perturbations.

        Returns:
            dict[str, tuple[float, float]]: Bounds named as in names, ready to use as the optimizer pbounds.
        '''
        lower, upper = self.lower_bounds, self.upper_bounds

        # The perturbations are relative to the reference, which must exist
        if self.relative_mode:
            if self.reference_parameters is None:
                raise RuntimeError("Call get_initial_parameters() before get_design_bounds() in relative mode.")
            lower = lower - self.reference_parameters
            upper = upper - self.reference_parameters

        return {name: (float(lo), float(hi)) for name, lo, hi in zip(self.names, lower, upper)}


    def generate_geometry(self, params:np.ndarray, x_coords:np.ndarray|None=None) -> np.ndarray:
        '''
        Generate the geometry from absolute CST coefficients.

        Args:
            params (np.ndarray): Absolute CST coefficients with shape (n_parameters,).
            x_coords (np.ndarray, optional): Chordwise locations in [0, 1], sorted in ascending order, at which to evaluate both surfaces. If None, the cosine distribution of n_points is used (default: ``None``).

        Returns:
            np.ndarray: Airfoil xy coordinates ordered TE -> upper -> LE -> lower -> TE, with shape (2*len(x_coords) - 1, 2).
        '''
        # The coefficients of both surfaces must be given
        if params.size != self.n_parameters:
            raise ValueError(f"Expected {self.n_parameters} parameters, got {params.size}.")

        if x_coords is None:
            x_coords = self.x_coords

        B       = self._basis(x_coords)
        y_upper = B @ params[:self.n_coeffs]
        y_lower = B @ params[self.n_coeffs:2 * self.n_coeffs]

        # Kulfan: LE modification on both surfaces and TE thickness split between them
        if self.kulfan:
            le_weight, te_thickness = params[-2:]
            y_upper += le_weight * self._le_mode(x_coords) + x_coords * te_thickness / 2.
            y_lower += le_weight * self._le_mode(x_coords) - x_coords * te_thickness / 2.

        # Upper surface reversed (TE -> LE) and lower surface (LE -> TE), without repeating the LE
        x = np.concatenate([x_coords[::-1], x_coords[1:]])
        y = np.concatenate([y_upper[::-1], y_lower[1:]])

        return np.column_stack([x, y])


    def _basis(self, x:np.ndarray) -> np.ndarray:
        '''
        CST basis functions: column i is C(x)*K_i*x^i*(1 - x)^(n - i), so that y = basis @ A.

        Args:
            x (np.ndarray): Chordwise locations in [0, 1] with shape (n_x,).

        Returns:
            np.ndarray: Basis matrix with shape (n_x, n_coeffs).
        '''
        n = self.n_coeffs - 1
        C = x**self.N1 * (1. - x)**self.N2

        return np.column_stack([C * comb(n, i) * x**i * (1. - x)**(n - i) for i in range(self.n_coeffs)])


    def _le_mode(self, x:np.ndarray) -> np.ndarray:
        '''
        Shape of the leading edge modification of Kulfan, x*(1 - x)^(n_coeffs + 0.5), as in aerosandbox.

        Args:
            x (np.ndarray): Chordwise locations in [0, 1] with shape (n_x,).

        Returns:
            np.ndarray: LE modification shape with shape (n_x,).
        '''
        return x * (1. - x)**(self.n_coeffs + 0.5)
