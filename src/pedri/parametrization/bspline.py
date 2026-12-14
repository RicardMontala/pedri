#!/usr/bin/env python
#
# PEDRI B-spline Parametrization.
#
# Airfoil parametrization using one clamped B-spline curve per surface.
#
# Last rev: 14/12/2026

import numpy as np

from scipy.interpolate import BSpline

from pedri.parametrization.base import BaseParametrization
from pedri.parametrization.utils.generic_utils import (
    bounds_from_naca4,
    construct_spline,
    order_airfoil,
)

# Number of samples of the table x(u) used to find the curve parameter u of a given x
U_TABLE_SIZE = 20001


class BSplineParametrization(BaseParametrization):
    r'''
    Airfoil parametrization using one clamped B-spline curve (x(u), y(u)) per surface,
    with u from 0 (LE) to 1 (TE). The control points of each surface are:

    - P_0 = (0, 0): fixed, the curve starts at the LE (clamped knot vector).
    - P_1 = (0, y_1): free, right above or below P_0, so the curve leaves the LE vertically (round nose).
    - P_2, ..., P_n: free, with x following a cosine distribution.
    - P_last = (1, 0): fixed, closed TE.

    The x of the control points are fixed and equal on both surfaces. The free parameters are
    their y, ordered as [Yupper_0, ..., Yupper_<n>, Ylower_0, ..., Ylower_<n>].
    '''

    def __init__(self,
        n_ctrl:int=4,
        degree:int=3,
        n_points:int=100,
        relative_mode:bool=False):
        '''
        Build the B-spline parametrization. The design bounds are computed here from a sweep of
        NACA 4-digit airfoils (see bounds_from_naca4()).

        Args:
            n_ctrl (int, optional): Number of free control points per surface (default: ``4``).
            degree (int, optional): Degree of the B-spline; 3 gives continuous curvature (default: ``3``).
            n_points (int, optional): Number of points along the chord, with a cosine distribution (default: ``100``).
            relative_mode (bool, optional): If True, the optimizer parameters are perturbations of the reference control points (default: ``False``).
        '''
        super().__init__(n_points=n_points, relative_mode=relative_mode)

        self.n_ctrl       = n_ctrl
        self.degree       = degree
        self.n_parameters = 2 * n_ctrl
        self.names        = [f"Yupper_{i}" for i in range(n_ctrl)] + [f"Ylower_{i}" for i in range(n_ctrl)]

        # x of the control points: P_0 and P_1 at x = 0 and the rest with a cosine distribution up to x = 1
        n_total     = n_ctrl + 2
        self.x_ctrl = np.concatenate([[0., 0.], 0.5 * (1. - np.cos(np.linspace(0., np.pi, n_total - 1)))[1:]])

        # Clamped knot vector: degree + 1 zeros, uniform interior knots and degree + 1 ones
        n_interior = n_total - degree - 1
        self.knots = np.concatenate([np.zeros(degree + 1), np.linspace(0., 1., n_interior + 2)[1:-1], np.ones(degree + 1)])

        # Table of x(u) to find the u of a given x (x(u) increases because x_ctrl does)
        self._u_table = np.linspace(0., 1., U_TABLE_SIZE)
        self._x_table = self._basis(self._u_table) @ self.x_ctrl

        self.x_coords = 0.5 * (1. - np.cos(np.linspace(0., np.pi, n_points)))  # cosine distribution

        self.reference_parameters = None
        self.reference_geometry   = None

        self.lower_bounds, self.upper_bounds = bounds_from_naca4(self.fit)


    # Methods
    def fit(self, xy:np.ndarray) -> np.ndarray:
        '''
        Find the y of the free control points that best match the given airfoil (least squares on each surface).
        Points with x slightly outside [0, 1] (e.g., the nose of a cambered NACA4) are moved to the ends.

        Args:
            xy (np.ndarray): Airfoil coordinates with shape (N, 2), ordered TE -> upper -> LE -> lower -> TE, with the LE at (0, 0) and the TE at (1, 0).

        Returns:
            np.ndarray: y of the free control points with shape (n_parameters,).
        '''
        upper, lower = self.split_surfaces(xy)

        y_upper = np.linalg.lstsq(self._free_basis(upper[:, 0]), upper[:, 1], rcond=None)[0]
        y_lower = np.linalg.lstsq(self._free_basis(lower[:, 0]), lower[:, 1], rcond=None)[0]

        return np.concatenate([y_upper, y_lower])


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
            np.ndarray: Reference y of the free control points with shape (n_parameters,).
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
        Generate the geometry from the absolute y of the free control points.

        Args:
            params (np.ndarray): Absolute y of the free control points with shape (n_parameters,).
            x_coords (np.ndarray, optional): Chordwise locations in [0, 1], sorted in ascending order, at which to evaluate both surfaces. If None, the cosine distribution of n_points is used (default: ``None``).

        Returns:
            np.ndarray: Airfoil xy coordinates ordered TE -> upper -> LE -> lower -> TE, with shape (2*len(x_coords) - 1, 2).
        '''
        # The control points of both surfaces must be given
        if params.size != self.n_parameters:
            raise ValueError(f"Expected {self.n_parameters} parameters, got {params.size}.")

        if x_coords is None:
            x_coords = self.x_coords

        N       = self._basis(self._u_from_x(x_coords))
        x_curve = N @ self.x_ctrl           # x_coords up to the error of the x(u) table
        y_upper = N[:, 1:-1] @ params[:self.n_ctrl]
        y_lower = N[:, 1:-1] @ params[self.n_ctrl:]

        # Upper surface reversed (TE -> LE) and lower surface (LE -> TE), without repeating the LE
        x = np.concatenate([x_curve[::-1], x_curve[1:]])
        y = np.concatenate([y_upper[::-1], y_lower[1:]])

        return np.column_stack([x, y])


    def _basis(self, u:np.ndarray) -> np.ndarray:
        '''
        B-spline basis functions: column j is N_j(u), the basis function of control point j.

        Args:
            u (np.ndarray): Curve parameter in [0, 1] with shape (n_u,).

        Returns:
            np.ndarray: Basis matrix with shape (n_u, n_ctrl + 2).
        '''
        return BSpline.design_matrix(np.clip(u, 0., 1.), self.knots, self.degree).toarray()


    def _u_from_x(self, x:np.ndarray) -> np.ndarray:
        '''
        Curve parameter u at which the curve passes through each x (interpolation in the x(u) table).

        Args:
            x (np.ndarray): Chordwise locations with shape (n_x,); values outside [0, 1] are moved to the ends.

        Returns:
            np.ndarray: Curve parameter with shape (n_x,).
        '''
        return np.interp(np.clip(x, 0., 1.), self._x_table, self._u_table)


    def _free_basis(self, x:np.ndarray) -> np.ndarray:
        '''
        Basis functions of the free control points at the given x (P_0 and P_last have y = 0).

        Args:
            x (np.ndarray): Chordwise locations with shape (n_x,).

        Returns:
            np.ndarray: Basis matrix with shape (n_x, n_ctrl).
        '''
        return self._basis(self._u_from_x(x))[:, 1:-1]
