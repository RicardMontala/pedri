#!/usr/bin/env python
#
# PEDRI Bezier Parametrization.
#
# Airfoil parametrization using piecewise quadratic Bezier curves.
#
# Last rev: 14/12/2026

import logging

import numpy as np
from scipy.optimize import minimize

from pedri.parametrization.base import BaseParametrization
from pedri.parametrization.utils.bezier_utils import (
    evaluate_surface,
)
from pedri.parametrization.utils.generic_utils import (
    construct_spline,
    order_airfoil,
    distribute_points,
)
from pedri.utils.geom_check import is_valid_airfoil

logger = logging.getLogger(__name__)


class BezierParametrization(BaseParametrization):
    r'''
    Airfoil parametrization using piecewise quadratic Bezier curves.

    The free parameters are the control-point coordinates, ordered as
    [x_upper_1, y_upper_1, ..., x_lower_1, y_lower_1, ...].

    The leading edge and trailing edge are fixed at (0, 0) and (1, 0).
    '''

    def __init__(
        self,
        n_ctlPts_upper=3,
        n_ctlPts_lower=3,
        n_points=100,
        relative_mode=True,
        bound_x=0.1,
        bound_y=0.025,
        bound_x_le=0.02,
    ):
        '''
        Build the Bezier parametrization.

        Args:
            n_ctlPts_upper (int, optional): Number of free control points on the upper surface (default: ``3``).
            n_ctlPts_lower (int, optional): Number of free control points on the lower surface (default: ``3``).
            n_points (int, optional): Number of points used to discretize each spline segment of the target airfoil (default: ``100``).
            relative_mode (bool, optional): If True, the optimizer parameters are perturbations of the reference control points (default: ``True``).
            bound_x (float, optional): Maximum x perturbation of each control point, used by get_design_bounds() (default: ``0.1``).
            bound_y (float, optional): Maximum y perturbation of each control point, used by get_design_bounds() (default: ``0.025``).
            bound_x_le (float, optional): Maximum x perturbation (downstream only) of the two control points closest to the LE, used by get_design_bounds(). Larger values give sharp noses that is_valid() rejects (default: ``0.02``).
        '''
        super().__init__(n_points=n_points, relative_mode=relative_mode)

        if n_ctlPts_upper < 1 or n_ctlPts_lower < 1:
            raise ValueError(
                "At least one free control point is required on each surface."
            )

        self.n_ctlPts_upper = n_ctlPts_upper
        self.n_ctlPts_lower = n_ctlPts_lower
        self.n_parameters = 2 * (n_ctlPts_upper + n_ctlPts_lower)

        self.bound_x    = bound_x
        self.bound_y    = bound_y
        self.bound_x_le = bound_x_le

        self.reference_parameters = None
        self.reference_geometry = None
        self.reference_x = None
        self.control_points = None


    def get_initial_parameters(self, target_airfoil,
                                split_points=np.array([[0.2,1.0],[1.0,0.0],[0.2,-1.0]]),
                                distribution='linear', max_iter=10000):
        '''
        From a list of xy points defining the airfoil geometry, create a matching airfoil using Bezier curves.
        It generates the geometry using N = (n_ctlPts_upper + n_ctlPts_lower) free control points, plus two fixed
        control points: one at the LE (0,0) and the other at the TE (1,0). It also stores the reference
        parameters, control points and geometry.

        Args:
            target_airfoil (np.ndarray): (x,y) points of the airfoil with shape (n_points, 2), usually the .dat file from airfoiltools.com. Points should go from x=0 to x=1.
            split_points (np.ndarray, optional): Coordinates of the n_split points, with shape (n_split, 2), at which the spline is split into separate segments. If None, a single spline is constructed using all the input points. The default points split the geometry into the upper surface, the leading-edge region and the lower surface, which prevents undesirable geometries when creating the initial spline (default: ``[[0.2,1.0],[1.0,0.0],[0.2,-1.0]]``).
            distribution (str, optional): How to distribute the initial control points, 'linear' or 'cosine' (default: ``'linear'``).
            max_iter (int, optional): Maximum number of iterations of the fitting optimization (default: ``10000``).

        Returns:
            np.ndarray: Reference parameters (free control-point coordinates) with shape (2*(n_ctlPts_upper + n_ctlPts_lower),).
        '''

        target_airfoil = np.asarray(target_airfoil, dtype=float)

        if (target_airfoil.shape[1] != 2):
            raise ValueError("target_airfoil must be an (N, 2) coordinate array.")

        # Create the spline of the airfoil
        xy = construct_spline(target_airfoil, n_points=self.n_points, split_points=split_points)

        # Order in the convenient order used in the following functions
        xy = order_airfoil(xy)

        # Initial guess provided to the optimizer (x1, y1, x2, y2, x3, y3, ..., x_N, y_N)
        initial_ctlPts = self._create_initial_distribution_ctlPts(xy, distribution)

        self.reference_x = np.clip(xy[:, 0], 0.0, 1.0)

        # Define the cost function to find the matching airfoil. We use the summ of squared error of the y-coordinate (is what we find)
        def shape_match(control_pts):

            '''
            Cost function that evaluates the matching between the Bezier curve and the original (x,y) coordinates.

            Args:
                control_pts (np.ndarray): Free control-point coordinates being optimized (without the LE and TE).

            Returns:
                float: Sum of squared errors of the y coordinate, or 1e10 for an invalid geometry.
            '''

            # Create Bezier airfoil surface with current parametrs "control_pts"
            try:
                text_xy = self.generate_geometry(control_pts, x_coords=self.reference_x)

                # Return cost function
                return np.sum((text_xy[:,1] - xy[:,1])**2) 
            
            except Exception:
                return 1e10 # When finding an invalid gemoetry, which breaks the logic of the Bezier curves, impose a high cost

        # Minimize the cost function to obtain the control points generating the matching airfoil
        result = minimize(shape_match, initial_ctlPts, method="L-BFGS-B", tol=1e-10, options={"maxiter": max_iter})
        logger.info("Bezier fitting completed.")
        logger.info("Optimization successful: %s", result.success)
        logger.info("Iterations: %d", result.nit)
        logger.info("Function evaluations: %d", result.nfev)
        logger.info("Final objective: %.6e", result.fun)

        self.reference_parameters = result.x.copy()
        self.control_points = self.transform_ctlpts(self.reference_parameters)
        self.reference_geometry = self.generate_geometry(self.reference_parameters)

        return self.reference_parameters.copy()


    def get_design_bounds(self):
        '''
        Return the bounds on the control-point perturbations. The x perturbations of the two
        control points closest to the leading edge are restricted to [0, bound_x_le]: they cannot
        move upstream of the LE, and moving them far downstream makes the nose sharp.

        Returns:
            dict[str, tuple[float, float]]: Bounds named Ax_<i> and Ay_<i>, ready to use as the optimizer pbounds.
        '''
        bounds = {}

        for i in range(self.n_ctlPts_upper + self.n_ctlPts_lower):
            bounds[f"Ax_{i}"] = (-self.bound_x, self.bound_x)
            bounds[f"Ay_{i}"] = (-self.bound_y, self.bound_y)

        # Restrict the x-displacement of the two control points closest to the leading edge
        bounds[f"Ax_{self.n_ctlPts_upper - 1}"] = (0.0, self.bound_x_le)
        bounds[f"Ax_{self.n_ctlPts_upper}"]     = (0.0, self.bound_x_le)

        return bounds


    def generate_geometry(self, params, x_coords=None):
        '''
        Generate the geometry from absolute control-point coordinates.

        Args:
            params (np.ndarray): Absolute free control-point coordinates, not perturbations.
            x_coords (np.ndarray, optional): Locations at which to evaluate the airfoil. If None, the reference airfoil x coordinates are used (default: ``None``).

        Returns:
            np.ndarray: Airfoil xy coordinates with shape (n_points, 2).
        '''
        #params = self.validate_parameters(params)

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

        control_points = self.transform_ctlpts(params)

        return self.bezier_airfoil(x_coords, control_points)


    def is_valid(self, params):
        '''
        Check that the airfoil generated from the candidate parameters is acceptable: the generic
        checks of every parametrization (positive thickness and no waves, see BaseParametrization.is_valid())
        and the Bezier ones (finite coordinates, x range, x ordering of the control points, curvature
        and LE radius, see is_valid_airfoil()).

        Args:
            params (np.ndarray): Candidate parameters with shape (n_parameters,), as for generate_perturbed_geometry().

        Returns:
            bool: True if the airfoil passes all the checks, False otherwise.
        '''
        xy = self.generate_perturbed_geometry(params)

        # The control points are built from the absolute parameters
        if self.relative_mode:
            params = self.reference_parameters + params
        control_points = self.transform_ctlpts(params)

        return (is_valid_airfoil(xy, control_points, self.n_ctlPts_upper, self.n_ctlPts_lower)
                and self.check_thickness(xy) and self.check_curvature(xy))


    def _create_initial_distribution_ctlPts(self, xy, distribution):
        '''
        Create an initial set of N = (n_ctlPts_upper + n_ctlPts_lower) control points
        to start the optimization that matches the airfoil shape.

        Args:
            xy (np.ndarray): (x,y) points of the airfoil with shape (n_points, 2), ordered TE -> upper -> LE -> lower -> TE. The initial control points lie on this curve.
            distribution (str): Distribution of the points along the airfoil surface, 'linear' or 'cosine'.

        Returns:
            np.ndarray: Control points in the optimizer format [p01_x, p01_y, p02_x, p02_y, ...] with shape (2*N,).
        '''

        # Find leading edge location
        id_le = np.argmin(xy[:,0])

        # Split into upper and lower surfaces
        upper = xy[:id_le+1]
        lower = xy[id_le:]

        upper_ids = distribute_points(upper, self.n_ctlPts_upper, distribution)
        lower_ids = distribute_points(lower, self.n_ctlPts_lower, distribution)

        return np.vstack((upper[upper_ids], lower[lower_ids])).flatten()


    def transform_ctlpts(self, ctlPts):
        '''
        Transform the optimizer parameters into the control points used by bezier_airfoil(),
        adding the fixed TE and LE points.

        Args:
            ctlPts (np.ndarray): Free control-point coordinates [px1, py1, px2, py2, ..., pxn, pyn].

        Returns:
            np.ndarray: Control points with shape (n_ctlPts_upper + n_ctlPts_lower + 3, 2), ordered TE -> upper -> LE -> lower -> TE.
        '''
        ctlPts = np.asarray(ctlPts, dtype=float)

        expected = 2 * (self.n_ctlPts_upper + self.n_ctlPts_lower)

        if ctlPts.size != expected:
            raise ValueError(f"Expected {expected} parameters, got {ctlPts.size}.")

        free_pts = ctlPts.reshape(-1, 2)

        te = np.array([[1.0, 0.0]])
        le = np.array([[0.0, 0.0]])

        upper = free_pts[:self.n_ctlPts_upper]
        lower = free_pts[self.n_ctlPts_upper:]

        return np.vstack((te, upper, le, lower, te))


    def bezier_airfoil(self, x_coords, ctl_pts):
        '''
        Given a set of Bezier control points, generate the complete airfoil surface.
        The midpoints between control points set where one Bezier segment transitions into the next.

        Args:
            x_coords (np.ndarray): x coordinates where the airfoil surface is evaluated, with shape (n_points,). They must be ordered TE -> upper -> LE -> lower -> TE (see order_airfoil), with the LE at (0,0) and the TE at (1,0).
            ctl_pts (np.ndarray): Control points (x,y) defining the airfoil shape, with shape (n_ctlPts, 2).

        Returns:
            np.ndarray: Airfoil xy coordinates with shape (n_points, 2).
        '''

        x_coords = np.asarray(x_coords, dtype=float)
        ctl_pts = np.asarray(ctl_pts, dtype=float)

        le_idx = np.argmin(x_coords)

        x_upper = x_coords[:le_idx + 1]
        x_lower = x_coords[le_idx:]

        n_ctl = len(ctl_pts)
        le_ctl_idx = (n_ctl - 1) // 2

        ctl_upper = ctl_pts[:le_ctl_idx + 1]
        ctl_lower = ctl_pts[le_ctl_idx:]

        y_upper = evaluate_surface(x_upper, ctl_upper)
        y_lower = evaluate_surface(x_lower, ctl_lower)

        y = np.concatenate((y_upper, y_lower[1:]))

        return np.column_stack((x_coords, y))