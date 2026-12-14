#!/usr/bin/env python
#
# PEDRI geometry checks.
#
# Checks that decide whether an airfoil geometry is valid.
#
# Last rev: 14/12/2026

import numpy as np

from pedri.parametrization.base import BaseParametrization

import logging
logger = logging.getLogger(__name__)

# Most negative x accepted. The upper surface of a cambered NACA 4-digit airfoil moves
# slightly ahead of the LE (min x is about -0.028 for a NACA 9130, the extreme of the examples)
X_MIN_TOL = -0.03


def _ctePts_check_xordering(ctePts, NctePts_upper, NctePts_lower):
    '''
    Check that the control points keep their x ordering.

    Args:
        ctePts (np.ndarray): xy coordinates of the control points, including the LE and TE, following the TE -> upper -> LE -> lower -> TE convention.
        NctePts_upper (int): Number of control points on the upper surface.
        NctePts_lower (int): Number of control points on the lower surface.

    Returns:
        bool: True if the control points preserve their x ordering, False otherwise.
    '''

    # Split into upper and lower (including LE and TE in each surface)
    ctePts_upper = ctePts[:NctePts_upper+2,:]
    ctePts_lower = ctePts[NctePts_upper+1:,:]

    # Upper surface: x must monotonically decrease from TE to LE.
    dx_upper = np.diff(ctePts_upper[:, 0])
    if np.any(dx_upper >= 0):
        return False

    # Lower surface: x must monotonically increase from LE to TE.
    dx_lower = np.diff(ctePts_lower[:, 0])
    if np.any(dx_lower <= 0):
        return False

    return True


def _check_thickness(xy):
    '''
    Check that the airfoil has positive thickness between x = 0.01 and x = 0.99
    (see BaseParametrization.check_thickness()).

    Args:
        xy (np.ndarray): Airfoil coordinates with shape (N, 2), following the TE -> upper -> LE -> lower -> TE convention.

    Returns:
        bool: True if the airfoil has positive thickness everywhere, False otherwise.
    '''

    return BaseParametrization.check_thickness(xy, x_min=0.01, x_max=0.99)


def _curvature(xy):
    '''
    Compute the local curvature at each xy point of the airfoil.

    The airfoil is treated as a parametric curve (x(s), y(s)) following the
    TE -> upper -> LE -> lower -> TE convention. The curve
    parameter s is the accumulated Euclidean distance between
    consecutive points:

    curvature = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)

    Args:
        xy (np.ndarray): Airfoil coordinates with shape (N, 2), following the TE -> upper -> LE -> lower -> TE convention.

    Returns:
        np.ndarray: Curvature at each xy point, with shape (N,).
    '''

    # Compute acumulated euclidian distance between points
    ds = np.sqrt(np.diff(xy[:, 0])**2 + np.diff(xy[:, 1])**2)
    s = np.concatenate(([0.0], np.cumsum(ds)))

    # Compute gradients
    dxds = np.gradient(xy[:, 0], s)
    dyds = np.gradient(xy[:, 1], s)

    # Compute second derivative
    d2xds2 = np.gradient(dxds, s)
    d2yds2 = np.gradient(dyds, s)

    # Compute curvature
    return np.abs(dxds * d2yds2 - dyds * d2xds2) / (dxds**2 + dyds**2)**1.5


def is_valid_airfoil(xy, ctlPts, NctePts_upper, NctePts_lower, curvature_limit=200, R_min=0.005):
    '''
    Check a list of requirements to decide whether the geometry is valid or not:
    finite coordinates, x within [0, 1], x ordering of the control points, positive thickness,
    curvature below the limit and leading-edge radius above the minimum.

    Args:
        xy (np.ndarray): Airfoil coordinates with shape (N, 2), following the TE -> upper -> LE -> lower -> TE convention, built from ctlPts.
        ctlPts (np.ndarray): Coordinates of all the control points used to generate xy, including the LE and TE points, with shape (n_ctlPts, 2).
        NctePts_upper (int): Number of control points on the upper surface.
        NctePts_lower (int): Number of control points on the lower surface.
        curvature_limit (float, optional): Maximum allowed local curvature (default: ``200``).
        R_min (float, optional): Minimum allowed leading-edge radius, to avoid a sharp LE (default: ``0.005``).

    Returns:
        bool: True if the geometry is valid, False otherwise.
    '''

    # Check for NaN / Inf
    if not np.all(np.isfinite(xy)):
        logger.info(f"Geometry not valid: NaNs found in the xy coordinates.")
        return False

    # Check x range (small negative x allowed near the LE of cambered airfoils, see X_MIN_TOL)
    if np.min(xy[:,0]) < X_MIN_TOL or np.max(xy[:,0]) > 1.0:
        logger.info(f"Geometry not valid: x-values exceeding [0,1] limits.")
        return False

    # Check for x-ordering preservation of the control points
    if not _ctePts_check_xordering(ctlPts, NctePts_upper, NctePts_lower):
        logger.info(f"Geometry not valid: ctePts intersecting in the x direction.")
        return False

    # Check thickness
    if not _check_thickness(xy):
        logger.info(f"Geometry not valid: Negative thickness generated.")
        return False

    # Chech curvature
    xy_curvature = _curvature(xy)
    if not np.all(np.isfinite(xy_curvature)):
        logger.info("Geometry not valid: Non-finite curvature.")
        return False

    if np.max(xy_curvature) > curvature_limit:
        logger.info("Geometry not valid: Maximum curvature exceeded.")
        return False
    
    # Check LE rounding (the LE is the point closest to the origin, see BaseParametrization.split_surfaces())
    le_idx = np.argmin(xy[:,0]**2 + xy[:,1]**2)
    radius_LE = 1.0 / (xy_curvature[le_idx])
    if (not np.isfinite(radius_LE)) or (radius_LE < R_min):
        logger.info(f"Geometry not valid: Invalid or below minimum LE radius.")
        return False

    return True