
#!/usr/bin/env python
#
# PEDRI Bezier utilities.
#
# Generic utilities for quadratic Bezier curves.
#
# Last rev: 11/12/2026

import numpy as np

def quadratic_bezier(t, ctlPts):
    '''
    Evaluate the xy coordinates of a quadratic Bezier curve at the given t values.
    In quadratic Bezier curves, P0 and P2 are the end points and P1 is the control point:
    B(t) = (1-t)[(1-t)P0 + tP1] + t[(1-t)P1 + tP2]

    Args:
        t (np.ndarray): Bezier parameter, between 0 and 1, with shape (n_points,).
        ctlPts (np.ndarray): x and y coordinates of the control points P0, P1 and P2, with shape (3, 2).

    Returns:
        tuple[np.ndarray, np.ndarray]: x and y coordinates for each value of t, each with shape (n_points,).
    '''

    x =(1-t)*((1-t)*ctlPts[0,0]+t*ctlPts[1,0])+t*((1-t)*ctlPts[1,0]+t*ctlPts[2,0])
    y =(1-t)*((1-t)*ctlPts[0,1]+t*ctlPts[1,1])+t*((1-t)*ctlPts[1,1]+t*ctlPts[2,1])

    return x, y


def get_t(x, ctlPts):
    '''
    Find the Bezier parameters t that correspond to the given x coordinates.
    Valid for quadratic Bezier curves defined by three (x,y) control points.

    Args:
        x (np.ndarray): Desired x coordinates with shape (n_points,).
        ctlPts (np.ndarray): Control points P0, P1 and P2 of the Bezier curve, ((P0_x, P0_y), (P1_x, P1_y), (P2_x, P2_y)), with shape (3, 2).

    Returns:
        np.ndarray: Values of t for the given x coordinates, with shape (n_points,).
    '''

    # Extract the three x-coordinates of the control points
    a = ctlPts[0,0]
    b = ctlPts[1,0]
    c = ctlPts[2,0]

    # Find the roots of the resulting equation for t: (a-2b+c)*t^2 + 2(b-a)*t + (a-x)=0
    # A*t^2 + B*t + C = 0 -> t = (-B +- sqrt(B^2-4AC))/2A
    A = c + a - 2*b
    B = 2*(b - a)
    C = a - x

    if abs(A) < 1e-12:
        return -C / B

    discriminant = B**2 - 4*A*C
    discriminant = np.maximum(discriminant, 0.0)

    sqrt_d = np.sqrt(discriminant)

    t0 = (-B + sqrt_d) / (2*A)
    t1 = (-B - sqrt_d) / (2*A)

    valid0 = (t0 >= -1e-10) & (t0 <= 1 + 1e-10) # Should be between 0 and 1
    
    return np.where(valid0, t0, t1) # Return t0 if it fall within [0,1], otherwise return t1


def evaluate_surface(x_coord, ctl_pts):
    '''
    Find the y coordinates of a curve made of concatenated quadratic Bezier segments
    at the given x coordinates. The midpoints between control points are the segment ends.

    Args:
        x_coord (np.ndarray): x coordinates where the curve is evaluated, with shape (n_points,).
        ctl_pts (np.ndarray): Control points of the curve with shape (n_ctlPts, 2).

    Returns:
        np.ndarray: y coordinates with shape (n_points,).
    '''

    y_coord = np.full_like(x_coord, np.nan)

    segments = []

    for j in range(len(ctl_pts) - 2):
        if j == 0:
            p0 = ctl_pts[0]
            p1 = ctl_pts[1]
            p2 = 0.5 * (ctl_pts[1] + ctl_pts[2])

        elif j == len(ctl_pts) - 3:
            p0 = 0.5 * (ctl_pts[-3] + ctl_pts[-2])
            p1 = ctl_pts[-2]
            p2 = ctl_pts[-1]

        else:
            p0 = 0.5 * (ctl_pts[j] + ctl_pts[j + 1])
            p1 = ctl_pts[j + 1]
            p2 = 0.5 * (ctl_pts[j + 1] + ctl_pts[j + 2])

        segments.append(np.array([p0, p1, p2]))

    for segment in segments:
        xmin = min(segment[0, 0], segment[2, 0])
        xmax = max(segment[0, 0], segment[2, 0])

        mask = ((x_coord >= xmin - 1e-10) & (x_coord <= xmax + 1e-10))

        if not np.any(mask):
            continue

        t = get_t(x_coord[mask], segment)
        _, y = quadratic_bezier(t, segment)

        # Preserve the original behavior at segment boundaries.
        y_coord[mask] = y

    if not np.all(np.isfinite(y_coord)):
        raise ValueError("Bezier segments did not cover all requested x-coordinates.")

    return y_coord
