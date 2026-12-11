#!/usr/bin/env python
#
# PEDRI NeuralFoil Solver.
#
# Surrogate solver for airfoil aerodynamic coefficients using NeuralFoil.
#
# Last rev: 11/12/2026

from typing import Callable
import numpy as np

# https://github.com/peterdsharpe/NeuralFoil
import neuralfoil as nf

from pedri.solver.base_solver import BaseSolver
from pedri.parametrization import BaseParametrization


class NeuralFoilSolver(BaseSolver):
    r'''
    Surrogate solver for fast airfoil aerodynamic predictions using NeuralFoil.
    '''

    def __init__(
        self,
        geom_parametrization: BaseParametrization,
        reynolds: float = 1e4,
        aoa: float = 0.0,
        model_size: str = "medium",
        objective_fn: Callable[..., np.ndarray | float] | None = None,
    ):
        '''
        Build the NeuralFoil solver.

        Args:
            geom_parametrization (BaseParametrization): Parametrization that maps a 1D parameter array to the airfoil xy coordinates with shape (n_points, 2).
            reynolds (float, optional): Reynolds number (default: ``1e4``).
            aoa (float, optional): Angle of attack in degrees (default: ``0.0``).
            model_size (str, optional): NeuralFoil model size: "xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge" or "xxxlarge" (default: ``"medium"``).
            objective_fn (Callable, optional): Function that maps the raw outputs (Cl, Cd, Cm) to the objective value (default: ``None``).
        '''

        super().__init__(objective_fn=objective_fn)
        self.geom_patrametrization = geom_parametrization
        self.reynolds = reynolds
        self.aoa = aoa
        self.model_size = model_size


    def run(self, X: np.ndarray) -> dict[str, np.ndarray]:
        '''
        Compute the lift, drag and moment coefficients for the airfoil geometries defined by X.

        Args:
            X (np.ndarray): Parameters of the airfoil parametrization with shape (n_samples, n_parameters).

        Returns:
            dict[str, np.ndarray]: Lift (Cl), drag (Cd) and moment (Cm) coefficients, each with shape (n_samples,).
        '''

        n_samples = X.shape[0]

        cl = np.zeros(n_samples)
        cd = np.zeros(n_samples)
        cm = np.zeros(n_samples)

        for i in range(n_samples):
            coords = self.geom_patrametrization.generate_perturbed_geometry(X[i])

            aero = nf.get_aero_from_coordinates(
                coordinates=coords,
                alpha=self.aoa,
                Re=self.reynolds,
                model_size=self.model_size,
            )

            cl[i] = aero["CL"][0]
            cd[i] = aero["CD"][0]
            cm[i] = aero.get("CM", [0.0])[0]

        return {"Cl": cl, "Cd": cd, "Cm": cm}