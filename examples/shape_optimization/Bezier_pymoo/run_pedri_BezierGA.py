import numpy as np
import math
import matplotlib.pyplot as plt

from scipy.stats import qmc

from pedri.optimizer import PymooOptimizer
from pedri.solver import NeuralFoilSolver
from pedri.parametrization import BezierParametrization
from pedri import Experiment
from pedri.utils.plotting import plot_convergence

import logging
import sys
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,                 # Set logging verbosity: INFO / DEBUG / WARNING /ERROR
    format='%(levelname)s - %(name)s - %(message)s',
    stream=sys.stdout # stderr by default
)

plt.rcParams.update({'font.size': 18}) # Matplotlib font size


# Parameters
filename = 'naca0012.dat' # Initial geometry
Ncte_upper = 3      # Number of control points upper surface
Ncte_lower = 3      # Number of control points lower surface
N = Ncte_upper + Ncte_lower # Total number of control points to optimize

Nini_samples = 10   # Number of samples of the initial dataset to start iterating
N_batch = 10        # Number of new samples in each BO iteration

restart = False    # Continue from a .dll restart point


# 1. Parametrize the original geometry
xy_airfoil = np.loadtxt(filename)

airfoil = BezierParametrization(
    n_ctlPts_upper=Ncte_upper,
    n_ctlPts_lower=Ncte_lower,
)
ctlPts_flat = airfoil.get_initial_parameters(xy_airfoil)

xy_param = airfoil.generate_geometry(ctlPts_flat)
ctlPts = airfoil.transform_ctlpts(ctlPts_flat).reshape((-1,2))

plt.figure(figsize=(14,5))
plt.plot(xy_airfoil[:,0], xy_airfoil[:,1], color='black', linewidth=2, label='original points')
plt.plot(xy_param[:,0], xy_param[:,1], '--', color='gray', linewidth=2, label='parametrized curve')
plt.plot(ctlPts[:,0], ctlPts[:,1], 'o', color='gray', markersize=10, markerfacecolor='none', markeredgewidth=2, label='control points')
plt.legend()
plt.xlabel('x/c')
plt.ylabel('y/c')
plt.axis('equal')
plt.tight_layout()
plt.savefig('Initial_geometry.png', dpi=150)
plt.close()


# 2. Define optimization objective
def shopt_objective(Cl, Cd, Cl_base=0.0, Cd_base=0.12, alpha=0.5, **kwargs):
    return (Cd_base-Cd) + alpha*(Cl-Cl_base)


# 3. Setup Solver
solver = NeuralFoilSolver(
    objective_fn=shopt_objective,
    reynolds=1000,
    aoa=0.0,
    geom_parametrization=airfoil,
)


# 4. Setup Optimizer
if restart:
    # Load checkpoint state
    optimizer = PymooOptimizer.load_checkpoint()

else:
    # Parameter bounds (We optimize perturbations (Ax,Ay) so that the final control point is ctePt = [x+Ax, y+Ay])
    # Control points are ordered as follows: TE -> upper surf -> LE -> lower surf -> TE
    bound_x = 0.1
    bound_y = 0.025
    bound_x_le = 0.02 # The LE control points only move downstream, and not far, to avoid sharp noses

    keys = [f'A{axis}_{k}' for k in range(N) for axis in ('x', 'y')]
    values = [(-bound_x, bound_x), (-bound_y, bound_y)] * N

    bounds = {key:value for key, value in zip(keys, values)}

    bounds[f'Ax_{Ncte_upper-1}'] = [0, bound_x_le] # Prevent the LE upper control point from moving upstream of the LE
    bounds[f'Ax_{Ncte_upper}']   = [0, bound_x_le] # Prevent the LE lower control point from moving upstream of the LE

    logger.info("\nImposed bounds: %s\n", bounds)

    optimizer = PymooOptimizer(
        pbounds=bounds,
        algorithm='ga',
        pop_size=N_batch,
        max_iterations=20,
        seed=42,
    )
   

# 5. Custom plotting callback (optional)
def custom_plots(exp: Experiment):
    plot_convergence(exp.optimizer, path=exp.checkpoint_dir)


# 6. Instantiate & Run
exp = Experiment(
    optimizer=optimizer,
    solver=solver,
    batch_size=N_batch,
    checkpoint_dir="./",
    on_iteration_end=custom_plots,
    seed=10,
)

best_X, best_y = exp.run(n_initial_samples=Nini_samples)


# 7. Plot results
airfoil_opt = airfoil.generate_perturbed_geometry(best_X)
new_ctlPts = airfoil.transform_ctlpts(ctlPts_flat + best_X).reshape((-1,2))   

plt.figure(figsize=(14,5))
plt.plot(xy_param[:,0], xy_param[:,1], '--', color='gray', linewidth=2, label='original airfoil')
plt.plot(airfoil_opt[:,0], airfoil_opt[:,1], '--', color='blue', linewidth=2, label='optimized airfoil')
plt.plot(ctlPts[:,0], ctlPts[:,1], 'o', color='gray', markersize=10, markerfacecolor='none', markeredgewidth=2, label='original control points')
plt.plot(new_ctlPts[:,0], new_ctlPts[:,1], 'o', color='blue', markersize=10, markerfacecolor='none', markeredgewidth=2, label='optimized control points')
plt.legend()
plt.xlabel('x/c')
plt.ylabel('y/c')
plt.axis('equal')
plt.tight_layout()
plt.savefig('Final_geometry.png', dpi=150)
plt.close()