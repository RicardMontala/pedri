import numpy as np
import matplotlib.pyplot as plt

from pedri.optimizer import BayesianOptimizer
from pedri.solver import NeuralFoilSolver
from pedri.parametrization import BSplineParametrization
from pedri.parametrization.utils.generic_utils import order_airfoil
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
filename = 'naca0012.dat' # Initial geometry (only plotted: the design space does not depend on it)
n_ctrl = 8                # Number of free control points per surface (2*n_ctrl parameters to optimize)

Nini_samples = 100  # Number of samples of the initial dataset to start iterating
N_batch = 10        # Number of new samples in each BO iteration


# 1. Parametrize the original geometry
# The .dat file starts at the LE, so it is ordered TE -> upper -> LE -> lower -> TE before the fit
xy_airfoil = order_airfoil(np.loadtxt(filename))

airfoil = BSplineParametrization(n_ctrl=n_ctrl)
params_ref = airfoil.get_initial_parameters(xy_airfoil)

xy_param = airfoil.generate_geometry(params_ref)

plt.figure(figsize=(14,5))
plt.plot(xy_airfoil[:,0], xy_airfoil[:,1], color='black', linewidth=2, label='original points')
plt.plot(xy_param[:,0], xy_param[:,1], '--', color='gray', linewidth=2, label='parametrized curve')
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

# 3. Setup modules
# Parameter bounds (We optimize directly the y of the B-spline control points, within a box that contains the NACA 4-digit family)
# Invalid airfoils (crossing surfaces) are not evaluated and get the worst objective seen
bounds = airfoil.get_design_bounds()

logger.info("\nImposed bounds: %s\n", bounds)

optimizer = BayesianOptimizer(
    pbounds=bounds,
    max_iterations=20
)

solver = NeuralFoilSolver(
    objective_fn=shopt_objective,
    reynolds=1000,
    aoa=0.0,
    geom_parametrization=airfoil,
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
logger.info("Best params: %s", best_X)
airfoil_opt = airfoil.generate_perturbed_geometry(best_X)

plt.figure(figsize=(14,5))
plt.plot(xy_param[:,0], xy_param[:,1], '--', color='gray', linewidth=2, label='original airfoil')
plt.plot(airfoil_opt[:,0], airfoil_opt[:,1], '--', color='blue', linewidth=2, label='optimized airfoil')
plt.legend()
plt.xlabel('x/c')
plt.ylabel('y/c')
plt.axis('equal')
plt.tight_layout()
plt.savefig('Final_geometry.png', dpi=150)
plt.close()
