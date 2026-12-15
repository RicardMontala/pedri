import numpy as np
import matplotlib.pyplot as plt

from pedri.solver import AnalyticalSolver
from pedri.optimizer import PymooOptimizer
from pedri import Experiment
from pedri.utils.plotting import plot_convergence

# Import the desired algorithm from pymoo
from pymoo.algorithms.soo.nonconvex.ga import GA

import logging
import sys
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, # Set logging verbosity: INFO / DEBUG / WARNING /ERROR
    format='%(levelname)s - %(name)s - %(message)s',
    stream=sys.stdout # stderr by default
)


# ------------ 1. DEFINE BENCHMARK FUNCTION -------------
def branin(x):
    """
    Branin-Hoo function.

    This function contains three minima of f(x) \approx 0.398
    at the points (-\pi, 12.275), (\pi, 2.275) or (3\pi, 2.475)

    Parameters
    ----------
    x: array-like
        [x1, x2]

    Returns
    -------
    y: float
        Branin function f(x) value.
    """
    x1, x2 = x

    a = 1.0
    b = 5.1 / (4.0 * np.pi**2)
    c = 5.0 / np.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * np.pi)

    return (a * (x2 - b * x1**2 + c * x1 - r)**2 + s * (1.0 - t) * np.cos(x1) + s)


# ------------ 2. DEFINE OBJECTIVE FUNCTION -------------
def minimize_branin(y):
    # PEDRI optimizers maximize y by default.
    # Negate function output to convert minimization -> maximization.
    return -y


# ------------ 3. SETUP PEDRI COMPONENTS -------------
bounds = {"x1": [-5.0, 10.0], "x2": [0.0, 15.0]}    # Exploration bounds of the parameters

n_batch = 10              # Number of samples used to update the GP each time

#convergence_threshold = 0.1 # Minimum relative improvement between iterations (in %) defining the convergence threshold
#convergence_patience = 5    # Number of consecutive iterations below the threshold required for convergence
max_iterations = 50         # Maximum number of BO iterations

optimizer = PymooOptimizer(
    pbounds=bounds,
    algorithm=GA(pop_size=n_batch),
    max_iterations=max_iterations,
    seed=42,
)

solver = AnalyticalSolver(
    eval_fn=branin,
    objective_fn=minimize_branin,
    output_name='y',
)


# ------------ 4. EXECUTE EXPERIMENT LOOP -------------
exp = Experiment(
    optimizer=optimizer,
    solver=solver,
    batch_size=n_batch,
    experiment_name="branin_test",
    checkpoint_dir="./",
    on_iteration_end=lambda e: plot_convergence(e.optimizer),
    seed=10,
)

best_X, best_y = exp.run(n_initial_samples=n_batch)


# ------------ 5. DISPLAY & PLOT RESULTS -------------
print("\nOBTAINED RESULTS:")
print(f"Local minimum location [x1, x2]: {best_X}")
print(f"Minimum function value f(x1, x2): {-best_y:.6f}")

# Plot contour map
num_evals = 100
X1_eval = np.linspace(bounds["x1"][0], bounds["x1"][1], num=num_evals)
X2_eval = np.linspace(bounds["x2"][0], bounds["x2"][1], num=num_evals)
X1_grid, X2_grid = np.meshgrid(X1_eval, X2_eval)

y_eval = np.array(
    [branin([x1, x2]) for x1, x2 in zip(X1_grid.ravel(), X2_grid.ravel())]
).reshape(X1_grid.shape)

plt.figure(figsize=(8, 6))
plt.contourf(X1_grid, X2_grid, y_eval, levels=50, cmap="viridis")
plt.plot(best_X[0], best_X[1], "ro", markersize=10, label="Optimum")
plt.colorbar(label="f(x1, x2)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.tight_layout()
plt.savefig("Optimization_branin_test.png", dpi=300)
