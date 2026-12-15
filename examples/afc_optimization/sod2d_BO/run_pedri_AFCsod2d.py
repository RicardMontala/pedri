import os
import numpy as np
import matplotlib.pyplot as plt

from pedri.optimizer import BayesianOptimizer
from pedri.solver import SOD2DSolver
from pedri import Experiment
from pedri.utils.plotting import plot_convergence, plot_parameter_slice

import logging
import sys

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, # Set logging verbosity: INFO / DEBUG / WARNING /ERROR
    format='%(levelname)s - %(name)s - %(message)s',
    stream=sys.stdout # stderr by default
)
cwd = os.path.dirname(os.path.realpath(__file__))


# 1. Define optimization objective
def afc_objective(Cl, Cd, Cl_std, Cl_base=0.810, Cd_base=0.399, alpha=0.3, beta=0.0,  **kwargs,):
    return (Cd_base-Cd) - alpha*Cl_std + beta*(Cl-Cl_base)


# 2. Setup modules
optimizer = BayesianOptimizer(
    pbounds={"A_DC": [-1.0, 1.0], "A": [0, 1.0], "f": [0.4, 0.7]},
    max_iterations=50,
    seed=42,
)

solver = SOD2DSolver(
    objective_fn=afc_objective,
    n_cfds=10,
    n_tasks_per_cfd=1,
    smartsim_launcher="slurm",
    sod_json="BluffBodySolverIncompAFC_pedri",
    cwd=cwd
)


# 3. Custom plotting callback (optional)
def custom_plots(exp: Experiment):
    plot_convergence(exp.optimizer, path=exp.checkpoint_dir)
    best_x, _ = exp.optimizer.get_best()
    plot_parameter_slice(exp.optimizer, best_x, path=exp.checkpoint_dir)


# 4. Instantiate & Run
exp = Experiment(
    optimizer=optimizer,
    solver=solver,
    batch_size=10,
    checkpoint_dir="./",
    on_iteration_end=custom_plots,
    seed=10,
)

best_params, best_score = exp.run(n_initial_samples=10)

