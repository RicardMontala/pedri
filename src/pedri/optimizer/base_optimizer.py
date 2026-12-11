#!/usr/bin/env python
#
# PEDRI Base Optimizer.
#
# Abstract base class with the dataset, convergence and checkpoint logic shared by all optimizers.
#
# Last rev: 11/12/2026

from abc import ABC, abstractmethod
import logging
import os
import dill
import numpy as np

logger = logging.getLogger(__name__)


class BaseOptimizer(ABC):
    r'''
    Abstract Base Class for all PEDRI optimizers.

    Provides standardized convergence checking, dataset tracking, and
    checkpoint management for optimization runs. The optimizers maximize the objective.
    '''

    def __init__(
        self,
        pbounds: dict[str, tuple[float, float]],
        parameter_types: dict[str, str] | None = None,
        convergence_threshold: float = 0.1,
        convergence_patience: int = 5,
        max_iterations: int = 50,
    ):
        '''
        Build the optimizer.

        Args:
            pbounds (dict[str, tuple[float, float]]): Parameter names as keys and (min, max) bounds as values, e.g., ``{'A_DC': (-1.0, 1.0), 'A': (0, 0.5), 'f': (0.1, 1.0)}``.
            parameter_types (dict[str, str], optional): Parameter names as keys and parameter type ('discrete' or 'continuous') as values, e.g., ``{'A_DC': 'continuous', 'A': 'continuous', 'f': 'discrete'}``. If None, all parameters are continuous (default: ``None``).
            convergence_threshold (float, optional): Relative change threshold (%) defining convergence (default: ``0.1``).
            convergence_patience (int, optional): Number of consecutive iterations below the threshold required to converge (default: ``5``).
            max_iterations (int, optional): Maximum allowable optimization iterations (default: ``50``).
        '''

        self.pbounds = pbounds
        self.parameter_names = list(pbounds)
        self.n_parameters = len(pbounds)

        self.convergence_threshold = convergence_threshold
        self.convergence_patience = convergence_patience
        self.max_iterations = max_iterations

        # Manage parameter_types dictionary
        if parameter_types is None:
            parameter_types = {name: "continuous" for name in self.parameter_names}

        if set(parameter_types) != set(self.parameter_names):
            raise ValueError("parameter_types must contain exactly the same keys as pbounds.")

        valid_types = {"continuous", "discrete"}
        if not set(parameter_types.values()).issubset(valid_types):
            raise ValueError("parameter_types must be 'continuous' or 'discrete'.")

        self.parameter_types = parameter_types

        # Training dataset storage (stored as numpy arrays at base level)
        self.training_X: np.ndarray | None = None
        self.training_y: np.ndarray | None = None

        # Convergence state
        self.no_improvement_count: int = 0
        self.best_history: list[float] = []


    # ------------------------------------------------------------------
    # Abstract Methods that must be implemented by the subclasses
    # ------------------------------------------------------------------
    @abstractmethod
    def suggest(self, n_samples: int) -> np.ndarray:
        '''
        Suggest the next batch of parameter candidates to evaluate.

        Args:
            n_samples (int): Number of new evaluations requested.

        Returns:
            np.ndarray: Candidate points with shape (n_samples, n_parameters).
        '''

        pass


    def _fit_model(self) -> None:
        '''
        Internal routine to train/refit the underlying surrogate model.
        Override only in model-based subclasses (e.g., Bayesian Optimization).
        '''

        pass


    def _on_initialize(self, X: np.ndarray, y: np.ndarray) -> None:
        '''
        Hook called during initialize() for algorithm-specific state updates.

        Args:
            X (np.ndarray): Initial parameter values with shape (n_samples, n_parameters).
            y (np.ndarray): Initial objective values with shape (n_samples,).
        '''

        pass


    def _on_update(self, X: np.ndarray, y: np.ndarray) -> None:
        '''
        Hook called during update() for algorithm-specific state updates.

        Args:
            X (np.ndarray): New parameter values with shape (n_samples, n_parameters).
            y (np.ndarray): New objective values with shape (n_samples,).
        '''

        pass


    def _get_extra_state(self) -> dict:
        '''
        Function called inside save_checkpoint().
        Override to return an optimizer-specific state dictionary.

        Returns:
            dict: Optimizer-specific state.
        '''

        return {}


    @classmethod
    def _build_from_checkpoint(cls, checkpoint: dict) -> "BaseOptimizer":
        '''
        Factory method to construct the instance during load_checkpoint().
        Include all the parameters required to initialize the desired optimizer class.

        Args:
            checkpoint (dict): Checkpoint data as written by save_checkpoint().

        Returns:
            BaseOptimizer: New optimizer instance.
        '''

        return cls(
            pbounds=checkpoint["pbounds"],
            parameter_types=checkpoint["parameter_types"],
            convergence_threshold=checkpoint["convergence_threshold"],
            convergence_patience=checkpoint["convergence_patience"],
            max_iterations=checkpoint["max_iterations"],
        )


    # ------------------------------------------------------------------
    # Shared functionalities across all subclasses
    # ------------------------------------------------------------------
    def initialize(self, X: np.ndarray, y: np.ndarray) -> None:
        '''
        Initialize the optimizer with an initial dataset.

        Args:
            X (np.ndarray): Parameter values to train the model with shape (n_samples, n_parameters).
            y (np.ndarray): Objective values to train the model with shape (n_samples,).
        '''

        self.training_X = np.asarray(X, dtype=np.float64)
        self.training_y = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        self._on_initialize(self.training_X, self.training_y.reshape(-1))
        self._fit_model()
        self.best_history.append(self.get_best()[1])


    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        '''
        Update the optimizer with newly evaluated solver samples.

        Args:
            X (np.ndarray): New parameter values to train the model with shape (n_samples, n_parameters).
            y (np.ndarray): New objective values to train the model with shape (n_samples,).
        '''
    
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        if self.training_X is None or self.training_y is None:
            self.initialize(X_arr, y_arr)
            return

        self.training_X = np.vstack([self.training_X, X_arr])
        self.training_y = np.vstack([self.training_y, y_arr])

        self._on_update(X_arr, y_arr.reshape(-1))
        self._fit_model()
        self.best_history.append(self.get_best()[1])


    def get_best(self) -> tuple[np.ndarray, float]:
        '''
        Return the best observed parameters and objective value.

        Returns:
            tuple[np.ndarray, float]: Parameters of the best observed objective with shape (n_parameters,), and the best observed objective value.
        '''

        if self.training_y is None or len(self.training_y) == 0:
            raise RuntimeError("Optimizer has no evaluated dataset.")

        best_idx = np.argmax(self.training_y)
        return self.training_X[best_idx].copy(), float(self.training_y[best_idx].item())


    def get_dataset(self) -> tuple[np.ndarray, np.ndarray]:
        '''
        Return the complete evaluated parameter and objective history.

        Returns:
            tuple[np.ndarray, np.ndarray]: All observed parameter values with shape (n_samples, n_parameters), and the observed objective values with shape (n_samples,).
        '''

        if self.training_X is None or self.training_y is None:
            return np.empty((0, self.n_parameters)), np.empty((0,))

        return self.training_X.copy(), self.training_y.squeeze(-1).copy()


    def get_iter(self) -> int:
        '''
        Return the current iteration index, where 0 is the initial evaluation,
        i.e., [initial, iter1, iter2, iter3, ...].

        Returns:
            int: Current iteration index.
        '''

        return max(0, len(self.best_history) - 1)


    # ------------------------------------------------------------------
    # Convergence Tracking
    # ------------------------------------------------------------------
    def check_convergence(self) -> bool:
        '''
        Check whether the convergence criterion or the maximum number of iterations has been reached.
        The criterion is met when the relative change of the best objective stays below
        convergence_threshold for convergence_patience consecutive iterations.

        Returns:
            bool: True if the optimization has converged or reached max_iterations.
        '''

        if len(self.best_history) < 2:
            logger.info("Convergence check skipped: single evaluation state.")
            return False

        best_old = self.best_history[-2]
        best_new = self.best_history[-1]

        relative_change = 100.0 * abs(best_old - best_new) / max(abs(best_old), 1e-12)
        logger.info(
            f"Best objective: {best_new:.6e}. Relative change with previous best: {relative_change:.3f}%"
        )

        if relative_change < self.convergence_threshold:
            self.no_improvement_count += 1
        else:
            self.no_improvement_count = 0

        if self.no_improvement_count >= self.convergence_patience:
            logger.info("CONVERGENCE CRITERIA REACHED!")
            return True

        if self.get_iter() >= self.max_iterations:
            logger.info("MAXIMUM NUMBER OF ITERATIONS REACHED!")
            return True

        return False


    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str = "./", dump2csv: bool = False) -> None:
        '''
        Save the optimizer state with dill in a file called checkpoint.dill.

        Args:
            path (str, optional): Directory where the checkpoint file will be stored (default: ``"./"``).
            dump2csv (bool, optional): If True, also save the training dataset to checkpoint.csv (default: ``False``).
        '''

        os.makedirs(path, exist_ok=True)
        checkpoint_data = {
            "class_name": self.__class__.__name__,
            "pbounds": self.pbounds,
            "parameter_types": self.parameter_types,
            "training_X": self.training_X,
            "training_y": self.training_y,
            "best_history": self.best_history,
            "no_improvement_count": self.no_improvement_count,
            "convergence_threshold": self.convergence_threshold,
            "convergence_patience": self.convergence_patience,
            "max_iterations": self.max_iterations,
            "extra_state": self._get_extra_state(),
        }
        
        dill_path = os.path.join(path, "checkpoint.dill")
        with open(dill_path, "wb") as f:
            dill.dump(checkpoint_data, f)

        if dump2csv and self.training_X is not None:
            X, y = self.get_dataset()
            data = np.column_stack((X, y))
            header = list(self.pbounds.keys()) + ["objective"]
            np.savetxt(
                os.path.join(path, "checkpoint.csv"),
                data,
                delimiter=",",
                header=",".join(header),
            )

        logger.info(f"Optimization saved at iteration {self.get_iter()}.")


    @classmethod
    def load_checkpoint(cls, path: str = "./") -> "BaseOptimizer":
        '''
        Universal checkpoint loader. Reads the saved state and restores
        the specific optimizer subclass automatically.

        Args:
            path (str, optional): Directory where the checkpoint file is stored (default: ``"./"``).

        Returns:
            BaseOptimizer: Restored optimizer.
        '''

        dill_path = os.path.join(path, "checkpoint.dill")
        if not os.path.exists(dill_path):
            raise FileNotFoundError(f"No checkpoint file found at {dill_path}")

        # Load state file
        with open(dill_path, "rb") as f:
            checkpoint = dill.load(f)

        # Resolve correct subclass dynamically
        target_class_name = checkpoint.get("class_name")
        subclasses = {sub.__name__: sub for sub in cls.__subclasses__()}
        target_cls = subclasses.get(target_class_name, cls)

        # Instantiate concrete subclass using its factory method
        optimizer = target_cls._build_from_checkpoint(checkpoint)

        # Restore common state
        optimizer.training_X = checkpoint["training_X"]
        optimizer.training_y = checkpoint["training_y"]
        optimizer.best_history = checkpoint["best_history"]
        optimizer.no_improvement_count = checkpoint["no_improvement_count"]

        # Re-fit surrogate model if applicable
        optimizer._fit_model()

        logger.info(f"Restored {optimizer.__class__.__name__} from iteration {optimizer.get_iter()}.")

        return optimizer