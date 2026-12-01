"""Seeded perturbations of ML positive-part Newton guesses, never physical states."""
from typing import Dict, List

import numpy as np

from VeraGridEngine.Utils.Symbolic.symbolic import Var
from VeraGridEngine.basic_structures import Vec


class MlAuxiliaryNoise:
    """Perturb only the square-root factors introduced by ml_positive_part."""
    __slots__ = ('indices', 'standard_deviation', 'seed', 'generator', 'applications')

    def __init__(self, algebraic_variables: List[Var], uid_to_index: Dict[int, int],
                 standard_deviation: float = 1e-3, seed: int | None = 0) -> None:
        """Select ML algebraic factors and configure a reproducible RNG.

        :param algebraic_variables: Algebraic unknowns, excluding physical states.
        :param uid_to_index: Indices in the complete Newton solution vector.
        :param standard_deviation: Gaussian noise scale; zero disables perturbation.
        :param seed: Random seed, or None for a nondeterministic stream.
        :return: None.
        """
        if not np.isfinite(standard_deviation) or standard_deviation < 0.:
            raise ValueError('ML auxiliary noise must be finite and nonnegative')
        else:
            pass
        variable: Var
        self.indices: np.ndarray = np.array(list(uid_to_index[variable.uid] for variable in algebraic_variables
            if variable.name.startswith(('u_plus1_', 'u_plus2_', 'u_minus1_', 'u_minus2_'))), dtype=np.int64)
        self.standard_deviation: float = standard_deviation
        self.seed: int | None = seed
        self.generator: np.random.Generator = np.random.default_rng(seed)
        self.applications: int = 0

    def reset(self) -> None:
        """Restart the random stream when the same solver is simulated again.

        :return: None.
        """
        self.generator = np.random.default_rng(self.seed)
        self.applications = 0

    def apply(self, initial_guess: Vec) -> None:
        """Perturb each selected auxiliary once at the start of a local step.

        :param initial_guess: Working Newton guess, not accepted state/history.
        :return: None.
        """
        if self.standard_deviation > 0. and self.indices.size > 0:
            initial_guess[self.indices] += self.generator.normal(0., self.standard_deviation, self.indices.size)
            self.applications += 1
        else:
            pass
