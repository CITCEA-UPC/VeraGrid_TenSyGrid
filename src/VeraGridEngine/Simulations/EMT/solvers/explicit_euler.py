# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

"""Fixed-step forward Euler for explicit, input-aware multilinear EMT ODEs."""

from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from scipy import sparse

if TYPE_CHECKING:
    from VeraGridEngine.Simulations.EMT.problems.emt_problem_multilinear import EmtProblemMultilinear
    from VeraGridEngine.Simulations.EMT.problems.emt_problem_template import EmtBoundaryUpdateProtocol


def discretize_mti(S: sparse.csc_matrix, Phi: sparse.csr_matrix,
                   h: float) -> tuple[sparse.csc_matrix, sparse.csr_matrix]:
    """Return the next-state map ``x + h * Phi @ monomials(S, [x,u])``.

    :param S: Monomial incidence matrix with state rows before input rows.
    :param Phi: Continuous right-hand-side coefficients, one row per state.
    :param h: Positive sampling period in seconds.
    :return: Discrete incidence and coefficient matrices; inputs are unchanged.
    """
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Euler sampling period must be finite and positive")
    if S.shape[1] != Phi.shape[1] or S.shape[0] < Phi.shape[0]:
        raise ValueError("Expected explicit S/Phi with states before inputs")
    n = Phi.shape[0]
    identity_basis = sparse.vstack((sparse.eye(n), sparse.csc_matrix((S.shape[0] - n, n))), format="csc")
    # Appended singleton monomials supply each state's unchanged contribution.
    return (sparse.hstack((S, identity_basis), format="csc"),
            sparse.hstack((h * Phi, sparse.eye(n)), format="csr"))


@njit(cache=True)
def evaluate_monomials(basis: np.ndarray, indices: np.ndarray,
                       indptr: np.ndarray) -> np.ndarray:
    """Evaluate incidence columns, including the empty constant monomial.

    :param basis: Ordered states and inputs.
    :param indices: CSC row indices.
    :param indptr: CSC column offsets.
    :return: One product per monomial.
    """
    products = np.ones(len(indptr) - 1)
    for column in range(len(products)):
        for entry in range(indptr[column], indptr[column + 1]):
            products[column] *= basis[indices[entry]]
    return products


class ExplicitEulerSolver:
    """Integrate explicit MTI models without a Newton or algebraic solve."""

    __slots__ = ("problem", "t0", "t_end", "h", "input_values")

    def __init__(self, problem: "EmtProblemMultilinear", t0: float, t_end: float, h: float) -> None:
        self.problem = problem
        self.t0 = t0
        self.t_end = t_end
        self.h = h
        self.input_values = np.empty((0, len(problem.sys_block.in_vars)))

    def simulate(self, boundary_updater: "EmtBoundaryUpdateProtocol | None" = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
        """Advance using left-endpoint inputs and include both interval endpoints.

        :param boundary_updater: Unsupported network boundary updater.
        :return: Time, states, derivatives, initialization and convergence flags.
        """
        problem = self.problem
        if boundary_updater is not None or problem.get_algebraic_vars() or not problem.options.explicit:
            raise ValueError("Explicit Euler requires an explicit ODE without algebraic/boundary updates")
        if not np.isfinite(self.h) or self.h <= 0:
            raise ValueError("Euler step must be finite and positive")
        count = int(round((self.t_end - self.t0) / self.h))
        if count < 1 or not np.isclose(count * self.h, self.t_end - self.t0, rtol=0, atol=1e-12):
            raise ValueError("Simulation interval must contain a positive integer number of Euler steps")
        problem.reset_boundary_update_state(self.t0)
        S, Phi = problem.build_multilinear_matrices_fast()
        states = problem.get_state_vars()
        input_indices = [problem.uid2idx_event_params[var.uid] for var in problem.sys_block.in_vars]
        time = self.t0 + np.arange(count + 1) * self.h
        values = np.empty((count + 1, len(states)))
        derivatives = np.empty_like(values)
        values[0] = [problem.init_guess[var.uid] for var in states]
        self.input_values = np.empty((count + 1, len(input_indices)))
        basis = np.empty(S.shape[0])
        for k, instant in enumerate(time):
            # Runtime expressions carry prescribed signals and scheduled reference events.
            params = problem.def_event_params_fn(problem.event_params_values.copy(), float(instant))
            basis[:len(states)] = values[k]
            self.input_values[k] = params[input_indices]
            basis[len(states):] = self.input_values[k]
            derivatives[k] = Phi @ evaluate_monomials(basis, S.indices, S.indptr)
            if not np.all(np.isfinite(derivatives[k])):
                raise RuntimeError(f"Explicit Euler became nonfinite at t={instant:g}; reduce the step")
            if k < count:
                values[k + 1] = values[k] + self.h * derivatives[k]
        return time, values, derivatives, True, True
