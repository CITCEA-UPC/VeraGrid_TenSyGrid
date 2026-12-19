# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

"""
EMT Floquet Linear Operators Module.

This module provides high-performance LinearOperator subclasses compatible with
SciPy's sparse linear algebra solvers (like ARPACK). These operators define the
action of the Monodromy Matrix (state-transition over one full limit cycle)
without explicitly constructing it.

Included Operators:
- EmtFloquetOperator: Standard (vector-by-vector) LU-cached operator.
- BlockEmtFloquetOperator: Block (matrix-by-matrix) LU-cached operator.
- AkStackBlockEmtFloquetOperator: Explicit pre-computed transition matrix stack operator.
"""

import concurrent.futures
import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import Any, Optional
from VeraGridEngine.Simulations.SmallSignalStabilityEmt.emt_floquet_numba_kernels import apply_ak_stack_block_numba
from VeraGridEngine.basic_structures import Mat, Vec
from VeraGridEngine.enumerations import DynamicIntegrationMethod


def _floquet_num_threads(n_total: int) -> int:
    """Choose safe thread count for SuperLU factorizations and block solves.

    Respects SLURM_CPUS_PER_TASK / OMP_NUM_THREADS so 1-core Slurm array
    workers never oversubscribe, while multi-core jobs and local runs scale
    across available CPUs (capped at 16 to avoid DRAM bandwidth saturation
    during sparse triangular solves).
    """
    if n_total < 300:
        return 1
    env_val = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("OMP_NUM_THREADS")
    if env_val:
        try:
            return max(1, min(16, int(env_val)))
        except ValueError:
            pass
    return max(1, min(16, int(os.cpu_count() or 1)))


def _differential_base_indices(problem: Any) -> np.ndarray:
    """Return the state-vector column owned by each differential variable."""
    state_index = {var.uid: i for i, var in enumerate(problem.get_state_vars())}
    return np.asarray([
        state_index.get(diff_var.base_var.uid, -1) if diff_var.base_var is not None else -1
        for diff_var in problem.get_diff_vars()
    ], dtype=np.int64)


def _structural_mass_matrices(n_total: int, n_states: int,
                              diff_base_indices: np.ndarray) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """Build derivative-to-residual and state-history mass mappings."""
    n_diff = len(diff_base_indices)
    diff_rows = np.arange(n_diff, dtype=np.int64)
    mass_derivative = sp.csc_matrix(
        (np.ones(n_diff), (diff_rows, diff_rows)), shape=(n_total, n_diff)
    )
    valid = diff_base_indices >= 0
    mass_state = sp.csc_matrix(
        (np.ones(int(np.count_nonzero(valid))),
         (diff_rows[valid], diff_base_indices[valid])),
        shape=(n_total, n_states),
    )
    return mass_state, mass_derivative


def _initial_tangent_derivative_map(mapping: Optional[Mat], n_diff: int,
                                    n_states: int) -> Mat:
    """Validate the initial derivative sensitivity; unspecified rows stay zero."""
    if mapping is None:
        return np.zeros((n_diff, n_states), dtype=np.float64)
    result = np.asarray(mapping, dtype=np.float64)
    if result.shape != (n_diff, n_states) or not np.all(np.isfinite(result)):
        raise ValueError(
            f"Initial tangent derivative map must be finite with shape {(n_diff, n_states)}"
        )
    return result


class EmtFloquetOperator(spla.LinearOperator):
    """
    HPC Matrix-Free Monodromy Operator for abc-frame EMT systems.

    Optimized with LU Factorization Caching to eliminate redundant computations
    during Krylov subspace iterations (Arnoldi). This operator processes single
    perturbation vectors.
    """
    __slots__ = (
        "problem",
        "trajectory",
        "h",
        "n_states",
        "method",
        "n_total",
        "lu_solvers",
        "initial_tangent_derivative",
    )

    def __init__(self, problem: Any, trajectory: Mat, h: float, n_states: int,
                 method: DynamicIntegrationMethod = DynamicIntegrationMethod.DaeBackEuler,
                 jac_evaluator: Optional[Any] = None, static_params:Optional[Vec] = None, n_event_params: int = 0,
                 t_trajectory: Optional[Vec] = None, d_trajectory: Optional[Mat] = None,
                 initial_tangent_derivative: Optional[Mat] = None):

        """
        Initializes the standard EmtFloquetOperator.

        Args:
            problem: The underlying EMT DAE problem instance.
            trajectory: Pre-captured steady-state trajectory over one period.
            h: Integration time step.
            n_states: Number of differential state variables.
            method_str: Numerical integration method (e.g., 'back_euler').
            jac_evaluator: JIT-compiled Jacobian evaluator function.
            static_params: Array of static system parameters.
            n_event_params: Number of event-driven parameters.
            t_trajectory: Time array corresponding to the limit cycle trajectory.
        """

        self.n_diff = len(problem.get_diff_vars())
        self.diff_base_indices = _differential_base_indices(problem)
        self.initial_tangent_derivative = _initial_tangent_derivative_map(
            initial_tangent_derivative, self.n_diff, n_states
        )
        # Derivative history is an internal integration coordinate, not an
        # independent physical perturbation.  Exposing it to Arnoldi doubles
        # the trapezoidal eigenproblem and introduces non-physical modes near
        # mu=-1 through eta[k+1] = ... - eta[k].
        op_shape = (n_states, n_states)
        op_dtype = np.float64

        super().__init__(dtype=op_dtype, shape=op_shape)

        self.problem = problem
        self.trajectory = trajectory
        self.h = h
        self.n_states = n_states
        self.method = method

        self.n_total = self.problem.get_states_number() + self.problem.get_algebraic_var_number()

        self.lu_solvers = []
        self.mass_state_matrices = []
        self.mass_derivative_matrices = []
        self.mass_state, self.mass_derivative = _structural_mass_matrices(
            self.n_total, self.n_states, self.diff_base_indices
        )

        # Pre-computing Router
        if jac_evaluator is not None and t_trajectory is not None:
            self._precompute_from_jit(jac_evaluator, static_params, n_event_params, t_trajectory, d_trajectory)
        else:
            self._precompute_lu_factorizations()

    def _precompute_from_jit(self, jac_evaluator: Any, static_params: Vec, n_ev_params: int,
                             t_trajectory: Vec, d_trajectory: Optional[Mat])->None:
        """
        Evaluates and caches sparse LU factorizations using the JIT compiled evaluator
        :param jac_evaluator:
        :param static_params:
        :param n_ev_params:
        :param t_trajectory:
        :return:
        """

        full_params = np.empty(n_ev_params + len(static_params), dtype=np.float64)
        if len(static_params) > 0:
            full_params[n_ev_params:] = static_params

        ev_params = np.zeros(n_ev_params, dtype=np.float64)
        dx_dummy = np.zeros(self.n_total, dtype=np.float64)
        if self.method == DynamicIntegrationMethod.DaeTrapezoidal and d_trajectory is None:
            raise ValueError("Trapezoidal Floquet requires the captured derivative trajectory")

        n_workers = _floquet_num_threads(self.n_total)
        chunk_size = max(8, 2 * n_workers)
        j_chunk: list[sp.csc_matrix] = []

        def _flush_chunk(executor: Optional[concurrent.futures.ThreadPoolExecutor]) -> None:
            if not j_chunk:
                return
            if executor is not None and len(j_chunk) > 1:
                self.lu_solvers.extend(executor.map(spla.splu, j_chunk))
            else:
                for J_mat in j_chunk:
                    self.lu_solvers.append(spla.splu(J_mat))
            j_chunk.clear()

        executor = (
            concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
            if n_workers > 1 else None
        )
        try:
            for i in range(1, len(self.trajectory)):
                step_k = self.trajectory[i]
                step_prev = self.trajectory[i - 1]
                step_prev2 = self.trajectory[i - 2] if i > 1 else step_prev

                x_k = step_k[0] if isinstance(step_k, tuple) else step_k
                x_prev = step_prev[0] if isinstance(step_prev, tuple) else step_prev
                x_prev2 = step_prev2[0] if isinstance(step_prev2, tuple) else step_prev2
                t_curr = t_trajectory[i] if t_trajectory is not None else (i * self.h)

                if n_ev_params > 0:
                    ev_params = self.problem.def_event_params_fn(ev_params, float(t_curr))
                    full_params[:n_ev_params] = ev_params

                d_prev = dx_dummy.copy()
                if d_trajectory is not None:
                    d_prev[:self.n_states] = np.asarray(d_trajectory[i - 1], dtype=np.float64)[:self.n_states]
                if self.method == DynamicIntegrationMethod.DaeTrapezoidal:
                    J_sparse = jac_evaluator(states=x_k, params=full_params, history=x_prev,
                                             d_history=d_prev, h=self.h, history2=x_prev2)
                    self.mass_state_matrices.append(self.mass_state)
                    self.mass_derivative_matrices.append(self.mass_derivative)
                else:
                    J_sparse = jac_evaluator(states=x_k, params=full_params, history=x_prev,
                                             d_history=dx_dummy, h=self.h, history2=x_prev2)
                if executor is not None:
                    j_chunk.append(J_sparse.copy())
                    if len(j_chunk) >= chunk_size:
                        _flush_chunk(executor)
                else:
                    self.lu_solvers.append(spla.splu(J_sparse))
            _flush_chunk(executor)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    def _precompute_lu_factorizations(self)-> None:
        """
        Pre-calculates SuperLU factorizations for the entire periodic trajectory.
        This reduces the cost of Arnoldi iterations from O(iters * steps * n^3)
        to O(steps * n^3 + iters * steps * n^2), an extreme HPC acceleration.
        """
        for x_k, y_k in self.trajectory:
            fx = self.problem.get_j11(x_k, y_k, self.h)
            fy = self.problem.get_j12(x_k, y_k, self.h)
            gx = self.problem.get_j21(x_k, y_k, self.h)
            gy = self.problem.get_j22(x_k, y_k, self.h)

            J_aug = sp.vstack([
                sp.hstack([fx, fy]),
                sp.hstack([gx, gy])
            ], format='csc')

            # splu requires CSC format and computes the exact LU factorization once
            self.lu_solvers.append(spla.splu(J_aug))

    def _matvec(self, v0: Vec)-> Vec:
        """
        Applies the Monodromy operator to a single vector v0
        :param v0:
        :return:
        """
        v_curr = np.zeros(self.n_total, dtype=np.float64)
        v_curr[:self.n_states] = v0[:self.n_states]

        v_prev = v_curr
        v_prev2 = v_curr
        # Scaled derivative history remains internal to trapezoidal propagation.
        # A supplied DAE-consistent derivative seeds the initial history;
        # the default remains zero for analyses without a tangent map.
        eta_prev = self.h * (self.initial_tangent_derivative @ v0)
        rhs = np.zeros(self.n_total, dtype=np.float64)
        valid_diff = np.flatnonzero(self.diff_base_indices >= 0)
        base_indices = self.diff_base_indices[valid_diff]
        n_diff = self.n_diff
        inv_h = 1.0 / self.h
        two_inv_h = 2.0 * inv_h
        is_trapezoidal = (self.method == DynamicIntegrationMethod.DaeTrapezoidal)
        is_bdf2 = (self.method == DynamicIntegrationMethod.DaeBDF2)
        is_identity_diff = (
            len(valid_diff) == n_diff
            and np.array_equal(valid_diff, base_indices)
        )

        for lu in self.lu_solvers:
            if is_trapezoidal:
                if is_identity_diff:
                    rhs[:n_diff] = two_inv_h * v_prev[:n_diff] + inv_h * eta_prev
                else:
                    rhs[:n_diff] = inv_h * eta_prev
                    rhs[valid_diff] += two_inv_h * v_prev[base_indices]
            elif is_bdf2:
                rhs[:self.n_states] = (2.0 * v_prev[:self.n_states] - 0.5 * v_prev2[:self.n_states]) * inv_h
            else:
                rhs[:self.n_states] = v_prev[:self.n_states] * inv_h

            v_curr = lu.solve(rhs)

            if is_trapezoidal:
                if is_identity_diff:
                    eta_prev = 2.0 * (v_curr[:n_diff] - v_prev[:n_diff]) - eta_prev
                else:
                    eta_prev[valid_diff] = 2.0 * (
                        v_curr[base_indices] - v_prev[base_indices]
                    ) - eta_prev[valid_diff]

            v_prev2 = v_prev
            v_prev = v_curr

        return v_curr[:self.n_states]

    def _rmatvec(self, w0: Vec) -> Vec:
        """
        Adjoint (Backward) integration to extract Left Eigenvectors.
        Utilizes the trans='T' flag in SuperLU for zero-cost matrix transposition.
        :param w0:
        :return:
        """
        w_curr = w0.copy()
        rhs = np.zeros(self.n_total)

        # Reverse-time integration using the transposed solvers
        for lu in reversed(self.lu_solvers):
            rhs[:self.n_states] = w_curr

            # Fast back-substitution solving J_aug^T * sol = rhs
            sol = lu.solve(rhs, trans='T')
            w_curr = sol[:self.n_states]

        return w_curr

#New Implementation System for Blocks calc.
class BlockEmtFloquetOperator(spla.LinearOperator):
    """
    Advanced HPC Block Monodromy Operator for EMT Small-Signal Stability.

    This class is specifically designed to support Randomized Numerical Linear
    Algebra (RandNLA) and Block Krylov subspace methods. Unlike standard operators
    that process a single column vector at a time (BLAS Level 2), this operator
    accepts a dense block matrix (N x p) of vectors simultaneously.

    By processing multiple perturbation vectors at once, it forces the underlying
    SciPy/SuperLU backend to utilize BLAS Level 3 routines (Matrix-Matrix
    multiplication and Block Forward/Backward Substitution). This maximizes CPU
    L1/L2 cache utilization, drastically reducing the memory-bound bottlenecks
    inherent to large-scale sparse electrical networks.

    Attributes:
        problem: The underlying EMT DAE problem instance.
        trajectory: List of pre-captured steady-state tuples (x, y) over one period T.
        h (float): Integration time step.
        n_states (int): Number of differential state variables.
        lu_solvers (list): Cached SuperLU factorizations for the entire trajectory.
    """
    __slots__ = (
        "problem",
        "trajectory",
        "h",
        "n_states",
        "method",
        "n_total",
        "lu_solvers",
        "initial_tangent_derivative",
    )

    def __init__(self, problem: Any, trajectory: Mat, h: float, n_states: int,
                 method: DynamicIntegrationMethod = DynamicIntegrationMethod.DaeBackEuler,
                 jac_evaluator: Optional[Any]=None, static_params:Optional[Vec]=None, n_event_params:int =0,
                 t_trajectory:Optional[Vec]=None, d_trajectory: Optional[Mat] = None,
                 initial_tangent_derivative: Optional[Mat] = None):
        """
        Initializes the BlockEmtFloquetOperator.

        Args:
            problem: The underlying EMT DAE problem instance.
            trajectory: List of pre-captured steady-state tuples (x, y) over one period T.
            h: Integration time step.
            n_states: Number of differential state variables.
            method_str: Numerical integration method string.
            jac_evaluator: JIT-compiled Jacobian evaluator function.
            static_params: Array of static system parameters.
            n_event_params: Number of event-driven parameters.
            t_trajectory: Time array corresponding to the limit cycle trajectory.
        """

        n_total_calc = problem.get_states_number() + problem.get_algebraic_var_number()
        self.n_diff = len(problem.get_diff_vars())
        self.diff_base_indices = _differential_base_indices(problem)
        self.initial_tangent_derivative = _initial_tangent_derivative_map(
            initial_tangent_derivative, self.n_diff, n_states
        )
        # Keep Arnoldi in the physical state space.  Trapezoidal derivative
        # history is propagated internally and must not become an independent
        # eigenvector coordinate.
        op_shape = (n_states, n_states)
        op_dtype = np.float64

        super().__init__(dtype=op_dtype, shape=op_shape)

        self.problem = problem
        self.trajectory = trajectory
        self.h = h
        self.n_states = n_states
        self.method = method

        self.n_total = n_total_calc

        self.lu_solvers = []
        self.mass_state_matrices = []
        self.mass_derivative_matrices = []
        self.mass_state, self.mass_derivative = _structural_mass_matrices(
            self.n_total, self.n_states, self.diff_base_indices
        )

        if jac_evaluator is not None:
            self._precompute_from_jit(jac_evaluator, static_params, n_event_params, t_trajectory, d_trajectory)
        else:
            self._precompute_lu_factorizations()

    def _precompute_from_jit(self, jac_evaluator: Any, static_params: Vec,
                             n_ev_params:int, t_trajectory:Optional[Vec]=None,
                             d_trajectory: Optional[Mat] = None)->None:
        """
        Evaluates and caches sparse LU factorizations using the JIT compiled evaluator.
        :param jac_evaluator:
        :param static_params:
        :param n_ev_params:
        :param t_trajectory:
        :return:
        """
        full_params = np.empty(n_ev_params + len(static_params), dtype=np.float64)
        if len(static_params) > 0:
            full_params[n_ev_params:] = static_params

        ev_params = np.zeros(n_ev_params, dtype=np.float64)
        dx_dummy = np.zeros(self.n_total, dtype=np.float64)
        if self.method == DynamicIntegrationMethod.DaeTrapezoidal and d_trajectory is None:
            raise ValueError("Trapezoidal Floquet requires the captured derivative trajectory")

        n_workers = _floquet_num_threads(self.n_total)
        chunk_size = max(8, 2 * n_workers)
        j_chunk: list[sp.csc_matrix] = []

        def _flush_chunk(executor: Optional[concurrent.futures.ThreadPoolExecutor]) -> None:
            if not j_chunk:
                return
            if executor is not None and len(j_chunk) > 1:
                self.lu_solvers.extend(executor.map(spla.splu, j_chunk))
            else:
                for J_mat in j_chunk:
                    self.lu_solvers.append(spla.splu(J_mat))
            j_chunk.clear()

        executor = (
            concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
            if n_workers > 1 else None
        )
        try:
            for i in range(1, len(self.trajectory)):
                step_k = self.trajectory[i]
                step_prev = self.trajectory[i - 1]
                step_prev2 = self.trajectory[i - 2] if i > 1 else step_prev

                x_k = step_k[0] if isinstance(step_k, tuple) else step_k
                x_prev = step_prev[0] if isinstance(step_prev, tuple) else step_prev
                x_prev2 = step_prev2[0] if isinstance(step_prev2, tuple) else step_prev2
                t_curr = t_trajectory[i] if t_trajectory is not None else (i * self.h)

                if n_ev_params > 0:
                    ev_params = self.problem.def_event_params_fn(ev_params, float(t_curr))
                    full_params[:n_ev_params] = ev_params

                d_prev = dx_dummy.copy()
                if d_trajectory is not None:
                    d_prev[:self.n_states] = np.asarray(d_trajectory[i - 1], dtype=np.float64)[:self.n_states]
                if self.method == DynamicIntegrationMethod.DaeTrapezoidal:
                    J_sparse = jac_evaluator(states=x_k, params=full_params, history=x_prev,
                                             d_history=d_prev, h=self.h, history2=x_prev2)
                    self.mass_state_matrices.append(self.mass_state)
                    self.mass_derivative_matrices.append(self.mass_derivative)
                else:
                    J_sparse = jac_evaluator(states=x_k, params=full_params, history=x_prev,
                                             d_history=dx_dummy, h=self.h, history2=x_prev2)

                if executor is not None:
                    j_chunk.append(J_sparse.copy())
                    if len(j_chunk) >= chunk_size:
                        _flush_chunk(executor)
                else:
                    self.lu_solvers.append(spla.splu(J_sparse))
            _flush_chunk(executor)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    def _precompute_lu_factorizations(self)-> None:
        """
        Pre-calculates and caches the Sparse LU factorizations for the Jacobian
        at every time step of the periodic limit cycle.
        """
        for x_k, y_k in self.trajectory:
            # Extract discrete DAE Jacobians from the exact analytical/AD backend
            fx = self.problem.get_j11(x_k, y_k, self.h)
            fy = self.problem.get_j12(x_k, y_k, self.h)
            gx = self.problem.get_j21(x_k, y_k, self.h)
            gy = self.problem.get_j22(x_k, y_k, self.h)

            # Assemble the full augmented Jacobian block matrix
            J_aug = sp.vstack([
                sp.hstack([fx, fy]),
                sp.hstack([gx, gy])
            ], format='csc')

            # splu requires CSC format and caches the exact LU decomposition
            self.lu_solvers.append(spla.splu(J_aug))

    def _propagate_block(self, X: Mat) -> Mat:
        """Propagate a column block (n_states, p_chunk) across all period steps."""
        p_cols = X.shape[1]
        X_curr = np.zeros((self.n_total, p_cols), dtype=X.dtype)
        X_curr[:self.n_states, :] = X[:self.n_states, :]

        X_prev = X_curr
        X_prev2 = X_curr
        # Scaled derivative history eta = h * delta(xdot), internal only.
        eta_prev = np.asfortranarray(self.h * (self.initial_tangent_derivative @ X))
        # Fortran-contiguous RHS avoids C->F copy inside SuperLU.solve on every step.
        rhs_block = np.zeros((self.n_total, p_cols), dtype=X.dtype, order="F")
        valid_diff = np.flatnonzero(self.diff_base_indices >= 0)
        base_indices = self.diff_base_indices[valid_diff]
        n_diff = self.n_diff
        inv_h = 1.0 / self.h
        two_inv_h = 2.0 * inv_h
        is_trapezoidal = (self.method == DynamicIntegrationMethod.DaeTrapezoidal)
        is_bdf2 = (self.method == DynamicIntegrationMethod.DaeBDF2)
        is_identity_diff = (
            len(valid_diff) == n_diff
            and np.array_equal(valid_diff, base_indices)
        )

        for lu in self.lu_solvers:
            if is_trapezoidal:
                if is_identity_diff:
                    rhs_block[:n_diff, :] = two_inv_h * X_prev[:n_diff, :] + inv_h * eta_prev
                else:
                    rhs_block[:n_diff, :] = inv_h * eta_prev
                    rhs_block[valid_diff, :] += two_inv_h * X_prev[base_indices, :]
            elif is_bdf2:
                rhs_block[:self.n_states, :] = (
                    2.0 * X_prev[:self.n_states, :] - 0.5 * X_prev2[:self.n_states, :]
                ) * inv_h
            else:
                rhs_block[:self.n_states, :] = X_prev[:self.n_states, :] * inv_h

            X_curr = lu.solve(rhs_block)

            if is_trapezoidal:
                if is_identity_diff:
                    eta_prev = 2.0 * (X_curr[:n_diff, :] - X_prev[:n_diff, :]) - eta_prev
                else:
                    eta_prev[valid_diff, :] = 2.0 * (
                        X_curr[base_indices, :] - X_prev[base_indices, :]
                    ) - eta_prev[valid_diff, :]

            X_prev2 = X_prev
            X_prev = X_curr

        return X_curr[:self.n_states, :]

    def _matmat(self, X: Mat) -> Mat:
        """
        Applies the Monodromy operator to a dense block of vectors.
        Splits columns across threads when multiple CPU cores are available
        (each column propagates independently across all time steps with a
        single fork/join per matmat, since SuperLU.solve releases the GIL).
        """
        p_cols = X.shape[1]
        max_workers = min(_floquet_num_threads(self.n_total), p_cols)
        if max_workers <= 1 or p_cols <= 1:
            return self._propagate_block(X)

        # Balance columns per thread evenly so we never waste memory bandwidth
        # on extra threads while stragglers process one extra column
        # (e.g. p_cols=22, max_workers=16 -> cols_per_thread=2 -> 11 threads).
        cols_per_thread = (p_cols + max_workers - 1) // max_workers
        n_workers = (p_cols + cols_per_thread - 1) // cols_per_thread
        chunks = np.array_split(X, n_workers, axis=1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(self._propagate_block, chunks))
        return np.hstack(results)

    def _matvec(self, v0:Vec)-> Vec:
        """
        Fallback routine: If a standard solver (like scipy.sparse.linalg.eigs)
        calls this operator with a single 1D vector, it wraps it into a 2D matrix
        and routes it through the high-performance _matmat implementation.
        """
        # Reshape to (N, 1), compute via block logic, and flatten back to 1D
        return self._matmat(v0.reshape(-1, 1)).flatten()


class AkStackBlockEmtFloquetOperator(spla.LinearOperator):
    """
    Monodromy operator from an explicit stack of state-transition matrices A_k.

    This is the preferred path for EMT/Floquet benchmarking when the EMT engine can
    expose the per-step linearized state map ``x_{k+1} = A_k x_k`` for one
    limit-cycle period. The operator applies
    ``Phi = A_{M-1} * ... * A_1 * A_0`` on vectors or blocks. When Numba is
    available and ``use_numba=True``, the block
    path is JIT-compiled to reduce Python overhead in repeated Arnoldi calls.
    """
    __slots__ = (
        "Ak_stack",
        "n_states",
        "n_steps",
        "use_numba",
    )

    def __init__(self, Ak_stack: Mat, use_numba: bool = True, **kwargs):
        """
        Initializes the AkStackBlockEmtFloquetOperator.

        Args:
            Ak_stack: 3D numpy array representing the sequence of transition matrices.
            use_numba: Flag to enable Numba acceleration for the block multiplication.
        """
        Ak = np.asarray(Ak_stack, dtype=np.float64, order='C')
        if Ak.ndim != 3 or Ak.shape[1] != Ak.shape[2]:
            raise ValueError(
                f"Ak_stack must have shape (n_steps, n, n); got {Ak.shape}"
            )
        self.n_states = int(Ak.shape[1])
        self.Ak_stack = Ak
        self.n_steps = int(Ak.shape[0])
        self.use_numba = bool(use_numba)
        super().__init__(dtype=np.float64, shape=(self.n_states, self.n_states), **kwargs)

    def _matvec(self, x: Vec) -> Vec:
        """Applies the operator to a single 1D vector."""
        X = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        Y = self._matmat(X)
        return Y[:, 0]

    def _matmat(self, X: Mat) -> Mat:
        """Applies the transition matrix stack to a block of vectors."""
        Xf = np.asarray(X, dtype=np.float64, order='C')
        if self.use_numba:
            return apply_ak_stack_block_numba(self.Ak_stack, Xf)

        Y = Xf
        for k in range(self.n_steps):
            Y = self.Ak_stack[k] @ Y
        return np.asarray(Y, dtype=np.float64, order='C')

    def matmat(self, X: Mat) -> Mat:
        """Public alias for matrix-matrix multiplication."""
        return self._matmat(X)
