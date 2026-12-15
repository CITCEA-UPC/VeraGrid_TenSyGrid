# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.linalg as la
from numba import njit
from scipy import sparse
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Utils.Symbolic.symbolic import Expr, Var, Const, BinOp, UnOp, get_expr_factors

if njit is not None:
    @njit(cache=True)
    def _compute_monomial_rank_products_numba(
            base_product: np.ndarray,
            ratio_matrix: np.ndarray,
            signs: np.ndarray,
            active_indptr: np.ndarray,
            active_indices: np.ndarray,
    ) -> np.ndarray:
        n_mon = signs.shape[0]
        rank = base_product.shape[0]
        out = np.empty((n_mon, rank), dtype=np.float64)

        for mon_idx in range(n_mon):
            for r in range(rank):
                out[mon_idx, r] = base_product[r]

            start = active_indptr[mon_idx]
            end = active_indptr[mon_idx + 1]
            for ptr in range(start, end):
                var_idx = active_indices[ptr]
                for r in range(rank):
                    out[mon_idx, r] *= ratio_matrix[var_idx, r]

            sign_val = signs[mon_idx]
            for r in range(rank):
                out[mon_idx, r] *= sign_val

        return out


@njit(cache=True, fastmath=False)
def _multilinear_jacobian_csc_numba(data: np.ndarray, indices: np.ndarray,
                                    indptr: np.ndarray, values: np.ndarray
                                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Differentiate monomials into CSC buffers without changing zero rules.

    :param data: Sparse monomial factor coefficients.
    :param indices: Variable index of each stored factor.
    :param indptr: Column boundaries for each monomial.
    :param values: Current real variable values.
    :return: Derivative data, row indices and column pointers.
    """
    # Every derivative occupies at most one slot per original factor.
    result_data: np.ndarray = np.empty(len(data), dtype=np.float64)
    result_indices: np.ndarray = np.empty_like(indices)
    result_indptr: np.ndarray = np.empty_like(indptr)
    result_indptr[0] = 0
    count: int = 0
    column: int
    position: int
    other: int
    start: int
    end: int
    product: float
    zero_hits: int
    zero_position: int
    coefficient: float
    factor: float
    derivative: float
    other_product: float
    other_coefficient: float
    include: bool
    for column in range(len(indptr) - 1):
        start, end = indptr[column], indptr[column + 1]
        product = 1.0
        zero_hits = 0
        zero_position = -1
        for position in range(start, end):
            coefficient = data[position]
            factor = coefficient * values[indices[position]] + (1.0 - abs(coefficient))
            product *= factor
            if abs(factor) <= 1e-12:
                zero_hits += 1
                zero_position = position
            else:
                pass
        # Preserve the original single-zero product derivative and threshold.
        for position in range(start, end):
            coefficient = data[position]
            factor = coefficient * values[indices[position]] + (1.0 - abs(coefficient))
            derivative = 0.0
            include = True
            if abs(factor) > 1e-12:
                derivative = coefficient * product / factor
            elif zero_hits == 1 and position == zero_position:
                other_product = 1.0
                for other in range(start, end):
                    if other != position:
                        other_coefficient = data[other]
                        other_product *= (other_coefficient * values[indices[other]]
                                          + (1.0 - abs(other_coefficient)))
                    else:
                        pass
                derivative = coefficient * other_product
            else:
                include = False
            if include:
                result_data[count] = derivative
                result_indices[count] = indices[position]
                count += 1
            else:
                pass
        result_indptr[column + 1] = count
    return result_data[:count], result_indices[:count], result_indptr


@njit(cache=True)
def _multilinear_monomials_csc_numba(data: np.ndarray, indices: np.ndarray,
                                      indptr: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Evaluate every affine-factor product stored in S.

    :param data: Stored factor coefficients.
    :param indices: Input index of each factor.
    :param indptr: Monomial column boundaries.
    :param values: Ordered independent basis values.
    :return: Exact monomial products, including constant columns.
    """
    monomials: np.ndarray = np.ones(indptr.size - 1, dtype=np.float64)
    column: int
    position: int
    coefficient: float
    for column in range(monomials.size):
        for position in range(indptr[column], indptr[column + 1]):
            coefficient = data[position]
            monomials[column] *= coefficient * values[indices[position]] + (1.0 - abs(coefficient))
    return monomials


@njit(cache=True, fastmath=False)
def _multilinear_parameters_equal(runtime: np.ndarray, constants: np.ndarray,
                                  cached: np.ndarray) -> bool:
    """Compare parameter snapshots without concatenating temporary arrays."""
    if cached.size != runtime.size + constants.size:
        return False
    for index in range(runtime.size):
        if runtime[index] != cached[index]:
            return False
    for index in range(constants.size):
        if constants[index] != cached[runtime.size + index]:
            return False
    return True


@njit(cache=True, fastmath=False)
def _copy_multilinear_basis(x: np.ndarray, dx: np.ndarray, basis: np.ndarray) -> bool:
    """Refresh an owned input snapshot and detect in-place candidate changes."""
    changed: bool = False
    for index in range(x.size):
        if basis[index] != x[index]:
            changed = True
        basis[index] = x[index]
    for index in range(dx.size):
        if basis[x.size + index] != dx[index]:
            changed = True
        basis[x.size + index] = dx[index]
    return changed


@njit(cache=True, fastmath=False)
def _fill_multilinear_rhs(s_data: np.ndarray, s_indices: np.ndarray,
                          s_indptr: np.ndarray, phi_data: np.ndarray,
                          phi_indices: np.ndarray, phi_indptr: np.ndarray,
                          basis: np.ndarray, monomials: np.ndarray,
                          residual: np.ndarray) -> None:
    """Evaluate S products and CSR Phi accumulation in reusable native buffers."""
    for column in range(monomials.size):
        start = s_indptr[column]
        stop = s_indptr[column + 1]
        degree = stop - start
        if degree == 0:
            product = 1.0
        else:
            coefficient = s_data[start]
            product = coefficient * basis[s_indices[start]] + (1.0 - abs(coefficient))
            if degree == 2:
                coefficient = s_data[start + 1]
                product *= coefficient * basis[s_indices[start + 1]] + (1.0 - abs(coefficient))
            elif degree > 2:
                for position in range(start + 1, stop):
                    coefficient = s_data[position]
                    product *= coefficient * basis[s_indices[position]] + (1.0 - abs(coefficient))
        monomials[column] = product
    for row in range(residual.size):
        value: float = 0.0
        for position in range(phi_indptr[row], phi_indptr[row + 1]):
            value += phi_data[position] * monomials[phi_indices[position]]
        residual[row] = value


class MultilinearRhsPlan:
    """Own numerical RHS workspaces; model rebuilds replace the plan."""
    __slots__ = ('monomials', 'residual')

    def __init__(self, S: sparse.csc_matrix, Phi: sparse.csr_matrix) -> None:
        """Reserve work arrays from the extracted monomial/equation layout."""
        self.monomials: np.ndarray = np.empty(S.shape[1], dtype=np.float64)
        self.residual: np.ndarray = np.empty(Phi.shape[0], dtype=np.float64)

    def update(self, S: sparse.csc_matrix, Phi: sparse.csr_matrix,
               basis: np.ndarray) -> np.ndarray:
        """Return the borrowed RHS, preserving the original accumulation order."""
        _fill_multilinear_rhs(S.data, S.indices, S.indptr, Phi.data,
                             Phi.indices, Phi.indptr, basis, self.monomials, self.residual)
        return self.residual



@njit(cache=True)
def _update_multilinear_jacobian(data, indices, indptr, values,
                                  factors, targets, weights, derivatives, output):
    """Evaluate factor derivatives and scatter into a precomputed CSC pattern."""
    output[:] = 0.0
    for column in range(len(indptr) - 1):
        start, end = indptr[column], indptr[column + 1]
        degree = end - start
        if degree == 1:
            coefficient = data[start]
            factor = coefficient * values[indices[start]] + (1.0 - abs(coefficient))
            if np.isfinite(coefficient * factor):
                derivatives[start] = coefficient
                continue
        if degree == 2:
            left, right = data[start], data[start + 1]
            left_factor = left * values[indices[start]] + (1.0 - abs(left))
            right_factor = right * values[indices[start + 1]] + (1.0 - abs(right))
            if np.isfinite(left_factor * right_factor):
                if abs(left_factor) <= 1e-12 and abs(right_factor) <= 1e-12:
                    # Preserve the generic kernel's multiple-near-zero rule.
                    derivatives[start] = 0.0
                    derivatives[start + 1] = 0.0
                else:
                    derivatives[start] = left * right_factor
                    derivatives[start + 1] = right * left_factor
                continue
        product = 1.0
        zero_hits = 0
        zero_position = -1
        for position in range(start, end):
            coefficient = data[position]
            factor = coefficient * values[indices[position]] + (1.0 - abs(coefficient))
            product *= factor
            if abs(factor) <= 1e-12:
                zero_hits += 1
                zero_position = position
        for position in range(start, end):
            coefficient = data[position]
            factor = coefficient * values[indices[position]] + (1.0 - abs(coefficient))
            derivative = 0.0
            if abs(factor) > 1e-12:
                derivative = coefficient * product / factor
            elif zero_hits == 1 and position == zero_position:
                other_product = 1.0
                for other in range(start, end):
                    if other != position:
                        other_product *= (data[other] * values[indices[other]]
                                          + (1.0 - abs(data[other])))
                derivative = coefficient * other_product
            derivatives[position] = derivative
    for contribution in range(len(targets)):
        output[targets[contribution]] += weights[contribution] * derivatives[factors[contribution]]


class MultilinearJacobianPlan:
    """Compile S/Phi connectivity once, keeping structural zeros at runtime."""
    __slots__ = ('jacobian', 'factors', 'targets', 'weights', 'derivatives')

    def __init__(self, S: sparse.csc_matrix, Phi: sparse.csr_matrix) -> None:
        coefficients = Phi.tocsc()
        # Positive structural operands retain entries even when coefficients cancel.
        left = coefficients.copy()
        left.data[:] = 1.0
        right = S.copy()
        right.data[:] = 1.0
        self.jacobian = (left @ right.T).tocsc()
        self.jacobian.sort_indices()
        offsets = {(int(self.jacobian.indices[k]), column): k
                   for column in range(self.jacobian.shape[1])
                   for k in range(self.jacobian.indptr[column], self.jacobian.indptr[column + 1])}
        factors, targets, weights = [], [], []
        for monomial in range(S.shape[1]):
            for factor in range(S.indptr[monomial], S.indptr[monomial + 1]):
                for entry in range(coefficients.indptr[monomial], coefficients.indptr[monomial + 1]):
                    factors.append(factor)
                    targets.append(offsets[(int(coefficients.indices[entry]), int(S.indices[factor]))])
                    weights.append(coefficients.data[entry])
        self.factors = np.asarray(factors, dtype=np.intp)
        self.targets = np.asarray(targets, dtype=np.intp)
        self.weights = np.asarray(weights, dtype=float)
        self.derivatives = np.empty(S.nnz, dtype=float)

    def update(self, S: sparse.csc_matrix, basis: np.ndarray) -> sparse.csc_matrix:
        """Update numeric values without allocating sparse intermediate matrices."""
        _update_multilinear_jacobian(S.data, S.indices, S.indptr, basis,
                                     self.factors, self.targets, self.weights,
                                     self.derivatives, self.jacobian.data)
        return self.jacobian



@njit(cache=True)
def _update_multilinear_descriptor(data, a_positions, a_values,
                                    e_positions, e_targets, e_values, diagonal):
    """Gather A and project derivative columns into reusable E storage."""
    for i in range(len(a_positions)):
        a_values[i] = data[a_positions[i]]
    e_values[:] = 0.0
    for i in range(len(e_positions)):
        e_values[e_targets[i]] += data[e_positions[i]]
    for i in range(len(diagonal)):
        e_values[diagonal[i]] -= 1.0


class MultilinearDescriptorPlan:
    """Cache the static-column selection and derivative-to-base projection."""
    __slots__ = ('E', 'A', 'a_positions', 'e_positions', 'e_targets', 'diagonal')

    def __init__(self, jacobian: sparse.csc_matrix, static_columns: list[int],
                 derivative_columns: list[tuple[int, int]], n_states: int) -> None:
        """Prepare layouts once, including structurally zero derivative entries."""
        dimension = max(jacobian.shape[0], len(static_columns))
        positions = sparse.csc_matrix(
            (np.arange(jacobian.nnz, dtype=np.intp), jacobian.indices, jacobian.indptr),
            shape=jacobian.shape)
        selected = positions[:, static_columns].tocoo()
        self.A = sparse.csc_matrix((np.ones(selected.nnz), (selected.row, selected.col)),
                                   shape=(dimension, dimension))
        # COO column-major traversal preserves each selected CSC data position.
        self.a_positions = selected.data.copy()
        rows, columns, source = [], [], []
        for source_column, destination in derivative_columns:
            for entry in range(jacobian.indptr[source_column], jacobian.indptr[source_column + 1]):
                rows.append(int(jacobian.indices[entry]))
                columns.append(destination)
                source.append(entry)
        count = len(source)
        rows.extend(range(n_states))
        columns.extend(range(n_states))
        self.E = sparse.csc_matrix((np.ones(len(rows)), (rows, columns)),
                                   shape=(dimension, dimension))
        lookup = {(int(self.E.indices[k]), column): k
                  for column in range(dimension)
                  for k in range(self.E.indptr[column], self.E.indptr[column + 1])}
        self.e_positions = np.asarray(source, dtype=np.intp)
        self.e_targets = np.asarray([lookup[(rows[i], columns[i])] for i in range(count)], dtype=np.intp)
        self.diagonal = np.asarray([lookup[(i, i)] for i in range(n_states)], dtype=np.intp)

    def update(self, jacobian: sparse.csc_matrix) -> None:
        """Fill both matrices without rebuilding projections or sparse products."""
        _update_multilinear_descriptor(jacobian.data, self.a_positions, self.A.data,
                                        self.e_positions, self.e_targets, self.E.data,
                                        self.diagonal)


class MultilinearJacobianBlocks:
    """Reuse CSC block patterns and one packed numerical data buffer.

    Each stored block borrows a slice of ``_values``. The source positions
    map full-Jacobian data to those slices without allocating sparse matrices
    during numerical updates. A changed source pattern requires a new instance.
    """
    __slots__ = ("blocks", "_positions", "_values")

    def __init__(self, jacobian: sparse.csc_matrix, n_states: int, n_variables: int) -> None:
        """Prepare block layouts from one actual Jacobian sparsity pattern.

        :param jacobian: Full equation Jacobian, including derivative inputs.
        :param n_states: Number of explicit state equations and variables.
        :param n_variables: Number of state and algebraic variables.
        """
        # Slice integer source positions once; subsequent calls only gather data.
        positions: sparse.csc_matrix = sparse.csc_matrix(
            (np.arange(jacobian.nnz, dtype=np.intp), jacobian.indices, jacobian.indptr),
            shape=jacobian.shape, copy=False)
        maps: tuple = (positions[:n_states, :n_states],
                       positions[:n_states, n_states:n_variables],
                       positions[:n_states, n_variables:],
                       positions[n_states:, :n_states],
                       positions[n_states:, n_states:n_variables],
                       positions[n_states:, n_variables:])
        self._positions: np.ndarray = np.concatenate([block.data for block in maps])
        self._values: np.ndarray = np.empty(self._positions.size, dtype=float)
        blocks: list[sparse.csc_matrix] = list()
        offset: int = 0
        block: sparse.csc_matrix
        end: int
        for block in maps:
            end = offset + block.nnz
            cached_block = sparse.csc_matrix(
                (self._values[offset:end], block.indices, block.indptr),
                shape=block.shape, copy=False)
            # Some supported SciPy constructors copy even with copy=False.
            cached_block.data = self._values[offset:end]
            blocks.append(cached_block)
            offset = end
        self.blocks: tuple[sparse.csc_matrix, ...] = tuple(blocks)

    def update(self, jacobian: sparse.csc_matrix) -> None:
        """Fill borrowed block values without sparse-object allocation.

        :param jacobian: Jacobian with the already validated source pattern.
        :return: None.
        """
        # The compiled plan fixes the source pattern. Clip mode avoids NumPy's
        # temporary output buffer for the bounds-checked default gather mode.
        np.take(jacobian.data, self._positions, out=self._values, mode="clip")


@dataclass(slots=True)
class SparseCoefficientTensor:
    """
    Sparse coordinate representation of the coefficient tensor H.

    H has shape:

        (n_eq, 2, 2, ..., 2)

    The first mode is the equation index. Each following mode corresponds to
    the local basis [1, x_i] of one variable.
    """

    coords: np.ndarray
    values: np.ndarray
    shape: tuple[int, ...]


@dataclass(slots=True)
class CpnFitDiagnostics:
    """
    Diagnostics from the implicit CP/CPN ALS fitting process.
    """

    relative_changes: list[float]
    iterations: int
    converged: bool


@dataclass(slots=True)
class MultilinearCpTensor:
    """
    CP factor representation of a multilinear coefficient tensor.
    """

    weights: np.ndarray
    factors: list[np.ndarray]


class MultilinearCpnApproximator:
    """
    Implicit CP/CPN approximator for a sparse multilinear representation.

    The exact multilinear residual is assumed to be represented as:

        f(x) = Phi @ varphi(x)

    where:
        - S has shape (n_vars, n_mon)
        - Phi has shape (n_eq, n_mon)
        - each column of S defines one multilinear monomial

    The equivalent coefficient tensor H has shape:

        (n_eq, 2, 2, ..., 2)

    with one binary basis mode [1, x_i] per variable. This class fits a CP/CPN
    approximation of H without ever constructing H explicitly.

    The fitted CP tensor has factors:

        factors[0]     -> equation factor, shape (n_eq, rank)
        factors[i + 1] -> variable i factor, shape (2, rank)
    """
    __slots__ = (
        "S",
        "Phi",
        "n_vars",
        "n_mon",
        "n_eq",
        "_Phi_csc",
        "_S_csr",
        "cp_tensor",
        "diagnostics",
    )

    def __init__(
            self,
            S: sparse.csc_matrix,
            Phi: sparse.csr_matrix,
    ) -> None:
        """
        Create the approximator from the exact sparse multilinear matrices.

        Parameters
        ----------
        S
            Monomial structure matrix with shape ``(n_vars, n_mon)``.
        Phi
            Equation-by-monomial coefficient matrix with shape ``(n_eq, n_mon)``.
        """
        if sparse.isspmatrix_csc(S):
            self.S = S
        else:
            self.S = S.tocsc()

        if sparse.isspmatrix_csr(Phi):
            self.Phi = Phi
        else:
            self.Phi = Phi.tocsr()

        self.n_vars, self.n_mon = self.S.shape
        self.n_eq, n_mon_phi = self.Phi.shape

        if self.n_mon != n_mon_phi:
            raise ValueError(
                f"S and Phi have incompatible monomial dimensions: "
                f"S has {self.n_mon}, Phi has {n_mon_phi}."
            )

        self._Phi_csc = self.Phi.tocsc()
        self._S_csr = self.S.tocsr()

        self.cp_tensor = None
        self.diagnostics: CpnFitDiagnostics | None = None

    def exact_phi_from_s(
            self,
            x: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluate the exact monomial basis vector varphi(x) from S.

        Returns
        -------
        np.ndarray
            Monomial vector with shape ``(n_mon,)``.
        """
        if x.shape[0] != self.n_vars:
            raise ValueError(
                f"x has size {x.shape[0]}, but S has {self.n_vars} variables."
            )

        varphi = np.ones(self.n_mon, dtype=float)

        for mon_idx in range(self.n_mon):
            start = self.S.indptr[mon_idx]
            end = self.S.indptr[mon_idx + 1]

            value = 1.0

            for ptr in range(start, end):
                var_idx = int(self.S.indices[ptr])
                s_val = float(self.S.data[ptr])
                value *= s_val * x[var_idx] + (1.0 - abs(s_val))

            varphi[mon_idx] = value

        return varphi

    def exact_residual(
            self,
            x: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluate the exact residual f(x) = Phi @ varphi(x).

        This is useful for validating the CPN approximation.
        """
        varphi = self.exact_phi_from_s(x=x)
        residual = self.Phi @ varphi
        return np.asarray(residual, dtype=float).reshape(-1)

    def _safe_divide_rank_vector(
            self,
            numerator: np.ndarray,
            denominator: np.ndarray,
            zero_tol: float,
    ) -> np.ndarray:
        """
        Divide two rank vectors with protection against near-zero denominators.
        """
        # Keep denominator sign while clipping magnitude away from zero.
        # This avoids boolean indexing and conditional branches in this hot path.
        safe_denominator = np.copysign(
            np.maximum(np.abs(denominator), zero_tol),
            denominator,
        )
        return numerator / safe_denominator

    def _solve_als_factor_update(
            self,
            mttkrp: np.ndarray,
            normal_matrix: np.ndarray,
            ridge: float,
    ) -> np.ndarray:
        """
        Solve one ALS normal-equation update.
        """
        rank = normal_matrix.shape[0]
        regularised_matrix = normal_matrix.copy()
        regularised_matrix[np.arange(rank), np.arange(rank)] += ridge

        return np.linalg.solve(
            regularised_matrix.T,
            mttkrp.T,
        ).T

    def _hadamard_gram_product(
            self,
            factors: list[np.ndarray],
    ) -> np.ndarray:
        """
        Compute Hadamard product of factor Gram matrices.
        """
        rank = factors[0].shape[1]
        result = np.ones((rank, rank), dtype=float)

        for factor in factors:
            result *= factor.T @ factor

        return result

    def _build_implicit_metadata(
            self,
            zero_tol: float,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """
        Build metadata required by implicit CP-ALS.

        Returns
        -------
        tuple[np.ndarray, list[np.ndarray], np.ndarray]
            signs
                Monomial signs/gains with shape ``(n_mon,)``.
            active_monomials_by_var
                Monomial indices where each variable appears.
            active_variables_by_mon
                Active variable indices for each monomial.
        """
        signs = np.ones(self.n_mon, dtype=float)
        active_variables_by_mon: list[np.ndarray] = list()

        for mon_idx in range(self.n_mon):
            start = self.S.indptr[mon_idx]
            end = self.S.indptr[mon_idx + 1]

            active_vars: list[int] = list()
            monomial_gain = 1.0

            for ptr in range(start, end):
                var_idx = int(self.S.indices[ptr])
                s_val = float(self.S.data[ptr])

                if abs(s_val) > zero_tol:
                    active_vars.append(var_idx)
                    monomial_gain *= s_val

            signs[mon_idx] = monomial_gain
            active_variables_by_mon.append(np.asarray(active_vars, dtype=np.int64))

        active_monomials_by_var: list[np.ndarray] = list()

        for var_idx in range(self.n_vars):
            start = self._S_csr.indptr[var_idx]
            end = self._S_csr.indptr[var_idx + 1]
            active_monomials_by_var.append(
                self._S_csr.indices[start:end].astype(np.int64)
            )

        return (
            signs,
            active_monomials_by_var,
            np.asarray(active_variables_by_mon, dtype=object),
        )

    def _flatten_active_variables_by_mon(
            self,
            active_variables_by_mon: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        active_indptr = np.zeros(self.n_mon + 1, dtype=np.int64)
        total = 0
        for mon_idx in range(self.n_mon):
            total += len(active_variables_by_mon[mon_idx])
            active_indptr[mon_idx + 1] = total

        active_indices = np.empty(total, dtype=np.int64)
        cursor = 0
        for mon_idx in range(self.n_mon):
            arr = active_variables_by_mon[mon_idx]
            n = len(arr)
            if n > 0:
                active_indices[cursor:cursor + n] = arr
                cursor += n

        return active_indptr, active_indices

    def _compute_monomial_rank_products(
            self,
            variable_factors: list[np.ndarray],
            signs: np.ndarray,
            active_variables_by_mon: np.ndarray,
            active_indptr: np.ndarray | None,
            active_indices: np.ndarray | None,
            zero_tol: float,
    ) -> np.ndarray:
        """
        Compute monomial rank products without constructing H.

        For each monomial j and rank r:

            P[j, r] = sign_j * prod_i A_i[b_i(j), r]

        with b_i(j) = 1 when variable i appears in monomial j, otherwise 0.
        """
        rank = variable_factors[0].shape[1]
        base_product = np.ones(rank, dtype=float)
        ratio_matrix = np.empty((self.n_vars, rank), dtype=float)

        for var_idx, factor in enumerate(variable_factors):
            base_product *= factor[0, :]
            ratio_matrix[var_idx, :] = self._safe_divide_rank_vector(
                numerator=factor[1, :],
                denominator=factor[0, :],
                zero_tol=zero_tol,
            )

        if njit is not None and active_indptr is not None and active_indices is not None:
            return _compute_monomial_rank_products_numba(
                base_product=base_product,
                ratio_matrix=ratio_matrix,
                signs=signs,
                active_indptr=active_indptr,
                active_indices=active_indices,
            )

        rank_products = np.empty((self.n_mon, rank), dtype=float)

        for mon_idx in range(self.n_mon):
            product = base_product.copy()
            active_vars = active_variables_by_mon[mon_idx]

            for var_idx in active_vars:
                product *= ratio_matrix[int(var_idx), :]

            rank_products[mon_idx, :] = signs[mon_idx] * product

        return rank_products

    def _normalise_variable_factors_into_equation_factor(
            self,
            equation_factor: np.ndarray,
            variable_factors: list[np.ndarray],
            zero_tol: float,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """
        Normalise variable-factor columns and absorb scale into equation factor.
        """
        scaled_equation_factor = equation_factor.copy()
        scaled_variable_factors: list[np.ndarray] = list()

        for factor in variable_factors:
            scaled_factor = factor.copy()
            column_norms = np.linalg.norm(scaled_factor, axis=0)
            safe_norms = column_norms.copy()
            small_mask = safe_norms <= zero_tol

            if np.any(small_mask):
                safe_norms[small_mask] = 1.0

            scaled_factor = scaled_factor / safe_norms[np.newaxis, :]
            scaled_equation_factor = scaled_equation_factor * safe_norms[np.newaxis, :]

            scaled_variable_factors.append(scaled_factor)

        return scaled_equation_factor, scaled_variable_factors

    def _finalise_as_cptensor(
            self,
            equation_factor: np.ndarray,
            variable_factors: list[np.ndarray],
            zero_tol: float,
    ) -> MultilinearCpTensor:
        """
        Convert raw factors into a normalized CP tensor representation.
        """
        factors = [equation_factor.copy()] + [factor.copy() for factor in variable_factors]
        rank = equation_factor.shape[1]
        weights = np.ones(rank, dtype=float)

        for factor_idx, factor in enumerate(factors):
            column_norms = np.linalg.norm(factor, axis=0)
            safe_norms = column_norms.copy()
            small_mask = safe_norms <= zero_tol

            if np.any(small_mask):
                safe_norms[small_mask] = 1.0

            factors[factor_idx] = factor / safe_norms[np.newaxis, :]
            weights *= safe_norms

        return MultilinearCpTensor(weights=weights, factors=factors)

    def fit(
            self,
            rank: int,
            max_iter: int = 30,
            tol: float = 1e-7,
            ridge: float = 1e-10,
            random_state: int = 0,
            zero_tol: float = 1e-12,
            verbose: bool = True,
    ):
        """
        Fit an implicit CP/CPN approximation of H.

        Returns
        -------
        MultilinearCpTensor
            Fitted CP tensor.
        """
        rng = np.random.default_rng(random_state)

        signs, active_monomials_by_var, active_variables_by_mon = (
            self._build_implicit_metadata(zero_tol=zero_tol)
        )
        active_indptr, active_indices = self._flatten_active_variables_by_mon(
            active_variables_by_mon=active_variables_by_mon,
        )

        equation_factor = rng.standard_normal((self.n_eq, rank))

        variable_factors: list[np.ndarray] = list()

        for _ in range(self.n_vars):
            factor = np.empty((2, rank), dtype=float)
            factor[0, :] = 1.0 + 0.01 * rng.standard_normal(rank)
            factor[1, :] = 0.10 * rng.standard_normal(rank)
            variable_factors.append(factor)

        equation_factor, variable_factors = (
            self._normalise_variable_factors_into_equation_factor(
                equation_factor=equation_factor,
                variable_factors=variable_factors,
                zero_tol=zero_tol,
            )
        )

        previous_equation_factor = equation_factor.copy()
        previous_variable_factors = [factor.copy() for factor in variable_factors]

        relative_changes: list[float] = list()
        converged = False

        for iteration in range(max_iter):
            monomial_rank_products = self._compute_monomial_rank_products(
                variable_factors=variable_factors,
                signs=signs,
                active_variables_by_mon=active_variables_by_mon,
                active_indptr=active_indptr,
                active_indices=active_indices,
                zero_tol=zero_tol,
            )

            mttkrp_equation = self.Phi @ monomial_rank_products
            normal_equation = self._hadamard_gram_product(variable_factors)

            equation_factor = self._solve_als_factor_update(
                mttkrp=mttkrp_equation,
                normal_matrix=normal_equation,
                ridge=ridge,
            )

            phi_transpose_times_equation = self.Phi.T @ equation_factor

            for var_idx in range(self.n_vars):
                monomial_rank_products = self._compute_monomial_rank_products(
                    variable_factors=variable_factors,
                    signs=signs,
                    active_variables_by_mon=active_variables_by_mon,
                    active_indptr=active_indptr,
                    active_indices=active_indices,
                    zero_tol=zero_tol,
                )

                weighted_products = (
                        phi_transpose_times_equation * monomial_rank_products
                )

                total_weighted_product = np.sum(weighted_products, axis=0)
                active_mon_indices = active_monomials_by_var[var_idx]

                if active_mon_indices.size > 0:
                    active_weighted_product = np.sum(
                        weighted_products[active_mon_indices, :],
                        axis=0,
                    )
                else:
                    active_weighted_product = np.zeros(rank, dtype=float)

                current_factor = variable_factors[var_idx]

                row_zero = self._safe_divide_rank_vector(
                    numerator=total_weighted_product - active_weighted_product,
                    denominator=current_factor[0, :],
                    zero_tol=zero_tol,
                )

                row_one = self._safe_divide_rank_vector(
                    numerator=active_weighted_product,
                    denominator=current_factor[1, :],
                    zero_tol=zero_tol,
                )

                mttkrp_variable = np.vstack((row_zero, row_one))

                other_factors: list[np.ndarray] = [equation_factor]

                for other_idx, other_factor in enumerate(variable_factors):
                    if other_idx != var_idx:
                        other_factors.append(other_factor)

                normal_variable = self._hadamard_gram_product(other_factors)

                variable_factors[var_idx] = self._solve_als_factor_update(
                    mttkrp=mttkrp_variable,
                    normal_matrix=normal_variable,
                    ridge=ridge,
                )

            equation_factor, variable_factors = (
                self._normalise_variable_factors_into_equation_factor(
                    equation_factor=equation_factor,
                    variable_factors=variable_factors,
                    zero_tol=zero_tol,
                )
            )

            equation_change = np.linalg.norm(equation_factor - previous_equation_factor)
            equation_norm = max(np.linalg.norm(previous_equation_factor), zero_tol)

            variable_change = 0.0
            variable_norm = 0.0

            for factor, previous_factor in zip(
                    variable_factors,
                    previous_variable_factors,
            ):
                variable_change += np.linalg.norm(factor - previous_factor)
                variable_norm += np.linalg.norm(previous_factor)

            relative_change = (
                                      equation_change + variable_change
                              ) / max(equation_norm + variable_norm, zero_tol)

            relative_changes.append(float(relative_change))

            if verbose:
                print(
                    f"[implicit CPN ALS] iter={iteration + 1:03d}, "
                    f"relative_change={relative_change:.6e}"
                )

            if relative_change < tol:
                converged = True
                break

            previous_equation_factor = equation_factor.copy()
            previous_variable_factors = [factor.copy() for factor in variable_factors]

        self.cp_tensor = self._finalise_as_cptensor(
            equation_factor=equation_factor,
            variable_factors=variable_factors,
            zero_tol=zero_tol,
        )

        self.diagnostics = CpnFitDiagnostics(
            relative_changes=relative_changes,
            iterations=len(relative_changes),
            converged=converged,
        )

        return self.cp_tensor

    def evaluate_residual(
            self,
            x: np.ndarray,
            cp_tensor: MultilinearCpTensor | None = None,
    ) -> np.ndarray:
        """
        Evaluate the approximate residual from a fitted CP tensor.

        If ``cp_tensor`` is not provided, this method uses the last fitted tensor.
        """
        if cp_tensor is None:
            if self.cp_tensor is None:
                raise ValueError("No CP tensor provided and no fitted tensor is stored.")
            cp_tensor = self.cp_tensor

        weights = np.asarray(cp_tensor.weights, dtype=float)
        factors = [np.asarray(factor, dtype=float) for factor in cp_tensor.factors]

        equation_factor = factors[0]
        variable_factors = factors[1:]

        if x.shape[0] != len(variable_factors):
            raise ValueError(
                f"x has {x.shape[0]} variables, but CP tensor has "
                f"{len(variable_factors)} variable modes."
            )

        rank_product = np.ones(weights.shape[0], dtype=float)

        for var_idx, factor in enumerate(variable_factors):
            rank_product *= factor[0, :] + factor[1, :] * x[var_idx]

        residual = equation_factor @ (weights * rank_product)

        return np.asarray(residual, dtype=float).reshape(-1)

    def relative_residual_error(
            self,
            x: np.ndarray,
            cp_tensor=None,
            norm_floor: float = 1e-12,
    ) -> float:
        """
        Compare exact S/Phi residual against the CPN approximation.
        """
        exact = self.exact_residual(x=x)
        approx = self.evaluate_residual(x=x, cp_tensor=cp_tensor)

        return float(
            np.linalg.norm(exact - approx) / max(np.linalg.norm(exact), norm_floor)
        )


class RmsProblemMultilinear(RmsProblemPhasor):
    """
    Phasor RMS problem with multilinear-oriented utilities.

    Model assembly and initialization are inherited from ``RmsProblemPhasor``.
    Runtime equations and independent Jacobian partials use the exact sparse
    S/Phi representation; time integrators own discretization and assembly.
    """
    __slots__ = (
        "Phi",
        "S",
        "_last_cp_tensor",
        "_last_cpn_approximator",
        "_ml_all_basis_vars",
        "_ml_all_vars_sa",
        "_ml_idx_vars",
        "_ml_uid_to_basis_idx",
        "_ml_uid_to_idx_full",
        "_ml_runtime_parameters",
        "_ml_runtime_basis",
        "_ml_runtime_residual",
        "_ml_runtime_jacobian",
        "_ml_runtime_blocks",
        "_ml_jacobian_plan",
        "_ml_rhs_plan",
        "_ml_descriptor_plan",
    )

    def __init__(self, *args, ssa_only: bool = False, **kwargs) -> None:
        """Assemble the model, optionally omitting unused symbolic Newton blocks.

        :param ssa_only: Use S/Phi for small-signal Jacobians without compiling symbolic blocks.
        :param args: Positional phasor problem constructor arguments.
        :param kwargs: Named phasor problem constructor arguments.
        """
        self.Phi: sparse.csr_matrix | None = None
        self.S: sparse.csc_matrix | None = None
        self._last_cp_tensor: MultilinearCpTensor | None = None
        self._last_cpn_approximator: MultilinearCpnApproximator | None = None
        self._ml_all_basis_vars: list[Var] | None = None
        self._ml_all_vars_sa: list[Var] | None = None
        self._ml_idx_vars: list[int] | None = None
        self._ml_uid_to_basis_idx: dict[int, int] | None = None
        self._ml_uid_to_idx_full: dict[int, int] | None = None
        self._ml_runtime_parameters: np.ndarray | None = None
        self._ml_runtime_basis: np.ndarray | None = None
        self._ml_runtime_residual: np.ndarray | None = None
        self._ml_runtime_jacobian: sparse.csc_matrix | None = None
        self._ml_runtime_blocks: MultilinearJacobianBlocks | None = None
        self._ml_rhs_plan: MultilinearRhsPlan | None = None
        self._ml_jacobian_plan: MultilinearJacobianPlan | None = None
        self._ml_descriptor_plan: MultilinearDescriptorPlan | None = None
        super().__init__(*args, compile_symbolic_jacobians=not ssa_only, **kwargs)

    def _prepare_runtime_basis(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Refresh coefficients and prepare the independent evaluation inputs.

        :param x: Current state and algebraic values.
        :param dx: Current derivative values, independent of x at this layer.
        :return: Cached basis in state, algebraic, derivative order.
        """
        # Equations stay fixed during numeric evaluation, as in the symbolic
        # compiled path. Parameter arrays are checked for boundary updates.
        self.build_multilinear_matrices()
        n_variables: int = self.get_all_vars_number()
        if x.shape != (n_variables,) or dx.shape != (self.get_diff_var_number(),):
            raise ValueError("Multilinear evaluation requires ordered one-dimensional x and dx vectors")
        else:
            pass
        if self._ml_runtime_basis is None:
            # Retain an owned snapshot; callers often mutate Newton inputs in place.
            self._ml_runtime_basis = np.concatenate((x, dx))
            self._ml_runtime_residual = None
            self._ml_runtime_jacobian = None
        elif _copy_multilinear_basis(x, dx, self._ml_runtime_basis):
            self._ml_runtime_residual = None
            self._ml_runtime_jacobian = None
        else:
            pass
        return self._ml_runtime_basis

    def evaluate_equations(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Evaluate raw equations from S/Phi without time discretization.

        :param x: State and algebraic values.
        :param dx: Independent derivative inputs.
        :return: Raw state equations followed by algebraic equations.
        """
        basis: np.ndarray = self._prepare_runtime_basis(x, dx)
        if self._ml_runtime_residual is None:
            if self._ml_rhs_plan is None:
                self._ml_rhs_plan = MultilinearRhsPlan(self.S, self.Phi)
            self._ml_runtime_residual = self._ml_rhs_plan.update(self.S, self.Phi, basis)
        else:
            pass
        return self._ml_runtime_residual.copy()

    def evaluate_rhs(self, x: np.ndarray, dx: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
        """Split a shared multilinear equation evaluation into f and g.

        :param x: State and algebraic values.
        :param dx: Independent derivative inputs.
        :return: State equations (None when absent) and algebraic equations.
        """
        residual: np.ndarray = self.evaluate_equations(x, dx)
        n_states: int = self.get_states_number()
        return (residual[:n_states] if n_states else None), residual[n_states:]

    def rhs_state(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Evaluate the raw state RHS from the multilinear representation.

        :param x: State and algebraic values.
        :param dx: Independent derivative inputs.
        :return: State-equation values.
        """
        residual: np.ndarray = self.evaluate_equations(x, dx)
        return residual[:self.get_states_number()]

    def rhs_algebraic(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Evaluate raw algebraic constraints from the same representation.

        :param x: State and algebraic values.
        :param dx: Independent derivative inputs.
        :return: Algebraic-equation values.
        """
        residual: np.ndarray = self.evaluate_equations(x, dx)
        return residual[self.get_states_number():]

    def evaluate_jacobian_partials(
            self, x: np.ndarray, dx: np.ndarray,
            derivative_base_indices: np.ndarray | None = None,
    ) -> tuple[sparse.csc_matrix, sparse.csc_matrix, sparse.csc_matrix,
               sparse.csc_matrix, sparse.csc_matrix, sparse.csc_matrix]:
        """Differentiate S/Phi with x and dx treated as independent inputs.

        :param x: State and algebraic values.
        :param dx: Independent derivative inputs.
        :param derivative_base_indices: Reserved upstream projection hint.
        :return: J11, J12, J13, J21, J22, J23 in compiled input order.
            Blocks borrow reusable buffers until a later evaluation. Copy blocks
            that must be retained, and do not modify their sparsity structure.
        """
        basis: np.ndarray = self._prepare_runtime_basis(x, dx)
        if self._ml_runtime_jacobian is None:
            if self._ml_jacobian_plan is None:
                self._ml_jacobian_plan = MultilinearJacobianPlan(self.S, self.Phi)
            self._ml_runtime_jacobian = self._ml_jacobian_plan.update(self.S, basis)
        else:
            pass
        jacobian: sparse.csc_matrix = self._ml_runtime_jacobian
        n_states: int = self.get_states_number()
        n_variables: int = self.get_all_vars_number()
        if self._ml_runtime_blocks is None:
            # The compiled connectivity retains structural zeros. Parameter or
            # explicit equation rebuilds invalidate both the plan and its blocks.
            self._ml_runtime_blocks = MultilinearJacobianBlocks(jacobian, n_states, n_variables)
        else:
            pass
        self._ml_runtime_blocks.update(jacobian)
        return self._ml_runtime_blocks.blocks

    def evaluate_jacobian_blocks(self, x: np.ndarray, dx: np.ndarray, h: float
                                 ) -> tuple[sparse.csc_matrix, sparse.csc_matrix,
                                            sparse.csc_matrix, sparse.csc_matrix]:
        """Return the direct x/y blocks without applying a derivative chain.

        :param x: State and algebraic values.
        :param dx: Independent derivative inputs.
        :param h: Legacy adapter argument, unused for raw partials.
        :return: J11, J12, J21, J22; solvers use six blocks when dx is present.
        """
        j11, j12, j13, j21, j22, j23 = self.evaluate_jacobian_partials(x, dx)
        return j11, j12, j21, j22

    def has_fixed_derivative_jacobian_patterns(self) -> bool:
        """Raw blocks retain structure; S/Phi rebuilds replace their objects."""
        return True

    def supports_derivative_jacobian_partials(self) -> bool:
        """Advertise independent derivative columns to the time integrators.

        :return: True; the solver owns their timestep projection.
        """
        return True

    def _ensure_multilinear_index_cache(self) -> None:
        """Build and cache multilinear index maps reused across methods."""
        if self._ml_all_vars_sa is not None:
            return
        else:
            pass

        all_vars_sa = list(self._state_vars) + list(self._algebraic_vars)
        all_basis_vars = all_vars_sa + list(self._diff_vars)
        n_state_alg = len(all_vars_sa)

        self._ml_all_vars_sa = all_vars_sa
        self._ml_all_basis_vars = all_basis_vars
        self._ml_idx_vars = [self._uid2idx_vars[v.uid] for v in all_vars_sa]
        self._ml_uid_to_basis_idx = {v.uid: i for i, v in enumerate(all_basis_vars)}

    def build_multilinear_matrices(self, force_rebuild: bool = False) -> tuple[sparse.csc_matrix, sparse.csr_matrix]:
        """
        Build (S, Phi) multilinear matrices from problem equations.

        S encodes monomial structure (variables x monomials),
        Phi encodes equation coefficients (equations x monomials).

        Equation structure and embedded literals are fixed after extraction.
        Call with ``force_rebuild=True`` after editing either. Runtime and
        constant-parameter array changes refresh coefficients automatically.

        :param force_rebuild: Re-extract edited equations or embedded literals.
        :return: Cached or rebuilt monomial structure S and equation coefficients Phi.
        """
        # Match the compiled evaluator's fixed-equation contract: a cache hit
        # checks numeric parameter values without walking the expression trees.
        if (not force_rebuild and self.S is not None and self.Phi is not None
                and self._ml_runtime_parameters is not None
                and _multilinear_parameters_equal(self._variable_parameters_values,
                                                  self._constant_params,
                                                  self._ml_runtime_parameters)):
            return self.S, self.Phi
        else:
            # Variable lists and ordering may have changed along with equations.
            self._ml_all_vars_sa = None
            self._ml_all_basis_vars = None
            self._ml_idx_vars = None
            self._ml_uid_to_basis_idx = None
            self._ml_uid_to_idx_full = None
        self._ensure_multilinear_index_cache()
        all_eqs = list(self._state_eqs) + list(self._algebraic_eqs)
        all_vars = self._ml_all_basis_vars
        uid_to_idx = self._ml_uid_to_basis_idx

        subs_map: dict = {}
        for p, val in zip(self._variable_parameters, self._variable_parameters_values):
            subs_map[p] = Const(float(val))
        for p, val in zip(self._constant_parameters, self._constant_params):
            subs_map[p] = Const(float(val))
        all_eqs = [eq.subs(subs_map) for eq in all_eqs]

        param_by_uid: dict[int, float] = {}
        for p, val in zip(self._variable_parameters, self._variable_parameters_values):
            param_by_uid[p.uid] = float(val)
        for p, val in zip(self._constant_parameters, self._constant_params):
            param_by_uid[p.uid] = float(val)

        s_cols: list[tuple[tuple[int, float], ...]] = []
        monom_to_idx: dict[tuple[tuple[int, float], ...], int] = {}
        phi_rows: list[dict[int, float]] = []

        for eq in all_eqs:
            eq_row: dict[int, float] = {}
            mono_terms = self._collect_monomials(eq.simplify())

            for mono in mono_terms:
                monom_tuple, gain = self._term_to_monomial(
                    factors=get_expr_factors(mono),
                    base_gain=1.0,
                    uid_to_idx=uid_to_idx,
                    param_by_uid=param_by_uid,
                )
                if monom_tuple is None:
                    raise ValueError(f"Equation is not multilinear and cannot be represented by S/Phi: {eq}")
                else:
                    pass

                col_idx = monom_to_idx.get(monom_tuple)
                if col_idx is None:
                    col_idx = len(s_cols)
                    monom_to_idx[monom_tuple] = col_idx
                    s_cols.append(monom_tuple)

                eq_row[col_idx] = eq_row.get(col_idx, 0.0) + gain

            phi_rows.append(eq_row)

        n_vars = len(all_vars)
        n_mon = len(s_cols)
        n_eq = len(all_eqs)

        s_row: list[int] = []
        s_col: list[int] = []
        s_val: list[float] = []
        for j, mon in enumerate(s_cols):
            for i, val in mon:
                s_row.append(i)
                s_col.append(j)
                s_val.append(val)

        p_row: list[int] = []
        p_col: list[int] = []
        p_val: list[float] = []
        for i, row in enumerate(phi_rows):
            for j, val in row.items():
                p_row.append(i)
                p_col.append(j)
                p_val.append(val)

        S = sparse.csc_matrix((s_val, (s_row, s_col)), shape=(n_vars, n_mon))
        Phi = sparse.csr_matrix((p_val, (p_row, p_col)), shape=(n_eq, n_mon))
        self.S = S
        self.Phi = Phi
        # Parameter updates can change coefficients, factors and even sparsity.
        self._ml_runtime_parameters = np.concatenate((self._variable_parameters_values, self._constant_params))
        self._ml_runtime_basis = None
        self._ml_runtime_residual = None
        self._ml_runtime_jacobian = None
        self._ml_runtime_blocks = None
        self._ml_rhs_plan = None
        self._ml_jacobian_plan = None
        self._ml_descriptor_plan = None
        return S, Phi

    def _term_to_monomial(
            self,
            factors: list[Expr],
            base_gain: float,
            uid_to_idx: dict[int, int],
            param_by_uid: dict[int, float],
    ) -> tuple[tuple[tuple[int, float], ...] | None, float]:
        """Map a symbolic product term to sparse monomial tuple and gain."""
        gain = float(base_gain)
        sparse_weights: dict[int, float] = {}

        for f in factors:
            # Normalize division by scalar constants: (expr / c) -> expr, gain *= 1/c.
            if isinstance(f, BinOp) and f.op == "/":
                den = f.right.simplify()
                if isinstance(den, Const) and den.value is not None:
                    den_val = float(den.value)
                    if abs(den_val) <= 1e-15:
                        return None, gain
                    gain /= den_val
                    f = f.left.simplify()

            f_vars_all = f.get_vars()
            if len(f_vars_all) == 0:
                gain *= self._expr_to_float(f)
                continue

            subs_local: dict = {}
            state_vars: list[Var] = []
            for v in f_vars_all:
                if v.uid in uid_to_idx:
                    state_vars.append(v)
                elif v.uid in param_by_uid:
                    subs_local[v] = Const(param_by_uid[v.uid])
                else:
                    # Unknown symbol: cannot classify term safely.
                    return None, gain

            f_reduced = f.subs(subs_local).simplify()

            if len(state_vars) == 0:
                gain *= self._expr_to_float(f_reduced)
                continue

            if len(state_vars) != 1:
                return None, gain

            s = state_vars[0]
            idx = uid_to_idx.get(s.uid)
            if idx is None:
                return None, gain

            # Distinct auxiliaries must be retained for repeated physical values.
            # Overwriting a weight here would silently turn x*x into x.
            if idx in sparse_weights:
                raise ValueError(
                    f"Repeated factor {s.name}: use distinct auxiliary variables constrained equal "
                    "to preserve multilinearity."
                )
            else:
                pass
            second_derivative: Expr = f_reduced.diff(s).diff(s).simplify()
            if not isinstance(second_derivative, Const) or second_derivative.value != 0:
                raise ValueError(f"Non-affine factor in multilinear extraction: {f_reduced}")
            else:
                pass

            b_expr = f_reduced.diff(s).subs({s: Const(0)}).simplify()
            a_expr = f_reduced.subs({s: Const(0)}).simplify()
            b_val = self._expr_to_float(b_expr)
            a_val = self._expr_to_float(a_expr)
            # S encodes one affine factor as
            #     gain_factor * (s*x + 1 - |s|).
            # Choose the branch from the signs of the intercept and slope so
            # this equals a_val + b_val*x exactly.  The previous absolute-sum
            # scaling changed (x-c) into (x+c), corrupting shifted factors.
            if a_val * b_val >= 0.0:
                gain_factor = a_val + b_val
            else:
                gain_factor = a_val - b_val
            if abs(gain_factor) <= 1e-15:
                return None, gain

            sparse_weights[idx] = b_val / gain_factor
            gain *= gain_factor

        monom_tuple = tuple(sorted(sparse_weights.items()))
        return monom_tuple, gain

    def _collect_monomials(self, expr: Expr) -> list[Expr]:
        """
        Recursively expand into monomial terms.

        Returns a list of expressions where each element is a product-like term
        with no top-level additive structure remaining.
        """
        if isinstance(expr, BinOp):
            if expr.op == "+":
                return self._collect_monomials(expr.left) + self._collect_monomials(expr.right)

            if expr.op == "-":
                left_terms = self._collect_monomials(expr.left)
                right_terms = self._collect_monomials(expr.right)
                neg_right = [(Const(-1.0) * t).simplify() for t in right_terms]
                return left_terms + neg_right

            if expr.op == "*":
                # A product of factors depending on disjoint basis variables is
                # already one separable CP/CPN1 term. Keep its affine factors
                # together instead of distributing every sum into monomials.
                factors = get_expr_factors(expr)
                seen_vars: set[int] = set()
                separable = True
                basis_idx = self._ml_uid_to_basis_idx or {}
                for factor in factors:
                    active = {v.uid for v in factor.get_vars() if v.uid in basis_idx}
                    if len(active) > 1 or seen_vars.intersection(active):
                        separable = False
                        break
                    seen_vars.update(active)
                if separable:
                    return [expr]

                left_terms = self._collect_monomials(expr.left)
                right_terms = self._collect_monomials(expr.right)
                out: list[Expr] = []
                for lt in left_terms:
                    for rt in right_terms:
                        out.append((lt * rt).simplify())
                return out

            if expr.op == "/":
                den = expr.right.simplify()
                if isinstance(den, Const) and den.value is not None:
                    den_val = float(den.value)
                    if abs(den_val) <= 1e-15:
                        return [expr]
                    num_terms = self._collect_monomials(expr.left)
                    scale = Const(1.0 / den_val)
                    return [(scale * t).simplify() for t in num_terms]
                return [expr]

            return [expr]

        if isinstance(expr, UnOp) and expr.op == "-":
            inner_terms = self._collect_monomials(expr.operand)
            return [(Const(-1.0) * t).simplify() for t in inner_terms]

        return [expr]

    @staticmethod
    def _expr_to_float(expr: Expr) -> float:
        """Evaluate expression expected to be scalar constant after substitutions."""
        simp = expr.simplify()
        if isinstance(simp, Const):
            if simp.value is None:
                raise ValueError("Encountered undefined Const while building multilinear matrices")
            return float(simp.value)
        if isinstance(simp, UnOp) and simp.op == "-" and isinstance(simp.operand, Const):
            if simp.operand.value is None:
                raise ValueError("Encountered undefined negated Const while building multilinear matrices")
            return float(-simp.operand.value)
        raise ValueError(f"Expected constant scalar expression, got: {simp}")

    def build_sparse_h_from_s_phi(
            self,
            zero_tol: float = 1e-12,
    ) -> SparseCoefficientTensor:
        """
        Build the exact sparse coordinate representation of the coefficient tensor H.

        The exact multilinear representation is:

            f(x) = Phi @ varphi(x)

        where:
            - S defines the monomial basis varphi(x)
            - Phi contains the equation-by-monomial coefficients

        The tensor H has shape:

            (n_eq, 2, 2, ..., 2)

        where:
            - mode 0 is the equation mode
            - mode i + 1 corresponds to the local basis [1, x_i]

        Returns
        -------
        SparseCoefficientTensor
            Sparse coordinate representation of H.
        """
        S = self.S
        Phi = self.Phi

        if not sparse.isspmatrix_csc(S):
            S = S.tocsc()

        if not sparse.isspmatrix_csr(Phi):
            Phi = Phi.tocsr()

        n_vars, n_mon_s = S.shape
        n_eq, n_mon_phi = Phi.shape

        if n_mon_s != n_mon_phi:
            raise ValueError(
                f"S and Phi have incompatible monomial dimensions: "
                f"S has {n_mon_s}, Phi has {n_mon_phi}."
            )

        Phi_csc = Phi.tocsc()

        coord_to_value: dict[tuple[int, ...], float] = dict()

        for mon_idx in range(n_mon_s):
            s_start = S.indptr[mon_idx]
            s_end = S.indptr[mon_idx + 1]

            binary_index = np.zeros(n_vars, dtype=np.int8)
            monomial_gain = 1.0

            for ptr in range(s_start, s_end):
                var_idx = int(S.indices[ptr])
                s_val = float(S.data[ptr])

                if abs(s_val) > zero_tol:
                    binary_index[var_idx] = 1
                    monomial_gain *= s_val
                else:
                    pass

            phi_start = Phi_csc.indptr[mon_idx]
            phi_end = Phi_csc.indptr[mon_idx + 1]

            for ptr in range(phi_start, phi_end):
                eq_idx = int(Phi_csc.indices[ptr])
                phi_val = float(Phi_csc.data[ptr])
                h_val = phi_val * monomial_gain

                if abs(h_val) > zero_tol:
                    coord = tuple([eq_idx] + binary_index.astype(int).tolist())
                    previous_value = coord_to_value.get(coord, 0.0)
                    coord_to_value[coord] = previous_value + h_val
                else:
                    pass

        coords: list[tuple[int, ...]] = list()
        values: list[float] = list()

        for coord, value in coord_to_value.items():
            if abs(value) > zero_tol:
                coords.append(coord)
                values.append(value)
            else:
                pass

        if len(coords) == 0:
            raise ValueError("The coefficient tensor H has no non-zero entries.")

        return SparseCoefficientTensor(
            coords=np.asarray(coords, dtype=np.int64),
            values=np.asarray(values, dtype=float),
            shape=tuple([n_eq] + [2 for _ in range(n_vars)]),
        )

    def fit_cptensor_from_s_phi(
            self,
            rank: int,
            max_iter: int = 30,
            tol: float = 1e-7,
            ridge: float = 1e-10,
            random_state: int = 0,
            zero_tol: float = 1e-12,
            verbose: bool = True,
    ):
        """
        Fit a CP/CPN approximation of the multilinear coefficient tensor H.

        This is a convenience wrapper around ``MultilinearCpnApproximator``. The
        fitting algorithm is implemented outside this class to keep
        ``RmsProblemMultilinear`` focused on the exact multilinear model.

        Returns
        -------
        MultilinearCpTensor
            Fitted CP tensor approximating the coefficient tensor H.
        """

        S, Phi = self.build_multilinear_matrices()

        approximator = MultilinearCpnApproximator(
            S=S,
            Phi=Phi,
        )

        cp_tensor = approximator.fit(
            rank=rank,
            max_iter=max_iter,
            tol=tol,
            ridge=ridge,
            random_state=random_state,
            zero_tol=zero_tol,
            verbose=verbose,
        )

        self._last_cpn_approximator = approximator
        self._last_cp_tensor = cp_tensor

        return cp_tensor

    def evaluate_residual_from_cptensor(
            self,
            x: np.ndarray,
            cp_tensor: MultilinearCpTensor,
    ) -> np.ndarray:
        """
        Evaluate the approximate residual from a CP tensor.

        This implements:

            q_r = prod_i (A_i[0, r] + A_i[1, r] * x_i)
            f   = B @ (weights * q)

        where:
            - B = factors[0]
            - A_i = factors[i + 1]

        Parameters
        ----------
        x
            Variable vector with shape ``(n_vars,)``.
        cp_tensor
            CP tensor representing the approximate coefficient tensor H.

        Returns
        -------
        np.ndarray
            Approximate residual vector with shape ``(n_eq,)``.
        """
        weights = np.asarray(cp_tensor.weights, dtype=float)
        factors = [np.asarray(factor, dtype=float) for factor in cp_tensor.factors]

        equation_factor = factors[0]
        variable_factors = factors[1:]

        n_vars = len(variable_factors)

        if x.shape[0] != n_vars:
            raise ValueError(
                f"x has {x.shape[0]} variables, but CP tensor has {n_vars} variable modes."
            )

        rank_product = np.ones(weights.shape[0], dtype=float)

        for var_idx, factor in enumerate(variable_factors):
            rank_product *= factor[0, :] + factor[1, :] * x[var_idx]

        residual = equation_factor @ (weights * rank_product)

        return np.asarray(residual, dtype=float).reshape(-1)

    def exact_phi_from_s(
            self,
            x: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluate the exact monomial basis vector varphi(x) from S.

        The matrix S has shape:

            (n_vars, n_mon)

        Each column j of S defines one multilinear monomial:

            varphi_j(x) = prod_i (S[i, j] * x_i + 1 - abs(S[i, j]))

        If S[i, j] = 0, the local factor is 1.
        If S[i, j] = 1, the local factor is x_i.
        If S[i, j] = -1, the local factor is -x_i.

        Parameters
        ----------
        x
            Variable vector with shape ``(n_vars,)``.

        Returns
        -------
        np.ndarray
            Monomial basis vector with shape ``(n_mon,)``.
        """
        if sparse.isspmatrix_csc(self.S):
            S_csc = self.S
        else:
            S_csc = self.S.tocsc()

        n_vars, n_mon = S_csc.shape

        if x.shape[0] != n_vars:
            raise ValueError(
                f"x has size {x.shape[0]}, but S has {n_vars} variables."
            )

        varphi = np.ones(n_mon, dtype=float)

        data = S_csc.data
        indices = S_csc.indices
        indptr = S_csc.indptr

        for mon_idx in range(n_mon):
            start = indptr[mon_idx]
            end = indptr[mon_idx + 1]

            value = 1.0

            for ptr in range(start, end):
                var_idx = int(indices[ptr])
                s_val = float(data[ptr])
                value *= s_val * x[var_idx] + (1.0 - abs(s_val))

            varphi[mon_idx] = value

        return varphi

    def exact_residual_from_s_phi(
            self,
            x: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluate the exact residual f(x) = Phi @ varphi(x).

        This is the exact residual of the sparse multilinear representation,
        not the CP/CPN approximation.
        """
        varphi = self.exact_phi_from_s(x=x)
        residual = self.Phi @ varphi
        return np.asarray(residual, dtype=float).reshape(-1)

    def _prepare_descriptor_matrices(self, x: np.ndarray) -> MultilinearDescriptorPlan:
        """Update shared E/A buffers at the steady-state derivative operating point."""
        x_vec = np.asarray(x, dtype=float)
        self.evaluate_jacobian_partials(x_vec, np.zeros(len(self._diff_vars)))
        if self._ml_descriptor_plan is None:
            static_columns = sorted(self._ml_idx_vars)
            derivative_columns = []
            for derivative in self._diff_vars:
                if derivative.base_var is None:
                    continue
                destination = self._uid2idx_vars.get(derivative.base_var.uid)
                source = self._ml_uid_to_basis_idx.get(derivative.uid)
                if destination is not None and destination < len(static_columns) and source is not None:
                    derivative_columns.append((source, destination))
            self._ml_descriptor_plan = MultilinearDescriptorPlan(
                self._ml_runtime_jacobian, static_columns, derivative_columns, len(self._state_vars))
        self._ml_descriptor_plan.update(self._ml_runtime_jacobian)
        return self._ml_descriptor_plan

    def linearize_multilinear(
            self,
            x: np.ndarray | None = None,
            sparse_output: bool = False,
    ) -> tuple[np.ndarray | sparse.csc_matrix, np.ndarray | sparse.csc_matrix, np.ndarray | sparse.csc_matrix]:
        """Linearize S/Phi and return independently owned (E, A, full Jacobian)."""
        matrices = self._prepare_descriptor_matrices(self.get_x0() if x is None else x)
        if sparse_output:
            return matrices.E.copy(), matrices.A.copy(), self._ml_runtime_jacobian.copy()
        return matrices.E.toarray(), matrices.A.toarray(), self._ml_runtime_jacobian.toarray()

    def get_small_signal_matrices(self, x: np.ndarray, dx: np.ndarray) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
        """Return E and A using cached layouts and shared differentiation.

        :param x: State and algebraic operating point.
        :param dx: Derivative inputs (steady-state linearization uses zeros).
        :return: Independently owned descriptor E and static A in CSC format.
        """
        matrices = self._prepare_descriptor_matrices(x)
        return matrices.E.copy(), matrices.A.copy()

    def get_E_matrix(self, x: np.ndarray, dx: np.ndarray):
        """Return an owned dense descriptor matrix at the steady-state point."""
        return self._prepare_descriptor_matrices(x).E.toarray()

    def get_static_state_matrix(self, x: np.ndarray, dx: np.ndarray):
        """Return an owned dense static matrix at the steady-state point."""
        return self._prepare_descriptor_matrices(x).A.toarray()

    @staticmethod
    def _compute_jacobian_sparse_from_S(S: sparse.csc_matrix, v: np.ndarray) -> sparse.csc_matrix:
        """Sparse multilinear Jacobian equivalent to PolynomialMatrixBuilder logic."""
        data, indices, indptr = _multilinear_jacobian_csc_numba(
            S.data, S.indices, S.indptr, np.asarray(v, dtype=np.float64))
        return sparse.csc_matrix((data, indices, indptr), shape=S.shape)
