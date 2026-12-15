"""Exact Newton reduction for disjoint, unit-coefficient algebraic copies."""
import numpy as np
from scipy import sparse
from VeraGridEngine.Utils.Symbolic.symbolic import BinOp, Var


def select_copies(problem):
    """Select symbolic a-z rows with no derivative, gauge or copy-chain involvement."""
    protected = set(problem.get_diff_var_base_indices())
    reference = problem.get_small_signal_reference_indices()
    if reference is not None:
        protected.add(reference[1])
    eliminated, retained, rows = [], [], []
    for row, expr in enumerate(problem._algebraic_eqs):
        if not (isinstance(expr, BinOp) and expr.op == '-'
                and isinstance(expr.left, Var) and isinstance(expr.right, Var)):
            continue
        a = problem._uid2idx_vars.get(expr.left.uid)
        z = problem._uid2idx_vars.get(expr.right.uid)
        if a is None or z is None or a == z:
            continue
        if a in protected or a in retained or a in eliminated or z in eliminated:
            continue
        if reference is not None and row == reference[0]:
            continue
        rows.append(row)
        eliminated.append(a)
        retained.append(z)
    return tuple(np.asarray(items, dtype=np.intp) for items in (rows, eliminated, retained))


class CopyReduction:
    """Cache CSC scatter positions for one assembled Newton sparsity pattern."""

    def __init__(self, matrix, copies):
        self.indices = matrix.indices.copy()
        self.indptr = matrix.indptr.copy()
        self.shape = matrix.shape
        self.copy_rows, self.aux, self.parents = copies
        n = matrix.shape[0]
        expected = sparse.csc_matrix(
            (np.tile([1., -1.], len(self.aux)),
             (np.repeat(np.arange(len(self.aux)), 2),
              np.column_stack((self.aux, self.parents)).ravel())),
            shape=(len(self.aux), n),
        )
        assert not np.any((matrix[self.copy_rows, :] - expected).data)
        self.expected = expected
        self.rows = np.setdiff1d(np.arange(n), self.copy_rows)
        self.cols = np.setdiff1d(np.arange(n), self.aux)
        row_map = np.full(n, -1)
        row_map[self.rows] = np.arange(len(self.rows))
        col_map = np.full(n, -1)
        col_map[self.cols] = np.arange(len(self.cols))
        col_map[self.aux] = col_map[self.parents]
        columns = np.repeat(np.arange(n), np.diff(matrix.indptr))
        rows = row_map[matrix.indices]
        self.entries = np.flatnonzero(rows >= 0)
        reduced_rows = rows[self.entries]
        reduced_cols = col_map[columns[self.entries]]
        self.matrix = sparse.csc_matrix(
            (np.ones(len(self.entries)), (reduced_rows, reduced_cols)),
            shape=(len(self.rows), len(self.cols)),
        )
        stored = np.repeat(np.arange(len(self.cols)), np.diff(self.matrix.indptr))
        keys = stored * len(self.rows) + self.matrix.indices
        self.destinations = np.searchsorted(keys, reduced_cols * len(self.rows) + reduced_rows)
        aux_map = np.full(n, -1)
        aux_map[self.aux] = np.arange(len(self.aux))
        sources = aux_map[columns[self.entries]]
        coupled = sources >= 0
        self.rhs_entries = self.entries[coupled]
        self.rhs_rows = reduced_rows[coupled]
        self.rhs_sources = sources[coupled]

    def matches(self, matrix):
        return (matrix.shape == self.shape and np.array_equal(matrix.indices, self.indices)
                and np.array_equal(matrix.indptr, self.indptr))

    def reduce(self, matrix, residual):
        self.matrix.data[:] = np.bincount(
            self.destinations, weights=matrix.data[self.entries], minlength=self.matrix.nnz,
        )
        copy_residual = residual[self.copy_rows]
        rhs = -residual[self.rows] + np.bincount(
            self.rhs_rows, weights=matrix.data[self.rhs_entries] * copy_residual[self.rhs_sources],
            minlength=len(self.rows),
        )
        return self.matrix, rhs

    def expand(self, reduced, residual):
        correction = np.empty(self.shape[1])
        correction[self.cols] = reduced
        correction[self.aux] = correction[self.parents] - residual[self.copy_rows]
        return correction


class DirectCopyJacobian:
    """Write fully implicit Backward Euler contributions into reduced CSC storage."""

    def __init__(self, problem, copies, step):
        from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import (
            MultilinearJacobianPlan,
        )
        self.structure = problem.S
        self.coefficients = problem.Phi
        raw = MultilinearJacobianPlan(problem.S, problem.Phi)
        copy_rows, self.aux, self.parents = copies
        n = problem.get_all_vars_number()
        self.rows = np.setdiff1d(np.arange(n), copy_rows)
        self.cols = np.setdiff1d(np.arange(n), self.aux)
        row_map = np.full(n, -1)
        row_map[self.rows] = np.arange(len(self.rows))
        col_map = np.full(n, -1)
        col_map[self.cols] = np.arange(len(self.cols))
        col_map[self.aux] = col_map[self.parents]

        bases = problem.get_diff_var_base_indices()
        orders = problem.get_diff_var_orders().astype(float)
        projected_cols = col_map[np.r_[np.arange(n), bases]]
        scale = np.r_[np.ones(n), step ** -orders]
        raw_cols = np.repeat(np.arange(raw.jacobian.shape[1]), np.diff(raw.jacobian.indptr))
        rows = row_map[raw.jacobian.indices[raw.targets]]
        cols = raw_cols[raw.targets]
        keep = rows >= 0
        rows = rows[keep]
        cols = cols[keep]
        destinations = projected_cols[cols]
        self.matrix = sparse.csc_matrix(
            (np.ones(len(rows)), (rows, destinations)),
            shape=(len(self.rows), len(self.cols)),
        )
        stored = np.repeat(np.arange(len(self.cols)), np.diff(self.matrix.indptr))
        keys = stored * len(self.rows) + self.matrix.indices
        self.targets = np.searchsorted(keys, destinations * len(self.rows) + rows)
        self.factors = raw.factors[keep]
        self.weights = raw.weights[keep] * scale[cols]
        self.derivatives = raw.derivatives

    def assemble(self, basis):
        from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import (
            _update_multilinear_jacobian,
        )
        s = self.structure
        _update_multilinear_jacobian(s.data, s.indices, s.indptr, basis, self.factors,
                                    self.targets, self.weights, self.derivatives, self.matrix.data)
        return self.matrix

    def expand(self, reduced):
        correction = np.empty(len(self.cols) + len(self.aux))
        correction[self.cols] = reduced
        correction[self.aux] = correction[self.parents]
        return correction
