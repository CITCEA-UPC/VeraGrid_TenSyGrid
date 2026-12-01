"""Benchmark-only native S/Phi evaluation and row-local parameter refresh."""
import time

import numpy as np
from numba import njit

from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import (
    RmsProblemMultilinear, _multilinear_parameters_equal,
)
from VeraGridEngine.Utils.Symbolic.jit_compiler import _compile_to_file
from VeraGridEngine.Utils.Symbolic.symbolic import Const, get_expr_factors


class NativeRhsPlan:
    """Emit bounded equation batches with dynamic Phi coefficients."""

    def __init__(self, structure, coefficients):
        self.output = np.empty(coefficients.shape[0])
        products = []
        for column in range(structure.shape[1]):
            factors = [
                f'({float(structure.data[i])!r} * x[{structure.indices[i]}] + '
                f'{1.0 - abs(float(structure.data[i]))!r})'
                for i in range(structure.indptr[column], structure.indptr[column + 1])
            ]
            products.append(' * '.join(factors) or '1.0')
        self.kernels = []
        for start in range(0, len(self.output), 64):
            lines = ['def ml_rhs_batch(x, weights, out):']
            for row in range(start, min(start + 64, len(self.output))):
                terms = [
                    f'weights[{i}] * ({products[coefficients.indices[i]]})'
                    for i in range(coefficients.indptr[row], coefficients.indptr[row + 1])
                ]
                lines.append(f"    out[{row}] = 0.0" + ''.join(f' + {term}' for term in terms))
            function = _compile_to_file('\n'.join(lines), 'ml_rhs_batch')
            self.kernels.append(njit(cache=True, fastmath=False)(function))

    def update(self, structure, coefficients, basis):
        for kernel in self.kernels:
            kernel(basis, coefficients.data, self.output)
        return self.output


class ExperimentalRefreshMl(RmsProblemMultilinear):
    """Refresh only dependent equation rows when their existing slots suffice."""

    __slots__ = ('refresh_times', 'rebuild_times', '_dependencies', '_weight_slots')

    def __init__(self, *args, **kwargs):
        self.refresh_times = []
        self.rebuild_times = []
        self._dependencies = {}
        self._weight_slots = None
        super().__init__(*args, **kwargs)

    def build_multilinear_matrices(self, force_rebuild=False):
        if not force_rebuild and self.S is not None and self.Phi is not None:
            if _multilinear_parameters_equal(self._variable_parameters_values, self._constant_params,
                                            self._ml_runtime_parameters):
                return self.S, self.Phi
            start = time.perf_counter()
            if self._refresh_rows():
                self.refresh_times.append(time.perf_counter() - start)
                return self.S, self.Phi
        start = time.perf_counter()
        structure, coefficients = super().build_multilinear_matrices(force_rebuild=force_rebuild)
        self._dependencies = {}
        for row, equation in enumerate(self._state_eqs + self._algebraic_eqs):
            for var in equation.get_vars():
                if var.uid not in self._ml_uid_to_basis_idx:
                    self._dependencies.setdefault(var.uid, set()).add(row)
        self._weight_slots = None
        self.rebuild_times.append(time.perf_counter() - start)
        return structure, coefficients

    def _refresh_rows(self):
        parameters = self._variable_parameters + self._constant_parameters
        values = np.concatenate((self._variable_parameters_values, self._constant_params))
        if values.shape != self._ml_runtime_parameters.shape or not np.all(np.isfinite(values)):
            return False
        changed = np.flatnonzero(values != self._ml_runtime_parameters)
        affected = set()
        for index in changed:
            affected.update(self._dependencies.get(parameters[index].uid, ()))
        equations = self._state_eqs + self._algebraic_eqs
        updates = {}
        bindings = {var.uid: float(value) for var, value in zip(parameters, values)}
        for row in affected:
            eq = equations[row]
            substitutions = {var: Const(bindings[var.uid]) for var in eq.get_vars()
                             if var.uid in bindings}
            slots = {}
            for entry in range(self.Phi.indptr[row], self.Phi.indptr[row + 1]):
                column = self.Phi.indices[entry]
                first, last = self.S.indptr[column:column + 2]
                slots[tuple(zip(self.S.indices[first:last], self.S.data[first:last]))] = entry
            row_updates = dict.fromkeys(slots.values(), 0.0)
            for term in self._collect_monomials(eq.subs(substitutions).simplify()):
                key, gain = self._term_to_monomial(get_expr_factors(term), 1.0,
                                                   self._ml_uid_to_basis_idx, bindings)
                if key not in slots:
                    if key == () and gain == 0.0:
                        continue
                    return False
                row_updates[slots[key]] += gain
            updates.update(row_updates)
        # Commit only once every affected row has passed structural checks.
        for slot, value in updates.items():
            self.Phi.data[slot] = value
        plan = self._ml_jacobian_plan
        if plan is not None and updates:
            if self._weight_slots is None:
                slots = self.Phi.copy()
                slots.data = np.arange(self.Phi.nnz, dtype=np.intp)
                columns = slots.tocsc()
                weight_slots = {}
                offset = 0
                for column, count in enumerate(np.diff(self.S.indptr)):
                    first, last = columns.indptr[column:column+2]
                    for position, slot in enumerate(columns.data[first:last]):
                        weight_slots[slot] = offset + position + np.arange(count) * (last-first)
                    offset += count * (last-first)
                self._weight_slots = weight_slots
            for slot, value in updates.items():
                plan.weights[self._weight_slots[slot]] = value
        self._ml_runtime_parameters = values
        self._ml_runtime_residual = None
        self._ml_runtime_jacobian = None
        return True

class ExperimentalNativeMl(ExperimentalRefreshMl):
    """Add generated native RHS batches to row-local parameter refresh."""

    __slots__ = ()

    def evaluate_equations(self, x, dx):
        basis = self._prepare_runtime_basis(x, dx)
        if self._ml_runtime_residual is None:
            if self._ml_rhs_plan is None:
                self._ml_rhs_plan = NativeRhsPlan(self.S, self.Phi)
            self._ml_runtime_residual = self._ml_rhs_plan.update(self.S, self.Phi, basis)
        return self._ml_runtime_residual.copy()
