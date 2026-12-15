"""Native batched evaluation for the rectangular RMS Phasor problem."""
from __future__ import annotations

import ast
import inspect

import numpy as np
from numba import njit
from scipy import sparse

from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Utils.Symbolic.jit_compiler import (
    SparseJacobianEvaluatorWrapper,
    _compile_to_file,
)


class NativeEquationBatches:
    """Compile bounded groups of generated assignments into in-place kernels."""

    __slots__ = ('kernels', 'output')

    def __init__(self, function, output_size=None):
        definition = ast.parse(inspect.getsource(function)).body[0]
        if output_size is None:
            arguments = 'vrs, diff, vprms, cprms, h, data_out'
            assignments = definition.body[1:]
            self.output = None
        else:
            arguments = 'vrs, diff, vprms, cprms, out'
            assignments = definition.body[2:-1]
            self.output = np.empty(output_size)
        kernels = []
        for start in range(0, len(assignments), 64):
            source = f'def phasor_batch({arguments}):\n    vars = vrs\n'
            source += '\n'.join('    ' + ast.unparse(node) for node in assignments[start:start+64])
            generated = _compile_to_file(source, 'phasor_batch')
            kernels.append(njit(cache=True, fastmath=False, error_model='numpy')(generated))
        self.kernels = tuple(kernels)

    def __call__(self, x, dx, runtime, constants, h=None, data_out=None):
        if self.output is None:
            for kernel in self.kernels:
                kernel(x, dx, runtime, constants, h, data_out)
            return None
        for kernel in self.kernels:
            kernel(x, dx, runtime, constants, self.output)
        return self.output.copy()


class RmsProblemPhasorNumba(RmsProblemPhasor):
    """Keep Phasor equations and compile RHS and Jacobian fillers in native batches.

    This adapts upstream's batching and reusable storage to the existing symbolic
    partials. It uses generated symbolic derivatives for its Jacobian kernels.
    """

    __slots__ = ('_native_partials',)

    def __init__(self, *args, **kwargs):
        self._native_partials = False
        super().__init__(*args, **kwargs)
        self._rhs_algeb_fn = NativeEquationBatches(self._rhs_algeb_fn, len(self._algebraic_eqs))
        if self._state_eqs:
            self._rhs_state_fn = NativeEquationBatches(self._rhs_state_fn, len(self._state_eqs))
        evaluators = (self._j11_fn, self._j12_fn, self._j21_fn, self._j22_fn) if self._state_eqs else (self._j22_fn,)
        for evaluator in evaluators:
            if isinstance(evaluator, SparseJacobianEvaluatorWrapper):
                evaluator._filler_fn = NativeEquationBatches(evaluator._filler_fn)

    def evaluate_jacobian_partials(self, x, dx, derivative_base_indices=None):
        if not self._native_partials:
            super().evaluate_jacobian_partials(x, dx, derivative_base_indices)
            for evaluator in self._independent_jacobian_fns:
                if isinstance(evaluator, SparseJacobianEvaluatorWrapper):
                    evaluator._filler_fn = NativeEquationBatches(evaluator._filler_fn)
            self._native_partials = True
        return super().evaluate_jacobian_partials(x, dx, derivative_base_indices)

    def has_fixed_derivative_jacobian_patterns(self):
        return True

    def get_small_signal_matrices(self, x, dx):
        """Build the descriptor pencil from the native independent partials."""
        j11, j12, j13, j21, j22, j23 = self.evaluate_jacobian_partials(x, dx)
        n = self.get_all_vars_number()
        ns = self.get_states_number()
        destinations = [self._uid2idx_vars.get(var.base_var.uid, -1)
                        if var.base_var is not None else -1 for var in self._diff_vars]
        bases = np.asarray(destinations, dtype=np.intp)
        valid = np.flatnonzero(bases >= 0)
        mapping = sparse.csc_matrix(
            (np.ones(valid.size), (valid, bases[valid])), shape=(bases.size, n)
        )
        derivative = sparse.vstack((j13, j23), format='csc')
        explicit = sparse.diags(np.r_[np.ones(ns), np.zeros(n-ns)], format='csc')
        return derivative @ mapping - explicit, sparse.bmat(((j11, j12), (j21, j22)), format='csc')

    def get_E_matrix(self, x, dx):
        return self.get_small_signal_matrices(x, dx)[0]

    def get_static_state_matrix(self, x, dx):
        return self.get_small_signal_matrices(x, dx)[1]
