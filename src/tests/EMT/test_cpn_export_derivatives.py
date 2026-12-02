"""CPN export must add dx/dt to RHS-only state rows without touching the core S/Phi."""
from types import SimpleNamespace

import numpy as np
import pytest

from TensyGridEngine.cpn_utils import process_cpn_system
from VeraGridEngine.Simulations.EMT.problems.emt_problem_multilinear import EmtProblemMultilinear
from VeraGridEngine.Utils.Symbolic.symbolic import Var
from VeraGridEngine.enumerations import DynamicIntegrationMethod


class CapacitorProblem(EmtProblemMultilinear):
    """dq_f/dt = i_cap_f (stored as RHS only), 0 = i_cap_f - u + k*q_f."""

    def __init__(self):
        q, i, u, k = Var('q_f'), Var('i_cap_f'), Var('u'), Var('k')
        dq = Var('dq_f', base_var=q)
        self._state_vars, self._algebraic_vars, self._diff_vars = [q], [i], [dq]
        self._state_eqs = [i]
        self._algebraic_eqs = [i - u + k * q]
        self._variable_parameters, self._constant_parameters = [u], [k]
        self._event_params_values, self._constant_params_values = np.array([1.]), np.array([2.])
        self._variable_parameters_values, self._constant_params = [1.], [2.]
        self._uid2idx_vars = {q.uid: 0, i.uid: 1}
        self.options = SimpleNamespace(integration_method=DynamicIntegrationMethod.DaeTrapezoidal,
                                       time_step=.01, explicit=False)
        self.S = self.Phi = self._ml_runtime_parameters = None
        self._ml_all_vars_sa = None

    state_and_algebraic_vars = property(lambda self: self._state_vars + self._algebraic_vars)
    get_state_eqs = property(lambda self: list(self._state_eqs))
    get_algebraic_eqs = property(lambda self: list(self._algebraic_eqs))

    def get_x0(self):
        return np.array([.5, 0.])


def _rows(cpn):
    """Map each equation to {monomial variable names: coefficient}."""
    S, Phi = cpn.S.toarray(), cpn.Phi.toarray()
    names = [tuple(cpn.vars_list[r] for r in np.nonzero(S[:, c])[0]) for c in range(S.shape[1])]
    return [{names[c]: Phi[e, c] for c in np.nonzero(Phi[e])[0]} for e in range(Phi.shape[0])]


@pytest.mark.parametrize('zero_derivatives', [True, False])
def test_state_rows_include_derivative_only_when_kept(zero_derivatives):
    problem = CapacitorProblem()
    problem.build_multilinear_matrices()
    S0, Phi0 = problem.S.copy(), problem.Phi.copy()

    cpn = process_cpn_system(problem, jaume_flag=False, zero_derivatives=zero_derivatives)

    expected_state_row = {('i_cap_f',): 1.0} if zero_derivatives else {('i_cap_f',): 1.0, ('dq_f',): -1.0}
    assert _rows(cpn) == [expected_state_row, {('i_cap_f',): 1.0, (): -1.0, ('q_f',): 2.0}]
    # The solver-facing matrices keep the RHS-only convention.
    assert abs(problem.S - S0).max() == 0 and abs(problem.Phi - Phi0).max() == 0
