"""Check the sparse Floquet adapter against a discrete residual derivative."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from VeraGridEngine.Simulations.EMT.problems.emt_problem_multilinear import EmtProblemMultilinear
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import RmsProblemMultilinear
from VeraGridEngine.enumerations import DynamicIntegrationMethod


class PolynomialProblem:
    """xdot=-2*x+x*z, 0=z-3*x, with explicit multilinear monomials."""
    get_floquet_jacobian_evaluator = EmtProblemMultilinear.get_floquet_jacobian_evaluator
    _compute_jacobian_sparse_from_S = staticmethod(RmsProblemMultilinear._compute_jacobian_sparse_from_S)

    def __init__(self, method):
        x, z = SimpleNamespace(uid=1), SimpleNamespace(uid=2)
        dx = SimpleNamespace(uid=3, base_var=x)
        self._state_vars, self._algebraic_vars, self._diff_vars = [x], [z], [dx]
        self._ml_all_vars_sa = [x, z]
        self.options = SimpleNamespace(integration_method=method, time_step=.01, explicit=False)

    def _ensure_multilinear_index_cache(self):
        pass

    def build_multilinear_matrices(self, **kwargs):
        return (sparse.csc_matrix([[1., 0., 1.], [0., 1., 1.], [0., 0., 0.]]),
                sparse.csc_matrix([[-2., 0., 1.], [-3., 1., 0.]]))


@pytest.mark.parametrize('method,coefficient', [
    (DynamicIntegrationMethod.DaeBackEuler, 1.),
    (DynamicIntegrationMethod.DaeTrapezoidal, 2.),
    (DynamicIntegrationMethod.DaeBDF2, 1.5),
])
@pytest.mark.parametrize('point', [[.8, .7], [0., 0.]])
def test_sparse_adapter_matches_independent_discrete_residual(method, coefficient, point):
    problem = PolynomialProblem(method)
    step, epsilon = .03, 1e-6
    alpha = coefficient / step
    def residual(values):
        x, z = values
        return np.array([alpha * x - (-2*x + x*z), z - 3*x])
    point = np.array(point)
    expected = np.column_stack([(residual(point + epsilon * direction)
                                - residual(point - epsilon * direction))/(2 * epsilon)
                               for direction in np.eye(2)])
    actual = problem.get_floquet_jacobian_evaluator()(states=point, h=step)
    assert sparse.issparse(actual)
    np.testing.assert_allclose(actual.toarray(), expected, atol=1e-8)


class PreparedEmtMultilinear(EmtProblemMultilinear):
    """Small raw EMT model with state, algebraic and derivative dependence."""
    def __init__(self, method):
        from VeraGridEngine.Utils.Symbolic.symbolic import Var
        x, z, gain, coefficient = (Var(name) for name in ('x', 'z', 'gain', 'coefficient'))
        dx = Var('dx', base_var=x)
        self._state_vars, self._algebraic_vars, self._diff_vars = [x], [z], [dx]
        self._state_eqs = [-gain*x + x*z + z*dx]
        self._algebraic_eqs = [coefficient*z - 3*x + .2*x*dx]
        self._variable_parameters, self._constant_parameters = [gain], [coefficient]
        self._event_params_values, self._constant_params_values = np.array([2.]), np.array([1.])
        self._uid2idx_vars = {x.uid: 0, z.uid: 1}
        self._n_vars, self._n_state, self._n_alg, self._n_diff = 2, 1, 1, 1
        self.options = SimpleNamespace(integration_method=method, time_step=.01, explicit=False)
        self.S = self.Phi = self._ml_runtime_parameters = None
        self._ml_all_vars_sa = None


def discrete_residual(values, previous, previous2, d_previous, step, method, gain=2., coefficient=1.):
    """Independent discrete EMT residual for the prepared model."""
    if method == DynamicIntegrationMethod.DaeTrapezoidal:
        alpha = 2./step
        dx = alpha*(values[0]-previous[0])-d_previous[0]
    elif method == DynamicIntegrationMethod.DaeBDF2:
        alpha = 1.5/step
        dx = (1.5*values[0]-2*previous[0]+.5*previous2[0])/step
    else:
        alpha = 1./step
        dx = (values[0]-previous[0])/step
    x, z = values
    # History constants in the explicit-state time derivative do not affect J.
    return np.array([alpha*x-(-gain*x+x*z+z*dx), coefficient*z-3*x+.2*x*dx])


@pytest.mark.parametrize('method', [DynamicIntegrationMethod.DaeBackEuler,
                                    DynamicIntegrationMethod.DaeTrapezoidal,
                                    DynamicIntegrationMethod.DaeBDF2])
def test_cached_emt_partials_match_discrete_residual_and_parameter_changes(method):
    problem = PreparedEmtMultilinear(method)
    evaluate = problem.get_floquet_jacobian_evaluator()
    first_S, first_Phi = problem.build_multilinear_matrices()
    previous, previous2, d_previous = np.array([.6, .4]), np.array([.5, .3]), np.array([.1, 0.])
    for index, (point, step) in enumerate([([.8, .7], .03), ([0., 0.], .01), ([.4, .2], .07)]):
        point = np.array(point)
        params = np.array([2. if index < 2 else 3., 1. if index < 2 else 1.5])
        actual = evaluate(states=point, params=params, history=previous,
                          d_history=d_previous, h=step, history2=previous2).toarray()
        epsilon = 1e-6
        expected = np.column_stack([
            (discrete_residual(point+epsilon*d, previous, previous2, d_previous, step, method, *params)
             -discrete_residual(point-epsilon*d, previous, previous2, d_previous, step, method, *params))/(2*epsilon)
            for d in np.eye(2)])
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-9)
        if index < 2:
            assert problem.S is first_S and problem.Phi is first_Phi
        else:
            assert problem.S is not first_S and problem.Phi is not first_Phi
        # Explicit parameter snapshots must not mutate the live boundary state.
        np.testing.assert_array_equal(problem._event_params_values, [2.])
        np.testing.assert_array_equal(problem._constant_params_values, [1.])


def test_emt_multilinear_force_rebuild_and_fallback():
    problem = PreparedEmtMultilinear(DynamicIntegrationMethod.DaeBackEuler)
    fallback_calls = []
    def fallback(**kwargs):
        fallback_calls.append(kwargs)
        return sparse.eye(2, format='csc')
    evaluate = problem.get_floquet_jacobian_evaluator(fallback)
    point = np.array([.4, .2])
    old = evaluate(states=point, h=.03).toarray()
    problem._algebraic_eqs[0] = problem._algebraic_eqs[0] + 4*problem._algebraic_vars[0]
    problem.build_multilinear_matrices(force_rebuild=True)
    changed = evaluate(states=point, h=.03).toarray()
    np.testing.assert_allclose(changed-old, [[0., 0.], [0., 4.]])
    # An equation edit can invalidate multi-affinity; retain the symbolic fallback.
    x = problem._state_vars[0]
    problem._algebraic_eqs[0] = x*x
    problem._ml_runtime_parameters = None
    np.testing.assert_array_equal(evaluate(states=point, h=.03).toarray(), np.eye(2))
    assert len(fallback_calls) == 1
    assert 'multi-affine' in problem._multilinear_fallback_reason


def test_emt_raw_rhs_and_descriptor_share_rms_numeric_buffers():
    problem = PreparedEmtMultilinear(DynamicIntegrationMethod.DaeBackEuler)
    for gain, x, z, dx in ((2., .4, .7, -.2), (2., 0., 0., 0.), (3., .3, .6, .1)):
        problem._event_params_values[0] = gain
        point, derivative = np.array([x, z]), np.array([dx])
        actual = problem.evaluate_equations(point, derivative)
        expected = np.array([-gain*x+x*z+z*dx, z-3*x+.2*x*dx])
        np.testing.assert_allclose(actual, expected)
        actual[:] = 999.  # Returned residuals must not expose the internal cache.
        np.testing.assert_allclose(problem.evaluate_equations(point, derivative), expected)
        state, algebraic = problem.evaluate_rhs(point, derivative)
        np.testing.assert_allclose(np.r_[state, algebraic], expected)
        e, a = problem.get_small_signal_matrices(point, derivative)
        np.testing.assert_allclose(e.toarray(), [[z-1., 0.], [.2*x, 0.]])
        np.testing.assert_allclose(a.toarray(), [[-gain+z, x], [-3., 1.]])
        e.data[:] = 999.
        np.testing.assert_allclose(problem.get_small_signal_matrices(point, derivative)[0].toarray(),
                                   [[z-1., 0.], [.2*x, 0.]])


def test_standalone_emt_model_initializes_shared_runtime_caches():
    from VeraGridEngine.Devices.Dynamic.var_factory import VarFactory
    from VeraGridEngine.Simulations.EMT.problems.emt_model_problem import EmtModelProblem
    from VeraGridEngine.Simulations.EMT.emt_options import EmtOptions
    from VeraGridEngine.Utils.Symbolic.block import Block
    from VeraGridEngine.Utils.Symbolic.symbolic import Const
    factory = VarFactory()
    x, u = factory.add_var('x'), factory.add_var('u')
    block = Block(name='polynomial', state_vars=[x], state_eqs=[-x+x*u],
                  in_vars=[u], init_eqs={x: Const(1.)})
    problem = EmtModelProblem(block, inputs={u: .2}, options=EmtOptions())
    np.testing.assert_allclose(problem.evaluate_equations(np.array([1.]), np.empty(0)), [-.8])
    e, a = problem.get_small_signal_matrices(np.array([1.]), np.empty(0))
    np.testing.assert_allclose(e.toarray(), [[-1.]])
    np.testing.assert_allclose(a.toarray(), [[-.8]])
