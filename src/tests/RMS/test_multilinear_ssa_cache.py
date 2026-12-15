"""Check cached multilinear assembly and SSA-only initialization numerically."""
import copy
import numpy as np
import VeraGridEngine.api as vge
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import RmsProblemMultilinear
from VeraGridEngine.Utils.Symbolic.symbolic import Var, Const
from TensyGridEngine.small_signal_analysis_main import load_grid, set_models


class PolynomialProblem(RmsProblemMultilinear):
    """Small explicit DAE with editable equation and parameter coefficients."""
    __slots__ = ('literal',)

    def __init__(self) -> None:
        """Prepare dx/dt=-gain*x and z=coefficient*x without a network loader."""
        x, z, gain, coefficient = Var('x'), Var('z'), Var('gain'), Var('coefficient')
        self.literal = Const(1.)
        self._state_vars, self._algebraic_vars, self._diff_vars = [x], [z], []
        self._state_eqs, self._algebraic_eqs = [-gain*x], [coefficient*z-self.literal*x]
        self._variable_parameters, self._variable_parameters_values = [gain], np.array([2.])
        self._constant_parameters, self._constant_params = [coefficient], np.array([3.])
        self._uid2idx_vars = {x.uid: 0, z.uid: 1}
        self._n_vars, self._n_state = 2, 1
        self.S = self.Phi = self._ml_runtime_parameters = None
        self._ml_all_vars_sa = self._ml_all_basis_vars = self._ml_idx_vars = None
        self._ml_uid_to_basis_idx = self._ml_uid_to_idx_full = None
        self._ml_runtime_basis = self._ml_runtime_residual = self._ml_runtime_jacobian = None


def test_cache_tracks_parameters_and_explicit_equation_rebuilds() -> None:
    """Refresh parameters automatically and rebuild fixed equations explicitly."""
    problem = PolynomialProblem()
    x = np.array([.4, .7])
    e, a = problem.get_small_signal_matrices(x, np.empty(0))
    structure, coefficients = problem.S, problem.Phi
    problem.get_small_signal_matrices(x*2, np.empty(0))
    assert problem.S is structure and problem.Phi is coefficients
    np.testing.assert_allclose(a.toarray(), [[-2., 0.], [-1., 3.]])
    problem._variable_parameters_values[0] = 4.
    problem._constant_params[0] = 5.
    _, a = problem.get_small_signal_matrices(x, np.empty(0))
    np.testing.assert_allclose(a.toarray(), [[-4., 0.], [-1., 5.]])
    problem.literal.value = 2.
    # Structural edits follow the compiled-model contract until explicitly rebuilt.
    _, unchanged = problem.get_small_signal_matrices(x, np.empty(0))
    np.testing.assert_allclose(unchanged.toarray(), [[-4., 0.], [-1., 5.]])
    problem.build_multilinear_matrices(force_rebuild=True)
    _, a = problem.get_small_signal_matrices(x, np.empty(0))
    np.testing.assert_allclose(a.toarray(), [[-4., 0.], [-2., 5.]])
    problem._algebraic_eqs[0] = problem._algebraic_vars[0]-3*problem._state_vars[0]
    problem.build_multilinear_matrices(force_rebuild=True)
    np.testing.assert_allclose(problem.evaluate_equations(x, np.empty(0)), [-1.6, -.5])
    _, a = problem.get_small_signal_matrices(x, np.empty(0))
    np.testing.assert_allclose(a.toarray(), [[-4., 0.], [-3., 1.]])
    cached = a.toarray()
    problem.build_multilinear_matrices(force_rebuild=True)
    _, rebuilt = problem.get_small_signal_matrices(x, np.empty(0))
    np.testing.assert_array_equal(cached, rebuilt.toarray())


def test_ssa_only_controlled_case_agrees_with_normal_initialization() -> None:
    """Omitting symbolic Newton compilation preserves full-controller results."""
    grid = load_grid('IEEE_9_Christoph.gridcal')
    set_models(grid)
    pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-8))
    assert pf.converged
    options = vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear, tolerance=1e-8)
    normal = RmsProblemMultilinear(grid=copy.deepcopy(grid), options=options, pf_results=pf)
    optimized = RmsProblemMultilinear(grid=copy.deepcopy(grid), options=options, pf_results=pf, ssa_only=True)
    assert normal._j22_fn is not None and optimized._j22_fn is None
    np.testing.assert_array_equal(normal.get_x0(), optimized.get_x0())
    x, dx = normal.get_x0(), normal.get_dx0()
    for reference, candidate in zip(normal.get_small_signal_matrices(x, dx), optimized.get_small_signal_matrices(x, dx)):
        np.testing.assert_array_equal(reference.toarray(), candidate.toarray())
    np.testing.assert_array_equal(normal.evaluate_equations(x, dx), optimized.evaluate_equations(x, dx))
    # The cached representation must still track boundary parameter changes.
    optimized._variable_parameters_values[:] = normal._variable_parameters_values
    for reference, candidate in zip(normal.evaluate_jacobian_partials(x, dx), optimized.evaluate_jacobian_partials(x, dx)):
        np.testing.assert_array_equal(reference.toarray(), candidate.toarray())


def test_small_signal_driver_selects_multilinear_ssa_initialization() -> None:
    """The production driver must select the optimized formulation directly."""
    grid = load_grid('IEEE_9_Christoph.gridcal')
    set_models(grid)
    pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-8))
    driver = vge.SmallSignalStabilityRmsDriver(
        grid=grid,
        rms_options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear, tolerance=1e-8),
        sss_options=vge.RmsSmallSignalStabilityOptions(ss_assessment_time=0),
        pf_results=pf)
    assert isinstance(driver.problem, RmsProblemMultilinear)
    assert driver.problem._j22_fn is None
    driver.run()
    assert driver.results.eigenvalues.size == 26
    assert np.all(np.isfinite(driver.results.eigenvalues))


def test_rhs_reuses_workspaces_and_detects_in_place_updates() -> None:
    """Reuse private workspaces while keeping returned residual snapshots owned."""
    problem = PolynomialProblem()
    x, dx = np.array([.4, .7]), np.empty(0)
    original = problem.evaluate_equations(x, dx)
    saved = original.copy()
    plan = problem._ml_rhs_plan
    basis = problem._ml_runtime_basis
    monomials, residual = plan.monomials, plan.residual
    # Mutating a returned result must not corrupt the cached equations.
    original[:] = 999.
    np.testing.assert_allclose(problem.evaluate_equations(x, dx), saved)
    x[:] = [.8, .2]
    updated = problem.evaluate_equations(x, dx)
    np.testing.assert_allclose(updated, [-1.6, -.2])
    assert problem._ml_rhs_plan is plan
    assert problem._ml_runtime_basis is basis
    assert plan.monomials is monomials and plan.residual is residual
    np.testing.assert_allclose(saved, [-.8, 1.7])
    # Boundary parameter changes must rebuild even at an unchanged candidate.
    problem._variable_parameters_values[0] = 4.
    problem._constant_params[0] = 5.
    np.testing.assert_allclose(problem.evaluate_equations(x, dx), [-3.2, .2])
    assert problem._ml_rhs_plan is not plan
    np.testing.assert_allclose(updated, [-1.6, -.2])
