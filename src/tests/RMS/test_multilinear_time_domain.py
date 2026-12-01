# SPDX-License-Identifier: MPL-2.0
"""Exercise solver-owned discretization with exact multilinear residuals."""
from __future__ import annotations

import copy
import numpy as np
import pytest
from scipy import sparse

from VeraGridEngine.Devices.multi_circuit import MultiCircuit
from VeraGridEngine.Devices.Substation.bus import Bus
from VeraGridEngine.Devices.Branches.line import Line
from VeraGridEngine.Devices.Injections.generator import Generator
from VeraGridEngine.Devices.Injections.load import Load
from VeraGridEngine.Simulations.PowerFlow.power_flow_driver import PowerFlowDriver, PowerFlowOptions
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import RmsProblemMultilinear
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
from VeraGridEngine.Simulations.Rms.numerical.back_euler_ts import BackEulerImplicitTensygrid
from VeraGridEngine.Simulations.Rms.numerical.midpoint import MidpointImplicitIntegration
from VeraGridEngine.Simulations.Rms.numerical.trapezoidal import TrapezoidalImplicitIntegration
from VeraGridEngine.Simulations.Rms.rms_options import RmsOptions
from VeraGridEngine.Simulations.Rms.rms_driver import RmsSimulationDriver
from VeraGridEngine.Utils.NumericalMethods.emt_sparse_superlu_backend import SuperLUSparseBackendProvider
from VeraGridEngine.Utils.Symbolic.symbolic import Var, Const
from VeraGridEngine.Utils.Symbolic.block import Block, find_name_in_block
from VeraGridEngine.Utils.Symbolic.block_helpers import to_implicit
from VeraGridEngine.Utils.Symbolic.templates_common_functions import set_rms_model
from VeraGridEngine.Templates.Rms.genqec_phasor_rms_template import get_genqec_phasor
from VeraGridEngine.Templates.Rms.line_phasor_rms_template import get_line_phasor_rms_template
from VeraGridEngine.Templates.Rms.load_phasor_current_rms_template import get_load_phasor_current_rms_template
from VeraGridEngine.Templates.Rms.bus_phasor_rms_template import initialize_bus_phasor_rms
from VeraGridEngine.enumerations import RmsProblemTypes, RmsInitializationMethod


class PreparedMultilinearProblem(RmsProblemMultilinear):
    """A DAE with independent dx dependence in both equation blocks."""
    __slots__ = ()

    def __init__(self, implicit: bool = False, derivative_order: int = 1) -> None:
        """Prepare a polynomial DAE without the unrelated network assembler.

        :param implicit: Store both equations in the implicit algebraic block.
        :param derivative_order: Order of the derivative input used by the equations.
        """
        u: Var = Var('u')
        z: Var = Var('z')
        du: Var = Var('du', base_var=u)
        first_derivative: Var = du
        if derivative_order == 2:
            du = Var('ddu', base_var=first_derivative)
        else:
            pass
        gain: Var = Var('gain')
        coefficient: Var = Var('coefficient')
        self._state_vars = list() if implicit else list((u,))
        self._algebraic_vars = list((u, z)) if implicit else list((z,))
        self._diff_vars = list((first_derivative, du)) if derivative_order == 2 else list((du,))
        self._state_eqs = list() if implicit else list((-gain*u + z*du,))
        self._algebraic_eqs = (list((du + gain*u - z*du, coefficient*z - 2*u + du*z)) if implicit
                               else list((coefficient*z - 2*u + du*z,)))
        self._variable_parameters = list((gain,))
        self._variable_parameters_values = np.array([2.])
        self._constant_parameters = list((coefficient,))
        self._constant_params = np.array([1.])
        self._uid2idx_vars = dict(((u.uid, 0), (z.uid, 1)))
        self._n_vars = 2
        self._n_state = len(self._state_vars)
        self.S = None
        self.Phi = None
        self._ml_all_vars_sa = None
        self._ml_all_basis_vars = None
        self._ml_idx_vars = None
        self._ml_uid_to_basis_idx = None
        self._ml_uid_to_idx_full = None
        self._ml_runtime_parameters = None
        self._ml_runtime_basis = None
        self._ml_runtime_residual = None
        self._ml_runtime_jacobian = None
        self.options = RmsOptions()
        if hasattr(self.options, "use_noise"):
            self.options.use_noise = False


@pytest.mark.parametrize('method', list(('backward_euler', 'legacy_backward_euler', 'midpoint', 'trapezoidal')))
@pytest.mark.parametrize('implicit', list((False, True)))
@pytest.mark.parametrize('h', list((.01, .07)))
@pytest.mark.parametrize('order', list((1, 2)))
def test_discrete_jacobian_matches_residual(method: str, implicit: bool, h: float, order: int) -> None:
    """Check the complete solver Jacobian against central differences.

    :param method: Integration rule under test.
    :param implicit: Whether all rows are stored as algebraic equations.
    :param h: Step size, which belongs to the solver rather than S/Phi.
    :param order: First or second derivative dependence.
    """
    problem: PreparedMultilinearProblem = PreparedMultilinearProblem(implicit, order)
    previous: np.ndarray = np.array([.6, .9])
    candidate: np.ndarray = np.array([.8, .7])
    dx: np.ndarray = np.array([(candidate[0] - previous[0])/h**level for level in range(1, order+1)])
    if method == 'backward_euler':
        solver = BackEulerImplicitIntegration(problem, 0., h, h, 12)
        solver._timings = dict(rhs_evaluation_time=0., jacobian_blocks_time=0.)
        evaluation = candidate
    elif method == 'legacy_backward_euler':
        solver = BackEulerImplicitTensygrid(problem, 0., h, h, 12)
        evaluation = candidate
    elif method == 'midpoint':
        solver = MidpointImplicitIntegration(problem, 0., h, h, 12)
        evaluation = .5*(candidate + previous)
    else:
        solver = TrapezoidalImplicitIntegration(problem, 0., h, h, 12)
        evaluation = candidate
    analytic: np.ndarray = solver._jacobian_implicit(evaluation, dx, h).toarray()
    expected: np.ndarray = np.empty((2, 2))
    epsilon: float = 1e-6
    column: int
    for column in range(2):
        values: list[np.ndarray] = list()
        sign: float
        for sign in (-1., 1.):
            trial: np.ndarray = candidate.copy()
            trial[column] += sign*epsilon
            derivative: np.ndarray = np.array([(trial[0] - previous[0])/h**level for level in range(1, order+1)])
            if method in ('backward_euler', 'legacy_backward_euler'):
                residual = solver._rhs_implicit(trial, derivative, previous, h)
            elif method == 'midpoint':
                residual, coordinates = solver._rhs_implicit(trial, previous, derivative, h)
            else:
                previous_slope = problem.rhs_state(previous, np.zeros(order)) if not implicit else None
                residual, coordinates = solver._rhs_implicit(trial, derivative, previous, h, previous_slope)
            values.append(residual)
        expected[:, column] = (values[1] - values[0])/(2*epsilon)
    np.testing.assert_allclose(analytic, expected, atol=2e-8, rtol=2e-8)


def test_parameter_update_and_candidate_mutation_invalidate_runtime_cache() -> None:
    """Refresh S/Phi after an event and avoid caching mutable solver arrays.

    :return: None.
    """
    problem: PreparedMultilinearProblem = PreparedMultilinearProblem()
    values: np.ndarray = np.array([.8, .7])
    derivative: np.ndarray = np.array([-.3])
    first: np.ndarray = problem.evaluate_equations(values, derivative)
    old_structure: sparse.csc_matrix = problem.S
    problem.evaluate_jacobian_partials(values, derivative)
    cached_jacobian: sparse.csc_matrix = problem._ml_runtime_jacobian
    problem.evaluate_jacobian_partials(values, derivative)
    assert problem._ml_runtime_jacobian is cached_jacobian
    assert problem.S is old_structure
    problem._variable_parameters_values[0] = 3.
    changed: np.ndarray = problem.evaluate_equations(values, derivative)
    np.testing.assert_allclose(changed - first, [-.8, 0.])
    assert problem.S is not old_structure
    values[0] = .4
    derivative[0] = .2
    np.testing.assert_allclose(problem.evaluate_equations(values, derivative), [-1.06, .04])
    # The returned residual is owned by the caller, so it cannot corrupt the cache.
    changed[:] = 999.
    np.testing.assert_allclose(problem.evaluate_equations(values, derivative), [-1.06, .04])
    problem._constant_params[0] = 2.
    np.testing.assert_allclose(problem.evaluate_equations(values, derivative), [-1.06, .74])
    problem._variable_parameters_values[0] = 0.
    np.testing.assert_allclose(problem.evaluate_equations(values, derivative), [.14, .74])


def test_runtime_preserves_small_nonzero_monomials() -> None:
    """Avoid cancellation when a unit factor multiplies a tiny state value.

    :return: None.
    """
    problem: PreparedMultilinearProblem = PreparedMultilinearProblem()
    residual: np.ndarray = problem.evaluate_equations(np.array([1e-17, 0.]), np.zeros(1))
    np.testing.assert_allclose(residual, [-2e-17, -2e-17], rtol=1e-14, atol=0.)


def build_network(implicit: bool) -> tuple[MultiCircuit, object]:
    """Build an actual phasor network with multilinear generator current ports.

    :param implicit: Convert explicit machine states into derivative constraints.
    :return: Initialized symbolic grid and converged power-flow results.
    """
    grid: MultiCircuit = MultiCircuit(Sbase=100.)
    source: Bus = Bus(name='source', Vnom=110., is_slack=True)
    target: Bus = Bus(name='target', Vnom=110.)
    grid.add_bus(source)
    grid.add_bus(target)
    line: Line = Line(bus_from=source, bus_to=target, r=.01, x=.1, b=.01)
    generator: Generator = Generator(P=50., vset=1.02)
    load: Load = Load(P=50., Q=10.)
    grid.add_line(line)
    grid.add_generator(bus=source, api_obj=generator)
    grid.add_load(bus=target, api_obj=load)
    initialize_bus_phasor_rms(source, grid.var_factory)
    initialize_bus_phasor_rms(target, grid.var_factory)
    machine: Block = get_genqec_phasor(grid.var_factory, name='machine').block
    machine.event_dict[machine.in_vars[2]] = find_name_in_block('Te', machine)
    machine.event_dict[machine.in_vars[3]] = find_name_in_block('IRPu', machine)
    line_model: Block = get_line_phasor_rms_template(grid.var_factory, name='line').block
    load_model: Block = get_load_phasor_current_rms_template(grid.var_factory, name='load').block
    devices: tuple = ((generator, machine, list((source,))),
                      (line, line_model, list((source, target))),
                      (load, load_model, list((target,))))
    device: object
    model: Block
    buses: list[Bus]
    for device, model, buses in devices:
        inputs: list[Var] = list()
        bus: Bus
        for bus in buses:
            inputs.extend(bus.rms_model.out_vars[:2])
        grid.var_factory.add_connections(model.in_vars[:len(inputs)], inputs)
        if implicit:
            to_implicit(model, grid.var_factory)
        else:
            pass
        set_rms_model(device, model, grid.var_factory)
    power_flow: PowerFlowDriver = PowerFlowDriver(grid, PowerFlowOptions(tolerance=1e-10))
    power_flow.run()
    assert power_flow.results.converged
    return grid, power_flow.results


@pytest.mark.parametrize('implicit', list((False, True)))
def test_network_runtime_matches_compiled_symbolic_equations(implicit: bool) -> None:
    """Compare actual machine/network equations and all six independent blocks.

    :param implicit: Explicit machine states or fully implicit formulation.
    """
    grid, power_flow = build_network(implicit)
    options: RmsOptions = RmsOptions(problem_type=RmsProblemTypes.Multilinear,
                                    initialization_method=RmsInitializationMethod.Explicit)
    problem: RmsProblemMultilinear = RmsProblemMultilinear(grid=grid, options=options, pf_results=power_flow)
    values: np.ndarray = problem.get_x0()
    random: np.random.Generator = np.random.default_rng(20)
    values += random.normal(scale=.002, size=values.size)
    derivative: np.ndarray = random.normal(scale=.03, size=problem.get_diff_var_number())
    symbolic: np.ndarray = problem._rhs_algeb_fn(values, derivative,
                                                 problem._variable_parameters_values, problem._constant_params)
    np.testing.assert_allclose(problem.rhs_algebraic(values, derivative), symbolic, atol=1e-11)
    if problem.get_states_number():
        symbolic_state = problem._rhs_state_fn(values, derivative,
                                               problem._variable_parameters_values, problem._constant_params)
        np.testing.assert_allclose(problem.rhs_state(values, derivative), symbolic_state, atol=1e-11)
    else:
        pass
    independent = RmsProblemPhasor.evaluate_jacobian_partials(problem, values, derivative)
    multilinear = problem.evaluate_jacobian_partials(values, derivative)
    for actual, expected in zip(multilinear, independent):
        np.testing.assert_allclose(actual.toarray(), expected.toarray(), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize('method', list(('backward_euler', 'midpoint', 'trapezoidal')))
def test_network_trajectory_matches_phasor(method: str) -> None:
    """Run the real solver after perturbing a machine state from equilibrium.

    :param method: Scalar integration rule consuming the raw problem interface.
    """
    grid, power_flow = build_network(False)
    trajectories: list[np.ndarray] = list()
    problem_class: type
    for problem_class in (RmsProblemPhasor, RmsProblemMultilinear):
        options: RmsOptions = RmsOptions(problem_type=(RmsProblemTypes.Multilinear
                                                       if problem_class is RmsProblemMultilinear
                                                       else RmsProblemTypes.CurrentBalance),
                                        initialization_method=RmsInitializationMethod.Explicit,
                                        simulation_time=.04, time_step=.01, max_iter=20, tolerance=1e-9)
        if hasattr(options, "use_noise"):
            options.use_noise = False
        problem = problem_class(grid=copy.deepcopy(grid), options=options, pf_results=power_flow)
        state: Var = problem.state_vars[1]
        problem.init_guess[state.uid] += .001
        if method == 'backward_euler':
            driver: RmsSimulationDriver = RmsSimulationDriver(
                grid=problem.grid, options=options, pf_results=power_flow)
            provider: SuperLUSparseBackendProvider = SuperLUSparseBackendProvider()
            solver = driver._build_back_euler_solver(problem, provider)
            assert solver._sparse_solver_backend_provider is provider
        elif method == 'midpoint':
            solver = MidpointImplicitIntegration(problem, 0., .04, .01, 20, tolerance=1e-9)
        else:
            solver = TrapezoidalImplicitIntegration(problem, 0., .04, .01, 20, tolerance=1e-9)
        times, trajectory, initialized, converged = solver.simulate()
        assert converged
        assert len(times) == 5
        assert np.all(np.isfinite(trajectory))
        trajectories.append(trajectory)
    np.testing.assert_allclose(trajectories[0], trajectories[1], atol=1e-8, rtol=1e-8)
    assert np.max(np.abs(trajectories[1][-1] - trajectories[1][0])) > 1e-6


@pytest.mark.parametrize('implicit', [False, True])
@pytest.mark.parametrize('order', [1, 2])
def test_jacobian_block_buffers_reuse_and_zero_crossings(implicit: bool, order: int) -> None:
    """Reuse numeric storage while preserving exact partials across pattern changes."""
    problem = PreparedMultilinearProblem(implicit, order)
    previous_blocks = None
    snapshot = None
    for iteration, (u, z, derivative) in enumerate(((.8, .7, -.3), (.4, .6, .2),
                                                  (.4, 0., 0.), (.4, .6, .2))):
        dx = np.zeros(order)
        dx[-1] = derivative
        blocks = problem.evaluate_jacobian_partials(np.array([u, z]), dx)
        ns = 0 if implicit else 1
        expected = np.zeros((2, 2 + order))
        expected[:, :2] = ([[2., -derivative], [-2., 1. + derivative]] if implicit
                           else [[-2., derivative], [-2., 1. + derivative]])
        expected[:, -1] = [1. - z if implicit else z, z]
        assembled = sparse.bmat([[blocks[0], blocks[1], blocks[2]],
                                 [blocks[3], blocks[4], blocks[5]]]).toarray()
        np.testing.assert_allclose(assembled, expected)
        assert blocks[0].shape == (ns, ns)
        if iteration == 0:
            previous_blocks = blocks
            snapshot = tuple(block.copy() for block in blocks)
        elif iteration == 1:
            assert blocks is previous_blocks
            for block in blocks:
                if block.nnz:
                    assert np.shares_memory(block.data, problem._ml_runtime_blocks._values)
            assert any(not np.array_equal(old.toarray(), new.toarray())
                       for old, new in zip(snapshot, blocks))


@pytest.mark.parametrize('implicit', [False, True])
@pytest.mark.parametrize('order', [1, 2])
def test_descriptor_buffers_match_independent_projection(implicit: bool, order: int) -> None:
    """Preserve descriptor signs, derivative mapping and owned return values."""
    problem = PreparedMultilinearProblem(implicit, order)
    previous_result = None
    snapshot = None
    cached_plan = None
    for u, z in ((.8, .7), (.4, 0.), (.2, .6)):
        x = np.array([u, z])
        actual_e, actual_a = problem.get_small_signal_matrices(x, np.zeros(order))
        if cached_plan is None:
            cached_plan = problem._ml_descriptor_plan
        else:
            assert problem._ml_descriptor_plan is cached_plan
        basis = np.concatenate((x, np.zeros(order)))
        full = (problem.Phi @ problem._compute_jacobian_sparse_from_S(problem.S, basis).T).toarray()
        expected_e = np.zeros((2, 2))
        for column, derivative in enumerate(problem._diff_vars, start=2):
            destination = problem._uid2idx_vars.get(derivative.base_var.uid)
            if destination is not None:
                expected_e[:, destination] += full[:, column]
        for row in range(len(problem._state_vars)):
            expected_e[row, row] -= 1.
        np.testing.assert_allclose(actual_e.toarray(), expected_e)
        np.testing.assert_allclose(actual_a.toarray(), full[:, :2])
        np.testing.assert_allclose(problem.get_E_matrix(x, np.zeros(order)), expected_e)
        np.testing.assert_allclose(problem.get_static_state_matrix(x, np.zeros(order)), full[:, :2])
        if previous_result is not None:
            for old, saved in zip(previous_result, snapshot):
                np.testing.assert_array_equal(old.toarray(), saved)
        previous_result = actual_e, actual_a
        snapshot = actual_e.toarray(), actual_a.toarray()
    problem._variable_parameters_values[0] = 0.
    problem.get_small_signal_matrices(np.array([.2, .6]), np.zeros(order))
    assert problem._ml_descriptor_plan is not cached_plan


@pytest.mark.parametrize('implicit', [False, True])
@pytest.mark.parametrize('order', [1, 2])
def test_backward_euler_reuses_derivative_projection(implicit, order, monkeypatch):
    """Retain maps across h/value changes, revalidate after parameter rebuilds."""
    import VeraGridEngine.Simulations.Rms.jacobian_assembler as assembly
    problem = PreparedMultilinearProblem(implicit, order)
    solver = BackEulerImplicitIntegration(problem, 0., .1, .01, 12)
    solver._timings = dict(jacobian_blocks_time=0.)
    original = assembly._csc_pattern_is_canonical
    checks = []

    def checked(*args):
        checks.append(1)
        return original(*args)

    monkeypatch.setattr(assembly, '_csc_pattern_is_canonical', checked)
    chain_object = None
    for iteration, h in enumerate((.07, .03, .03, .02)):
        if iteration == 3:
            problem._constant_params[0] = 1.2
        x = np.array([.8, .7 if iteration % 2 == 0 else 0.])
        dx = np.arange(1, order + 1, dtype=float) * .2
        count_before = len(checks)
        actual = solver._jacobian_implicit(x, dx, h).toarray()
        chain = solver._jacobian_assembler._derivative_chain_cache[0]
        if chain_object is None:
            chain_object = chain
        assert chain is chain_object
        np.testing.assert_allclose(chain.toarray(),
                                   np.column_stack((h ** (-np.arange(1, order + 1, dtype=float)),
                                                    np.zeros(order))))
        if iteration in (1, 2):
            assert len(checks) == count_before
        else:
            assert len(checks) > count_before
        j11, j12, j13, j21, j22, j23 = problem.evaluate_jacobian_partials(x, dx)
        projected = sparse.bmat([[j11, j12], [j21, j22]], format='csc')
        projected = projected + sparse.vstack((j13, j23), format='csc') @ chain
        expected = projected.toarray()
        if not implicit:
            expected[0] *= -h
            expected[0, 0] += 1.
        np.testing.assert_allclose(actual, expected)


def test_derivative_chain_cache_uses_solver_coefficients():
    """Reuse arbitrary coefficients and rebuild reordered derivative mappings."""
    from VeraGridEngine.Simulations.Rms.jacobian_assembler import JacobianAssembler
    assembler = JacobianAssembler()
    bases = np.array([2, 0, 2])
    coefficients = np.array([3., 5., 7.])
    chain = assembler.get_derivative_chain(bases, coefficients, 3)
    np.testing.assert_array_equal(chain.toarray(), [[0., 0., 3.], [5., 0., 0.], [0., 0., 7.]])
    coefficients[:] = [11., 13., 17.]
    assert assembler.get_derivative_chain(bases, coefficients, 3) is chain
    np.testing.assert_array_equal(chain.toarray(), [[0., 0., 11.], [13., 0., 0.], [0., 0., 17.]])
    bases[:] = [0, 2, 0]
    changed = assembler.get_derivative_chain(bases, coefficients, 3)
    assert changed is not chain
    np.testing.assert_array_equal(changed.toarray(), [[11., 0., 0.], [0., 0., 13.], [17., 0., 0.]])
    resized = assembler.get_derivative_chain(bases, coefficients, 4)
    assert resized is not changed
    assert resized.shape == (3, 4)
