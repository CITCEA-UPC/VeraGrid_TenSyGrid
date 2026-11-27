"""Real equation inputs, rather than state bookkeeping, define the dx vector."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg, sparse

import VeraGridEngine.api as gce
from VeraGridEngine.Devices.multi_circuit import MultiCircuit
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import RmsProblemMultilinear
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
from VeraGridEngine.Utils.Symbolic.block import Block
from VeraGridEngine.Utils.Symbolic.symbolic import Var, Const
from VeraGridEngine.Utils.Symbolic.templates_common_functions import set_rms_model
from VeraGridEngine.enumerations import RmsProblemTypes, VarPowerFlowReferenceType as Ref


def build_problem(problem_class: type[RmsProblemPhasor], order: int, forced: bool = False) -> tuple[RmsProblemPhasor, Var]:
    """Build a voltage source with xdot=-x, optionally reading a real derivative.

    :param problem_class: Symbolic or multilinear phasor implementation.
    :param order: -1 has no metadata, 0 has unused metadata, 1/2 read dx/d2x.
    :param forced: Start at rest and apply a unit forcing event after the first step.
    :return: Compiled problem and its explicit state.
    """
    grid: MultiCircuit = MultiCircuit(Sbase=100.)
    source = gce.Bus(name='source', Vnom=110., is_slack=True)
    target = gce.Bus(name='target', Vnom=110.)
    grid.add_bus(source)
    grid.add_bus(target)
    for bus in grid.buses:
        gce.initialize_bus_phasor_rms(bus, grid.var_factory)
    line = gce.Line(name='line', bus_from=source, bus_to=target, r=.01, x=.1)
    grid.add_line(line)
    set_rms_model(line, gce.get_line_phasor_rms_template(grid.var_factory).block, grid.var_factory)
    state: Var = grid.var_factory.add_var('x')
    declared: list[Var] = list()
    rhs = -state
    if order >= 0:
        derivative: Var = grid.var_factory.add_diff_var('dx', base_var=state)
        if order == 2:
            derivative = grid.var_factory.add_diff_var('d2x', base_var=derivative)
        else:
            pass
        declared.append(derivative)
        if order > 0:
            rhs = rhs + Const(.5) * derivative
        else:
            pass
    else:
        pass
    forcing: Var = grid.var_factory.add_var('forcing')
    if forced:
        rhs = rhs + forcing
    else:
        pass
    vr, vi = source.rms_model.out_vars[:2]
    ir, ii, active, reactive = [grid.var_factory.add_var(name) for name in ('Ir', 'Ii', 'P', 'Q')]
    model: Block = Block(name='source_model', state_vars=[state], state_eqs=[rhs],
        diff_vars=declared, algebraic_vars=[ir, ii, active, reactive],
        algebraic_eqs=[vr-Const(1.), vi, active-vr*ir-vi*ii, reactive-vi*ir+vr*ii],
        in_vars=[vr, vi], out_vars=[ir, ii], init_eqs={state: Const(0. if forced else 1.)}, event_dict={forcing: Const(0.)} if forced else dict(),
        external_mapping={Ref.Vr: vr, Ref.Vi: vi, Ref.Ir: ir, Ref.Ii: ii, Ref.P: active, Ref.Q: reactive})
    generator = gce.Generator(name='source', P=0., vset=1.)
    grid.add_generator(bus=source, api_obj=generator)
    generator.rms_model = model
    if forced:
        grid.add_rms_event(gce.RmsEvent(device=generator, parameter=forcing, time=.02, value=1.))
    else:
        pass
    pf = gce.power_flow(grid, gce.PowerFlowOptions(tolerance=1e-10))
    assert pf.converged
    options = gce.RmsOptions(problem_type=RmsProblemTypes.Multilinear, tolerance=1e-9,
                             max_iter=30)
    if hasattr(options, "use_noise"):
        options.use_noise = False
    problem = problem_class(grid=grid, options=options, pf_results=pf)
    return problem, state


@pytest.mark.parametrize('problem_class', (RmsProblemPhasor, RmsProblemMultilinear))
@pytest.mark.parametrize('order', (-1, 0, 1, 2))
def test_only_real_derivative_inputs_are_registered(problem_class: type[RmsProblemPhasor], order: int) -> None:
    """Keep actual dx/d2x inputs and needed chains, dropping unused declarations.

    :param problem_class: Phasor implementation under test.
    :param order: Derivative case configured by the fixture.
    """
    problem, state = build_problem(problem_class, order)
    expected: int = max(order, 0)
    assert problem.get_states_number() == 1
    assert problem.get_diff_var_number() == expected
    assert problem.get_dx0().size == expected
    if order == -1:
        assert state.diff_var is None
    else:
        pass
    x = problem.get_x0()
    values = np.arange(1., expected+1.)
    rhs = problem.rhs_state(x, values)
    np.testing.assert_allclose(rhs, [-1. + (.5*expected if order > 0 else 0.)])
    if order > 0:
        np.testing.assert_array_equal(problem.get_diff_var_orders(), np.arange(1, order+1))
        partials = problem.evaluate_jacobian_partials(x, values)
        expected_partial = np.zeros((1, order))
        expected_partial[0, -1] = .5
        np.testing.assert_allclose(partials[2].toarray(), expected_partial)
    else:
        pass


@pytest.mark.parametrize('problem_class', (RmsProblemPhasor, RmsProblemMultilinear))
@pytest.mark.parametrize('order,rate', ((0, 1.), (1, 2.)))
def test_registration_preserves_ssa_and_backward_euler(problem_class: type[RmsProblemPhasor], order: int, rate: float) -> None:
    """Validate poles and trajectories for xdot=-x and xdot=-x+0.5*xdot.

    :param problem_class: Phasor implementation under test.
    :param order: Whether the equation reads the actual derivative.
    :param rate: Analytic decay rate after eliminating any derivative input.
    """
    problem, state = build_problem(problem_class, order, forced=order > 0)
    x, dx = problem.get_x0(), problem.get_dx0()
    descriptor, static = problem.get_small_signal_matrices(x, dx)
    descriptor = sparse.csc_matrix(descriptor).toarray()
    static = sparse.csc_matrix(static).toarray()
    modes = linalg.eigvals(static, -descriptor)
    np.testing.assert_allclose(modes[np.isfinite(modes)], [-rate], atol=1e-8)
    solver = BackEulerImplicitIntegration(problem=problem, t0=0., t_end=.05, h=.01,
        max_iter=20, tolerance=1e-9)
    times, values, initialized, converged = solver.simulate()
    assert initialized and converged
    if order > 0:
        expected = np.zeros(times.size)
        for index in range(1, times.size):
            forcing_value: float = 1. if times[index] > .02 + 1e-12 else 0.
            expected[index] = (expected[index-1] + .01*rate*forcing_value)/(1.+.01*rate)
    else:
        expected = (1./(1.+.01*rate))**np.arange(times.size)
    np.testing.assert_allclose(values[:, problem.get_var_idx(state)], expected, rtol=1e-8, atol=1e-9)
