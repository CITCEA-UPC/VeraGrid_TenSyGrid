"""Explicit Euler simulation and exported next-state maps agree."""

import numpy as np
import pytest
from scipy import sparse
from scipy.io import loadmat

from TensyGridEngine.emt.emt_explicit_converter_demo.utils.simulation_data import save_case_data
from VeraGridEngine.Devices.Dynamic.var_factory import VarFactory
from VeraGridEngine.Simulations.EMT.emt_options import EmtOptions
from VeraGridEngine.Simulations.EMT.problems.emt_model_problem import EmtModelProblem
from VeraGridEngine.Simulations.EMT.solvers.explicit_euler import discretize_mti, evaluate_monomials
from VeraGridEngine.Utils.Symbolic.block import Block
from VeraGridEngine.Utils.Symbolic.symbolic import Const, Var, rand
from VeraGridEngine.enumerations import EmtSolverTypes


@pytest.mark.parametrize("random_input", [False, True])
def test_euler_simulation_and_matlab_export(tmp_path, random_input):
    """Replay an input-driven bilinear ODE from its saved discrete matrices."""
    factory = VarFactory()
    x = factory.add_var("x")
    dx = factory.add_diff_var("dx", base_var=x)
    u = factory.add_var("u")
    time = Var("time")
    block = Block(name="bilinear", state_vars=[x], diff_vars=[dx],
                  state_eqs=[-x + x * u + Const(2)], algebraic_vars=[],
                  algebraic_eqs=[], in_vars=[u], out_vars=[], init_eqs={x: Const(1)})
    options = EmtOptions(explicit=True, solver_type=EmtSolverTypes.ExplicitEuler,
                         time_step=0.01, simulation_time=0.1)
    problem = EmtModelProblem(block, inputs={u: rand(time) if random_input else time}, options=options, glob_time=time)
    S, Phi = problem.build_multilinear_matrices_fast()
    result = problem.simulate()
    assert result.initialized and result.converged
    assert len(result.time) == 11
    save_case_data(tmp_path, S=S, Phi=Phi, time=result.time, states=result.values,
                   state_names=["x"], inputs=result.input_values, input_names=["u"],
                   basis_names=["x", "u"])
    saved_S = loadmat(tmp_path / "S.mat")["S"].tocsc()
    saved_Phi = loadmat(tmp_path / "Phi.mat")["Phi"]
    assert loadmat(tmp_path / "Phi.mat")["sample_time"].item() == 0.01
    for k in range(len(result.time) - 1):
        expected = result.values[k] + 0.01 * (-result.values[k] + result.values[k] * result.input_values[k, 0] + 2)
        replay = saved_Phi @ evaluate_monomials(
            np.r_[result.values[k], result.input_values[k]], saved_S.indices, saved_S.indptr)
        np.testing.assert_allclose(result.values[k + 1], expected, rtol=1e-14)
        np.testing.assert_allclose(replay, result.values[k + 1], rtol=1e-14)
    # Discretization must leave the caller's continuous coefficients intact.
    assert Phi.shape[1] + 1 == saved_Phi.shape[1]


@pytest.mark.parametrize("h", [0, -1, np.nan, np.inf])
def test_discretization_rejects_invalid_period(h):
    """Reject periods that cannot define a discrete-time map."""
    with pytest.raises(ValueError):
        discretize_mti(sparse.eye(1, format="csc"), sparse.eye(1, format="csr"), h)
