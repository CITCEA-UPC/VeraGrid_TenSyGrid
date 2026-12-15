"""The RMS dashboard should explain unsupported saved model coordinates."""

import pytest
import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment
import VeraGridEngine.api as vge
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import RmsProblemMultilinear

from TensyGridEngine.small_signal_analysis_main import (
    load_grid,
    set_models,
    validate_phasor_rms_models,
    run_small_signal_analysis,
)


def test_stamp_grid_reports_polar_rms_model_mismatch():
    grid = load_grid("ieee9_stamp_gfor_gfol.veragrid")
    set_models(grid)

    with pytest.raises(ValueError, match="requires phasor RMS bus models with Vr and Vi") as error:
        validate_phasor_rms_models(grid)
    assert "Select EMT Floquet" in str(error.value)


def test_generated_phasor_rms_models_are_accepted():
    grid = load_grid("IEEE 9 Bus.gridcal")
    set_models(grid)
    validate_phasor_rms_models(grid)


def test_saved_stamp_phasor_rms_grid_rejects_nonmultilinear_equations():
    grid = load_grid("ieee9_stamp_gfor_gfol_phasor_rms.veragrid")
    set_models(grid)
    assert sum(len(line.rms_model.state_vars) for line in grid.lines) == 12
    assert sum(len(load.rms_model.state_vars) for load in grid.loads) == 18
    assert {gen.name: len(gen.rms_model.state_vars) for gen in grid.generators} == {
        "STAMP SG1": 17,
        "STAMP GFOR1": 21,
        "STAMP GFOL2": 20,
    }

    # Rectangular bus interfaces alone do not make a saved model multilinear.
    # A cosine of algebraic bus angle must not be silently dropped/linearized.
    with pytest.raises(ValueError, match="Non-affine factor.*cos"):
        run_small_signal_analysis(grid)


def test_saved_christoph_model_has_exact_multilinear_small_signal_matrices() -> None:
    """Repair legacy voltage squares and compare both exact linearizations."""
    grid = load_grid("IEEE_9_Christoph.gridcal")
    set_models(grid)
    power_flow = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-5))
    assert power_flow.converged
    options = vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear)
    problem = RmsProblemMultilinear(grid=grid, options=options, pf_results=power_flow)
    initial = problem.get_x0()
    derivatives = problem.get_dx0()

    # Compare evaluators on exactly the same assembled equations and ordering.
    descriptor, static = problem.get_small_signal_matrices(initial, derivatives)
    symbolic_descriptor = RmsProblemPhasor.get_E_matrix(problem, initial, derivatives)
    symbolic_static = RmsProblemPhasor.get_static_state_matrix(problem, initial, derivatives)
    np.testing.assert_allclose(descriptor.toarray(), symbolic_descriptor.toarray(), atol=1e-12)
    np.testing.assert_allclose(static.toarray(), symbolic_static.toarray(), atol=1e-10)

    # Full equation values must agree too, including the new equality constraints.
    basis = np.r_[initial, derivatives]
    exact = problem.exact_residual_from_s_phi(basis)
    compiled = problem.rhs_algebraic(initial, derivatives)
    np.testing.assert_allclose(exact, compiled, atol=1e-10)

    multilinear_modes = linalg.eigvals(static.toarray(), -descriptor.toarray())
    symbolic_modes = linalg.eigvals(symbolic_static.toarray(), -symbolic_descriptor.toarray())
    multilinear_modes = multilinear_modes[np.isfinite(multilinear_modes)]
    symbolic_modes = symbolic_modes[np.isfinite(symbolic_modes)]
    assert multilinear_modes.size == symbolic_modes.size
    rows, cols = linear_sum_assignment(np.abs(multilinear_modes[:, None] - symbolic_modes[None, :]))
    np.testing.assert_allclose(multilinear_modes[rows], symbolic_modes[cols], rtol=1e-7, atol=1e-7)
