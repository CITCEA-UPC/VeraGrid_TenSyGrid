"""Verify that auxiliary perturbations affect guesses only and permit real crossings."""
from pathlib import Path

import numpy as np
import pytest

from VeraGridEngine.Utils.Symbolic.symbolic import Var
from VeraGridEngine.Utils.NumericalMethods.ml_auxiliary_noise import MlAuxiliaryNoise
from demo_consortium.limiter_demo import run_uninterrupted


def test_noise_changes_only_auxiliaries_and_restarts_seed() -> None:
    """Preserve physical/history entries and reproduce the seeded guess sequence."""
    physical = Var('physical_algebraic_voltage')
    plus = Var('u_plus1_test_max')
    minus = Var('u_minus2_test_max')
    noise = MlAuxiliaryNoise([physical, plus, minus], {physical.uid: 2, plus.uid: 3, minus.uid: 4}, 1e-3, 17)
    accepted = np.array([1., 2., 3., 0., 0.])
    first = accepted.copy()
    noise.apply(first)
    np.testing.assert_array_equal(first[:3], accepted[:3])
    np.testing.assert_array_equal(accepted, [1., 2., 3., 0., 0.])
    assert np.any(first[3:] != 0.)
    second = accepted.copy()
    noise.apply(second)
    assert np.any(first[3:] != second[3:])
    noise.reset()
    repeated = accepted.copy()
    noise.apply(repeated)
    np.testing.assert_array_equal(first, repeated)


def test_zero_noise_preserves_the_original_guess() -> None:
    """Expose a true disabled mode for comparisons and non-ML workflows."""
    variable = Var('u_plus1_test')
    noise = MlAuxiliaryNoise([variable], {variable.uid: 0}, 0., 0)
    guess = np.array([0.])
    noise.apply(guess)
    np.testing.assert_array_equal(guess, [0.])
    assert noise.applications == 0


@pytest.mark.parametrize('scale', [-1., np.nan, np.inf])
def test_invalid_noise_is_rejected(scale: float) -> None:
    """Reject invalid scales rather than silently altering the random guess."""
    with pytest.raises(ValueError):
        MlAuxiliaryNoise([], {}, scale, 0)


def test_uninterrupted_ieee9_limiter_matches_hard_clip(tmp_path: Path) -> None:
    """Exercise upper/lower activation and release inside one network solve."""
    t, ml, summary, grid, command, limited = run_uninterrupted(tmp_path/'ml', False, 1e-3, 0)
    t_ref, ref, reference, _, _, ref_limited = run_uninterrupted(tmp_path/'reference', True, 0., 0)
    assert summary['valid'] and reference['valid']
    assert t[-1] == pytest.approx(1.6)
    np.testing.assert_allclose(t, t_ref, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(limited, np.clip(command, summary['lower'], summary['upper']), atol=1e-7, rtol=0.)
    assert summary['perturbed_steps'] == len(t)-1
    for key in ml:
        if key.endswith(':omega'):
            np.testing.assert_allclose(ml[key]*grid.fBase, ref[key]*grid.fBase, atol=1e-4, rtol=0.)


@pytest.mark.parametrize('enabled', [False, True])
def test_rms_use_noise_controls_solver(enabled: bool) -> None:
    """The public option controls noise even when a nonzero scale is supplied."""
    from types import SimpleNamespace
    from VeraGridEngine.Simulations.Rms.rms_options import RmsOptions
    from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration

    variable = Var('u_plus1_option_test')
    options = RmsOptions(use_noise=enabled)
    problem = SimpleNamespace(options=options, algebraic_vars=[variable],
                              uid2idx_vars={variable.uid: 0}, get_all_vars_number=lambda: 1)
    solver = BackEulerImplicitIntegration(problem, 0., .01, .01, 10)
    guess = np.zeros(1)
    solver.ml_auxiliary_noise.apply(guess)
    assert bool(guess[0] != 0.) == enabled
    assert solver.ml_auxiliary_noise.applications == int(enabled)
    assert 'use_noise' in options.registered_properties
