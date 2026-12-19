"""Fast mathematical regression tests for RMS low-rank pencil and EMT StructuralAD tape."""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from VeraGridEngine.Simulations.EMT.solvers import structural_ad_tape as ad_tape
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import (
    _solve_reduced_pencil_eigenproblem,
)


def test_rms_reduced_pencil_matches_dense_qz_eigenvalues_and_pf() -> None:
    """Coupled DAE pencil (r=4 differential, 6 algebraic -> N=10) matches dense QZ to machine precision."""
    rng = np.random.default_rng(42)
    r, m = 4, 6
    n = r + m
    A_dd = rng.standard_normal((r, r)) - 2.0 * np.eye(r)
    A_da = rng.standard_normal((r, m))
    A_ad = rng.standard_normal((m, r))
    A_aa = rng.standard_normal((m, m)) + 3.0 * np.eye(m)  # nonsingular algebraic block
    A_dense = np.block([[A_dd, A_da], [A_ad, A_aa]])
    E_raw_dense = np.zeros((n, n), dtype=float)
    E_raw_dense[:r, :r] = -np.diag([1.0, 2.5, 0.7, 1.8])

    # Dense QZ reference
    eig_ref, w_ref, v_ref = la.eig(A_dense, -E_raw_dense, left=True, right=True)
    finite = np.isfinite(eig_ref) & (np.abs(eig_ref) < 1e8)
    # Sort complex conjugate pairs cleanly without 1e-16 real-part tie-break flips
    _sort_key = lambda arr: np.array(sorted(arr, key=lambda z: (round(float(z.real), 8), round(float(z.imag), 8))))
    eig_ref_sorted = _sort_key(eig_ref[finite])

    # Reduced low-rank solver
    res = _solve_reduced_pencil_eigenproblem(
        sp.csc_matrix(A_dense), sp.csc_matrix(E_raw_dense)
    )
    assert res is not None
    eig_red, w_red, v_red = res
    eig_red_sorted = _sort_key(eig_red)

    assert len(eig_red_sorted) == r
    assert np.max(np.abs(eig_red_sorted - eig_ref_sorted)) < 1e-12

    # Check generalized participation factors match dense QZ for each mode
    for k in range(r):
        lam = eig_red[k]
        idx_ref = int(np.argmin(np.abs(eig_ref[finite] - lam)))
        v_r = v_red[:, k]
        w_r = w_red[:, k]
        pf_red = np.abs(v_r * (E_raw_dense.T @ w_r.conj()))
        pf_red /= np.sum(pf_red)

        v_q = v_ref[:, finite][:, idx_ref]
        w_q = w_ref[:, finite][:, idx_ref]
        pf_ref = np.abs(v_q * (E_raw_dense.T @ w_q.conj()))
        pf_ref /= np.sum(pf_ref)
        assert np.max(np.abs(pf_red - pf_ref)) < 1e-11


def test_rms_reduced_pencil_near_pole_shift_does_not_drop_finite_modes() -> None:
    """Copilot counterexample: a pole at sigma + 1e-14 must not discard ordinary finite modes."""
    A = sp.diags([0.37000000000001, 1.0, -2.5, 5.0], format="csc")
    E_raw = sp.diags([-1.0, -1.0, -1.0, 0.0], format="csc")
    res = _solve_reduced_pencil_eigenproblem(A, E_raw)
    assert res is not None
    eigs = np.sort(res[0].real)
    assert len(eigs) == 3
    assert np.allclose(eigs, [-2.5, 0.37000000000001, 1.0], atol=1e-10)


def test_rms_reduced_pencil_singular_algebraic_block_returns_none() -> None:
    """Singular algebraic row must return None (never silently perturb differential equations)."""
    A_sing = sp.diags([0.5, -2.0, 0.0], format="csc")
    E_sing = sp.diags([-1.0, -1.0, 0.0], format="csc")
    assert _solve_reduced_pencil_eigenproblem(A_sing, E_sing) is None


def test_emt_structural_ad_tape_heaviside_value_and_zero_tangent() -> None:
    """Verify _HEAVISIDE opcode is registered and evaluates exact step with zero partial derivative."""
    assert hasattr(ad_tape, "_HEAVISIDE")
    ops = np.array([ad_tape._STATE, ad_tape._HEAVISIDE], dtype=np.int32)
    left = np.array([0, 0], dtype=np.int32)
    right = np.array([-1, -1], dtype=np.int32)
    literals = np.array([0.0, 0.0], dtype=np.float64)
    params = np.zeros(1, dtype=np.float64)
    history = np.zeros(1, dtype=np.float64)
    d_history = np.zeros(1, dtype=np.float64)
    history2 = np.zeros(1, dtype=np.float64)

    for x_in, expected in [(2.5, 1.0), (1e-12, 1.0), (0.0, 0.0), (-3.0, 0.0)]:
        states = np.array([x_in], dtype=np.float64)
        values = np.zeros(2, dtype=np.float64)
        partial_left = np.full(2, 99.0, dtype=np.float64)
        partial_right = np.full(2, 99.0, dtype=np.float64)
        ad_tape._evaluate_values(
            ops, left, right, literals, states, params, history,
            d_history, history2, 1e-3, 0, values, partial_left, partial_right,
        )
        assert values[1] == expected
        assert partial_left[1] == 0.0
        assert partial_right[1] == 0.0
