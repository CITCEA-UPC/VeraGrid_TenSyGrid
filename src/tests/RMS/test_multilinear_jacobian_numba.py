"""Check compiled monomial derivatives against independent product differentiation."""
import numpy as np
import pytest
from scipy import sparse
from VeraGridEngine.Utils.Symbolic.symbolic import Var, Const
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import (
    RmsProblemMultilinear, _multilinear_jacobian_csc_numba,
)


@pytest.mark.parametrize('zero_fraction', [0., .2, 1.])
@pytest.mark.parametrize('index_dtype', [np.int32, np.int64])
def test_compiled_monomial_derivatives_preserve_zero_factors(zero_fraction, index_dtype):
    rng = np.random.default_rng(8)
    coefficients = rng.choice([-1., 0., 0., 0., 1.], size=(20, 30))
    coefficients[:, 0] = 0.  # A constant monomial has no derivatives.
    matrix = sparse.csc_matrix(coefficients)
    matrix.indices = matrix.indices.astype(index_dtype)
    matrix.indptr = matrix.indptr.astype(index_dtype)
    values = rng.normal(size=20)
    values[rng.random(20) < zero_fraction] = 0.
    expected = np.zeros((20, 30))
    for column in range(30):
        active = np.flatnonzero(coefficients[:, column])
        for row in active:
            # Differentiate a product by multiplying all other factors, without division.
            product = coefficients[row, column]
            for other in active:
                if other != row:
                    coefficient = coefficients[other, column]
                    product *= coefficient * values[other] + 1 - abs(coefficient)
            expected[row, column] = product
    actual = RmsProblemMultilinear._compute_jacobian_sparse_from_S(matrix, values)
    np.testing.assert_allclose(actual.toarray(), expected, atol=1e-14)
    assert _multilinear_jacobian_csc_numba.nopython_signatures


@pytest.mark.parametrize('values,expected', [
    ([5e-13, 2.], [2., 5e-13]),
    ([5e-13, 3e-13], [0., 0.]),
])
def test_compiled_kernel_keeps_existing_near_zero_factor_rule(values, expected):
    matrix = sparse.csc_matrix([[1.], [1.]])
    actual = RmsProblemMultilinear._compute_jacobian_sparse_from_S(matrix, np.array(values))
    np.testing.assert_array_equal(actual.toarray().ravel(), np.array(expected))


@pytest.mark.parametrize("power", list((False, True)))
def test_nonmultilinear_square_is_rejected(power: bool) -> None:
    """Squares must be lifted, never silently reduced to a linear factor.

    :param power: Whether the square is represented as a power or product.
    """
    variable: Var = Var("voltage")
    factors: list = list((variable ** Const(2),)) if power else list((variable, variable))
    problem: RmsProblemMultilinear = RmsProblemMultilinear.__new__(RmsProblemMultilinear)
    with pytest.raises(ValueError, match="Repeated factor|Non-affine factor"):
        problem._term_to_monomial(factors, 1.0, {variable.uid: 0}, dict())


@pytest.mark.parametrize('zero_fraction', [0., .2, 1.])
@pytest.mark.parametrize('index_dtype', [np.int32, np.int64])
def test_direct_jacobian_plan_matches_sparse_product(zero_fraction, index_dtype):
    """Check reused scatter plans against the original S/Phi product at changing inputs."""
    from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import MultilinearJacobianPlan
    rng = np.random.default_rng(27)
    factors = rng.choice([-1., -.4, 0., 0., .3, 1.], size=(12, 20))
    factors[:, 0] = 0.
    S = sparse.csc_matrix(factors)
    S.indices = S.indices.astype(index_dtype)
    S.indptr = S.indptr.astype(index_dtype)
    Phi = sparse.random(8, 20, density=.3, random_state=rng, format='csr')
    plan = MultilinearJacobianPlan(S, Phi)
    original_data = plan.jacobian.data
    original_indices = plan.jacobian.indices.copy()
    for _ in range(5):
        values = rng.normal(size=12)
        values[rng.random(12) < zero_fraction] = 0.
        expected = Phi @ RmsProblemMultilinear._compute_jacobian_sparse_from_S(S, values).T
        actual = plan.update(S, values)
        np.testing.assert_allclose(actual.toarray(), expected.toarray(), atol=1e-14)
        assert actual.data is original_data
        np.testing.assert_array_equal(actual.indices, original_indices)


def test_direct_plan_retains_cancelled_entries_and_near_zero_rules():
    """Cancellations and near-zero factors must not invalidate the compiled layout."""
    from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import MultilinearJacobianPlan
    S = sparse.csc_matrix([[1., 1., 1.], [1., 1., 0.]])
    Phi = sparse.csr_matrix([[1., -1., 0.], [1., 0., 2.]])
    plan = MultilinearJacobianPlan(S, Phi)
    for values in ([5e-13, 2.], [5e-13, 3e-13], [0., 0.], [2., 3.]):
        values = np.array(values)
        expected = Phi @ RmsProblemMultilinear._compute_jacobian_sparse_from_S(S, values).T
        np.testing.assert_allclose(plan.update(S, values).toarray(), expected.toarray(), atol=1e-14)
    assert plan.jacobian.nnz == 4  # Includes both structurally present cancelled entries.


def test_descriptor_plan_sums_shared_destinations_and_pads():
    """Projection may sum multiple derivative columns and cancel the state identity."""
    from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import MultilinearDescriptorPlan
    jacobian = sparse.csc_matrix([[2., 1., 3.], [4., 5., 6.], [7., 8., 9.]])
    plan = MultilinearDescriptorPlan(jacobian, [0], [(1, 0), (2, 0)], 1)
    for scale in (1., 0., -2.):
        jacobian.data *= scale
        plan.update(jacobian)
        expected_a = np.zeros((3, 3))
        expected_a[:, 0] = jacobian.toarray()[:, 0]
        expected_e = np.zeros((3, 3))
        expected_e[:, 0] = jacobian.toarray()[:, 1:].sum(axis=1)
        expected_e[0, 0] -= 1.
        np.testing.assert_array_equal(plan.A.toarray(), expected_a)
        np.testing.assert_array_equal(plan.E.toarray(), expected_e)
