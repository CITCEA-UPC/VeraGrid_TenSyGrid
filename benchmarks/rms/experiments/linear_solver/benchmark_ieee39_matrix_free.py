"""Benchmark S/Phi Jacobian products with reused LU on a disturbed IEEE 39 grid."""
import copy
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numba import njit
from scipy.sparse import csc_matrix, vstack
from scipy.sparse.linalg import LinearOperator, aslinearoperator, gmres, splu
from threadpoolctl import threadpool_limits

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import RESULTS_DIR

from benchmark_complete_grid import RmsEvent, RmsEventsGroup, prepare, vge
from experiments.rhs.experimental_native_ml import ExperimentalRefreshMl
from VeraGridEngine.Simulations.Rms.numerical import back_euler_fx as integrator
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import _update_multilinear_jacobian

direct_solve = integrator.solve_rms_newton_correction
empty_indices = np.empty(0, dtype=np.intp)
empty_values = np.empty(0)


@njit
def apply_monomial_partials(indptr, indices, partials, direction, output):
    for term in range(len(output)):
        value = 0.0
        for factor in range(indptr[term], indptr[term + 1]):
            value += partials[factor] * direction[indices[factor]]
        output[term] = value


class MatrixFreeIntegrator(integrator.BackEulerImplicitIntegration):
    """Use current products and refresh the preconditioner when reuse fails."""

    def __init__(self, *args, assemble_products=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.assemble_products = assemble_products
        self.lu = None
        self.corrections = self.factorizations = self.iterations = self.fallbacks = 0
        self.factorization_s = 0.0
        self.max_product_error = 0.0

    def _jacobian_implicit(self, x, dx, h):
        self.point = (x, dx, h)
        if self.assemble_products:
            return aslinearoperator(super()._jacobian_implicit(x, dx, h))
        p = self.problem
        basis = p._prepare_runtime_basis(x, dx)
        structure, phi = p.S, p.Phi
        count, ns = x.size, p.get_states_number()
        bases = p.get_diff_var_base_indices()
        scales = h ** (-p.get_diff_var_orders().astype(float))
        partials = np.empty(structure.nnz)
        _update_multilinear_jacobian(
            structure.data, structure.indices, structure.indptr, basis,
            empty_indices, empty_indices, empty_values, partials, empty_values)
        direction = np.empty(basis.size)
        monomials = np.empty(structure.shape[1])

        def matvec(v):
            direction[:count] = v
            direction[count:] = v[bases] * scales
            apply_monomial_partials(structure.indptr, structure.indices, partials, direction, monomials)
            result = phi @ monomials
            result[:ns] = v[:ns] - h * result[:ns]
            return result

        return LinearOperator((phi.shape[0], count), matvec=matvec, dtype=float)

    def solve(self, jacobian, residual, reference_column, sparse_solver_backend_provider=None):
        self.corrections += 1
        rows, cols = jacobian.shape
        append_gauge = rows + 1 == cols and reference_column is not None
        if not append_gauge and rows != cols:
            raise ValueError('Experiment requires a square or reference-augmented system')
        rhs = np.r_[-residual, 0.] if append_gauge else -residual

        def product(v):
            value = jacobian @ v
            return np.r_[value, v[reference_column]] if append_gauge else value

        if self.lu is not None:
            operator = LinearOperator((cols, cols), matvec=product, dtype=float)
            # Right preconditioning makes GMRES minimize the original linear residual.
            preconditioned = LinearOperator(operator.shape, matvec=lambda v: product(self.lu.solve(v)), dtype=float)

            def count_iteration(_):
                self.iterations += 1

            z, info = gmres(preconditioned, rhs, rtol=1e-9, atol=1e-12, restart=8,
                            maxiter=1, callback=count_iteration, callback_type='pr_norm')
            correction = self.lu.solve(z)
            if info == 0 and np.linalg.norm(product(correction) - rhs) <= max(1e-12, 1e-9*np.linalg.norm(rhs)):
                return correction

        start = perf_counter()
        assembled = jacobian.A if self.assemble_products else super()._jacobian_implicit(*self.point)
        if append_gauge:
            gauge = csc_matrix(([1.], ([0], [reference_column])), shape=(1, cols))
            assembled = vstack((assembled, gauge), format='csc')
        probe = np.sin(np.arange(cols, dtype=float))
        np.testing.assert_allclose(product(probe), assembled @ probe, rtol=1e-9, atol=1e-8)
        self.max_product_error = max(self.max_product_error, np.max(np.abs(product(probe) - assembled @ probe)))
        self.factorizations += 1
        try:
            self.lu = splu(assembled)
            correction = self.lu.solve(rhs)
            if np.linalg.norm(assembled @ correction - rhs) <= max(1e-12, 1e-9*np.linalg.norm(rhs)):
                return correction
        except RuntimeError:
            self.lu = None
        finally:
            self.factorization_s += perf_counter() - start
        self.fallbacks += 1
        return direct_solve(super()._jacobian_implicit(*self.point), residual, reference_column)


def main():
    with threadpool_limits(limits=1):
        grid, pf, _ = prepare('IEEE39.gridcal')
        options = vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear, tolerance=1e-8, max_iter=40)
        options.use_noise = False
        seed = ExperimentalRefreshMl(grid=copy.deepcopy(grid), options=options, pf_results=pf)
        parameter, value = next((p, v) for p, v in zip(seed._variable_parameters, seed._variable_parameters_values)
                                if p.name == 'Pl0' and v != 0.)
        load = next(d for d in grid.loads if any(v.uid == parameter.uid for b in d.rms_model.get_all_blocks() for v in b.event_dict))
        grid.add_rms_event(RmsEvent(device=load, parameter=parameter, time=.05, value=value*1.01,
                                   group=RmsEventsGroup('IEEE39 load step')))
        runs = []
        for repeat in range(4):
            metrics, trajectories = {}, {}
            variants = ('direct', 'assembled_gmres', 'matrix_free')
            offset = repeat % len(variants)
            for name in variants[offset:] + variants[:offset]:
                p = ExperimentalRefreshMl(grid=copy.deepcopy(grid), options=options, pf_results=pf)
                iterative = name != 'direct'
                if iterative:
                    solver = MatrixFreeIntegrator(p, 0., .5, .001, 40, tolerance=1e-8,
                                                  assemble_products=name == 'assembled_gmres')
                else:
                    solver = integrator.BackEulerImplicitIntegration(p, 0., .5, .001, 40, tolerance=1e-8)
                count = 0

                def counted_direct(*args, **kwargs):
                    nonlocal count
                    count += 1
                    return direct_solve(*args, **kwargs)

                solve = solver.solve if iterative else counted_direct
                with patch.object(integrator, 'solve_rms_newton_correction', solve):
                    start = perf_counter()
                    t, y, initialized, converged = solver.simulate()
                    elapsed = perf_counter() - start
                assert initialized and converged and len(t) == 501 and np.all(np.isfinite(y))
                trajectories[name] = (t, y)
                timers = solver._timings
                metrics[name] = dict(total_s=elapsed, rhs_s=timers['rhs_time'],
                                     jacobian_and_solve_s=timers['jacobian_time'] + timers['linear_solver_time'],
                                     corrections=solver.corrections if iterative else count,
                                     factorizations=solver.factorizations + solver.fallbacks if iterative else count)
                if iterative:
                    metrics[name].update(krylov_iterations=solver.iterations, direct_fallbacks=solver.fallbacks,
                                         refresh_s=solver.factorization_s, max_product_error=solver.max_product_error)
            ta, ya = trajectories['direct']
            errors = {}
            for name in variants[1:]:
                tb, yb = trajectories[name]
                np.testing.assert_array_equal(ta, tb)
                np.testing.assert_allclose(ya, yb, atol=1e-7, rtol=1e-7)
                errors[name] = float(np.max(np.abs(ya-yb)))
            assert np.max(np.abs(ya - ya[0])) > 1e-6
            runs.append(dict(metrics=metrics, max_trajectory_error=errors))
            print(runs[-1], flush=True)
        medians = {name: {k: median(run['metrics'][name][k] for run in runs[1:]) for k in metrics[name]}
                   for name in variants}
        output = RESULTS_DIR / 'complete_IEEE39_matrix_free_control_results.json'
        output.write_text(json.dumps(dict(runs=runs, medians=medians), indent=2) + '\n')


if __name__ == '__main__':
    main()
