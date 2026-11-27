"""Compare rebuilt and cached ML E/A assembly on IEEE 9 with derivative inputs."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
import VeraGridEngine.api as vge
from TensyGridEngine.small_signal_analysis_main import load_grid, set_models


def rebuilt_matrices(problem, x):
    """Reference: rebuild projection and identity using the same optimized Jacobian."""
    problem.evaluate_jacobian_partials(x, np.zeros(problem.get_diff_var_number()))
    full = problem._ml_runtime_jacobian.copy()
    columns = sorted(problem._ml_idx_vars)
    static = full[:, columns].tocsc()
    rows, destinations = [], []
    for derivative in problem._diff_vars:
        if derivative.base_var is None:
            continue
        destination = problem._uid2idx_vars.get(derivative.base_var.uid)
        source = problem._ml_uid_to_basis_idx.get(derivative.uid)
        if destination is not None and destination < len(columns) and source is not None:
            rows.append(source)
            destinations.append(destination)
    projection = sparse.csc_matrix((np.ones(len(rows)), (rows, destinations)),
                                   shape=(full.shape[1], len(columns)))
    n_states = problem.get_states_number()
    identity = sparse.csc_matrix((np.ones(n_states), (np.arange(n_states), np.arange(n_states))),
                                  shape=static.shape)
    return (full @ projection).tocsc() - identity, static


def main():
    with threadpool_limits(limits=1, user_api='blas'):
        grid = load_grid('IEEE_9_Christoph.gridcal')
        set_models(grid)
        pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-8))
        assert pf.converged
        problem = vge.RmsProblemMultilinear(
            grid=grid, options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear,
                                              tolerance=1e-8), pf_results=pf, ssa_only=True)
        assert problem.get_diff_var_number() > 0
        x0 = problem.get_x0()
        dx = np.zeros(problem.get_diff_var_number())
        functions = {'rebuilt': lambda x: rebuilt_matrices(problem, x),
                     'cached': lambda x: problem.get_small_signal_matrices(x, dx)}
        for function in functions.values():
            function(x0)
        samples = {name: [] for name in functions}
        errors = []
        rng = np.random.default_rng(27)
        for repeat in range(51):
            x = x0 + 1e-6 * rng.normal(size=x0.size)
            outputs = {}
            for name in (list(functions) if repeat % 2 else list(reversed(functions))):
                # Both timed paths must evaluate the Jacobian at changed inputs.
                problem._ml_runtime_basis = None
                problem._ml_runtime_jacobian = None
                start = time.perf_counter()
                outputs[name] = functions[name](x)
                samples[name].append(time.perf_counter() - start)
            error = [float(abs(a-b).max()) for a, b in zip(outputs['rebuilt'], outputs['cached'])]
            assert max(error) < 1e-10
            errors.append(error)
        report = dict(case='IEEE 9 Christoph', variables=x0.size,
                      states=problem.get_states_number(), diff_vars=problem.get_diff_var_number(),
                      repetitions=51, warm=True, blas_threads=1, samples_s=samples,
                      median_ms={name: statistics.median(times)*1000 for name, times in samples.items()},
                      max_E_error=max(row[0] for row in errors), max_A_error=max(row[1] for row in errors))
        output = (RESULTS_DIR / 'descriptor_assembly_results.json')
        output.write_text(json.dumps(report, indent=2))
        print(json.dumps({key: value for key, value in report.items() if key != 'samples_s'}))


if __name__ == '__main__':
    main()
