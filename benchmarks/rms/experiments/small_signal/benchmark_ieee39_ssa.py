"""Compare full-descriptor dense SSA on matching IEEE 39 RMS models."""
import copy
import json
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import eigvals
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import RESULTS_DIR

from benchmark_complete_grid import RmsProblemPhasorNumba, prepare, vge
from experiments.rhs.experimental_native_ml import ExperimentalRefreshMl


def main():
    backends = {
        'phasor_numba': RmsProblemPhasorNumba,
        'ml_refresh': ExperimentalRefreshMl,
    }
    results = {'runs': []}
    with threadpool_limits(limits=1):
        start = perf_counter()
        grid, pf, _ = prepare('IEEE39.gridcal')
        results['shared_grid_and_power_flow_s'] = perf_counter() - start
        for repeat in range(4):
            timings, matrices, modes, problems = {}, {}, {}, {}
            order = list(backends)
            if repeat % 2:
                order.reverse()
            for name in order:
                owned = copy.deepcopy(grid)
                options = vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear,
                                         tolerance=1e-8, max_iter=40)
                if hasattr(options, 'use_noise'):
                    options.use_noise = False
                start = perf_counter()
                p = backends[name](grid=owned, options=options, pf_results=pf)
                x = p.get_x0()
                dx = np.zeros_like(p.get_dx0())
                construction = perf_counter() - start
                start = perf_counter()
                e, a = p.get_small_signal_matrices(x, dx)
                first_descriptor = perf_counter() - start
                start = perf_counter()
                e, a = e.toarray(), a.toarray()
                dense_conversion = perf_counter() - start
                start = perf_counter()
                eigenvalues = eigvals(a, -e)
                solve = perf_counter() - start
                samples = []
                point = x.copy()
                for k in range(20):
                    point[0] = x[0] + (k + 1) * 1e-8
                    start = perf_counter()
                    p.get_small_signal_matrices(point, dx)
                    samples.append(perf_counter() - start)
                timings[name] = dict(construction_s=construction,
                                     first_descriptor_s=first_descriptor,
                                     warm_descriptor_s=median(samples),
                                     dense_conversion_s=dense_conversion,
                                     eigensolve_s=solve,
                                     total_s=construction + first_descriptor + dense_conversion + solve)
                matrices[name] = (e, a)
                modes[name] = eigenvalues[np.isfinite(eigenvalues)]
                problems[name] = p
            phasor = problems['phasor_numba']
            ml = problems['ml_refresh']
            assert phasor._uid2idx_vars == ml._uid2idx_vars
            assert [v.uid for v in phasor._diff_vars] == [v.uid for v in ml._diff_vars]
            np.testing.assert_array_equal(phasor.get_x0(), ml.get_x0())
            errors = []
            for left, right in zip(matrices['phasor_numba'], matrices['ml_refresh']):
                np.testing.assert_allclose(left, right, atol=1e-9, rtol=1e-9)
                errors.append(float(np.max(np.abs(left - right))))
            left, right = modes['phasor_numba'], modes['ml_refresh']
            assert len(left) == len(right)
            rows, cols = linear_sum_assignment(np.abs(left[:, None] - right[None, :]))
            np.testing.assert_allclose(left[rows], right[cols], atol=1e-5, rtol=1e-6)
            run = dict(warmup=repeat == 0, timings=timings, variables=ml.get_all_vars_number(),
                       finite_modes=len(left), E_error=errors[0], A_error=errors[1],
                       finite_mode_error=float(np.max(np.abs(left[rows] - right[cols]))))
            results['runs'].append(run)
            print(json.dumps(run), flush=True)
    results['medians'] = {
        name: {key: median(run['timings'][name][key] for run in results['runs'][1:])
               for key in results['runs'][1]['timings'][name]}
        for name in backends
    }
    output = RESULTS_DIR / 'complete_IEEE39_matched_ssa_results.json'
    output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
