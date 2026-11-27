
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import sys
import time
import json
import copy
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parents[3].parent / 'VeraGrid' / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
import VeraGridEngine.api as vge
from TensyGridEngine.small_signal_analysis_main import load_grid, set_models
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import run_dense_small_signal_stability

def dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)

def measure(fn, repeats=5):
    values = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        values.append(time.perf_counter() - start)
    return result, {'median_s': float(np.median(values)), 'min_s': min(values), 'samples_s': values}

def main():
    grid = load_grid()
    set_models(grid)
    pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-5))
    assert pf.converged
    results = {}
    matrices = {}
    eigenvalues = {}
    for name, cls, kind in [('phasor', vge.RmsProblemPhasor, vge.RmsProblemTypes.Multilinear), ('multilinear', vge.RmsProblemMultilinear, vge.RmsProblemTypes.Multilinear)]:
        opts = vge.RmsOptions(time_step=0.01, simulation_time=1.0, tolerance=1e-6, max_iter=20, problem_type=kind)
        start = time.perf_counter()
        problem = cls(grid=copy.deepcopy(grid), options=opts, pf_results=pf)
        construction = time.perf_counter() - start
        x, dx = problem.get_x0(), problem.get_dx0()
        start = time.perf_counter()
        e, a = problem.get_small_signal_matrices(x, dx)
        first = time.perf_counter() - start
        _, timing = measure(lambda: problem.get_small_signal_matrices(x, dx))
        run_dense_small_signal_stability(problem, x, dx)
        ss, total = measure(lambda: run_dense_small_signal_stability(problem, x, dx))
        _, separate = measure(lambda: (problem.get_E_matrix(x, dx), problem.get_static_state_matrix(x, dx)))
        results_separate = separate
        matrices[name] = (dense(e), dense(a))
        ev = ss[0]
        eigenvalues[name] = ev[np.isfinite(ev)]
        results[name] = {'construction_s': construction, 'first_E_A_s': first, 'warm_E_A': timing, 'warm_separate_E_A': results_separate, 'warm_dense_analysis': total, 'n_vars': len(x), 'n_states': problem.get_states_number(), 'n_diff': problem.get_diff_var_number(), 'finite_eigenvalues': len(eigenvalues[name]), 'x': x.tolist()}
        print(name, json.dumps({key: val for key, val in results[name].items() if key != 'x'}), flush=True)
    comparison = {}
    for idx, label in enumerate(['E', 'A']):
        p, m = matrices['phasor'][idx], matrices['multilinear'][idx]
        comparison[label] = {'max_abs_error': float(np.max(np.abs(p-m))), 'relative_frobenius_error': float(np.linalg.norm(p-m)/max(np.linalg.norm(p), 1e-30))}
    p, m = eigenvalues['phasor'], eigenvalues['multilinear']
    rows, cols = linear_sum_assignment(np.abs(p[:,None]-m[None,:]))
    comparison['eigenvalue_max_matched_abs_error'] = float(np.max(np.abs(p[rows]-m[cols])))
    results['comparison'] = comparison
    Path('/tmp/benchmark_rms_ml_fixed_results.json').write_text(json.dumps(results, indent=2))
    print('COMPARISON', json.dumps(comparison), flush=True)

if __name__ == '__main__':
    main()
