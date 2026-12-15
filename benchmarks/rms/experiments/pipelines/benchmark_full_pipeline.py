"""End-to-end SSA phase timings for the matched phasor/multilinear fixtures."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from benchmark_large_grids import ROOT, attach_rms, vge
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import run_dense_small_signal_stability
from VeraGridEngine.Utils.Symbolic.block import Block


class TimedPhasor(vge.RmsProblemPhasor):
    """Measure matrix assembly inside the unmodified production SSA routine."""
    __slots__ = ('matrix_seconds',)
    def get_small_signal_matrices(self, x, dx):
        start = time.perf_counter()
        result = super().get_small_signal_matrices(x, dx)
        self.matrix_seconds = time.perf_counter() - start
        return result


class TimedMultilinear(vge.RmsProblemMultilinear):
    """Measure shared matrix assembly inside the production SSA routine."""
    __slots__ = ('matrix_seconds',)
    def get_small_signal_matrices(self, x, dx):
        start = time.perf_counter()
        result = super().get_small_signal_matrices(x, dx)
        self.matrix_seconds = time.perf_counter() - start
        return result


def main():
    output = (RESULTS_DIR / 'full_pipeline_results.json')
    report = dict(scope='Loading through production dense SSA including left/right eigenvectors and participation factors; no time simulation or plotting',
                  blas_threads=1, timing_repetitions=3, cache='Existing process/disk JIT caches; not clean-install cold compilation', cases=[])
    with threadpool_limits(limits=1, user_api='blas'):
        for label, path in [('IEEE39', ROOT/'Grids_and_profiles/grids/IEEE39.gridcal'),
                            ('IEEE118', ROOT/'src/tests/data/grids/RAW/IEEE 118 Bus.raw')]:
            print('START', label, flush=True)
            start = time.perf_counter()
            grid = vge.open_file(str(path))
            load = time.perf_counter()-start
            start = time.perf_counter()
            for devices in (grid.buses, grid.generators, grid.lines, grid.loads, grid.transformers2w, grid.shunts):
                for device in devices:
                    device.rms_model = Block()
            attach_rms(grid)
            models = time.perf_counter()-start
            start = time.perf_counter()
            pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-8, max_iter=50))
            pf_time = time.perf_counter()-start
            assert pf.converged
            case = dict(case=label, load_s=load, model_setup_s=models, power_flow_s=pf_time, backends={})
            evs = dict()
            for name, cls in [('phasor', TimedPhasor), ('multilinear', TimedMultilinear)]:
                owned = copy.deepcopy(grid)
                opts = vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear, time_step=.01, tolerance=1e-8, max_iter=30)
                start = time.perf_counter()
                problem = cls(grid=owned, options=opts, pf_results=pf)
                construction = time.perf_counter()-start
                x, dx = problem.get_x0(), problem.get_dx0()
                print('BUILT', label, name, len(x), flush=True)
                runs = list()
                for repeat in range(3):
                    start = time.perf_counter()
                    result = run_dense_small_signal_stability(problem, x, dx)
                    total = time.perf_counter()-start
                    runs.append(dict(ssa_s=total, matrix_s=problem.matrix_seconds,
                                     eigensolve_and_postprocess_s=total-problem.matrix_seconds))
                    print('SSA', label, name, repeat, runs[-1], flush=True)
                evs[name] = result[0][np.isfinite(result[0])]
                med = {key: float(np.median([run[key] for run in runs])) for key in runs[0]}
                case['backends'][name] = dict(variables=len(x), construction_s=construction,
                    first_pipeline_s=load+models+pf_time+construction+runs[0]['ssa_s'],
                    pipeline_using_median_ssa_s=load+models+pf_time+construction+med['ssa_s'],
                    median=med, samples=runs, finite_modes=len(evs[name]))
            p, m = evs['phasor'], evs['multilinear']
            assert len(p) == len(m)
            rows, cols = linear_sum_assignment(abs(p[:,None]-m[None,:]))
            case['matched_eigenvalue_max_abs_error'] = float(np.max(abs(p[rows]-m[cols])))
            report['cases'].append(case)
            output.write_text(json.dumps(report, indent=2))
            print('RESULT', json.dumps(case), flush=True)
    print('DONE', output, flush=True)


if __name__ == '__main__':
    main()
