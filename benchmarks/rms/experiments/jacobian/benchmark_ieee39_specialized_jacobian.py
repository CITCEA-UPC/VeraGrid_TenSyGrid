import copy
import json
from statistics import median
from time import perf_counter_ns

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import RESULTS_DIR

from benchmark_complete_grid import RmsProblemPhasorNumba, SparseJacobianEvaluatorWrapper, prepare, vge
from experiments.rhs.experimental_native_ml import ExperimentalRefreshMl
from experiments.jacobian.experimental_specialized_ml_jacobian import build_specialized_fill

with threadpool_limits(limits=1):
    grid, pf, _ = prepare('IEEE39.gridcal')
    opts = vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear, tolerance=1e-8, max_iter=40)
    if hasattr(opts, 'use_noise'):
        opts.use_noise = False
    ml = ExperimentalRefreshMl(grid=copy.deepcopy(grid), options=copy.deepcopy(opts), pf_results=pf)
    ph = RmsProblemPhasorNumba(grid=copy.deepcopy(grid), options=copy.deepcopy(opts), pf_results=pf)
    x, dx = ml.get_x0(), ml.get_dx0()
    assert ml.uid2idx_vars == ph.uid2idx_vars
    assert [v.uid for v in ml.get_diff_vars()] == [v.uid for v in ph.get_diff_vars()]
    np.testing.assert_array_equal(x, ph.get_x0())
    rng = np.random.default_rng(39)
    points = [(x + rng.normal(0., 1e-4, x.size), dx + rng.normal(0., 1e-4, dx.size)) for _ in range(64)]
    start = perf_counter_ns()
    ml.evaluate_jacobian_partials(*points[0])
    ml_first_partials_s = (perf_counter_ns() - start) / 1e9
    start = perf_counter_ns()
    ph.evaluate_jacobian_partials(*points[0])
    ph_first_partials_s = (perf_counter_ns() - start) / 1e9
    print('first partials', ml_first_partials_s, ph_first_partials_s, flush=True)
    max_error = 0.
    for xx, dd in points:
        for a, b in zip(ml.evaluate_jacobian_partials(xx, dd), ph.evaluate_jacobian_partials(xx, dd)):
            delta = a - b
            max_error = max(max_error, np.max(abs(delta.data), initial=0.))
    assert max_error < 1e-9
    print('partials verified', max_error, flush=True)

    plan, structure = ml._ml_jacobian_plan, ml.S
    fillers = [(e._filler_fn, e._matrix.data) for e in ph._independent_jacobian_fns
               if isinstance(e, SparseJacobianEvaluatorWrapper)]
    prepared = [(xx, dd, np.concatenate((xx, dd))) for xx, dd in points]
    ph_v, ph_c = ph._variable_parameters_values, ph._constant_params

    def ml_partials(xx, dd, basis):
        ml.evaluate_jacobian_partials(xx, dd)

    def ph_partials(xx, dd, basis):
        ph.evaluate_jacobian_partials(xx, dd)

    def ml_values(xx, dd, basis):
        plan.update(structure, basis)

    def ph_values(xx, dd, basis):
        for fill, output in fillers:
            fill(xx, dd, ph_v, ph_c, 1., output)

    namespace = {}
    calls = []
    for block, (filler, output) in enumerate(fillers):
        for kernel in filler.kernels:
            key = f"batch_{len(calls)}"
            namespace[key] = kernel
            calls.append(f"    {key}(x, dx, v, c, 1., outputs[{block}])")
    exec("def call_batches(x, dx, v, c, outputs):\n" + "\n".join(calls), namespace)
    compiled = njit(error_model='numpy')(namespace['call_batches'])
    outputs = tuple(output for _, output in fillers)

    def ph_single(xx, dd, basis):
        compiled(xx, dd, ph_v, ph_c, outputs)

    start = perf_counter_ns()
    ph_single(*prepared[0])
    ph_caller_first_s = (perf_counter_ns() - start) / 1e9
    start = perf_counter_ns()
    specialized, work, high_work, degrees, ml_batches = build_specialized_fill(structure, plan)
    ml_source_s = (perf_counter_ns() - start) / 1e9
    specialized_output = np.empty_like(plan.jacobian.data)

    def ml_specialized(xx, dd, basis):
        specialized(basis, plan.weights, work, high_work, specialized_output)

    print('compiling specialized ML', ml_batches, degrees, flush=True)
    start = perf_counter_ns()
    ml_specialized(*prepared[0])
    ml_specialized_first_s = (perf_counter_ns() - start) / 1e9
    specialized_error = 0.
    direct_phasor_error = 0.
    for args in prepared:
        ml_blocks = ml.evaluate_jacobian_partials(*args[:2])
        ph_blocks = ph.evaluate_jacobian_partials(*args[:2])
        ml_specialized(*args)
        reference = plan.jacobian.data
        specialized_error = max(specialized_error, np.max(abs(reference - specialized_output)))
        np.testing.assert_array_equal(specialized_output, reference)
        for a, b in zip(ml_blocks, ph_blocks):
            direct_phasor_error = max(direct_phasor_error, np.max(abs((a-b).data), initial=0.))
        ph_values(*args)
        expected = [output.copy() for output in outputs]
        for output in outputs:
            output.fill(np.nan)
        ph_single(*args)
        for output, reference in zip(outputs, expected):
            np.testing.assert_array_equal(output, reference)
    print('batch checks passed', len(calls), flush=True)

    funcs = {'ml_partials': ml_partials, 'phasor_partials': ph_partials,
             'ml_values': ml_values, 'phasor_values': ph_values, 'phasor_single_dispatch': ph_single, 'ml_specialized': ml_specialized}
    for f in funcs.values():
        for args in prepared:
            f(*args)
    samples = {name: [] for name in funcs}
    for repeat in range(9):
        order = list(funcs) if repeat % 2 == 0 else list(reversed(funcs))
        for name in order:
            f = funcs[name]
            start = perf_counter_ns()
            for _ in range(80):
                for args in prepared:
                    f(*args)
            samples[name].append((perf_counter_ns() - start) / (80*len(prepared)*1000))
    results = dict(ml_batches=ml_batches, monomial_degrees=degrees,
                   first_call_s=dict(ml_generic=ml_first_partials_s, phasor_batches=ph_first_partials_s,
                                     phasor_caller=ph_caller_first_s, ml_specialized=ml_specialized_first_s),
                   ml_source_generation_s=ml_source_s, specialized_vs_generic_max_error=float(specialized_error),
                   specialized_vs_phasor_max_error=float(direct_phasor_error), phasor_batches=len(calls), variables=x.size, derivative_inputs=dx.size, points=len(points),
                   max_partial_abs_error=float(max_error), samples_us=samples,
                   medians_us={name: median(s) for name, s in samples.items()})
    print(json.dumps(results), flush=True)
    (RESULTS_DIR / 'complete_IEEE39_matched_specialized_jacobian_results.json').write_text(json.dumps(results, indent=2) + '\n')
