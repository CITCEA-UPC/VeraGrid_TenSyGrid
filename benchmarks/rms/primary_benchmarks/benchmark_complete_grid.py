"""Full-controller IEEE-grid DAE versus ML RHS and disturbed transient benchmark.

Uses the saved network and standard complete GENQEC/governor/AVR/PSS templates.
These are template dynamics, not a validated IEEE dynamic parameter dataset.
No controller branches are frozen. DAE adds equivalent polar and P/Q identities.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS_DIR
import argparse, ast, copy, hashlib, inspect, json, platform, time
import numpy as np
from scipy import linalg, sparse
from scipy.optimize import linear_sum_assignment
from numba import njit
from threadpoolctl import threadpool_limits
from controlled_matched_probe import ROOT, vge, adapt_native, SeededDae
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor_numba import RmsProblemPhasorNumba
from VeraGridEngine.Utils.Symbolic.jit_compiler import SparseJacobianEvaluatorWrapper, _compile_to_file
from TensyGridEngine.small_signal_analysis_main import set_models
from VeraGridEngine.Utils.Symbolic.block import Block
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
from VeraGridEngine.Devices.Events.rms_event import RmsEvent
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup


def prepare(filename):
    path = ROOT / 'Grids_and_profiles/grids' / filename
    grid = vge.open_file(str(path))
    # Rebuild a matched rectangular model family, avoiding mixed saved polar blocks.
    for devices in (grid.buses, grid.generators, grid.lines, grid.loads, grid.transformers2w, grid.shunts):
        for device in devices:
            device.rms_model = Block()
    set_models(grid)
    for device in grid.get_injection_devices_iter():
        for block in device.rms_model.get_all_blocks():
            for var in block.state_vars + block.algebraic_vars + block.diff_vars:
                var.name = f'v_{var.uid}'
    pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-9, max_iter=100))
    assert pf.converged
    return grid, pf, path


class NativeRhs:
    """Native scalar-expression chunks sharing one output per RHS call."""
    def __init__(self, function, size, block_size=64):
        self.size = size
        tree = ast.parse(inspect.getsource(function)).body[0]
        statements = tree.body[2:-1]  # vars alias, allocation, equation writes, return
        self.kernels = []
        for start in range(0, len(statements), block_size):
            source = 'def rhs_chunk(vrs, diff, vprms, cprms, out):\n    vars = vrs\n'
            source += '\n'.join('    '+ast.unparse(node) for node in statements[start:start+block_size])
            self.kernels.append(njit(cache=True, fastmath=False)(_compile_to_file(source, 'rhs_chunk')))

    def __call__(self, vrs, diff, vprms, cprms):
        out = np.empty(self.size)
        for kernel in self.kernels:
            kernel(vrs, diff, vprms, cprms, out)
        return out


class NativeJacobianFiller:
    """Native chunks write directly to the existing sparse numerical buffer."""
    def __init__(self, function, block_size=64):
        tree = ast.parse(inspect.getsource(function)).body[0]
        statements = tree.body[1:]
        self.kernels = []
        for start in range(0, len(statements), block_size):
            source = 'def jac_chunk(vrs, diff, vprms, cprms, h, data_out):\n    vars = vrs\n'
            source += '\n'.join('    '+ast.unparse(node) for node in statements[start:start+block_size])
            self.kernels.append(njit(cache=True, fastmath=False)(_compile_to_file(source, 'jac_chunk')))

    def __call__(self, vrs, diff, vprms, cprms, h, data_out):
        for kernel in self.kernels:
            kernel(vrs, diff, vprms, cprms, h, data_out)


def compile_native_dae(problem, x, dx, step):
    """Benchmark-only native compilation; preserve strict floating-point order.

    Compile the generated normal RHS and sparse-Jacobian filler, keeping the
    existing model equations and borrowed CSC output buffers. Check both against
    their Python implementations before using them in the simulation.
    """
    start = time.perf_counter()
    rhs_python = problem._rhs_algeb_fn
    rhs_native = NativeRhs(rhs_python, problem.get_algebraic_var_number())
    expected = rhs_python(x, dx, problem._variable_parameters_values, problem._constant_params)
    actual = rhs_native(x, dx, problem._variable_parameters_values, problem._constant_params)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    print("NATIVE_RHS_READY", time.perf_counter()-start, len(rhs_native.kernels), flush=True)
    problem._rhs_algeb_fn = rhs_native
    assert problem.get_states_number() == 0
    evaluator = problem._j22_fn
    assert isinstance(evaluator, SparseJacobianEvaluatorWrapper)
    filler_python = evaluator._filler_fn
    expected_j = evaluator(x, dx, problem._variable_parameters_values, problem._constant_params, step).copy()
    filler_native = NativeJacobianFiller(filler_python)
    filler_native(x, dx, problem._variable_parameters_values, problem._constant_params, step, evaluator._matrix.data)
    np.testing.assert_allclose(evaluator._matrix.data, expected_j.data, rtol=1e-12, atol=1e-12)
    evaluator._filler_fn = filler_native
    return time.perf_counter()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', default='IEEE39.gridcal')
    parser.add_argument('--native-dae', action='store_true', help='Native-compile normal DAE RHS and Jacobian filler, with strict math; benchmark-only experiment')
    parser.add_argument('--refresh-only', action='store_true', help='With --experimental-native-ml, keep the generic RHS kernel')
    parser.add_argument('--experimental-native-ml', action='store_true', help='Compare native ML RHS and parameter refresh against ordinary ML')
    parser.add_argument('--phasor-numba', action='store_true', help='Compare native Phasor and ML on identical equations')
    parser.add_argument('--ssa', action='store_true', help='Also compare matched Phasor/ML descriptor assembly and eigenvalues')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--end', type=float, default=.5)
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--rhs-calls', type=int, default=1000)
    parser.add_argument('--time-jacobian-setup', action='store_true',
                        help='Time the first Jacobian call before the transient.')
    args = parser.parse_args()
    if args.time_jacobian_setup and not (args.phasor_numba and args.refresh_only):
        parser.error('--time-jacobian-setup requires --phasor-numba and --refresh-only')
    if args.refresh_only and not args.experimental_native_ml:
        parser.error('--refresh-only requires --experimental-native-ml')
    if args.experimental_native_ml and (args.ssa or args.native_dae):
        parser.error('--experimental-native-ml is a standalone transient comparison')
    assert args.repeats > 0 and args.end > .05 and args.rhs_calls > 0
    suffix = '_native' if args.native_dae else ''
    if args.experimental_native_ml:
        suffix += '_refresh_only_ml' if args.refresh_only else '_experimental_ml'
    if args.phasor_numba:
        suffix += '_phasor_numba'
    if args.ssa:
        suffix += '_ssa'
    if args.time_jacobian_setup:
        suffix += '_jacobian_setup'
    output = RESULTS_DIR / f'complete_{Path(args.grid).stem.replace(" ", "_")}{suffix}_results.json'
    report = {'configuration': vars(args), 'physics': __doc__, 'python': platform.python_version(),
              'blas_threads': 1, 'tolerance': 1e-8, 'max_iter': 40,
              'policy': 'One warmup pair, then alternating paired runs. RHS uses varying candidates and fixed parameters. Simulation includes initial projection and lazy setup; construction reported separately.', 'runs': []}
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        grid, pf, path = prepare(args.grid)
        report.update(preparation_s=time.perf_counter()-start, buses=len(grid.buses),
                      generators=sum(g.active for g in grid.generators), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        def options(kind):
            o = vge.RmsOptions(problem_type=kind, tolerance=1e-8, max_iter=40)
            if hasattr(o, 'use_noise'): o.use_noise = False
            return o
        seed = vge.RmsProblemMultilinear(grid=copy.deepcopy(grid), options=options(vge.RmsProblemTypes.Multilinear), pf_results=pf)
        pv, value = next((v, float(z)) for v, z in zip(seed._variable_parameters, seed._variable_parameters_values) if v.name=='Pl0' and z != 0.)
        group = RmsEventsGroup('complete grid load step')
        # Identify the owning load by its actual event parameter, not list position.
        load = next(d for d in grid.loads if any(v.uid == pv.uid for b in d.rms_model.get_all_blocks() for v in b.event_dict))
        grid.add_rms_event(RmsEvent(device=load, parameter=pv, time=.05, value=value*1.01, group=group))
        report['disturbance'] = {'load': load.name, 'time_s': .05, 'parameter': 'Pl0', 'before_pu': value, 'after_pu': value*1.01}
        for repeat in range(args.repeats+1):
            trajectories = {}; record = {'warmup': repeat==0, 'backends': {}}
            if args.experimental_native_ml:
                names = ['experimental_ml', 'ml']
                if args.phasor_numba:
                    names.append('phasor')
                    if not args.refresh_only:
                        names.append('refresh_ml')
            elif args.phasor_numba:
                names = ['phasor', 'ml']
            else:
                names = ['dae', 'ml', 'phasor'] if args.ssa else ['dae', 'ml']
            if repeat % 2:
                names.reverse()
            pencils = {}
            for name in names:
                owned = copy.deepcopy(grid); start = time.perf_counter()
                if name=='dae': adapt_native(owned)
                cls = {'dae': SeededDae, 'ml': vge.RmsProblemMultilinear, 'phasor': RmsProblemPhasorNumba if args.phasor_numba else RmsProblemPhasor}.get(name)
                if name in ('experimental_ml', 'refresh_ml'):
                    from experiments.rhs.experimental_native_ml import ExperimentalNativeMl, ExperimentalRefreshMl
                    cls = ExperimentalRefreshMl if args.refresh_only or name == 'refresh_ml' else ExperimentalNativeMl
                p = cls(grid=owned, options=options(vge.RmsProblemTypes.PowerBalance if name=='dae' else vge.RmsProblemTypes.Multilinear), pf_results=pf)
                if name=='dae': p.set_events_group(group)
                construction = time.perf_counter()-start
                x, dx = p.get_x0(), p.get_dx0()
                native_compile = 0.
                if name=='dae' and args.native_dae:
                    print('NATIVE_COMPILE_START', repeat, flush=True)
                    native_compile = compile_native_dae(p, x, dx, args.step)
                    print('NATIVE_COMPILE_DONE', repeat, native_compile, flush=True)
                if name == 'phasor' and args.phasor_numba:
                    start = time.perf_counter()
                    p.evaluate_equations(x, dx)
                    if not args.time_jacobian_setup:
                        p.evaluate_jacobian_partials(x, dx)
                    native_compile = time.perf_counter()-start
                    print('NATIVE_PHASOR_PREPARED', repeat, native_compile, flush=True)
                if args.experimental_native_ml and name != 'phasor':
                    start = time.perf_counter()
                    p.evaluate_equations(x, dx)
                    native_compile = time.perf_counter() - start
                jacobian_setup = 0.
                if args.time_jacobian_setup:
                    start = time.perf_counter()
                    p.evaluate_jacobian_partials(x, dx)
                    jacobian_setup = time.perf_counter() - start
                state, algebraic = p.evaluate_rhs(x, dx)
                initial = np.r_[state if state is not None else [], algebraic]
                assert np.max(abs(initial)) < 1e-8, (name, np.max(abs(initial)))
                points = [x.copy() for _ in range(32)]
                for k, point in enumerate(points): point[0] += (k+1)*1e-7
                for point in points: p.evaluate_rhs(point, dx)
                samples = []
                for _ in range(5):
                    start = time.perf_counter()
                    for k in range(args.rhs_calls): p.evaluate_rhs(points[k%32], dx)
                    samples.append((time.perf_counter()-start)/args.rhs_calls)
                checks = {}
                if name=='ml' and repeat==0:
                    checks['rhs_max_abs_error'] = 0.; checks['partial_max_abs_error'] = 0.
                    for point in points[:3]:
                        expected = p._rhs_algeb_fn(point, dx, p._variable_parameters_values, p._constant_params)
                        actual = p.rhs_algebraic(point, dx)
                        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)
                        checks['rhs_max_abs_error'] = max(checks['rhs_max_abs_error'], float(np.max(abs(actual-expected))))
                        symbolic = RmsProblemPhasor.evaluate_jacobian_partials(p, point, dx)
                        for a, b in zip(p.evaluate_jacobian_partials(point, dx), symbolic):
                            delta = a-b
                            error = float(np.max(abs(delta.data), initial=0.))
                            assert error < 1e-8
                            checks['partial_max_abs_error'] = max(checks['partial_max_abs_error'], error)
                if args.ssa:
                    start = time.perf_counter()
                    e, a = p.get_small_signal_matrices(x, dx)
                    checks['ssa_descriptor_s'] = time.perf_counter()-start
                    start = time.perf_counter()
                    e, a = (m.toarray() if sparse.issparse(m) else m for m in (e, a))
                    eigenvalues = linalg.eigvals(a, -e)
                    checks['ssa_dense_eigensolve_s'] = time.perf_counter()-start
                    finite = eigenvalues[np.isfinite(eigenvalues)]
                    checks['ssa_finite_modes'] = len(finite)
                    pencils[name] = (e, a, finite)
                # Return parameters and x to the same initial point before integration.
                start = time.perf_counter()
                solver = BackEulerImplicitIntegration(p, 0., args.end, args.step, 40, tolerance=1e-8)
                t, y, initialized, converged = solver.simulate()
                elapsed = time.perf_counter()-start
                assert initialized and converged and len(t)==int(np.ceil(args.end/args.step))+1
                assert np.all(np.isfinite(y))
                trajectories[name] = (t, y, p)
                record['backends'][name] = dict(construction_s=construction, simulation_s=elapsed,
                    total_s=construction+native_compile+jacobian_setup+elapsed, native_compilation_s=native_compile, rhs_s=float(np.median(samples)), rhs_samples_s=samples,
                    variables=len(x), explicit_states=p.get_states_number(), derivative_inputs=len(dx),
                    initial_residual_inf=float(np.max(abs(initial))), solver_timers_s=dict(solver._timings), **checks)
                if args.time_jacobian_setup:
                    record['backends'][name]['jacobian_setup_s'] = jacobian_setup
                if args.experimental_native_ml and name != 'phasor':
                    # Measure a reverse load change outside the transient timing.
                    index = next(i for i, var in enumerate(p._variable_parameters) if var.uid == pv.uid)
                    assert np.isclose(p._variable_parameters_values[index], value*1.01)
                    p._variable_parameters_values[index] = value
                    start = time.perf_counter()
                    p.build_multilinear_matrices()
                    record['backends'][name]['isolated_reverse_parameter_update_s'] = time.perf_counter() - start
                if name in ('experimental_ml', 'refresh_ml'):
                    record['backends'][name].update(refresh_times_s=p.refresh_times, rebuild_times_s=p.rebuild_times)
                print('RUN', repeat, name, json.dumps(record['backends'][name]), flush=True)
            ta, ya, pa = trajectories[next(name for name in names if name != 'ml')]; tb, yb, pb = trajectories['ml']
            if args.phasor_numba or args.experimental_native_ml:
                assert pa._uid2idx_vars == pb._uid2idx_vars
                assert [v.uid for v in pa._diff_vars] == [v.uid for v in pb._diff_vars]
                assert [str(eq) for eq in pa._state_eqs + pa._algebraic_eqs] == [
                    str(eq) for eq in pb._state_eqs + pb._algebraic_eqs
                ]
            np.testing.assert_array_equal(ta, tb)
            shared = sorted(set(pa._uid2idx_vars)&set(pb._uid2idx_vars))
            a = ya[:, [pa._uid2idx_vars[u] for u in shared]]; b = yb[:, [pb._uid2idx_vars[u] for u in shared]]
            np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-7)
            record.update(shared_variables=len(shared), trajectory_max_abs_error=float(np.max(abs(a-b))),
                          trajectory_max_change=float(np.max(abs(a-a[0]))))
            if args.experimental_native_ml and args.phasor_numba:
                record['per_backend_trajectory_max_error'] = {}
                for name, (times, values, problem) in trajectories.items():
                    assert problem._uid2idx_vars == pb._uid2idx_vars
                    assert [v.uid for v in problem._diff_vars] == [v.uid for v in pb._diff_vars]
                    assert [str(eq) for eq in problem._state_eqs + problem._algebraic_eqs] == [
                        str(eq) for eq in pb._state_eqs + pb._algebraic_eqs
                    ]
                    np.testing.assert_array_equal(times, tb)
                    np.testing.assert_allclose(values, yb, atol=1e-7, rtol=1e-7)
                    record['per_backend_trajectory_max_error'][name] = float(np.max(abs(values-yb)))
            if args.ssa:
                ep, ap, mp = pencils['phasor']
                em, am, mm = pencils['ml']
                np.testing.assert_allclose(ep, em, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(ap, am, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(trajectories['phasor'][1], yb, rtol=1e-7, atol=1e-7)
                record['phasor_ml_descriptor_max_error'] = float(max(np.max(abs(ep-em)), np.max(abs(ap-am))))
                record['phasor_ml_trajectory_max_error'] = float(np.max(abs(trajectories['phasor'][1]-yb)))
                record['mode_max_errors'] = {}
                for name in (name for name in pencils if name != 'ml'):
                    modes = pencils[name][2]
                    assert len(modes) == len(mm)
                    rows, cols = linear_sum_assignment(abs(modes[:, None]-mm[None, :]))
                    np.testing.assert_allclose(modes[rows], mm[cols], rtol=1e-6, atol=1e-5)
                    record['mode_max_errors'][name] = float(np.max(abs(modes[rows]-mm[cols])))
            assert record['trajectory_max_change'] > 1e-6
            report['runs'].append(record); output.write_text(json.dumps(report, indent=2))
        report['medians'] = {name: {key: float(np.median([r['backends'][name][key] for r in report['runs'][1:]]))
                            for key in ['construction_s', 'native_compilation_s', 'simulation_s', 'total_s', 'rhs_s']} for name in names}
        for name in names:
            measured = [r['backends'][name] for r in report['runs'][1:]]
            for key in ('rhs_time', 'jacobian_time', 'linear_solver_time'):
                report['medians'][name]['transient_'+key+'_s'] = float(np.median([r['solver_timers_s'][key] for r in measured]))
            if 'isolated_reverse_parameter_update_s' in measured[0]:
                key = 'isolated_reverse_parameter_update_s'
                report['medians'][name][key] = float(np.median([r[key] for r in measured]))
            if args.ssa:
                for key in ('ssa_descriptor_s', 'ssa_dense_eigensolve_s'):
                    report['medians'][name][key] = float(np.median([r[key] for r in measured]))
        output.write_text(json.dumps(report, indent=2)); print('DONE', output, json.dumps(report['medians']), flush=True)

if __name__=='__main__': main()
