"""Compare exact RMS symbolic and shared multilinear small-signal assembly."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import copy
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import norm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
import VeraGridEngine.api as vge
from VeraGridEngine.Templates.Rms.genqec_phasor_rms_template import get_genqec_phasor
from VeraGridEngine.Templates.Rms.transformer_rms_template_legacy import initialize_trafo_rms
from VeraGridEngine.Utils.Symbolic.templates_common_functions import set_rms_model
from VeraGridEngine.Utils.Symbolic.block import find_name_in_block
from VeraGridEngine.Utils.Symbolic.block import Block


def attach_device(grid, device, model, buses, implicit=True):
    """Attach a current-port model with the standard bus voltage connections."""
    inputs = [var for bus in buses for var in bus.rms_model.out_vars[:2]]
    grid.var_factory.add_connections(model.in_vars[:len(inputs)], inputs)
    if implicit:
        model = vge.to_implicit(model, grid.var_factory)
    set_rms_model(device, model, grid.var_factory)


def attach_rms(grid):
    """Match trunk/benchmarks/multilinear_ssa.py's verified large-grid models."""
    for bus in grid.buses:
        vge.initialize_bus_phasor_rms(bus, grid.var_factory)
    for index, gen in enumerate(grid.generators):
        model = get_genqec_phasor(grid.var_factory, name=f'generator_{index}').block
        model.event_dict[model.in_vars[2]] = find_name_in_block('Te', model)
        model.event_dict[model.in_vars[3]] = find_name_in_block('IRPu', model)
        attach_device(grid, gen, model, [gen.bus])
    for index, line in enumerate(grid.lines):
        attach_device(grid, line, vge.get_line_phasor_rms_template(grid.var_factory, name=f'line_{index}').block,
                      [line.bus_from, line.bus_to])
    for index, load in enumerate(grid.loads):
        attach_device(grid, load, vge.get_load_phasor_current_rms_template(grid.var_factory, name=f'load_{index}').block,
                      [load.bus], implicit=False)
    for trafo in grid.transformers2w:
        attach_device(grid, trafo, initialize_trafo_rms(trafo, grid.var_factory, Sbase=grid.Sbase,
                      use_phasor_template=True).block, [trafo.bus_from, trafo.bus_to])
    for index, shunt in enumerate(grid.shunts):
        attach_device(grid, shunt, vge.get_shunt_template(grid.var_factory, name=f'shunt_{index}', phasor=True).block,
                      [shunt.bus])


def metrics(reference: sparse.csc_matrix, actual: sparse.csc_matrix) -> dict:
    """Compare sparse matrices without allocating dense copies."""
    delta = (reference - actual).tocsc()
    maximum = float(np.max(np.abs(delta.data))) if delta.nnz else 0.0
    relative = float(norm(delta) / max(float(norm(reference)), 1e-30))
    return dict(max_abs_error=maximum, relative_frobenius_error=relative,
                agrees=bool(maximum <= 1e-9 + 1e-10 * abs(reference).max()))


def summary(samples: list[float]) -> dict:
    """Summarize repeated wall-clock measurements in seconds."""
    return dict(median_s=float(np.median(samples)), min_s=min(samples), samples_s=samples)


def run_case(label: str, path: Path) -> dict:
    """Build independently owned problems with identical continuous equations."""
    print('START', label, flush=True)
    grid = vge.open_file(str(path))
    # Use the established sixth-order machine benchmark on both grid sizes.
    # Regenerating RMS Blocks avoids stale serialized auxiliary aliases.
    for devices in (grid.buses, grid.generators, grid.lines, grid.loads, grid.transformers2w, grid.shunts):
        for device in devices:
            device.rms_model = Block()
    attach_rms(grid)
    pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-8, max_iter=50))
    if not pf.converged:
        raise RuntimeError('Power flow failed for ' + label)
    problems = dict()
    timings = dict()
    points = dict()
    for name, problem_class in (('phasor', vge.RmsProblemPhasor), ('multilinear', vge.RmsProblemMultilinear)):
        owned_grid = copy.deepcopy(grid)
        options = vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear,
                                time_step=.01, tolerance=1e-8, max_iter=30)
        start = time.perf_counter()
        problem = problem_class(grid=owned_grid, options=options, pf_results=pf)
        timings[name] = dict(construction_s=time.perf_counter()-start)
        problems[name] = problem
        points[name] = problem.get_x0()
        print('BUILT', label, name, len(points[name]), flush=True)
    phasor, multilinear = problems['phasor'], problems['multilinear']
    np.testing.assert_array_equal(points['phasor'], points['multilinear'])
    assert [v.uid for v in phasor.state_and_algebraic_vars] == [v.uid for v in multilinear.state_and_algebraic_vars]
    assert [str(eq) for eq in phasor.state_eqs + phasor.algebraic_eqs] == [str(eq) for eq in multilinear.state_eqs + multilinear.algebraic_eqs]
    initial = points['phasor']
    derivatives = np.zeros(phasor.get_diff_var_number())
    for name in problems:
        start = time.perf_counter()
        problems[name].get_small_signal_matrices(initial, derivatives)
        timings[name]['first_E_A_s'] = time.perf_counter()-start
    print('WARMED', label, flush=True)
    samples = dict(phasor=[], multilinear=[], multilinear_separate=[])
    # Alternate first backend to limit systematic drift/order bias.
    for repeat in range(7):
        order = ('phasor', 'multilinear') if repeat % 2 == 0 else ('multilinear', 'phasor')
        for name in order:
            start = time.perf_counter()
            problems[name].get_small_signal_matrices(initial, derivatives)
            samples[name].append(time.perf_counter()-start)
        start = time.perf_counter()
        multilinear.get_E_matrix(initial, derivatives)
        multilinear.get_static_state_matrix(initial, derivatives)
        samples['multilinear_separate'].append(time.perf_counter()-start)
        print('REPEAT', label, repeat+1, flush=True)
    checks = list()
    rng = np.random.default_rng(17)
    for sample in range(3):
        x = initial.copy()
        if sample:
            x += 1e-6*np.maximum(1.0, abs(x))*rng.normal(size=len(x))
        p_e, p_a = phasor.get_small_signal_matrices(x, derivatives)
        m_e, m_a = multilinear.get_small_signal_matrices(x, derivatives)
        e_check, a_check = metrics(sparse.csc_matrix(p_e), m_e), metrics(sparse.csc_matrix(p_a), m_a)
        if not e_check['agrees'] or not a_check['agrees']:
            raise AssertionError((label, sample, e_check, a_check))
        # Derivative inputs may be nonzero for the representation check; matrix
        # comparisons above follow the shared steady-state dx=0 convention.
        dx = derivatives if sample == 0 else rng.normal(size=len(derivatives))*1e-6
        state = multilinear.rhs_state(x, dx) if multilinear.get_states_number() else np.empty(0)
        compiled = np.r_[state, multilinear.rhs_algebraic(x, dx)]
        exact = multilinear.exact_residual_from_s_phi(np.r_[x, dx])
        np.testing.assert_allclose(exact, compiled, rtol=1e-10, atol=1e-9)
        checks.append(dict(sample=sample, E=e_check, A=a_check,
                           residual_max_abs_error=float(np.max(abs(exact-compiled)))))
    for name in problems:
        timings[name]['warm_E_A'] = summary(samples[name])
    timings['multilinear']['warm_separate_E_A'] = summary(samples['multilinear_separate'])
    return dict(case=label, grid_file=str(path), grid_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                buses=len(grid.buses), generators=len(grid.generators), variables=len(initial),
                states=phasor.get_states_number(), derivative_variables=len(derivatives),
                model='Sixth-order genqec phasor generators; fixed PF-seeded torque/field; implicit form',
                same_equations=True, same_initial_point=True, power_flow_converged=True,
                operating_points_checked=3, repetitions=7, timings=timings, checks=checks,
                speedup_phasor_over_shared=timings['phasor']['warm_E_A']['median_s']/timings['multilinear']['warm_E_A']['median_s'],
                speedup_separate_over_shared=float(np.median(samples['multilinear_separate']))/float(np.median(samples['multilinear'])))


def main() -> None:
    """Run both grid sizes and checkpoint each completed case."""
    output = (RESULTS_DIR / 'large_grid_results.json')
    result = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  engine_source=vge.__file__, platform=platform.platform(),
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  scope='E/A matrix construction; excludes power flow, problem construction and eigensolver',
                  cases=[])
    for label, path in (('IEEE39', ROOT/'Grids_and_profiles/grids/IEEE39.gridcal'),
                        ('IEEE118', ROOT/'src/tests/data/grids/RAW/IEEE 118 Bus.raw')):
        case = run_case(label, path)
        result['cases'].append(case)
        output.write_text(json.dumps(result, indent=2))
        print('RESULT', json.dumps(case), flush=True)
    print('DONE', str(output), flush=True)


if __name__ == '__main__':
    main()
