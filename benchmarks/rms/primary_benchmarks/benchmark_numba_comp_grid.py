"""Compare upstream compiled RMS backends and local ML on one serialized IEEE39.

Run separately with --backend scalar, fullvec, and ml, then --compare.
All use the same 1% active-load step, Backward Euler .5 s / .001 s, tolerance1e-8.
Upstream native dispatch selects the existing native residual/Newton API while
retaining its shared integration loop; local ML uses its optimized local solver.
"""
from __future__ import annotations
import argparse,sys,time,json,hashlib,subprocess,faulthandler
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from scipy import linalg, sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import splu

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--direct-copy', action='store_true', help='Assemble directly into the reduced Jacobian when copy residuals vanish')
parser.add_argument('--copy-elimination', action='store_true', help='Experimental algebraic-copy elimination in the matched ML loop')
parser.add_argument('--matched-newton', action='store_true', help='Use the same fresh-Newton benchmark loop on scalar and ML')
parser.add_argument('--ssa', action='store_true', help='Time descriptor assembly from independent partials and the dense eigensolve')
parser.add_argument('--case', choices=['IEEE9', 'IEEE39'], default='IEEE39')
parser.add_argument('--backend',choices=['scalar','fullvec','ml'],default='scalar')
parser.add_argument('--repeats',type=int,default=3)
parser.add_argument('--end',type=float,default=.5)
parser.add_argument('--rhs-calls',type=int,default=1000)
parser.add_argument('--compare',action='store_true')
parser.add_argument('--diagnostics',action='store_true')
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'benchmarks/rms'))
from _paths import DATA_DIR,CACHE_DIR,RESULTS_DIR
PREFIX = 'numba_comp_ieee9' if args.case == 'IEEE9' else 'numba_comp'
ENGINE=ROOT if args.backend=='ml' else ROOT.parent/'VeraGrid'
sys.path.insert(0,str(ENGINE/'src'))
import VeraGridEngine.api as vge
from VeraGridEngine.Devices.Substation.bus import Bus
from VeraGridEngine.Utils.Symbolic.jit_compiler import RMSCompiler
from VeraGridEngine.Simulations.Rms.problems.rms_problem_template import RmsProblemTemplate
from VeraGridEngine.basic_structures import Logger
from VeraGridEngine.enumerations import VarPowerFlowReferenceType as Ref
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Devices.Events.rms_event import RmsEvent
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
if args.backend!='ml':
    from controlled_power_adapter import adapt_native
    from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae_numba_comp import RmsProblemDae as ScalarProblem
    from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae_full_vectorized_numba_comp import RmsProblemDaeFullVec as FullProblem


class WritableCacheTemplate(RmsProblemTemplate):
    """The native constructors omit cache options; redirect only the file location."""
    def __init__(self,progress_signal=None,progress_text=None,sparse_solver=None,logger=None,
                 use_block_string_cache=True,block_string_cache_path=None):
        super().__init__(progress_signal=progress_signal,progress_text=progress_text,
                         sparse_solver=sparse_solver,logger=logger,
                         use_block_string_cache=use_block_string_cache,
                         block_string_cache_path=str(CACHE_DIR/f'{PREFIX}_{args.backend}.sqlite'))


class PortInitialization:
    """Only seed rectangular coordinate/port identities added for power balance."""
    def add_variables_to_compilation_dicts(self,elm,mdl):
        super().add_variables_to_compilation_dicts(elm,mdl)
        mapping=mdl.external_mapping
        if isinstance(elm,Bus):
            voltage=self.power_flow_results.voltage[self.grid.buses.index(elm)]
            self.init_guess[mapping[Ref.Vr].uid]=float(voltage.real)
            self.init_guess[mapping[Ref.Vi].uid]=float(voltage.imag)
        branches=self.grid.get_branches()
        if elm in branches:
            index=branches.index(elm)
            for bus,power,rr,ii in [(elm.bus_from,self.Sf[index],Ref.Irf,Ref.Iif),(elm.bus_to,self.St[index],Ref.Irt,Ref.Iit)]:
                voltage=self.power_flow_results.voltage[self.grid.buses.index(bus)]
                current=np.conj(power/voltage)
                self.init_guess[mapping[rr].uid]=float(current.real)
                self.init_guess[mapping[ii].uid]=float(current.imag)


class NativeDispatchSolver(BackEulerImplicitIntegration):
    """Use upstream's native APIs; keep its Newton, event and reuse policy."""
    def _rhs_implicit(self,x,dx,xn,h):
        start=time.perf_counter()
        result=self.problem.evaluate_backward_euler_residual(x,dx,xn,h)
        self._timings['rhs_evaluation_time']+=time.perf_counter()-start
        return result

    def _jacobian_implicit(self,x,dx,h):
        start=time.perf_counter()
        result=self.problem.get_jacobian(x,dx,h)
        self._timings['jacobian_blocks_time']+=time.perf_counter()-start
        return result


class CoordinatedImplicitRhs:
    """The native solver's fused API is also raw RHS when explicit state count=0."""
    def __init__(self,problem):
        assert problem.get_states_number()==0
        self.problem=problem
    def __call__(self,x,dx):
        return self.problem.evaluate_backward_euler_residual(x,dx,x,1.)


def place_coordinate_equations_on_devices(grid):
    """FullVec compiles device categories, not equations owned by bus models.

    Relocate only the equivalent rectangular/polar identities. Their variables,
    expressions and parameters remain unchanged; native category gathering then
    includes these foreign bus reads through the supported device interface.
    """
    for bus in grid.buses:
        owner=next((g for g in grid.generators if g.bus is bus),None)
        if owner is None: owner=next((d for d in grid.loads if d.bus is bus),None)
        if owner is None: owner=next(d for d in grid.get_branches() if d.bus_from is bus or d.bus_to is bus)
        owner.rms_model.algebraic_eqs.extend(bus.rms_model.algebraic_eqs)
        bus.rms_model.algebraic_eqs=[]


def simulate_matched(problem, solver):
    """Run the fully implicit fixture with fresh Jacobians and SciPy LU on both paths."""
    step = .001
    times = np.arange(round(args.end / step) + 1) * step
    values = np.empty((len(times), problem.get_all_vars_number()))
    values[0] = problem.get_x0()
    dx_previous = problem.get_dx0()
    timers = dict(rhs_time=0., jacobian_time=0., linear_solver_time=0.,
                  jacobian_blocks_time=0.)
    solver._timings = timers
    corrections = 0
    from experiments.linear_solver.experimental_copy_elimination import CopyReduction, DirectCopyJacobian, select_copies
    if args.copy_elimination:
        assert problem.get_states_number() == 0
        copies = select_copies(problem)
    else:
        copies = None
    plan = None
    direct_plan = None
    timers.update(copy_setup_s=0., copy_reduce_s=0., factorization_s=0.,
                  triangular_s=0., copy_expand_s=0., max_linear_residual=0.,
                  factor_nnz=0, full_nnz=0, solved_nnz=0, solved_dimension=0,
                  direct_corrections=0,
                  eliminated_copies=0 if copies is None else len(copies[0]))
    for index, t in enumerate(times[1:], 1):
        previous = values[index-1]
        candidate = previous.copy()
        problem.update_variable_params(t=t, x_snapshot=previous, scheduled_t=times[index-1])
        problem.update(t, previous, problem._variable_parameters_values)
        for iteration in range(41):
            dx = problem.get_dx(candidate, previous, dx_previous, step)
            start = time.perf_counter()
            residual = problem.evaluate_equations(candidate, dx)
            timers['rhs_time'] += time.perf_counter() - start
            if np.max(abs(residual)) < 1e-8:
                break
            assert iteration < 40
            start = time.perf_counter()
            use_direct = args.direct_copy and not np.any(residual[copies[0]])
            matrix = None
            if use_direct:
                if (direct_plan is None or direct_plan.structure is not problem.S
                        or direct_plan.coefficients is not problem.Phi):
                    setup_start = time.perf_counter()
                    direct_plan = DirectCopyJacobian(problem, copies, step)
                    timers['copy_setup_s'] += time.perf_counter() - setup_start
                    matrix = solver._jacobian_implicit(candidate, dx, step)
                    reference_plan = CopyReduction(matrix, copies)
                    reference, _ = reference_plan.reduce(matrix, residual)
                    direct = direct_plan.assemble(problem._ml_runtime_basis)
                    np.testing.assert_allclose(direct.toarray(), reference.toarray(),
                                               rtol=1e-12, atol=1e-10)
                solved_matrix = direct_plan.assemble(problem._ml_runtime_basis)
                rhs = -residual[direct_plan.rows]
                timers['direct_corrections'] += 1
            else:
                matrix = (problem.get_jacobian(candidate, dx, step) if args.backend == 'scalar'
                          else solver._jacobian_implicit(candidate, dx, step))
            timers['jacobian_time'] += time.perf_counter() - start
            start = time.perf_counter()
            if not use_direct:
                if copies is not None:
                    if plan is None or not plan.matches(matrix):
                        setup_start = time.perf_counter()
                        plan = CopyReduction(matrix, copies)
                        timers['copy_setup_s'] += time.perf_counter() - setup_start
                    reduce_start = time.perf_counter()
                    solved_matrix, rhs = plan.reduce(matrix, residual)
                    timers['copy_reduce_s'] += time.perf_counter() - reduce_start
                else:
                    solved_matrix, rhs = matrix, -residual
            factor_start = time.perf_counter()
            factor = splu(solved_matrix)
            solve_start = time.perf_counter()
            reduced = factor.solve(rhs)
            timers['factorization_s'] += solve_start - factor_start
            timers['triangular_s'] += time.perf_counter() - solve_start
            if use_direct:
                expand_start = time.perf_counter()
                correction = direct_plan.expand(reduced)
                timers['copy_expand_s'] += time.perf_counter() - expand_start
            elif plan is not None:
                expand_start = time.perf_counter()
                correction = plan.expand(reduced, residual)
                timers['copy_expand_s'] += time.perf_counter() - expand_start
            else:
                correction = reduced
            timers['linear_solver_time'] += time.perf_counter() - start
            timers['factor_nnz'] = max(timers['factor_nnz'], factor.nnz)
            if matrix is not None:
                timers['full_nnz'] = max(timers['full_nnz'], matrix.nnz)
            timers['solved_nnz'] = max(timers['solved_nnz'], solved_matrix.nnz)
            timers['solved_dimension'] = solved_matrix.shape[0]
            linear_error = (float(np.max(abs(matrix @ correction + residual))) if matrix is not None
                            else float(np.max(abs(solved_matrix @ reduced - rhs))))
            timers['max_linear_residual'] = max(timers['max_linear_residual'], linear_error)
            assert np.all(np.isfinite(correction)) and linear_error < 1e-8
            candidate += correction
            corrections += 1
        values[index] = candidate
        dx_previous = dx
    return times, values, corrections


def compare_matched():
    names = ('scalar', 'ml')
    reports = {name: json.loads((RESULTS_DIR / f'{PREFIX}_{name}_matched_results.json').read_text())
               for name in names}
    assert reports['scalar']['fixture_sha256'] == reports['ml']['fixture_sha256']
    with np.load(RESULTS_DIR / f'{PREFIX}_scalar_matched_trajectory.npz') as scalar, \
         np.load(RESULTS_DIR / f'{PREFIX}_ml_matched_trajectory.npz') as ml:
        np.testing.assert_array_equal(scalar['t'], ml['t'])
        columns = {uid: i for i, uid in enumerate(scalar['uids'])}
        a = scalar['y'][:, [columns[uid] for uid in ml['uids']]]
        b = ml['y']
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-7)
    summaries = {}
    modes = {}
    for name in names:
        runs = reports[name]['runs'][1:]
        summary = dict(reports[name]['medians'])
        for key in ('rhs_time', 'jacobian_time', 'linear_solver_time'):
            summary[key] = float(np.median([run['solver_timers_s'][key] for run in runs]))
        for key in ('descriptor_s', 'eigensolve_s'):
            summary[key] = float(np.median([run['ssa'][key] for run in runs]))
        summary['newton_corrections'] = [run['jacobians'] for run in runs]
        modes[name] = np.array([complex(*z) for z in runs[-1]['ssa']['finite_modes']])
        summaries[name] = summary
    assert len(modes['scalar']) == len(modes['ml'])
    rows, cols = linear_sum_assignment(abs(modes['scalar'][:, None] - modes['ml'][None, :]))
    np.testing.assert_allclose(modes['scalar'][rows], modes['ml'][cols], atol=1e-5, rtol=1e-6)
    cold = json.loads((RESULTS_DIR / f'{PREFIX}_scalar_results.json').read_text())
    assert cold['fixture_sha256'] == reports['scalar']['fixture_sha256']
    output = {
        'medians': summaries,
        'scalar_first_preparation_s': cold['runs'][0]['preparation_s'],
        'scalar_first_worker_compilation_s': cold['runs'][0]['worker_compilation_s'],
        'finite_modes': len(rows),
        'eigenvalue_max_abs_error': float(np.max(abs(modes['scalar'][rows] - modes['ml'][cols]))),
        'trajectory_max_abs_error': float(np.max(abs(a-b))),
        'shared_variables': b.shape[1],
        'policy': 'Fresh Newton and SciPy LU on every correction; initial state from each prepared problem.',
    }
    (RESULTS_DIR / f'{PREFIX}_matched_comparison_results.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


def compare():
    reports={name:json.loads((RESULTS_DIR/f'{PREFIX}_{name}_results.json').read_text()) for name in ['scalar','fullvec','ml']}
    ml=np.load(RESULTS_DIR/f'{PREFIX}_ml_trajectory.npz')
    mi={int(uid):i for i,uid in enumerate(ml['uids'])}
    checks={}
    for name in ['scalar','fullvec']:
        data=np.load(RESULTS_DIR/f'{PREFIX}_{name}_trajectory.npz')
        ids={int(uid):i for i,uid in enumerate(data['uids'])}
        shared=sorted(set(mi)&set(ids))
        np.testing.assert_array_equal(data['t'],ml['t'])
        a=ml['y'][:,[mi[u] for u in shared]];b=data['y'][:,[ids[u] for u in shared]]
        np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-7)
        checks[name]={'shared_variables':len(shared),'trajectory_max_abs_error':float(np.max(abs(a-b)))}
    report={'configuration':{'case':args.case + ', complete machine/governor/AVR/PSS models','end_s':.5,'step_s':.001,'tolerance':1e-8,'disturbance':'+1% first-load active power at .05 s','warmup_runs':1,'measured_runs':3,'blas_threads':1},
            'first_preparation_s':{n:r['runs'][0]['preparation_s'] for n,r in reports.items()},
            'first_worker_compilation_s':{n:r['runs'][0]['worker_compilation_s'] for n,r in reports.items()},
            'medians':{n:r['medians'] for n,r in reports.items()},'checks':checks,
            'fixture_sha256':reports['ml']['fixture_sha256'],
            'backends':{n:{k:r.get(k) for k in ['engine','head','source_sha256','relevant_worktree_status','compatibility','integration_policy']} for n,r in reports.items()},
            'rhs_reference_max_abs_error':{n:max(x['rhs_reference_error'] for x in r['runs']) for n,r in reports.items()},
            'notes':['RHS calls vary candidates; parameters stay fixed, so ML cannot return the same cached residual.',
                     'FullVec fused RHS uses its native implicit API; with zero explicit state rows it equals the raw RHS.',
                     'Upstream solvers use chord/factorization reuse; local ML solver uses fresh Newton corrections.',
                     'FullVec retains the same coordinate equations on device owners because its category assembly omits bus-owned equations.',
                     'Source paths refer to actual local checkouts, including any pre-existing changes; upstream engine sources were not edited.']}
    assert len(set(r['fixture_sha256'] for r in reports.values()))==1
    (RESULTS_DIR/f'{PREFIX}_comparison_results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def main():
    if args.compare:
        if args.matched_newton:
            compare_matched()
        else:
            compare()
        return
    fixture=DATA_DIR/f'complete_{args.case}.veragrid'
    if args.direct_copy and not args.copy_elimination:
        parser.error('--direct-copy requires --copy-elimination')
    if args.copy_elimination and (args.case != 'IEEE9' or not args.matched_newton
                                  or args.backend != 'ml' or args.ssa):
        parser.error('--copy-elimination requires --case IEEE9 --matched-newton --backend ml without --ssa')
    suffix = '_matched' if args.matched_newton else ('_ssa' if args.ssa else '')
    if args.case == 'IEEE9' and args.matched_newton and not args.ssa:
        suffix += '_direct_copy' if args.direct_copy else ('_copy' if args.copy_elimination else '_full_lu')
    output=RESULTS_DIR/f'{PREFIX}_{args.backend}{suffix}_results.json'
    source_names=['numerical/back_euler_fx.py','problems/rms_problem_template.py',('problems/rms_problem_multilinear.py' if args.backend=='ml' else ('problems/rms_problem_dae_numba_comp.py' if args.backend=='scalar' else 'problems/rms_problem_dae_full_vectorized_numba_comp.py'))]
    source_hashes={n:hashlib.sha256((ENGINE/'src/VeraGridEngine/Simulations/Rms'/n).read_bytes()).hexdigest() for n in source_names}
    report={'source_sha256':source_hashes,'backend':args.backend,'engine':vge.__file__,'head':subprocess.check_output(['git','-C',str(ENGINE),'rev-parse','HEAD'],text=True).strip(),'fixture_sha256':hashlib.sha256(fixture.read_bytes()).hexdigest(),'runs':[],'integration_policy':'Upstream shared Newton with native API dispatch for scalar/fullvec; local optimized Backward Euler for ML. Same h/tolerance/event; solver reuse differs.', 'compatibility':'Both upstream variants seed equivalent P/Q/polar adapters and redirect a source cache path omitted by their constructors. FullVec additionally owns the unchanged bus-coordinate equations on connected device models, because its category assembly excludes bus-owned equations. Upstream sources untouched.'}
    if args.matched_newton:
        report['integration_policy'] = 'Common fresh Newton loop with SciPy LU; no Jacobian or factor reuse.'
    with threadpool_limits(limits=1):
        for repeat in range(args.repeats+1):
            grid=vge.open_file(str(fixture))
            metadata=json.loads((RESULTS_DIR/('complete_IEEE_9_Bus_ssa_results.json' if args.case == 'IEEE9' else 'complete_IEEE39_results.json')).read_text())['disturbance']
            load=next(d for d in grid.loads if d.name==metadata['load'])
            parameter=next(v for b in load.rms_model.get_all_blocks() for v in b.event_dict if v.name=='Pl0')
            group=RmsEventsGroup(f'identical {args.case} load step')
            grid.add_rms_event(RmsEvent(device=load,parameter=parameter,time=.05,value=metadata['after_pu'],group=group))
            if args.backend!='ml':adapt_native(grid)
            if args.backend=='fullvec':place_coordinate_equations_on_devices(grid)
            pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-9,max_iter=100));assert pf.converged
            options=vge.RmsOptions(problem_type=(vge.RmsProblemTypes.Multilinear if args.backend=='ml' else vge.RmsProblemTypes.PowerBalance),tolerance=1e-8,max_iter=40)
            if args.backend=='ml':options.use_noise=False
            else: options.block_string_cache_path=str(CACHE_DIR/f'{PREFIX}_{args.backend}.sqlite')
            print('PREPARE',args.backend,repeat,flush=True)
            if args.diagnostics: faulthandler.dump_traceback_later(45,repeat=True)
            start=time.perf_counter()
            if args.backend=='ml':
                problem=vge.RmsProblemMultilinear(grid=grid,options=options,pf_results=pf)
            else:
                cls=type('SeededNative'+args.backend,(PortInitialization,ScalarProblem if args.backend=='scalar' else FullProblem,WritableCacheTemplate),{'__slots__':()})
                problem=cls(grid=grid,options=options,pf_results=pf,logger=Logger())
            problem.set_events_group(group)
            preparation=time.perf_counter()-start
            if args.diagnostics: faulthandler.cancel_dump_traceback_later()
            compile_seconds=None
            if args.backend=='scalar': compile_seconds=problem.get_equation_ad_evaluator().get_worker_compile_seconds()
            elif args.backend=='fullvec': compile_seconds=problem.get_category_ad_backend().get_worker_compile_seconds()
            print('PREPARED',args.backend,repeat,preparation,flush=True)
            x,dx=problem.get_x0(),problem.get_dx0()
            initial=problem.evaluate_equations(x,dx).copy()
            assert np.max(abs(initial))<1e-8,(args.backend,np.max(abs(initial)))
            # Compare the native raw RHS against the existing symbolic evaluator
            # at varied x and dx, outside both timing regions.
            assert problem.get_states_number()==0
            compiler=RMSCompiler(problem._state_vars+problem._algebraic_vars,problem._diff_vars,
                                 problem._variable_parameters,problem._constant_parameters,
                                 problem._compiler_names_dict.copy())
            reference=compiler.compile_rhs(problem._algebraic_eqs,'native_benchmark_reference_rhs')
            points=[x.copy() for _ in range(32)]
            for k,p in enumerate(points):p[0]+=(k+1)*1e-7
            error=0.
            for index,p in enumerate(points[:3]):
                check_x=p if index==0 else p+1e-7*np.sin(np.arange(x.size))
                check_dx=dx if index==0 else dx+1e-5*np.sin(np.arange(dx.size))
                actual=problem.evaluate_equations(check_x,check_dx).copy()
                expected=reference(check_x,check_dx,problem._variable_parameters_values,problem._constant_params).copy()
                worst=int(np.argmax(abs(actual-expected)))
                if abs(actual[worst]-expected[worst])>1e-8:
                    print('RHS_MISMATCH',index,worst,actual[worst],expected[worst],str(problem._algebraic_eqs[worst]),flush=True)
                np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-10)
                error=max(error,float(np.max(abs(actual-expected))))
            jacobian_error=None
            if args.backend!='ml':
                direction=np.sin(np.arange(x.size)+.5)
                bases=problem.get_diff_var_base_indices()
                orders=problem.get_diff_var_orders()
                scales=np.ones(x.size)
                np.minimum.at(scales,bases,.001**orders.astype(float))
                direction*=scales
                derivative_direction=.001**(-orders.astype(float))*direction[bases]
                matrix=problem.get_jacobian(x,dx,.001).copy()
                eps=1e-6
                plus=problem.evaluate_backward_euler_residual(x+eps*direction,dx+eps*derivative_direction,x,.001).copy()
                minus=problem.evaluate_backward_euler_residual(x-eps*direction,dx-eps*derivative_direction,x,.001).copy()
                numerical=(plus-minus)/(2*eps)
                analytic=matrix@direction
                np.testing.assert_allclose(analytic,numerical,rtol=2e-6,atol=2e-6)
                jacobian_error=float(np.max(abs(analytic-numerical)))
            for point in points:problem.evaluate_equations(point,dx)
            samples=[]
            for _ in range(7):
                start=time.perf_counter()
                for k in range(args.rhs_calls):problem.evaluate_equations(points[k%32],dx)
                samples.append((time.perf_counter()-start)/args.rhs_calls)
            # Also time the fused native path actually used by the solver.
            # All rows are implicit here, so it returns the same g(x,dx) without
            # performing a state discretization or computing derivative inputs.
            fused_samples=[]
            if args.backend=='fullvec':
                fused=CoordinatedImplicitRhs(problem)
                for point in points:
                    np.testing.assert_allclose(fused(point,dx),reference(point,dx,problem._variable_parameters_values,problem._constant_params),atol=1e-8,rtol=1e-10)
                for _ in range(7):
                    start=time.perf_counter()
                    for k in range(args.rhs_calls):fused(points[k%32],dx)
                    fused_samples.append((time.perf_counter()-start)/args.rhs_calls)
            else:
                fused_samples=samples
            ssa = {}
            if args.ssa:
                assert not np.any(problem.get_diff_var_orders() != 1)
                start = time.perf_counter()
                a, derivative = problem.evaluate_jacobian_partials(x, dx)[4:6]
                bases = problem.get_diff_var_base_indices()
                mapping = sparse.csc_matrix(
                    (np.ones(bases.size), (np.arange(bases.size), bases)),
                    shape=(bases.size, x.size),
                )
                e = derivative @ mapping
                ssa['descriptor_s'] = time.perf_counter() - start
                # Verify that the same raw partials reconstruct the native BE matrix.
                if args.backend != "ml":
                    difference = a + e / .001 - problem.get_jacobian(x, dx, .001)
                    ssa['newton_reconstruction_max_error'] = float(np.max(abs(difference.data), initial=0.))
                    assert ssa['newton_reconstruction_max_error'] < 1e-8
                start = time.perf_counter()
                modes = linalg.eigvals(a.toarray(), -e.toarray())
                ssa['eigensolve_s'] = time.perf_counter() - start
                finite = modes[np.isfinite(modes)]
                ssa['finite_modes'] = [[float(z.real), float(z.imag)] for z in finite]
            solver_cls=BackEulerImplicitIntegration if args.backend=='ml' else NativeDispatchSolver
            solver=solver_cls(problem,0.,args.end,.001,40,tolerance=1e-8)
            start = time.perf_counter()
            if args.matched_newton:
                t, y, corrections = simulate_matched(problem, solver)
                initialized = converged = True
            else:
                t, y, initialized, converged = solver.simulate()
            simulation = time.perf_counter()-start
            assert initialized and converged and len(t)==int(np.ceil(args.end/.001))+1,(initialized,converged,len(t))
            assert np.all(np.isfinite(y)) and np.max(abs(y-y[0]))>1e-6
            record={'warmup':repeat==0,'preparation_s':preparation,'worker_compilation_s':compile_seconds,'rhs_s':float(np.median(samples)),'rhs_samples_s':samples,'fused_rhs_s':float(np.median(fused_samples)),'simulation_s':simulation,'variables':len(x),'derivatives':len(dx),'initial_residual':float(np.max(abs(initial))),'rhs_reference_error':error,'newton_directional_fd_error':jacobian_error,'solver_timers_s':dict(solver._timings)}
            if args.ssa:
                record['ssa'] = ssa
            if args.matched_newton:
                record.update(jacobians=corrections, factor_reuse_hits=0)
            elif args.backend!='ml':record.update(jacobians=solver._last_jacobian_evaluations,factor_reuse_hits=solver._last_factorization_reuse_hits)
            report['runs'].append(record);output.write_text(json.dumps(report,indent=2))
            ids=sorted(problem._uid2idx_vars,key=problem._uid2idx_vars.get)
            np.savez_compressed(RESULTS_DIR/f'{PREFIX}_{args.backend}{suffix}_trajectory.npz',t=t,y=y,uids=np.array([str(u) for u in ids]))
            print('RUN',args.backend,repeat,json.dumps(record),flush=True)
        report['medians']={k:float(np.median([r[k] for r in report['runs'][1:]])) for k in ['preparation_s','rhs_s','fused_rhs_s','simulation_s']}
        output.write_text(json.dumps(report,indent=2));print('DONE',args.backend,json.dumps(report['medians']),flush=True)

if __name__=='__main__':main()
