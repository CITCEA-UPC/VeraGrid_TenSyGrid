"""Profile native zero-derivative-input SSA on fully controlled IEEE14."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import sys,time,json,copy,hashlib,subprocess
from pathlib import Path
ROOT=(Path(__file__).resolve().parents[3].parent / 'VeraGrid');sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import VeraGridEngine.api as vge
from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae import RmsProblemDae
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Utils.Symbolic.block_helpers import to_implicit
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import run_dense_small_signal_stability,compute_state_matrix,compute_participation_factors_generalized,select_eigs_without_conjugates,compute_damping_ratios_and_frequencies
from benchmarks.dynamics_andes.small_signal.IEEE14.ieee14_benchmark_case import _assign_ieee14_rms_models
from scipy import linalg,sparse
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
import numpy as np


class ZeroDiffDae(RmsProblemDae):
    """Fail if the zero-diff SSA workflow unexpectedly requests E."""
    __slots__=()
    def get_E_matrix(self,x,dx):
        raise AssertionError('Zero-diff SSA should not request E')


def build(grid,pf,implicit):
    start=time.perf_counter();grid=copy.deepcopy(grid)
    if implicit:
        for device in grid.get_injection_devices_iter():
            if not device.rms_model.empty():to_implicit(device.rms_model,grid.var_factory)
    adapter=time.perf_counter()-start
    start=time.perf_counter();cls=RmsProblemDae if implicit else ZeroDiffDae
    problem=cls(grid=grid,options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.PowerBalance,tolerance=1e-8,max_iter=50,
       block_string_cache_path=str((CACHE_DIR / 'ieee14_cache.sqlite'))),pf_results=pf)
    problem.set_events_group(RmsEventsGroup('benchmark'))
    construction=time.perf_counter()-start
    x,dx=problem.get_x0(),problem.get_dx0()
    state=problem.rhs_state(x,dx) if problem.get_states_number() else []
    residual=np.r_[state,problem.rhs_algebraic(x,dx)]
    assert np.max(abs(residual))<1e-8
    return problem,x,dx,dict(copy_and_formulation_s=adapter,construction_and_compilation_s=construction,
       variables=len(x),states=problem.get_states_number(),derivative_inputs=problem.get_diff_var_number(),residual_inf=float(np.max(abs(residual))))


def implicit_ssa(problem,x,dx):
    """Evaluate the unchanged pencil without adding diagonal regularization."""
    start=time.perf_counter();e=problem.get_E_matrix(x,dx);a=problem.get_static_state_matrix(x,dx);assembly=time.perf_counter()-start
    start=time.perf_counter();e=sparse.csc_matrix(e).toarray();a=sparse.csc_matrix(a).toarray()
    values,left,right=linalg.eig(a,-e,left=True,right=True);finite=np.isfinite(values)
    values=values[finite];left=left[:,finite];right=right[:,finite]
    participation=compute_participation_factors_generalized(right,left.conj(),e)
    compute_damping_ratios_and_frequencies(values,select_eigs_without_conjugates(values))
    assert np.all(np.isfinite(participation))
    eigen=time.perf_counter()-start
    return values,dict(matrix_assembly_s=assembly,eigensolve_and_postprocess_s=eigen,ssa_s=assembly+eigen)


def main():
    path=ROOT/'trunk/dynamics/small_signal/ieee14_rms_sss.veragrid'
    output=(RESULTS_DIR / 'zero_diff_ieee14_results.json')
    report=dict(engine=vge.__file__,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      grid=str(path),grid_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),buses=14,generators=5,
      models='GENROU + TGOV1 on all five generators; four ESST3A and one EXST1 exciters; all dynamic states explicit',
      controls='Active machine/governor/exciter dynamics; no frozen torque or field',blas_threads=1,
      comparison='Exact to_implicit reformulation of same device equations; implicit full-pencil and native explicit reduced-state solvers both return finite modes and participation factors',
      E_not_called_on_zero_diff_path=True,cache='Existing library/disk caches; one warm-up pair then seven alternating-order pairs',runs=[])
    with threadpool_limits(limits=1,user_api='blas'):
        for repeat in range(8):
            start=time.perf_counter();grid=vge.open_file(str(path));load=time.perf_counter()-start
            start=time.perf_counter();_assign_ieee14_rms_models(grid);setup=time.perf_counter()-start
            start=time.perf_counter();pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-9,max_iter=50));pf_time=time.perf_counter()-start;assert pf.converged
            records={};spectra={};points={}
            order=[False,True] if repeat%2==0 else [True,False]
            for implicit in order:
                name='implicit' if implicit else 'zero_diff_explicit'
                problem,x,dx,record=build(grid,pf,implicit)
                points[name]={uid:float(x[index]) for uid,index in problem._uid2idx_vars.items()}
                if implicit:
                    spectra[name],timings=implicit_ssa(problem,x,dx);record.update(timings)
                else:
                    assert problem.get_diff_var_number()==0 and problem.get_states_number()==56
                    start=time.perf_counter();result=run_dense_small_signal_stability(problem,x,dx);record['ssa_s']=time.perf_counter()-start;spectra[name]=result[0]
                    start=time.perf_counter();compute_state_matrix(problem,x,dx);record['reduced_matrix_s']=time.perf_counter()-start
                record.update(load_s=load,model_setup_s=setup,power_flow_s=pf_time)
                record['pipeline_s']=load+setup+pf_time+record['copy_and_formulation_s']+record['construction_and_compilation_s']+record['ssa_s']
                record['finite_modes']=len(spectra[name]);records[name]=record
            p,m=spectra['zero_diff_explicit'],spectra['implicit'];assert len(p)==len(m)==56
            rows,cols=linear_sum_assignment(abs(p[:,None]-m[None,:]));errors=abs(p[rows]-m[cols])
            assert np.all(errors<1e-6+1e-7*abs(p[rows]))
            shared=set(points['zero_diff_explicit'])&set(points['implicit'])
            point_error=max(abs(points['zero_diff_explicit'][uid]-points['implicit'][uid]) for uid in shared)
            assert point_error<1e-8
            run=dict(warmup=repeat==0,index=repeat,backends=records,eigenvalue_max_abs_error=float(np.max(errors)),shared_initial_point_max_abs_error=point_error)
            report['runs'].append(run);output.write_text(json.dumps(report,indent=2));print('PAIR',repeat,json.dumps(run),flush=True)
        report['medians']={name:{key:float(np.median([run['backends'][name][key] for run in report['runs'][1:]])) for key in report['runs'][1]['backends'][name]} for name in ['zero_diff_explicit','implicit']}
        output.write_text(json.dumps(report,indent=2));print('DONE',json.dumps(report['medians']),flush=True)


if __name__=='__main__':main()
