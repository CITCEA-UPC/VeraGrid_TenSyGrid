"""Compare full native DAE and reduced multilinear finite-spectrum pipelines."""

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
from experiments.pipelines.benchmark_dae_pipeline import setup as attach_dae
from VeraGridEngine.Utils.Symbolic.block import Block
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae import RmsProblemDae
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import run_dense_small_signal_stability
sys.path.insert(0,str(ROOT))
from trunk.benchmarks.rms_descriptor import finite_descriptor_modes


class Matrices:
    """Supply an already assembled descriptor pencil to the existing reducer."""
    def __init__(self,e,a):self.e,self.a=e,a
    def get_E_matrix(self,x,dx):return self.e
    def get_static_state_matrix(self,x,dx):return self.a


def main():
    output=(RESULTS_DIR / 'dae_vs_ml_pipeline_results.json')
    report=dict(blas_threads=1,cache_policy='Existing JIT/library caches, imports excluded; three fresh problem instances per backend and case',
      native_solver='Production dense SSA: algebraic elimination, state eigensolve, left/right eigenvectors and participation',
      multilinear_solver='Existing benchmark sparse algebraic elimination plus reduced generalized eigensolve and full right eigenvectors; no left eigenvectors or participation',
      warning='Different model coordinates and auxiliary states; native 6 physical machine states, multilinear includes 2 additional trig states per machine',cases=[])
    with threadpool_limits(limits=1,user_api='blas'):
        for label,path in [('IEEE39',ROOT/'Grids_and_profiles/grids/IEEE39.gridcal'),('IEEE118',ROOT/'src/tests/data/grids/RAW/IEEE 118 Bus.raw')]:
            case=dict(case=label,backends={});spectra={}
            for name in ['dae','multilinear']:
                samples=[]
                for repeat in range(3):
                    phases={};start=time.perf_counter();grid=vge.open_file(str(path));phases['load_s']=time.perf_counter()-start
                    start=time.perf_counter()
                    for devices in (grid.buses,grid.generators,grid.lines,grid.loads,grid.transformers2w,grid.shunts):
                        for device in devices:device.rms_model=Block()
                    (attach_dae if name=='dae' else attach_rms)(grid);phases['model_setup_s']=time.perf_counter()-start
                    start=time.perf_counter();pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8,max_iter=50));phases['power_flow_s']=time.perf_counter()-start
                    assert pf.converged
                    start=time.perf_counter();opts=vge.RmsOptions(problem_type=(vge.RmsProblemTypes.PowerBalance if name=='dae' else vge.RmsProblemTypes.Multilinear),tolerance=1e-8,max_iter=30)
                    problem=(RmsProblemDae if name=='dae' else vge.RmsProblemMultilinear)(grid=grid,options=opts,pf_results=pf)
                    if name=='dae':problem.set_events_group(RmsEventsGroup('benchmark'))
                    phases['construction_s']=time.perf_counter()-start
                    x,dx=problem.get_x0(),problem.get_dx0()
                    residual=np.r_[problem.rhs_state(x,dx) if problem.get_states_number() else [],problem.rhs_algebraic(x,dx)]
                    assert np.max(abs(residual))<1e-6
                    start=time.perf_counter()
                    if name=='dae':
                        result=run_dense_small_signal_stability(problem,x,dx);values=result[0]
                    else:
                        matrix_start=time.perf_counter();e,a=problem.get_small_signal_matrices(x,dx);phases['matrix_s']=time.perf_counter()-matrix_start
                        values,_,validation=finite_descriptor_modes(Matrices(e,a),x,dx)
                    phases['ssa_s']=time.perf_counter()-start
                    phases['pipeline_s']=sum(phases[key] for key in ['load_s','model_setup_s','power_flow_s','construction_s','ssa_s'])
                    samples.append(phases);spectra[name]=values[np.isfinite(values)]
                    print('RUN',label,name,repeat,json.dumps(phases),flush=True)
                case['backends'][name]=dict(variables=len(x),states=problem.get_states_number(),derivative_inputs=problem.get_diff_var_number(),finite_modes=len(spectra[name]),
                   initial_residual_inf=float(np.max(abs(residual))),medians={key:float(np.median([sample[key] for sample in samples])) for key in samples[0]},samples=samples)
            p=spectra['dae'];m=spectra['multilinear'];p=p[abs(p)>1e-5];m=m[abs(m)>1e-5]
            rows,cols=linear_sum_assignment(abs(p[:,None]-m[None,:]))
            case['nonzero_mode_comparison']=dict(native_count=len(p),multilinear_count=len(m),max_matched_abs_error=float(np.max(abs(p[rows]-m[cols]))))
            report['cases'].append(case);output.write_text(json.dumps(report,indent=2));print('RESULT',label,json.dumps(case),flush=True)


if __name__=='__main__':main()
