"""Real IEEE9 EMT grid: matched non-ML/ML capture and Floquet Jacobian benchmark.

Both time captures use the same compiled-symbolic solver. Only the Floquet Jacobian backend
changes; this deliberately does not attribute transient solver gains to S/Phi.
"""
import sys,os,argparse,copy,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('VERAGRID_EMT_INIT_CACHE_DIR',str(ROOT/'benchmarks/rms/data/cache/emt_initialization'))
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
import VeraGridEngine.api as vge
from VeraGridEngine.Simulations.EMT.problems.emt_problem_dae import EmtProblemDae
from VeraGridEngine.Simulations.EMT.problems.emt_problem_multilinear import EmtProblemMultilinear
from VeraGridEngine.Simulations.EMT.solvers.jit_symbolic_solver import JitSymbolicSolver
from VeraGridEngine.Simulations.EMT.emt_options import EmtOptions
from VeraGridEngine.Utils.Symbolic.block_multilinearization import multilinearize_block
from VeraGridEngine.Utils.Symbolic.templates_common_functions import set_emt_model
from VeraGridEngine.enumerations import EmtProblemTypes,EmtInitializationMethod,DynamicIntegrationMethod,EmtSolverTypes


def main(postprocess=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=400)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--h',type=float,default=5e-5)
    args=parser.parse_args()
    source=ROOT/'Grids_and_profiles/grids/IEEE 9 Bus EMT Multilinear.veragrid'
    output=Path(__file__).with_name('grid_multilinear_results.json')
    report={'source':str(source.relative_to(ROOT)),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'physics':'Saved complete machines, governors, exciters and stabilizers, exact auxiliary lifts applied identically to both backends; no frozen controls or selected limiter branches',
            'non_ml_backend':'Compiled symbolic discrete Jacobian',
            'method':'Trapezoidal','h_s':args.h,'steps':args.steps,'repeats':args.repeats,
            'capture_backend':'Symbolic for both, S/Phi is used only by the multilinear Floquet evaluator',
            'backends':{},'checks':[]}
    def save():output.write_text(json.dumps(report,indent=2))
    with threadpool_limits(limits=1):
        start=time.perf_counter();grid=vge.open_file(str(source))
        report['grid']={'buses':len(grid.buses),'generators':len(grid.generators),'lines':len(grid.lines),'transformers':len(grid.transformers2w),'loads':len(grid.loads),'frequency_hz':grid.fBase}
        report['original_generator_states']=[sum(len(b.state_vars) for b in g.emt_model.get_all_blocks()) for g in grid.generators]
        for devices in (grid.generators,grid.lines,grid.loads,grid.transformers2w,grid.shunts):
            for device in devices:
                if not device.emt_model.empty():
                    set_emt_model(device,multilinearize_block(device.emt_model,grid.var_factory),grid.var_factory)
        pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8,max_iter=100));assert pf.converged
        report['shared_load_lift_pf_s']=time.perf_counter()-start
        problems={};solvers={};trajectories={}
        for name,cls,kind in [('non_ml',EmtProblemDae,EmtProblemTypes.CurrentBalance),('ml',EmtProblemMultilinear,EmtProblemTypes.Multilinear)]:
            opts=EmtOptions(problem_type=kind,initialization_method=EmtInitializationMethod.Explicit,
                solver_type=EmtSolverTypes.Symbolic,integration_method=DynamicIntegrationMethod.DaeTrapezoidal,
                time_step=args.h,simulation_time=args.h*args.steps,tolerance=1e-7)
            start=time.perf_counter();p=cls(grid=copy.deepcopy(grid),options=opts,pf_results=pf)
            build=time.perf_counter()-start
            start=time.perf_counter();solver=JitSymbolicSolver(p,0.,args.steps*args.h,args.h,
                method=opts.integration_method,dense_threshold=0,newton_max_iter=30,newton_tolerance=opts.tolerance)
            kernel=time.perf_counter()-start
            print('BUILT',name,p.get_all_vars_number(),'states',p.get_states_number(),'diff',p.get_diff_var_number(),'kernel_s',kernel,flush=True)
            record={'problem_initialization_s':build,'solver_constructor_s':kernel,
                    'variables':p.get_all_vars_number(),'states':p.get_states_number(),'diff_inputs':p.get_diff_var_number(),
                    'simulation_samples_s':[],'jacobian_samples_s':[]}
            problems[name],solvers[name]=p,solver;report['backends'][name]=record;save()
            for repeat in range(args.repeats+1):
                start=time.perf_counter();t,y,dy,initialized,converged=solver.simulate();elapsed=time.perf_counter()-start
                assert initialized and converged,(name,initialized,converged,len(t))
                assert len(t)==args.steps+1 and np.all(np.isfinite(y))
                if repeat:record['simulation_samples_s'].append(elapsed)
                else:record['first_capture_including_lazy_compilation_s']=elapsed
                print('CAPTURE',name,repeat,elapsed,flush=True)
            trajectories[name]=(t,y,dy)
            record['simulation_median_s']=float(np.median(record['simulation_samples_s']));save()
        assert problems['ml'].uid2idx_vars==problems['non_ml'].uid2idx_vars
        t,y,dy=trajectories['non_ml'];mt,my,mdy=trajectories['ml']
        np.testing.assert_allclose(mt,t,atol=0,rtol=0)
        np.testing.assert_allclose(my,y,atol=1e-9,rtol=1e-9)
        report['trajectory_max_abs_error']=float(np.max(abs(my-y)))
        report['max_trajectory_change']=float(np.max(abs(y-y[0])))
        start=time.perf_counter();ml=problems['ml'].get_floquet_jacobian_evaluator()
        report['backends']['ml']['floquet_setup_s']=time.perf_counter()-start
        normal=solvers['non_ml'].jit_jacobian_symbolic[f'{problems["non_ml"].options.integration_method}_True'].evaluate
        cases=[]
        p=problems['non_ml'];constants=np.array([float(v.value) for v in p.get_parameters_values()])
        for i in range(1,len(t)):
            event=p.def_event_params_fn(p._event_params_values.copy(),float(t[i]))
            cases.append(dict(states=y[i],params=np.r_[event,constants],history=y[i-1],
                              d_history=np.pad(dy[i-1],(0,y.shape[1]-dy.shape[1])),h=args.h,history2=y[max(i-2,0)]))
        for i,kw in enumerate(cases):
            a=normal(**kw).copy();b=ml(**kw)
            delta=(a-b).tocsc();error=float(np.max(abs(delta.data),initial=0.))
            scale=float(np.max(abs(a.data),initial=0.))
            assert error<=1e-7+1e-9*scale,(i,error,scale)
            report['checks'].append({'time_s':float(t[i+1]),'max_abs_error':error,'scale':scale})
        for repeat in range(args.repeats):
            for name,fn in ([('non_ml',normal),('ml',ml)] if repeat%2==0 else [('ml',ml),('non_ml',normal)]):
                start=time.perf_counter()
                for kw in cases:fn(**kw)
                elapsed=time.perf_counter()-start
                report['backends'][name]['jacobian_samples_s'].append(elapsed)
                print('JACOBIANS',name,repeat,elapsed,flush=True)
        for record in report['backends'].values():
            record['jacobian_median_s']=float(np.median(record['jacobian_samples_s']))
            record['jacobian_median_us_per_call']=1e6*record['jacobian_median_s']/len(cases)
        report['max_abs_jacobian_error']=max(c['max_abs_error'] for c in report['checks'])
        if postprocess is not None:postprocess(report,problems,solvers,trajectories,args)
        save()
        np.savez_compressed(output.with_suffix('.npz'),time=t,non_ml=y,ml=my,derivatives=dy)
        print('DONE',json.dumps({n:r for n,r in report['backends'].items()}),'error',report['max_abs_jacobian_error'],flush=True)
if __name__=='__main__':main()
