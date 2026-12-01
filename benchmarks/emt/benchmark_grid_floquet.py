"""Complete monodromy and multiplier comparison on the controlled IEEE9 EMT grid."""
import sys,json,time
from pathlib import Path
import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment
from benchmark_grid_multilinear import main as capture
from VeraGridEngine.Simulations.EMT.initialization_emt import _emt_is_absolute_angle
from VeraGridEngine.Simulations.SmallSignalStabilityEmt.emt_consistent_tangent import build_consistent_emt_tangent,ProjectedEmtFloquetOperator
from VeraGridEngine.Simulations.SmallSignalStabilityEmt.emt_floquet_operator import BlockEmtFloquetOperator


def floquet(report,problems,solvers,trajectories,args):
    p=problems['non_ml'];t,y,dy=trajectories['non_ml']
    period=1./p.grid.fBase
    if not np.isclose(args.steps*args.h,period,rtol=1e-10,atol=1e-12):
        raise ValueError('Capture must span one grid-frequency period')
    difference=y[-1]-y[0]
    angles=[i for i,v in enumerate(p.get_state_vars()) if _emt_is_absolute_angle(v)]
    difference[angles]=(difference[angles]+np.pi)%(2*np.pi)-np.pi
    scaled=abs(difference)/np.maximum(1.,np.maximum(abs(y[-1]),abs(y[0])))
    result={'period_s':period,'phase_wrapped_state_indices':angles,
            'orbit_closure_max_scaled_error':float(np.max(scaled)),
            'orbit_closure_max_abs_error':float(np.max(abs(difference))),
            'closure_tolerance':1e-3,'backends':{},'eigenproblem':'Dense monodromy on consistent DAE tangent; full spectrum',
            'trajectory_capture_included_in_pipeline':True}
    output=Path(__file__).with_name('grid_floquet_results.json')
    if result['orbit_closure_max_scaled_error']>result['closure_tolerance']:
        result['status']='capture_is_not_periodic_enough';output.write_text(json.dumps(result,indent=2))
        raise RuntimeError('Orbit closure too large for Floquet: '+str(result['orbit_closure_max_scaled_error']))
    output.write_text(json.dumps(result,indent=2))
    print('ORBIT_CLOSURE',result['orbit_closure_max_scaled_error'],flush=True)
    values={};matrices={};bases={}
    constants=np.array([float(v.value) for v in p.get_parameters_values()])
    for name in ['non_ml','ml']:
        problem=problems[name];method=problem.options.integration_method
        setup=time.perf_counter()
        evaluate=(solvers[name].jit_jacobian_symbolic[f'{method}_True'].evaluate if name=='non_ml'
                  else problem.get_floquet_jacobian_evaluator())
        evaluator_setup=time.perf_counter()-setup
        timings=[]
        for repeat in range(args.repeats):
            phases={};start=time.perf_counter()
            tangent=build_consistent_emt_tangent(problem,y,dy,t,args.h,evaluate,constants,
                                               problem.get_variable_parameter_number())
            phases['consistent_tangent_s']=time.perf_counter()-start
            start=time.perf_counter()
            full=BlockEmtFloquetOperator(problem,y,args.h,problem.get_states_number(),method,
                jac_evaluator=evaluate,static_params=constants,n_event_params=problem.get_variable_parameter_number(),
                t_trajectory=t,d_trajectory=dy,initial_tangent_derivative=tangent.initial_derivative_map)
            phases['jacobians_and_lu_s']=time.perf_counter()-start
            projected=ProjectedEmtFloquetOperator(full,tangent.basis)
            start=time.perf_counter();matrix=projected.matmat(np.eye(projected.shape[0]))
            phases['monodromy_propagation_s']=time.perf_counter()-start
            start=time.perf_counter();eigenvalues=linalg.eigvals(matrix)
            phases['eigensolve_s']=time.perf_counter()-start
            assert np.all(np.isfinite(matrix)) and np.all(np.isfinite(eigenvalues))
            phases['floquet_s']=sum(phases.values());timings.append(phases)
            print('FLOQUET',name,repeat,'dimension',projected.shape[0],phases,flush=True)
        record={'evaluator_setup_s':evaluator_setup,'tangent_dimension':projected.shape[0],
                'samples':timings,'medians':{k:float(np.median([v[k] for v in timings])) for k in timings[0]},
                'multipliers':[[float(v.real),float(v.imag)] for v in eigenvalues]}
        record['warm_pipeline_s']=record['medians']['floquet_s']+report['backends'][name]['simulation_median_s']
        record['capture_median_s']=report['backends'][name]['simulation_median_s']
        record['initial_s_phi_setup_s']=report['backends'][name].get('floquet_setup_s',0.)
        record['pipeline_with_initial_s_phi_s']=record['warm_pipeline_s']+record['initial_s_phi_setup_s']
        result['backends'][name]=record
        values[name],matrices[name],bases[name]=eigenvalues,matrix,tangent.basis
        output.write_text(json.dumps(result,indent=2))
    a,b=values['non_ml'],values['ml'];assert len(a)==len(b)
    rows,cols=linear_sum_assignment(abs(a[:,None]-b[None,:]))
    result['multiplier_max_abs_error']=float(np.max(abs(a[rows]-b[cols])))
    result['tangent_projector_max_abs_error']=float(np.max(abs(bases['non_ml']@bases['non_ml'].T-bases['ml']@bases['ml'].T)))
    # Transform ML's tangent coordinates into the non-ML basis before comparison.
    change=bases['non_ml'].T@bases['ml']
    result['monodromy_max_abs_error']=float(np.max(abs(matrices['non_ml']-change@matrices['ml']@change.T)))
    np.testing.assert_allclose(a[rows],b[cols],rtol=1e-5,atol=1e-7)
    result['status']='complete';output.write_text(json.dumps(result,indent=2))
    np.savez_compressed(output.with_suffix('.npz'),non_ml=matrices['non_ml'],ml=matrices['ml'],non_ml_basis=bases['non_ml'],ml_basis=bases['ml'])
    print('FLOQUET_DONE',json.dumps(result),flush=True)


if __name__=='__main__':
    if '--h' not in sys.argv:sys.argv.extend(['--h',str(1./(60.*400))])
    if '--steps' not in sys.argv:sys.argv.extend(['--steps','400'])
    if '--repeats' not in sys.argv:sys.argv.extend(['--repeats','3'])
    capture(postprocess=floquet)
