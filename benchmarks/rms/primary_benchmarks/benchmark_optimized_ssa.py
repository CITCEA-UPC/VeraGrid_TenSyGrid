"""Matched full-controller RMS benchmark with identical numerical outputs."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import copy,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy import linalg,sparse
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from controlled_matched_probe import ROOT,vge,load_grid,set_models,adapt_native,SeededDae,Ref
from rms_problem_multilinear_before import RmsProblemMultilinear as BeforeMultilinear
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import compute_participation_factors_generalized,select_eigs_without_conjugates,compute_damping_ratios_and_frequencies


def prepare():
    """Retain the saved generator's complete active closed-loop controllers."""
    start=time.perf_counter();grid=load_grid('IEEE_9_Christoph.gridcal');load=time.perf_counter()-start
    start=time.perf_counter();set_models(grid)
    original_names=[]
    for device in grid.get_injection_devices_iter():
        for block in device.rms_model.get_all_blocks():
            for var in block.state_vars+block.algebraic_vars+block.diff_vars:
                original_names.append(var.name)
                var.name=f'v_{var.uid}'
    setup=time.perf_counter()-start
    start=time.perf_counter();pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8));power_flow=time.perf_counter()-start
    assert pf.converged
    return grid,pf,dict(load_s=load,model_setup_s=setup,power_flow_s=power_flow),original_names


def evaluate(grid,pf,name):
    """Use identical eigensolver, vector and participation outputs for both pencils."""
    phases={};start=time.perf_counter();owned=copy.deepcopy(grid)
    # Both backends use identical rectangular device equations.
    phases['coordinate_adapter_and_copy_s']=time.perf_counter()-start
    start=time.perf_counter();kind=vge.RmsProblemTypes.Multilinear
    cls=BeforeMultilinear if name=='before' else vge.RmsProblemMultilinear
    options=vge.RmsOptions(problem_type=kind,tolerance=1e-8,max_iter=50)
    problem=(cls(grid=owned,options=options,pf_results=pf) if name=='before' else cls(grid=owned,options=options,pf_results=pf,ssa_only=True))
    phases['problem_initialization_and_compilation_s']=time.perf_counter()-start
    x,dx=problem.get_x0(),problem.get_dx0()
    start=time.perf_counter();residual=problem.rhs_algebraic(x,dx);phases['representation_and_initial_residual_s']=time.perf_counter()-start
    assert np.max(abs(residual))<1e-8
    start=time.perf_counter();e,a=problem.get_small_signal_matrices(x,dx);phases['matrix_assembly_s']=time.perf_counter()-start
    start=time.perf_counter();e=sparse.csc_matrix(e).toarray();a=sparse.csc_matrix(a).toarray()
    values,left,right=linalg.eig(a,-e,left=True,right=True)
    finite=np.isfinite(values);values=values[finite];left=left[:,finite];right=right[:,finite]
    participation=compute_participation_factors_generalized(right,left.conj(),e)
    frequencies=compute_damping_ratios_and_frequencies(values,select_eigs_without_conjugates(values))
    phases['eigensolve_and_postprocess_s']=time.perf_counter()-start
    assert np.all(np.isfinite(participation))
    phases['ssa_s']=phases['matrix_assembly_s']+phases['eigensolve_and_postprocess_s']
    metadata=dict(variables=len(x),explicit_states=problem.get_states_number(),derivative_variables=len(dx),
                  finite_modes=len(values),initial_residual_inf=float(np.max(abs(residual))),
                  runtime_parameters={str(var.uid):float(val) for var,val in zip(problem._variable_parameters,problem._variable_parameters_values)})
    metadata['runtime_parameters'].update({str(var.uid):float(val) for var,val in zip(problem._constant_parameters,problem._constant_params)})
    point={uid:float(x[index]) for uid,index in problem._uid2idx_vars.items()}
    return phases,metadata,values,point,e,a,(participation,frequencies[0],frequencies[1])


def main():
    output=(RESULTS_DIR / 'optimized_ssa_results.json')
    report=dict(case='Saved Christoph controlled case',file='Grids_and_profiles/grids/IEEE_9_Christoph.gridcal',
      grid_sha256=hashlib.sha256((ROOT/'Grids_and_profiles/grids/IEEE_9_Christoph.gridcal').read_bytes()).hexdigest(),
      physics='Same saved generator, governor, exciter and stabilizer equations and parameters; no frozen torque or field voltage',
      native_adapter='None; before and optimized use identical device equations and ordering',
      solver='Same unregularized dense generalized eigensolver with both left/right finite eigenvectors, participation factors and damping/frequency calculation',
      blas_threads=1,cache='One warm-up pair, then fifteen alternating paired runs; imports and clean-cache JIT startup excluded',runs=[])
    with threadpool_limits(limits=1,user_api='blas'):
        for repeat in range(16):
            grid,pf,common,names=prepare();report['buses']=len(grid.buses);report['generators']=len(grid.generators)
            results={};metadata={};spectra={};points={};matrices={};postprocessing={}
            order=['before','optimized'] if repeat%2==0 else ['optimized','before']
            for name in order:
                phases,metadata[name],spectra[name],points[name],e,a,postprocessing[name]=evaluate(grid,pf,name)
                matrices[name]=(e,a)
                phases.update(common)
                phases['pipeline_s']=sum(phases[key] for key in ['load_s','model_setup_s','power_flow_s','coordinate_adapter_and_copy_s','problem_initialization_and_compilation_s','matrix_assembly_s','eigensolve_and_postprocess_s','representation_and_initial_residual_s'])
                results[name]=phases
            for reference,candidate in zip(postprocessing['before'],postprocessing['optimized']):
                np.testing.assert_allclose(reference,candidate,rtol=0,atol=0,equal_nan=True)
            np.testing.assert_array_equal(matrices['before'][0],matrices['optimized'][0])
            np.testing.assert_array_equal(matrices['before'][1],matrices['optimized'][1])
            p,m=spectra['before'],spectra['optimized'];assert len(p)==len(m)
            rows,cols=linear_sum_assignment(abs(p[:,None]-m[None,:]));errors=abs(p[rows]-m[cols])
            assert np.all(errors<=1e-6+1e-7*abs(p[rows]))
            shared=set(points['before'])&set(points['optimized'])
            point_error=max(abs(points['before'][uid]-points['optimized'][uid]) for uid in shared)
            assert point_error<1e-6
            pd=metadata['before']['runtime_parameters'];pm=metadata['optimized']['runtime_parameters']
            shared_parameters=set(pd)&set(pm)
            parameter_error=max(abs(pd[uid]-pm[uid]) for uid in shared_parameters);assert parameter_error<1e-10
            print('PARAMETERS',len(pd),len(pm),'shared',len(shared_parameters),'only_native',len(set(pd)-set(pm)),'only_ml',len(set(pm)-set(pd)),flush=True)
            metadata['before'].pop('runtime_parameters');metadata['optimized'].pop('runtime_parameters')
            record=dict(index=repeat,warmup=repeat==0,timings=results,metadata=metadata,E_A_bitwise_identical=True,participation_damping_frequency_identical=True,
                finite_eigenvalue_max_abs_error=float(np.max(errors)),shared_variable_initial_point_max_abs_error=point_error,runtime_parameter_max_abs_error=parameter_error)
            report['runs'].append(record);output.write_text(json.dumps(report,indent=2));print('PAIR',repeat,json.dumps(record),flush=True)
        report['medians']={name:{key:float(np.median([run['timings'][name][key] for run in report['runs'][1:]])) for key in report['runs'][1]['timings'][name]} for name in ['before','optimized']}
        output.write_text(json.dumps(report,indent=2));print('DONE',json.dumps(report['medians']),flush=True)


if __name__=='__main__':main()
