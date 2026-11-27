"""Run the same controlled native-DAE benchmark using the full VeraGrid checkout."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import sys,time,json,copy
from pathlib import Path
ENGINE_ROOT=(Path(__file__).resolve().parents[3].parent / 'VeraGrid')
sys.path.insert(0,str(ENGINE_ROOT/'src'))
import VeraGridEngine.api as vge
assert str(ENGINE_ROOT/'src') in vge.__file__
from controlled_power_adapter import adapt_native,SeededDae
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import compute_participation_factors_generalized,select_eigs_without_conjugates,compute_damping_ratios_and_frequencies
import numpy as np
from scipy import sparse,linalg
from threadpoolctl import threadpool_limits


def main():
    output=(RESULTS_DIR / 'upstream_checkout_pipeline_results.json')
    report=dict(engine=vge.__file__,scope='Full local VeraGrid checkout; same controlled device fixture and unregularized eigensolver as comparison',samples=[])
    with threadpool_limits(limits=1,user_api='blas'):
        for repeat in range(4):
            start=time.perf_counter();grid=vge.open_file(str((DATA_DIR / 'controlled_fixture.veragrid')));phases={'load_s':time.perf_counter()-start,'model_setup_s':0.0}
            start=time.perf_counter()
            for device in grid.get_injection_devices_iter():
                for block in device.rms_model.get_all_blocks():
                    for var in block.state_vars+block.algebraic_vars+block.diff_vars:var.name=f'v_{var.uid}'
            phases['model_setup_s']=time.perf_counter()-start
            start=time.perf_counter();pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8));phases['power_flow_s']=time.perf_counter()-start;assert pf.converged
            start=time.perf_counter();grid=copy.deepcopy(grid);adapt_native(grid);phases['coordinate_adapter_and_copy_s']=time.perf_counter()-start
            start=time.perf_counter();p=SeededDae(grid=grid,options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.PowerBalance,tolerance=1e-8,max_iter=50,block_string_cache_path=str((CACHE_DIR / 'upstream_blocks_cache.sqlite'))),pf_results=pf);p.set_events_group(RmsEventsGroup('benchmark'));phases['problem_initialization_and_compilation_s']=time.perf_counter()-start
            x,dx=p.get_x0(),p.get_dx0();residual=p.rhs_algebraic(x,dx);assert np.max(abs(residual))<1e-8
            start=time.perf_counter();e=p.get_E_matrix(x,dx);a=p.get_static_state_matrix(x,dx);phases['matrix_assembly_s']=time.perf_counter()-start
            assert sparse.isspmatrix_csc(e)
            start=time.perf_counter();e=e.toarray();a=sparse.csc_matrix(a).toarray();values,left,right=linalg.eig(a,-e,left=True,right=True)
            finite=np.isfinite(values);values=values[finite];left=left[:,finite];right=right[:,finite]
            participation=compute_participation_factors_generalized(right,left.conj(),e)
            compute_damping_ratios_and_frequencies(values,select_eigs_without_conjugates(values))
            phases['eigensolve_and_postprocess_s']=time.perf_counter()-start;phases['ssa_s']=phases['matrix_assembly_s']+phases['eigensolve_and_postprocess_s']
            phases['pipeline_s']=sum(phases[key] for key in ['load_s','model_setup_s','power_flow_s','coordinate_adapter_and_copy_s','problem_initialization_and_compilation_s','matrix_assembly_s','eigensolve_and_postprocess_s'])
            report['samples'].append(dict(warmup=repeat==0,timings=phases,variables=len(x),derivatives=len(dx),finite_modes=len(values),residual_inf=float(np.max(abs(residual)))))
            output.write_text(json.dumps(report,indent=2));print('SAMPLE',repeat,json.dumps(report['samples'][-1]),flush=True)
        report['validation_eigenvalues']=[[float(value.real),float(value.imag)] for value in values]
        report['initial_bindings']={str(uid):float(x[index]) for uid,index in p._uid2idx_vars.items()}
        report['medians']={key:float(np.median([sample['timings'][key] for sample in report['samples'][1:]])) for key in phases}
        output.write_text(json.dumps(report,indent=2));print('DONE',json.dumps(report['medians']),flush=True)


if __name__=='__main__':main()
