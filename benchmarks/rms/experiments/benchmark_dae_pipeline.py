"""Time the native explicit-state power-balance DAE SSA workflow."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import json
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from benchmark_large_grids import ROOT, vge, attach_device
from VeraGridEngine.Utils.Symbolic.bus_rms_template import initialize_bus_rms
from VeraGridEngine.Templates.Rms.genqec_exc_gov_sat_template_references import get_genqec_rms
from VeraGridEngine.Templates.Rms.line_rms_template import get_line_rms_template
from VeraGridEngine.Templates.Rms.load_rms_template import get_load_rms_template
from VeraGridEngine.Templates.Rms.transformer_rms_template_legacy import initialize_trafo_rms
from VeraGridEngine.Utils.Symbolic.block import Block, find_name_in_block
from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae import RmsProblemDae
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import run_dense_small_signal_stability, compute_state_matrix


def setup(grid):
    for bus in grid.buses:
        initialize_bus_rms(bus, grid.var_factory)
    for index, gen in enumerate(grid.generators):
        model = get_genqec_rms(grid.var_factory, name=f'generator_{index}').block
        model.name = f'generator_{index}'
        model.event_dict[model.in_vars[2]] = find_name_in_block('Te', model)
        model.event_dict[model.in_vars[3]] = find_name_in_block('IRPu', model)
        attach_device(grid, gen, model, [gen.bus], implicit=False)
    for index, line in enumerate(grid.lines):
        attach_device(grid, line, get_line_rms_template(grid.var_factory, name=f'line_{index}').block,
                      [line.bus_from, line.bus_to], implicit=False)
    for index, load in enumerate(grid.loads):
        attach_device(grid, load, get_load_rms_template(grid.var_factory, name=f'load_{index}').block,
                      [load.bus], implicit=False)
    for trafo in grid.transformers2w:
        attach_device(grid, trafo, initialize_trafo_rms(trafo, grid.var_factory, Sbase=grid.Sbase,
                      use_phasor_template=False).block, [trafo.bus_from, trafo.bus_to], implicit=False)
    for index, shunt in enumerate(grid.shunts):
        attach_device(grid, shunt, vge.get_shunt_template(grid.var_factory, name=f'shunt_{index}', phasor=False).block,
                      [shunt.bus], implicit=False)


def main():
    output=(RESULTS_DIR / 'dae_pipeline_results.json')
    report=dict(model='Native sixth-order GENQEC reference; explicit states; fixed PF-seeded torque and field',
                formulation='PowerBalance RmsProblemDae; polar bus voltages', blas_threads=1, cases=[])
    with threadpool_limits(limits=1, user_api='blas'):
        for label, path in [('IEEE39',ROOT/'Grids_and_profiles/grids/IEEE39.gridcal'),('IEEE118',ROOT/'src/tests/data/grids/RAW/IEEE 118 Bus.raw')]:
            start=time.perf_counter();grid=vge.open_file(str(path));load=time.perf_counter()-start
            start=time.perf_counter()
            for devices in (grid.buses,grid.generators,grid.lines,grid.loads,grid.transformers2w,grid.shunts):
                for device in devices:device.rms_model=Block()
            setup(grid);models=time.perf_counter()-start
            start=time.perf_counter();pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8,max_iter=50));pf_time=time.perf_counter()-start
            assert pf.converged
            start=time.perf_counter();problem=RmsProblemDae(grid=grid,options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.PowerBalance,tolerance=1e-8,max_iter=30),pf_results=pf);problem.set_events_group(RmsEventsGroup("benchmark"));construction=time.perf_counter()-start
            x,dx=problem.get_x0(),problem.get_dx0()
            initial=np.r_[problem.rhs_state(x,dx),problem.rhs_algebraic(x,dx)]
            print('BUILT',label,len(x),problem.get_states_number(),'residual',float(np.max(abs(initial))),flush=True)
            if not np.all(np.isfinite(initial)) or np.max(abs(initial))>1e-6:raise RuntimeError('Not at equilibrium')
            runs=[]
            for repeat in range(3):
                start=time.perf_counter();result=run_dense_small_signal_stability(problem,x,dx);ssa=time.perf_counter()-start
                runs.append(ssa);print('SSA',label,repeat,ssa,flush=True)
            reduction=[]
            for repeat in range(3):
                start=time.perf_counter();compute_state_matrix(problem,x,dx);reduction.append(time.perf_counter()-start)
            median=float(np.median(runs))
            case=dict(case=label,variables=len(x),states=problem.get_states_number(),derivative_inputs=problem.get_diff_var_number(),
                      initial_residual_inf=float(np.max(abs(initial))),load_s=load,model_setup_s=models,power_flow_s=pf_time,
                      construction_s=construction,median_ssa_s=median,ssa_samples_s=runs,median_reduced_matrix_s=float(np.median(reduction)),
                      first_pipeline_s=load+models+pf_time+construction+runs[0],pipeline_using_median_ssa_s=load+models+pf_time+construction+median,
                      finite_modes=int(np.count_nonzero(np.isfinite(result[0]))))
            report['cases'].append(case);output.write_text(json.dumps(report,indent=2));print('RESULT',json.dumps(case),flush=True)


if __name__=='__main__':main()
