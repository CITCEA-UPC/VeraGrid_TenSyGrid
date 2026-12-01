"""Check exact explicit-state conversion of the saved closed-loop controller case."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import sys,time,json,copy
from pathlib import Path
ROOT=(Path(__file__).resolve().parents[4].parent / 'VeraGrid');sys.path.insert(0,str(ROOT/'src'))
import VeraGridEngine.api as vge
from controlled_power_adapter import adapt_native,SeededDae
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Utils.Symbolic.block_helpers import to_explicit
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import run_dense_small_signal_stability,compute_state_matrix
from scipy import linalg,sparse
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
import numpy as np

with threadpool_limits(limits=1,user_api='blas'):
    grid=vge.open_file(str((DATA_DIR / 'controlled_fixture.veragrid')));adapt_native(grid)
    for device in grid.get_injection_devices_iter():
        if not device.rms_model.empty():
            device.rms_model.unify_blocks()
            used={v.uid for eq in device.rms_model.state_eqs+device.rms_model.algebraic_eqs for v in eq.get_vars()}
            print('DIFF_USED',len(device.rms_model.diff_vars),sum(v.uid in used for v in device.rms_model.diff_vars),flush=True)
            device.rms_model.diff_vars=[v for v in device.rms_model.diff_vars if v.uid in used]
            to_explicit(device.rms_model,grid.var_factory)
            for block in device.rms_model.get_all_blocks():
                for var in block.state_vars+block.algebraic_vars+block.diff_vars:
                    var.name=f'v_{var.uid}'
    pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8));assert pf.converged
    start=time.perf_counter();p=SeededDae(grid=grid,options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.PowerBalance,tolerance=1e-8,max_iter=50,block_string_cache_path=str((CACHE_DIR / 'zero_diff_cache.sqlite'))),pf_results=pf);p.set_events_group(RmsEventsGroup('benchmark'))
    x,dx=p.get_x0(),p.get_dx0();r=np.r_[p.rhs_state(x,dx),p.rhs_algebraic(x,dx)]
    print('MODEL',len(x),'states',p.get_states_number(),'diff',p.get_diff_var_number(),'residual',float(np.max(abs(r))),'seconds',time.perf_counter()-start,flush=True)
    start=time.perf_counter();result=run_dense_small_signal_stability(p,x,dx);print('SSA',time.perf_counter()-start,'modes',len(result[0]),flush=True)
    output=dict(variables=len(x),states=p.get_states_number(),diff=p.get_diff_var_number(),residual_inf=float(np.max(abs(r))),eigenvalues=[[float(v.real),float(v.imag)] for v in result[0]])
    (RESULTS_DIR / 'zero_diff_probe_results.json').write_text(json.dumps(output,indent=2))
