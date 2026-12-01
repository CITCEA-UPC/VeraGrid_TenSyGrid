
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import sys,time,json
from pathlib import Path
ROOT=(Path(__file__).resolve().parents[4].parent / 'VeraGrid');sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import VeraGridEngine.api as vge
from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae import RmsProblemDae
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import run_dense_small_signal_stability
from benchmarks.dynamics_andes.small_signal.IEEE14.ieee14_benchmark_case import _assign_ieee14_rms_models
from threadpoolctl import threadpool_limits
import numpy as np

with threadpool_limits(limits=1,user_api='blas'):
    grid=vge.open_file(str(ROOT/'trunk/dynamics/small_signal/ieee14_rms_sss.veragrid'))
    print('SAVED',len(grid.buses),len(grid.generators),[(g.name,sum(len(b.state_vars) for b in g.rms_model.get_all_blocks()),sum(len(b.diff_vars) for b in g.rms_model.get_all_blocks())) for g in grid.generators],flush=True)
    _assign_ieee14_rms_models(grid)
    pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-9,max_iter=50));assert pf.converged
    start=time.perf_counter();p=RmsProblemDae(grid=grid,options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.PowerBalance,tolerance=1e-8,max_iter=50,block_string_cache_path=str((CACHE_DIR / 'ieee14_cache.sqlite'))),pf_results=pf);p.set_events_group(RmsEventsGroup('benchmark'))
    x,dx=p.get_x0(),p.get_dx0();r=np.r_[p.rhs_state(x,dx),p.rhs_algebraic(x,dx)]
    print('MODEL',len(x),p.get_states_number(),p.get_diff_var_number(),'residual',float(np.max(abs(r))),'build',time.perf_counter()-start,flush=True)
    for i in range(4):
        start=time.perf_counter();result=run_dense_small_signal_stability(p,x,dx);print('SSA',i,time.perf_counter()-start,'modes',len(result[0]),flush=True)
