"""Matched controlled transient: standard power-balance DAE versus S/Phi ML."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import copy,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from benchmark_controlled_pipeline import prepare,vge
from controlled_matched_probe import SeededDae, adapt_native
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
from VeraGridEngine.Devices.Events.rms_event import RmsEvent

def main():
    report={'case':'Christoph: 6 buses, full generator/governor/exciter/PSS','disturbance':'First load active power +1% at 0.05 s','solver':'Backward Euler, h=0.001 s, tolerance=1e-8, max_iter=30, noise disabled','runs':[]}
    with threadpool_limits(limits=1):
        grid,pf,common,_=prepare()
        def opts(kind=vge.RmsProblemTypes.Multilinear):
            options = vge.RmsOptions(problem_type=kind, tolerance=1e-8, max_iter=30)
            if hasattr(options, "use_noise"):
                options.use_noise = False
            return options
        seed=vge.RmsProblemMultilinear(grid=copy.deepcopy(grid),options=opts(),pf_results=pf)
        pv,value=next((v,float(value)) for v,value in zip(seed._variable_parameters,seed._variable_parameters_values) if v.name=='Pl0')
        group=RmsEventsGroup('transient benchmark')
        grid.add_rms_event(RmsEvent(device=grid.loads[0],parameter=pv,time=.05,value=value*1.01,group=group))
        report['load_parameter_before_after']=[value,value*1.01]
        for repeat in range(4):
            outputs={};record={'warmup':repeat==0,'timings':{}}
            for name,cls in ([('dae',SeededDae),('multilinear',vge.RmsProblemMultilinear)] if repeat%2==0 else [('multilinear',vge.RmsProblemMultilinear),('dae',SeededDae)]):
                owned=copy.deepcopy(grid);start=time.perf_counter()
                if name=='dae': adapt_native(owned)
                p=cls(grid=owned,options=opts(vge.RmsProblemTypes.PowerBalance if name=='dae' else vge.RmsProblemTypes.Multilinear),pf_results=pf)
                if name=='dae': p.set_events_group(group)
                build=time.perf_counter()-start
                counts={'rhs':0,'jacobian':0}
                # Count without altering problem instance methods (slotted classes).
                class CountingSolver(BackEulerImplicitIntegration):
                    def _rhs_implicit(self,*args,**kwargs):
                        counts['rhs']+=1
                        return super()._rhs_implicit(*args,**kwargs)
                    def _jacobian_implicit(self,*args,**kwargs):
                        counts['jacobian']+=1
                        return super()._jacobian_implicit(*args,**kwargs)
                start=time.perf_counter();solver=CountingSolver(p,0.,.5,.001,30,tolerance=1e-8)
                t,y,initialized,converged=solver.simulate();solve=time.perf_counter()-start
                assert initialized and converged,(name,initialized,converged)
                assert len(t)==501 and np.all(np.isfinite(y)),(name,len(t))
                outputs[name]=(t,y,p)
                record['timings'][name]={'construction_s':build,'simulation_s':solve,'total_s':build+solve,**counts}
                print('RUN',repeat,name,record['timings'][name],flush=True)
            ta,ya,pa=outputs['dae'];tb,yb,pb=outputs['multilinear']
            shared=sorted(set(pa._uid2idx_vars)&set(pb._uid2idx_vars))
            ya=ya[:,[pa._uid2idx_vars[u] for u in shared]]
            yb=yb[:,[pb._uid2idx_vars[u] for u in shared]]
            np.testing.assert_allclose(ta,tb,atol=0,rtol=0)
            np.testing.assert_allclose(ya,yb,atol=1e-7,rtol=1e-7)
            record['max_abs_trajectory_difference']=float(np.max(abs(ya-yb)))
            record['max_trajectory_change']=float(np.max(abs(ya-ya[0])))
            report['variables']=ya.shape[1];report['derivative_inputs']=pa.get_diff_var_number();report['runs'].append(record)
            (RESULTS_DIR / 'time_simulation_dae_results.json').write_text(json.dumps(report,indent=2))
            np.savez_compressed((RESULTS_DIR / 'time_simulation_dae_trajectories.npz'),t=ta,dae=ya,multilinear=yb)
        report['medians']={name:{key:float(np.median([r['timings'][name][key] for r in report['runs'][1:]])) for key in report['runs'][1]['timings'][name]} for name in ['dae','multilinear']}
        (RESULTS_DIR / 'time_simulation_dae_results.json').write_text(json.dumps(report,indent=2))
        print('DONE',json.dumps(report['medians']),flush=True)
if __name__=='__main__':main()
