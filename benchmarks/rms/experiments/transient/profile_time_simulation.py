"""Profile matched DAE, symbolic Phasor and multilinear disturbed transients.

Built-in solver timers are measured without cProfile; separate final runs provide
call profiles. Nested timers are reported separately and must not be added.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from _paths import RESULTS_DIR
import copy,cProfile,json,pstats,time,io
import numpy as np
from threadpoolctl import threadpool_limits
from benchmark_controlled_pipeline import prepare,vge
from controlled_matched_probe import SeededDae,adapt_native
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
from VeraGridEngine.Devices.Events.rms_event import RmsEvent
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup

def main():
    report={'case':'Christoph full controllers, +1% active load at .05 s; .5 s, h=.001, tolerance=1e-8','runs':[],'timer_note':'rhs_time, jacobian_time, linear_solver_time and lag_update_time are distinct solver regions. rhs_evaluation_time and jacobian_blocks_time are nested. Method timers are nested too.'}
    with threadpool_limits(limits=1):
        grid,pf,_,_=prepare()
        def options(kind):
            o=vge.RmsOptions(problem_type=kind,tolerance=1e-8,max_iter=30)
            if hasattr(o,'use_noise'):o.use_noise=False
            return o
        seed=vge.RmsProblemMultilinear(grid=copy.deepcopy(grid),options=options(vge.RmsProblemTypes.Multilinear),pf_results=pf)
        pv,value=next((v,float(z)) for v,z in zip(seed._variable_parameters,seed._variable_parameters_values) if v.name=='Pl0')
        group=RmsEventsGroup('profile load step');grid.add_rms_event(RmsEvent(device=grid.loads[0],parameter=pv,time=.05,value=value*1.01,group=group))
        variants={'dae':(SeededDae,vge.RmsProblemTypes.PowerBalance),'ml':(vge.RmsProblemMultilinear,vge.RmsProblemTypes.Multilinear),'phasor':(RmsProblemPhasor,vge.RmsProblemTypes.CurrentBalance)}
        for repeat in range(5):
            trajectories={}
            for name in (list(variants) if repeat%2==0 else list(reversed(variants))):
                cls,kind=variants[name];method_times={};counts={};durations={}
                def wrapper(method,label):
                    def timed(self,*a,**kw):
                        start=time.perf_counter()
                        try:return method(self,*a,**kw)
                        finally:
                            duration=time.perf_counter()-start
                            method_times[label]=method_times.get(label,0.)+duration
                            durations.setdefault(label,[]).append(duration)
                            counts[label]=counts.get(label,0)+1
                    return timed
                names=['rhs_state','rhs_algebraic','evaluate_rhs','evaluate_jacobian_partials','get_j22','get_dx','update_variable_params','update','build_multilinear_matrices']
                tracked=type('Profiled'+cls.__name__,(cls,),{n:wrapper(getattr(cls,n),n) for n in names if hasattr(cls,n)})
                owned=copy.deepcopy(grid)
                if name=='dae':adapt_native(owned)
                p=tracked(grid=owned,options=options(kind),pf_results=pf)
                if name=='dae':p.set_events_group(group)
                method_times.clear();counts.clear();durations.clear()
                solver=BackEulerImplicitIntegration(p,0.,.5,.001,30,tolerance=1e-8)
                profiler=cProfile.Profile() if repeat==4 else None
                if profiler:profiler.enable()
                start=time.perf_counter();t,y,initialized,converged=solver.simulate();elapsed=time.perf_counter()-start
                if profiler:
                    profiler.disable();profiler.dump_stats(str(RESULTS_DIR/f'time_profile_{name}.prof'))
                    out=io.StringIO();pstats.Stats(profiler,stream=out).strip_dirs().sort_stats('cumulative').print_stats(65)
                    (RESULTS_DIR/f'time_profile_{name}.txt').write_text(out.getvalue())
                assert initialized and converged and len(t)==501
                trajectories[name]=(p,y)
                record={'repeat':repeat,'warmup':repeat==0,'cprofile':repeat==4,'variant':name,'simulation_s':elapsed,'solver_timers_s':dict(solver._timings),'method_timers_s':method_times.copy(),'method_counts':counts.copy(),'slowest_method_calls_s':{k:sorted(v,reverse=True)[:3] for k,v in durations.items()},'variables':len(p.get_x0()),'derivatives':p.get_diff_var_number()}
                report['runs'].append(record);print(json.dumps(record),flush=True)
            pa,ya=trajectories['ml']
            for name,(pb,yb) in trajectories.items():
                shared=sorted(set(pa._uid2idx_vars)&set(pb._uid2idx_vars))
                a=ya[:,[pa._uid2idx_vars[u] for u in shared]];b=yb[:,[pb._uid2idx_vars[u] for u in shared]]
                np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-7)
                report.setdefault('trajectory_max_abs_error',{})[name]=float(np.max(abs(a-b)))
        report['medians']={}
        for name in variants:
            runs=[r for r in report['runs'] if r['variant']==name and not r['warmup'] and not r['cprofile']]
            report['medians'][name]={'simulation_s':float(np.median([r['simulation_s'] for r in runs]))}
            for key in ['solver_timers_s','method_timers_s']:
                report['medians'][name][key]={k:float(np.median([r[key].get(k,0.) for r in runs])) for k in runs[0][key]}
        (RESULTS_DIR/'time_profile_results.json').write_text(json.dumps(report,indent=2))
        print('MEDIANS',json.dumps(report['medians']),flush=True)
if __name__=='__main__':main()
