"""Run the complete IEEE39 fixture in a clean upstream DAE process."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from _paths import DATA_DIR,CACHE_DIR,RESULTS_DIR
ENGINE_ROOT=Path(__file__).resolve().parents[4].parent/'VeraGrid'
sys.path.insert(0,str(ENGINE_ROOT/'src'))
import VeraGridEngine.api as vge
assert str(ENGINE_ROOT/'src') in vge.__file__
from controlled_power_adapter import adapt_native,SeededDae
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Devices.Events.rms_event import RmsEvent
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
from threadpoolctl import threadpool_limits
import numpy as np,json,time
from scipy import sparse

class CompleteUpstreamDae(SeededDae):
    """Supply empty blocks missing from upstream's fully implicit raw API."""
    def evaluate_jacobian_partials(self, x, dx, derivative_base_indices=None):
        if self.get_states_number():
            return super().evaluate_jacobian_partials(x, dx, derivative_base_indices)
        n = self.get_algebraic_var_number()
        nd = self.get_diff_var_number()
        return (sparse.csc_matrix((0, 0)), sparse.csc_matrix((0, n)),
                sparse.csc_matrix((0, nd)), sparse.csc_matrix((n, 0)),
                self._j22_fn(x, dx, self._variable_parameters_values, self._constant_params, 0.).copy(),
                self._j23_fn(x, dx, self._variable_parameters_values, self._constant_params, 0.).copy())


def main():
    report={'engine':vge.__file__,'runs':[],'compatibility_shim':'Empty raw Jacobian blocks supplied for fully implicit equations; upstream source untouched', 'case':'Serialized complete IEEE39 fixture from TenSyGrid; same equations, initialization fixes and load step; upstream DAE and integrator unchanged'}
    with threadpool_limits(limits=1):
        for repeat in range(4):
            g=vge.open_file(str(DATA_DIR/'complete_IEEE39.veragrid'))
            adapt_native(g)
            pf=vge.power_flow(g,vge.PowerFlowOptions(tolerance=1e-9,max_iter=100));assert pf.converged
            start=time.perf_counter()
            p=CompleteUpstreamDae(grid=g,options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.PowerBalance,tolerance=1e-8,max_iter=40,block_string_cache_path=str(CACHE_DIR/'upstream_complete.sqlite')),pf_results=pf)
            p.set_events_group(RmsEventsGroup('initial parameters'))
            group=RmsEventsGroup('complete load step')
            pv,value=next((v,float(z)) for v,z in zip(p._variable_parameters,p._variable_parameters_values) if v.name=='Pl0' and z!=0.)
            load=next(d for d in g.loads if any(v.uid==pv.uid for b in d.rms_model.get_all_blocks() for v in b.event_dict))
            g.add_rms_event(RmsEvent(device=load,parameter=pv,time=.05,value=value*1.01,group=group))
            p.set_events_group(group);construction=time.perf_counter()-start
            x,dx=p.get_x0(),p.get_dx0();assert np.max(abs(p.rhs_algebraic(x,dx)))<1e-8
            points=[x.copy() for _ in range(32)]
            for k,point in enumerate(points):point[0]+=(k+1)*1e-7
            for point in points:p.evaluate_rhs(point,dx)
            samples=[]
            for _ in range(5):
                start=time.perf_counter()
                for k in range(1000):p.evaluate_rhs(points[k%32],dx)
                samples.append((time.perf_counter()-start)/1000)
            start=time.perf_counter();solver=BackEulerImplicitIntegration(p,0.,.5,.001,40,tolerance=1e-8)
            t,y,initialized,converged=solver.simulate();elapsed=time.perf_counter()-start
            assert initialized and converged and len(t)==501
            order=sorted(p._uid2idx_vars,key=p._uid2idx_vars.get)
            np.savez_compressed(RESULTS_DIR/'upstream_complete_trajectory.npz',t=t,y=y,uids=np.array([str(u) for u in order]))
            record={'warmup':repeat==0,'construction_s':construction,'rhs_s':float(np.median(samples)),'simulation_s':elapsed,'variables':len(x),'derivatives':len(dx),'jacobian_evaluations':solver._last_jacobian_evaluations,'reuse_hits':solver._last_factorization_reuse_hits}
            report['runs'].append(record);print('RUN',repeat,json.dumps(record),flush=True)
            (RESULTS_DIR/'upstream_complete_results.json').write_text(json.dumps(report,indent=2))
        report['medians']={k:float(np.median([r[k] for r in report['runs'][1:]])) for k in ['construction_s','rhs_s','simulation_s','jacobian_evaluations','reuse_hits']}
        (RESULTS_DIR/'upstream_complete_results.json').write_text(json.dumps(report,indent=2));print('DONE',json.dumps(report['medians']),flush=True)
if __name__=='__main__':main()
