"""Separate cache validation, monomial derivatives and sparse block extraction."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import copy,cProfile,pstats,time,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from zero_diff_local_branch import *


def summarize(samples):
    return dict(median_us=float(np.median(samples))*1e6,min_us=float(min(samples))*1e6)


def main():
    with threadpool_limits(limits=1,user_api='blas'):
        grid=make_grid(lift=False);pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-9));assert pf.converged
        options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear,tolerance=1e-8,max_iter=50)
        reference=vge.RmsProblemPhasor(grid=copy.deepcopy(grid),options=options,pf_results=pf)
        grid=select_grid_branch(grid,reference)
        p=vge.RmsProblemMultilinear(grid=grid,options=options,pf_results=pf,ssa_only=True)
        assert p.get_diff_var_number()==0
        x=p.get_x0();dx=np.empty(0);p.evaluate_jacobian_blocks(x,dx,.01)
        rng=np.random.default_rng(17);points=[x+1e-6*rng.normal(size=x.size) for _ in range(201)]
        timings={name:[] for name in ('complete_jacobian','cache_validation','differentiate_and_sparse_product','six_block_slices')}
        n=p.get_states_number();nv=p.get_all_vars_number();s,phi=p.S,p.Phi
        f=p._compute_jacobian_sparse_from_S(s,x);j=(phi@f.T).tocsc()
        for point in points:
            start=time.perf_counter();p.evaluate_jacobian_blocks(point,dx,.01);timings['complete_jacobian'].append(time.perf_counter()-start)
            start=time.perf_counter();p.build_multilinear_matrices();timings['cache_validation'].append(time.perf_counter()-start)
            start=time.perf_counter();f=p._compute_jacobian_sparse_from_S(s,point);result=(phi@f.T).tocsc();timings['differentiate_and_sparse_product'].append(time.perf_counter()-start)
            start=time.perf_counter();blocks=(j[:n,:n].tocsc(),j[:n,n:nv].tocsc(),j[:n,nv:].tocsc(),j[n:,:n].tocsc(),j[n:,n:nv].tocsc(),j[n:,nv:].tocsc());timings['six_block_slices'].append(time.perf_counter()-start)
        profiler=cProfile.Profile();profiler.enable()
        for point in points:p.evaluate_jacobian_blocks(point,dx,.01)
        profiler.disable()
        stats=pstats.Stats(profiler);rows=[]
        for (file,line,name),(primitive,calls,total,cumulative,callers) in stats.stats.items():
            rows.append(dict(name=name,file=file,line=line,calls=calls,self_ms=total*1e3,cumulative_ms=cumulative*1e3))
        rows.sort(key=lambda row:row['cumulative_ms'],reverse=True)
        report=dict(case='Same 14-state controlled zero-diff fixture',samples=len(points),variables=nv,monomials=s.shape[1],
             timings={name:summarize(values[1:]) for name,values in timings.items()},profile_top=rows[:25])
        output=(RESULTS_DIR / 'zero_diff_ml_profile_results.json');output.write_text(json.dumps(report,indent=2))
        print('TIMINGS',json.dumps(report['timings']),flush=True)
        print('PROFILE',json.dumps(rows[:16]),flush=True)


if __name__=='__main__':main()
