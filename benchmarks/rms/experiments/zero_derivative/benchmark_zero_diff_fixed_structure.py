"""Matched zero-diff-input symbolic versus S/Phi SSA on an explicit controlled plant."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import sys,time,json,copy
from pathlib import Path
import numpy as np
from scipy import sparse,linalg
from scipy.sparse.linalg import splu
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from zero_diff_local_branch import *
from VeraGridEngine.Simulations.SmallSignalStabilityRms.small_signal_driver import compute_participation_factors,compute_damping_ratios_and_frequencies,select_eigs_without_conjugates


def solve(problem,x):
    start=time.perf_counter();fx,fy,gx,gy=problem.evaluate_jacobian_blocks(x,np.empty(0),.01);assembly=time.perf_counter()-start
    start=time.perf_counter();reduced=fx.toarray()-fy@splu(gy.tocsc()).solve(gx.toarray());reduction=time.perf_counter()-start
    start=time.perf_counter();values,left,right=linalg.eig(reduced,left=True,right=True)
    participation=compute_participation_factors(right.astype(complex),left.conj().astype(complex))
    compute_damping_ratios_and_frequencies(values,select_eigs_without_conjugates(values))
    eigen=time.perf_counter()-start
    return values,reduced,dict(jacobian_s=assembly,reduction_s=reduction,eigen_and_postprocess_s=eigen,ssa_s=assembly+reduction+eigen)


def main():
    output=(RESULTS_DIR / 'zero_diff_fixed_structure_results.json')
    with threadpool_limits(limits=1,user_api='blas'):
        grid=make_grid(lift=False);pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-9));assert pf.converged
        options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear,tolerance=1e-8,max_iter=50)
        reference=vge.RmsProblemPhasor(grid=copy.deepcopy(grid),options=options,pf_results=pf)
        assert reference.get_diff_var_number()==0
        xr=reference.get_x0();original=sparse.bmat([[reference.get_j11(xr,np.empty(0),.01),reference.get_j12(xr,np.empty(0),.01)],[reference.get_j21(xr,np.empty(0),.01),reference.get_j22(xr,np.empty(0),.01)]],format='csc')
        grid=select_grid_branch(grid,reference)
        report=dict(case='Controlled two-bus generator: GENQEC + TGOV1 + EXST1',
            physical_machine_states=6,governor_states=2,exciter_states=4,trig_lift_states=2,
            limiter_policy='Select local operating-point branches in both evaluators; validate their Jacobians against the original limiter model',
            derivative_metadata_adapter=False,solver='Identical sparse LU algebraic elimination, dense state eigensolve, left/right vectors, participation and damping',
            repetitions=21,blas_threads=1,backends={},checks=[])
        problems={}
        for name,cls in [('symbolic',vge.RmsProblemPhasor),('multilinear',vge.RmsProblemMultilinear)]:
            start=time.perf_counter();p=cls(grid=copy.deepcopy(grid),options=options,pf_results=pf);build=time.perf_counter()-start
            assert p.get_diff_var_number()==0 and p.get_states_number()==14
            x=p.get_x0();r=np.r_[p.rhs_state(x,np.empty(0)),p.rhs_algebraic(x,np.empty(0))];assert np.max(abs(r))<1e-8
            assert [v.uid for v in p.state_and_algebraic_vars]==[v.uid for v in reference.state_and_algebraic_vars]
            blocks=p.evaluate_jacobian_blocks(x,np.empty(0),.01);assembled=sparse.bmat([[blocks[0],blocks[1]],[blocks[2],blocks[3]]],format='csc')
            error=float(abs(assembled-original).max());assert error<1e-9
            report['backends'][name]=dict(construction_s=build,states=14,variables=len(x),diff_vars=p.get_diff_var_number(),residual_inf=float(np.max(abs(r))),original_limiter_jacobian_max_error=error,samples=[])
            problems[name]=p;solve(p,x)
        rng=np.random.default_rng(17)
        for repeat in range(21):
            x=xr.copy() if repeat==0 else xr+1e-6*rng.normal(size=xr.size)
            order=['symbolic','multilinear'] if repeat%2==0 else ['multilinear','symbolic']
            modes={};matrices={}
            for name in order:
                modes[name],matrices[name],timing=solve(problems[name],x)
                report['backends'][name]['samples'].append(timing)
            np.testing.assert_allclose(matrices['symbolic'],matrices['multilinear'],rtol=1e-10,atol=1e-10)
            # Check selected limiter branches remain equivalent in this neighborhood.
            blocks=reference.evaluate_jacobian_blocks(x,np.empty(0),.01)
            original_reduced=blocks[0].toarray()-blocks[1]@splu(blocks[3].tocsc()).solve(blocks[2].toarray())
            np.testing.assert_allclose(matrices['symbolic'],original_reduced,rtol=1e-10,atol=1e-10)
            p,m=modes['symbolic'],modes['multilinear'];rows,cols=linear_sum_assignment(abs(p[:,None]-m[None,:]))
            report['checks'].append(dict(reduced_matrix_max_error=float(np.max(abs(matrices['symbolic']-matrices['multilinear']))),mode_max_abs_error=float(np.max(abs(p[rows]-m[cols])))))
        for record in report['backends'].values():
            record['medians']={key:float(np.median([sample[key] for sample in record['samples']])) for key in record['samples'][0]}
        output.write_text(json.dumps(report,indent=2));print('RESULT',json.dumps(report),flush=True)


if __name__=='__main__':main()
