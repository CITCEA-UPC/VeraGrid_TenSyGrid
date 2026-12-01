"""Synthetic EMT DAE microbenchmark of cached Floquet assembly versus sparse operations.

This measures Jacobian evaluation, not time simulation or a physical grid.
"""
import sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
from VeraGridEngine.Utils.Symbolic.symbolic import Var
from VeraGridEngine.Simulations.EMT.problems.emt_problem_multilinear import EmtProblemMultilinear
from VeraGridEngine.Simulations.Rms.numerical.implicit_jacobian_assembler import ImplicitJacobianAssembler
from VeraGridEngine.enumerations import DynamicIntegrationMethod


class PolynomialEmt(EmtProblemMultilinear):
    """Repeated bilinear cells exercise derivative-dependent sparse equations."""
    def __init__(self, cells):
        xs=[Var(f'x{k}') for k in range(cells)];zs=[Var(f'z{k}') for k in range(cells)]
        ds=[Var(f'dx{k}',base_var=x) for k,x in enumerate(xs)]
        gain=Var('gain')
        self._state_vars,self._algebraic_vars,self._diff_vars=xs,zs,ds
        self._state_eqs=[-gain*x+x*z+z*d for x,z,d in zip(xs,zs,ds)]
        self._algebraic_eqs=[z-3*x+.2*x*d for x,z,d in zip(xs,zs,ds)]
        self._uid2idx_vars={v.uid:i for i,v in enumerate(xs+zs)}
        self._variable_parameters,self._constant_parameters=[gain],[]
        self._event_params_values,self._constant_params_values=np.array([2.]),np.empty(0)
        self.options=SimpleNamespace(explicit=False,integration_method=DynamicIntegrationMethod.DaeBackEuler,time_step=.01)
        self.S=self.Phi=self._ml_runtime_parameters=self._ml_all_vars_sa=None


def main():
    cells=128;problem=PolynomialEmt(cells);S,Phi=problem.build_multilinear_matrices()
    optimized=problem.get_floquet_jacobian_evaluator()
    assembler=ImplicitJacobianAssembler()
    mapping=sparse.csc_matrix((np.ones(cells),(np.arange(cells),np.arange(cells))),shape=(cells,2*cells))
    previous=np.r_[np.full(cells,.3),np.full(cells,.2)]
    def reference(point,h):
        basis=np.r_[point,(point[:cells]-previous[:cells])/h]
        differentiated=problem._compute_jacobian_sparse_from_S(S,basis)
        raw=(Phi@differentiated.T).tocsc()
        jac=(raw[:,:2*cells]+(1./h)*(raw[:,2*cells:]@mapping)).tocsc()
        return assembler.assemble_jacobian_bdf(cells,1./h,
            jac[:cells,:cells].tocsc(),jac[:cells,cells:].tocsc(),
            jac[cells:,:cells].tocsc(),jac[cells:,cells:].tocsc())
    functions={'sparse_reference':lambda p,h:reference(p,h),
               'reused':lambda p,h:optimized(states=p,history=previous,h=h)}
    points=[previous+1e-5*k for k in range(4)]
    errors=[];samples={name:[] for name in functions}
    with threadpool_limits(limits=1):
        for p in points:
            a=functions['sparse_reference'](p,.01).copy();b=functions['reused'](p,.01)
            delta=(a-b).data;errors.append(float(np.max(abs(delta),initial=0.)))
            np.testing.assert_allclose(a.toarray(),b.toarray(),atol=1e-10,rtol=1e-12)
        for repeat in range(7):
            for name in (list(functions) if repeat%2==0 else list(reversed(functions))):
                start=time.perf_counter()
                for k in range(200):functions[name](points[k%4],.01)
                samples[name].append((time.perf_counter()-start)/200)
    report={'case':'Synthetic repeated polynomial EMT DAE, not a grid/transient benchmark',
            'states':cells,'algebraics':cells,'derivative_inputs':cells,
            'max_abs_matrix_error':max(errors),'samples_s':samples,
            'median_s':{name:float(np.median(values)) for name,values in samples.items()}}
    Path(__file__).with_name('multilinear_reuse_results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
