"""Paired RHS-only comparison against the pre-optimization ML evaluation path.

The legacy subclass preserves the former hot methods, so both backends run in
one process with identical S/Phi and alternate order to reduce timing drift.
"""
import sys,time,copy,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR,RESULTS_DIR
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from threadpoolctl import threadpool_limits
import VeraGridEngine.api as vge
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import RmsProblemMultilinear,_multilinear_monomials_csc_numba


class PreviousRhs(RmsProblemMultilinear):
    """Historical hot path; delegate only cold equation extraction to the engine."""
    def build_multilinear_matrices(self,force_rebuild=False):
        parameters=np.concatenate((self._variable_parameters_values,self._constant_params))
        if (not force_rebuild and self.S is not None and self.Phi is not None
                and np.array_equal(parameters,self._ml_runtime_parameters)):
            return self.S,self.Phi
        return super().build_multilinear_matrices(force_rebuild=True)

    def _prepare_runtime_basis(self,x,dx):
        self.build_multilinear_matrices()
        if x.shape!=(self.get_all_vars_number(),) or dx.shape!=(self.get_diff_var_number(),):
            raise ValueError('Ordered one-dimensional x/dx required')
        basis=np.concatenate((x,dx))
        if self._ml_runtime_basis is None or not np.array_equal(basis,self._ml_runtime_basis):
            self._ml_runtime_basis=basis
            self._ml_runtime_residual=None
            self._ml_runtime_jacobian=None
        return self._ml_runtime_basis

    def evaluate_equations(self,x,dx):
        basis=self._prepare_runtime_basis(x,dx)
        if self._ml_runtime_residual is None:
            monomials=_multilinear_monomials_csc_numba(self.S.data,self.S.indices,self.S.indptr,basis)
            self._ml_runtime_residual=np.asarray(self.Phi@monomials).reshape(-1)
        return self._ml_runtime_residual.copy()


def main():
    with threadpool_limits(limits=1):
        grid=vge.open_file(str(DATA_DIR/'complete_IEEE39.veragrid'))
        pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-9,max_iter=100));assert pf.converged
        options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear,tolerance=1e-8)
        problems={'before':PreviousRhs(grid=copy.deepcopy(grid),options=options,pf_results=pf),
                  'after':RmsProblemMultilinear(grid=copy.deepcopy(grid),options=options,pf_results=pf)}
        x=problems['after'].get_x0();dx=problems['after'].get_dx0()
        points=[x.copy() for _ in range(32)]
        for i,p in enumerate(points):p[0]+=(i+1)*1e-7
        for p in points:
            np.testing.assert_allclose(problems['before'].evaluate_equations(p,dx),problems['after'].evaluate_equations(p,dx),rtol=1e-12,atol=1e-12)
        report={'case':'Same complete IEEE39 S/Phi; warmed varying candidates; no integration/parameter rebuilds',
                'calls_per_run':4000,'runs_s':{'before':[],'after':[]},'max_abs_error':0.}
        for repeat in range(11):
            for name in (['before','after'] if repeat%2==0 else ['after','before']):
                p=problems[name];start=time.perf_counter()
                for k in range(4000):p.evaluate_equations(points[k%32],dx)
                report['runs_s'][name].append((time.perf_counter()-start)/4000)
        report['median_s']={n:float(np.median(samples)) for n,samples in report['runs_s'].items()}
        for p in points:
            a=problems['before'].evaluate_equations(p,dx);b=problems['after'].evaluate_equations(p,dx)
            report['max_abs_error']=max(report['max_abs_error'],float(np.max(abs(a-b))))
        report['speedup']=report['median_s']['before']/report['median_s']['after']
        (RESULTS_DIR/'multilinear_rhs_reuse_results.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
