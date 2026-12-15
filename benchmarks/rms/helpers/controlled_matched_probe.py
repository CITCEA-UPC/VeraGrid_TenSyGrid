"""Use identical controlled rectangular device Blocks in both RMS formulations."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import copy,json,sys,time
from pathlib import Path
import numpy as np
from scipy import linalg,sparse
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import VeraGridEngine.api as vge
from TensyGridEngine.small_signal_analysis_main import load_grid,set_models
from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae import RmsProblemDae
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Devices.Substation.bus import Bus
from VeraGridEngine.Utils.Symbolic.symbolic import Const,cos,sin,Var
from VeraGridEngine.enumerations import VarPowerFlowReferenceType as Ref


def power_port(grid,model,vr,vi,ir,ii,pref,qref,sign=1.):
    """Expose the exact terminal complex-power identity to the P/Q assembler."""
    p,q=grid.var_factory.add_var('terminal_P'),grid.var_factory.add_var('terminal_Q')
    pexpr=Const(sign)*(vr*ir+vi*ii);qexpr=Const(sign)*(vi*ir-vr*ii)
    model.algebraic_vars.extend([p,q]);model.algebraic_eqs.extend([p-pexpr,q-qexpr]);model.init_eqs.update({p:pexpr,q:qexpr})
    model.external_mapping[pref]=p;model.external_mapping[qref]=q


def adapt_native(grid):
    """Add polar bus coordinates and physical P/Q ports without changing devices."""
    for bus in grid.buses:
        model=bus.rms_model;vr,vi=model.external_mapping[Ref.Vr],model.external_mapping[Ref.Vi]
        vm,va=grid.var_factory.add_var('Vm',reference=Ref.Vm),grid.var_factory.add_var('Va',reference=Ref.Va)
        model.algebraic_vars.extend([vm,va]);model.algebraic_eqs.extend([vr-vm*cos(va),vi-vm*sin(va)])
        model.external_mapping[Ref.Vm]=vm;model.external_mapping[Ref.Va]=va
    for branch in grid.get_branches():
        model=branch.rms_model;mapping=model.external_mapping
        power_port(grid,model,mapping[Ref.Vrf],mapping[Ref.Vif],mapping[Ref.Irf],mapping[Ref.Iif],Ref.Pf,Ref.Qf)
        power_port(grid,model,mapping[Ref.Vrt],mapping[Ref.Vit],mapping[Ref.Irt],mapping[Ref.Iit],Ref.Pt,Ref.Qt)
    for load in grid.loads:
        model=load.rms_model;mapping=model.external_mapping
        power_port(grid,model,mapping[Ref.Vr],mapping[Ref.Vi],mapping[Ref.Ir],mapping[Ref.Ii],Ref.P,Ref.Q,1.)


class SeededDae(RmsProblemDae):
    """Seed the added coordinate/port variables from the same power-flow point."""
    __slots__=()
    def add_variables_to_compilation_dicts(self,elm,mdl):
        super().add_variables_to_compilation_dicts(elm,mdl)
        mapping=mdl.external_mapping
        if isinstance(elm,Bus):
            voltage=self.power_flow_results.voltage[self.grid.buses.index(elm)]
            self.init_guess[mapping[Ref.Vr].uid]=float(voltage.real);self.init_guess[mapping[Ref.Vi].uid]=float(voltage.imag)
        branches=self.grid.get_branches()
        if elm in branches:
            index=branches.index(elm)
            for bus,power,rref,iref in [(elm.bus_from,self.Sf[index],Ref.Irf,Ref.Iif),(elm.bus_to,self.St[index],Ref.Irt,Ref.Iit)]:
                voltage=self.power_flow_results.voltage[self.grid.buses.index(bus)];current=np.conj(power/voltage)
                self.init_guess[mapping[rref].uid]=float(current.real);self.init_guess[mapping[iref].uid]=float(current.imag)


def main():
    grid=load_grid('IEEE_9_Christoph.gridcal');set_models(grid)
    # The saved flattened controller Blocks reuse display names across units.
    # Unique labels avoid native DAE name-registry collisions; UIDs/equations stay fixed.
    for device in grid.get_injection_devices_iter():
        for block in device.rms_model.get_all_blocks():
            for var in block.state_vars+block.algebraic_vars+block.diff_vars:
                var.name = f'v_{var.uid}'
    pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8));assert pf.converged
    native=copy.deepcopy(grid);adapt_native(native)
    spectra={}
    with threadpool_limits(limits=1,user_api='blas'):
        for name,g,cls,kind in [('dae',native,SeededDae,vge.RmsProblemTypes.PowerBalance),('ml',copy.deepcopy(grid),vge.RmsProblemMultilinear,vge.RmsProblemTypes.Multilinear)]:
            start=time.perf_counter();p=cls(grid=g,options=vge.RmsOptions(problem_type=kind,tolerance=1e-8,max_iter=50),pf_results=pf)
            if name=='dae':p.set_events_group(RmsEventsGroup('benchmark'))
            x,dx=p.get_x0(),p.get_dx0();r=p.rhs_algebraic(x,dx)

            for row in np.argsort(abs(r))[-6:]:
                print('RESIDUAL',name,int(row),float(r[row]),p.algebraic_eqs[row],flush=True)
            print('BUILT',name,len(x),'states',p.get_states_number(),'diff',len(dx),'residual',float(np.max(abs(r))),'build',time.perf_counter()-start,flush=True)
            e,a=p.get_small_signal_matrices(x,dx);e=sparse.csc_matrix(e);a=sparse.csc_matrix(a)
            values=linalg.eigvals(a.toarray(),-e.toarray());spectra[name]=values[np.isfinite(values)]
            print('MODES',name,len(spectra[name]),flush=True)
    a,b=spectra['dae'],spectra['ml'];i,j=linear_sum_assignment(abs(a[:,None]-b[None,:]));print('ERROR',len(a),len(b),float(np.max(abs(a[i]-b[j]))),flush=True)


if __name__=='__main__':main()
