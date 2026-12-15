
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import numpy as np
from VeraGridEngine.Simulations.Rms.problems.rms_problem_dae import RmsProblemDae
from VeraGridEngine.Devices.Substation.bus import Bus
from VeraGridEngine.Utils.Symbolic.symbolic import Const, cos, sin, Var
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
