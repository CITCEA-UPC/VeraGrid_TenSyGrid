"""Explicit-state controlled current-balance fixture for a matched ML comparison."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import copy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import VeraGridEngine.api as vge
from VeraGridEngine.Utils.Symbolic.block import Block
from VeraGridEngine.Utils.Symbolic.symbolic import Const,sqrt
from VeraGridEngine.Utils.Symbolic.block_multilinearization import multilinearize_block
from VeraGridEngine.Utils.Symbolic.symbolic_ml import promote_trig_algebraics_exact
from VeraGridEngine.Utils.Symbolic.templates_common_functions import set_rms_model
from VeraGridEngine.Templates.Rms.genqec_phasor_rms_template import get_genqec_phasor
from VeraGridEngine.Templates.Rms.genrou_exc_gov_rms_template import get_tgov1_rms_template,get_exst1_rms_template
from VeraGridEngine.enumerations import VarPowerFlowReferenceType as Ref


def explicit_generator(grid, lift=True):
    vf=grid.var_factory
    machine=get_genqec_phasor(vf,name='GENQEC').block
    machine=promote_trig_algebraics_exact(machine,'u_cos','u_sin','delta').block
    governor=get_tgov1_rms_template(vf,name='TGOV1').block.children[0]
    exciter=get_exst1_rms_template(vf,name='EXST1').block.children[0]
    vr,vi=machine.in_vars[:2]
    vm,vmc,vrc,vic=[vf.add_var(name) for name in ['vm','vm_copy','vr_copy','vi_copy']]
    magnitude=Block(name='terminal_magnitude',algebraic_vars=[vm,vmc,vrc,vic],
        algebraic_eqs=[vm*vmc-vr*vrc-vi*vic,vm-vmc,vrc-vr,vic-vi],
        init_eqs={vm:sqrt(vr*vr+vi*vi),vmc:vm,vrc:vr,vic:vi})
    machine.update_model_bulk({machine.in_vars[2]:governor.out_vars[0],machine.in_vars[3]:exciter.out_vars[0]})
    governor.update_model_bulk({governor.in_vars[0]:machine.out_vars[2],governor.in_vars[1]:machine.out_vars[4]})
    exciter.update_model_bulk({exciter.in_vars[0]:machine.out_vars[3],exciter.in_vars[1]:vm})
    governor.init_eqs[governor.out_vars[0]]=machine.out_vars[4]
    exciter.init_eqs[exciter.out_vars[0]]=machine.out_vars[3]
    pss=exciter.in_vars[2];exciter.algebraic_vars.append(pss);exciter.algebraic_eqs.append(-pss);exciter.init_eqs[pss]=Const(0.)
    wrapper=Block(name='controlled_generator',children=[machine,governor,exciter,magnitude],
        in_vars=[vr,vi],out_vars=machine.out_vars,external_mapping=dict(machine.external_mapping),api_obj_mapping=dict(machine.api_obj_mapping))
    # The machine trig lift refers to delta-dot. Substitute the already known
    # explicit delta RHS, preserving dynamics while removing derivative inputs.
    derivatives={var.diff_var:rhs for block in wrapper.get_all_blocks() for var,rhs in zip(block.state_vars,block.state_eqs) if var.diff_var is not None}
    for iteration in range(3):
        for block in wrapper.get_all_blocks():
            block.state_eqs=[eq.subs(derivatives).simplify() for eq in block.state_eqs]
            block.algebraic_eqs=[eq.subs(derivatives).simplify() for eq in block.algebraic_eqs]
    if lift:wrapper=multilinearize_block(wrapper,vf)
    # All differential equations are explicit; derivative declarations in the
    # trig-lift metadata do not appear as inputs to any continuous equation.
    equations=[eq for block in wrapper.get_all_blocks() for eq in block.state_eqs+block.algebraic_eqs]
    actual={var.uid for eq in equations for var in eq.get_vars()}
    declared={var.uid for block in wrapper.get_all_blocks() for var in block.diff_vars}
    assert not actual & declared
    for block in wrapper.get_all_blocks():
        for var in block.state_vars+block.algebraic_vars+block.diff_vars:var.name=f'v_{var.uid}'
    return wrapper


def make_grid(lift=True):
    grid=vge.MultiCircuit(Sbase=100.)
    source=vge.Bus(name='source',Vnom=110.,is_slack=True);target=vge.Bus(name='load_bus',Vnom=110.)
    grid.add_bus(source);grid.add_bus(target)
    grid.add_line(vge.Line(name='line',bus_from=source,bus_to=target,r=.01,x=.1,b=.01))
    grid.add_generator(bus=source,api_obj=vge.Generator(name='controlled_generator',P=50.,vset=1.02,Snom=100.))
    grid.add_load(bus=target,api_obj=vge.Load(name='load',P=50.,Q=10.))
    for bus in grid.buses:vge.initialize_bus_phasor_rms(bus,grid.var_factory)
    gen=grid.generators[0];model=explicit_generator(grid,lift=lift)
    model.update_model_bulk(dict(zip(model.in_vars[:2],gen.bus.rms_model.out_vars[:2])));gen.rms_model=model
    line=grid.lines[0];model=vge.get_line_phasor_rms_template(grid.var_factory,name='line').block
    grid.var_factory.add_connections(model.in_vars[:4],source.rms_model.out_vars[:2]+target.rms_model.out_vars[:2]);set_rms_model(line,model,grid.var_factory)
    load=grid.loads[0];model=vge.get_load_phasor_current_rms_template(grid.var_factory,name='load').block
    grid.var_factory.add_connections(model.in_vars[:2],target.rms_model.out_vars[:2]);set_rms_model(load,model,grid.var_factory)
    return grid


def remove_unused_derivative_metadata(problem):
    equations=problem.state_eqs+problem.algebraic_eqs
    used={var.uid for eq in equations for var in eq.get_vars()}
    declared={var.uid for var in problem._diff_vars}
    assert not used & declared,'Cannot remove real derivative inputs'
    count=len(problem._diff_vars)
    problem._diff_vars=[]
    assert problem.get_diff_var_number()==0
    return count
