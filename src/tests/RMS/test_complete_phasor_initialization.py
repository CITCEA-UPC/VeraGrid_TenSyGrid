"""Complete generator initial values must satisfy the physical port equations."""
import numpy as np
import pytest
from VeraGridEngine.Devices.Dynamic.var_factory import VarFactory
from VeraGridEngine.Templates.Rms.generation_tensygrid_ml import ExciterBuild
from VeraGridEngine.Templates.Rms.genqec_phasor_rms_template import get_genqec_phasor
from VeraGridEngine.Utils.Symbolic.block import find_name_in_block
from VeraGridEngine.Utils.Symbolic import symbolic as sym


@pytest.mark.parametrize('mode', ['normal', 'ml'])
@pytest.mark.parametrize('field_current', [.001, .5, 1., 5., 20., 100.])
def test_complete_exciter_initial_field_balance(mode, field_current):
    """High field current cannot start in the rectifier's zero-output region."""
    block = ExciterBuild(VarFactory(), hard_sat_type=mode).block
    ve = find_name_in_block('y_subexciter1', block)
    expression = block.init_eqs[ve]
    assert ve.uid not in {v.uid for v in expression.get_vars()}
    voltage = expression.eval_uid({block.in_vars[0].uid: field_current})
    loading = .1*field_current/voltage
    factor = sym.f_exc(sym.Const(loading)).eval_uid({})
    assert voltage*factor == pytest.approx(field_current, rel=1e-12)


@pytest.mark.parametrize('delta', [-2., -.1, .8, 2.])
def test_machine_internal_current_initialization(delta):
    """Internal current seeds agree with complex terminal power for any angle."""
    block = get_genqec_phasor(VarFactory()).block
    id_var, iq_var = (find_name_in_block(n, block) for n in ['Id', 'Iq'])
    cos_var, sin_var = (find_name_in_block(n, block) for n in ['u_cos', 'u_sin'])
    ir, ii = (find_name_in_block(n, block) for n in ['Irg', 'Iig'])
    voltage = 1.03*np.exp(.2j); power = 9.+2.j
    current = np.conj(power/voltage)
    values = {id_var.uid: current.real*np.sin(delta)-current.imag*np.cos(delta),
              iq_var.uid: current.real*np.cos(delta)+current.imag*np.sin(delta),
              cos_var.uid: np.cos(delta), sin_var.uid: np.sin(delta)}
    actual = block.init_eqs[ir].eval_uid(values)+1j*block.init_eqs[ii].eval_uid(values)
    assert actual == pytest.approx(current)


def test_ieee39_complete_generators_initialize_at_equilibrium():
    """Ten full controlled machines must initialize without a projection repair."""
    from pathlib import Path
    import VeraGridEngine.api as vge
    from VeraGridEngine.Utils.Symbolic.block import Block
    from TensyGridEngine.small_signal_analysis_main import set_models
    from threadpoolctl import threadpool_limits
    path = Path(__file__).resolve().parents[3] / 'Grids_and_profiles/grids/IEEE39.gridcal'
    with threadpool_limits(limits=1):
        grid = vge.open_file(str(path))
        for devices in (grid.buses, grid.generators, grid.lines, grid.loads,
                        grid.transformers2w, grid.shunts):
            for device in devices:
                device.rms_model = Block()
        set_models(grid)
        for device in grid.get_injection_devices_iter():
            for block in device.rms_model.get_all_blocks():
                for var in block.state_vars + block.algebraic_vars + block.diff_vars:
                    var.name = f'v_{var.uid}'
        pf = vge.power_flow(grid, vge.PowerFlowOptions(tolerance=1e-9, max_iter=100))
        assert pf.converged
        problem = vge.RmsProblemMultilinear(
            grid=grid, options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear),
            pf_results=pf)
        assert len(grid.generators) == 10
        residual = problem.rhs_algebraic(problem.get_x0(), problem.get_dx0())
        assert np.max(abs(residual)) < 1e-8
