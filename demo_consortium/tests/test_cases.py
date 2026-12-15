"""Check the exported demo workflow and the declared multilinear device equations."""
from pathlib import Path

import pytest
import VeraGridEngine.api as gce

from demo_consortium.audit import audit_model
from demo_consortium.cases import build_case
from demo_consortium.run import run_case


@pytest.mark.parametrize('case,buses', [('ieee9', 9), ('kundur11', 11)])
@pytest.mark.parametrize('emt', [False, True])
def test_case_models_survive_export(case: str, buses: int, emt: bool, tmp_path: Path):
    grid, pf, inverter = build_case(case, emt)
    assert pf.converged and len(grid.buses) == buses
    assert sum(g.code == 'consortium_averaged_gfm' for g in grid.generators) == 1
    for generator in grid.generators:
        model = generator.emt_model if emt else generator.rms_model
        assert audit_model(model)['multilinear']
    path = tmp_path/f'{case}.veragrid'
    gce.save_file(grid, str(path))
    reloaded = gce.open_file(str(path))
    assert len(reloaded.buses) == buses
    for generator in reloaded.generators:
        assert audit_model(generator.emt_model if emt else generator.rms_model)['multilinear']


@pytest.mark.parametrize('emt', [False, True])
def test_live_load_step_completes(emt: bool, tmp_path: Path):
    summary = run_case('ieee9', emt, .08, .0001 if emt else .002, tmp_path)
    assert summary['valid'] and summary['initial_algebraic_residual'] < 1e-6
