# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

"""
Utilities for CPN1 (Companion Power Network) steady-state computation.

The CPN1 system solves for the steady-state operating point of a power system
including generator controllers (exciters, governors, limiters). Unlike power
flow which only solves P(V,θ)=0, Q(V,θ)=0 for bus voltages, CPN1 solves the
full differential-algebraic system with all time derivatives set to zero.

The system is represented as: Phi @ varphi(v) = 0

where:
    S: (n_vars, n_mon) — maps variables to monomials
    Phi: (n_eqs, n_mon) — equation coefficients
    varphi_j(v) = prod_p (s_{i_p,j} * v_{i_p} + (1 - |s_{i_p,j}|))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import scipy
from scipy import sparse
import numpy as np

from VeraGridEngine.Utils.Symbolic.symbolic import Const

project_base = Path(__file__).resolve().parents[2]

# Number of decimal places used when publishing CPN coefficients/equations.
# Symbolic substitution frequently leaves representations such as
# ``0.9999999999999999``; rounding at the output boundary keeps exported
# matrices and equations readable without changing the internal solve.
CPN_DECIMALS = 6
# Snap values within ~1.5 6th-decimal units of an integer to that integer.
# This removes artifacts such as 0.999999000001 -> 1.0 and
# 0.9999999999999 -> 1.0, while leaving genuine values like 0.999998 intact.
CPN_INT_SNAP_TOL = 1.5 * 10.0 ** (-CPN_DECIMALS)


def _clean_float(value: float, decimals: int = CPN_DECIMALS) -> float:
    """Round to ``decimals`` and snap near-integers to exact integers.

    Examples: ``0.9999999999999`` -> ``1.0``, ``0.999999000001`` -> ``1.0``,
    ``-9.99999e-7`` -> ``0.0``, ``1.0000002`` -> ``1.0``.
    """
    v = float(value)
    if not np.isfinite(v):
        return v
    rounded = round(v, decimals)
    nearest = round(rounded)
    if abs(rounded - nearest) <= CPN_INT_SNAP_TOL:
        rounded = float(nearest)
    if rounded == 0.0:
        rounded = 0.0
    return rounded


def _round_sparse(matrix, decimals: int = CPN_DECIMALS):
    """Return a sparse matrix copy with cleaned numeric values."""
    result = matrix.copy()
    result.data = np.array([_clean_float(v, decimals) for v in result.data], dtype=float)
    result.eliminate_zeros()
    return result


def _format_coefficient(value: float, decimals: int = CPN_DECIMALS) -> str:
    """Format a cleaned number with minimal decimals (no noise tails)."""
    rounded = _clean_float(value, decimals)
    if float(rounded).is_integer() and abs(rounded) < 1e12:
        return str(int(round(rounded)))
    text = f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"



def stable_rank(A, method='svd'):
    """Compute the numerical rank of a matrix using a stable method.

    Two methods are available:
        - 'svd': SVD-based, equivalent to MATLAB's ``rank(A)``.
          Tolerance = max(m,n) * eps * sigma_max.
        - 'qr': Rank-Revealing QR (RRQR) with column pivoting.
          Faster for large sparse matrices. Uses the same tolerance formula
          applied to the diagonal of R.

    Args:
        A: Input matrix (dense or sparse).
        method: 'svd' (default) or 'qr'.

    Returns:
        Numerical rank (int).
    """
    import scipy.sparse as sp

    if sp.issparse(A):
        A_dense = A.toarray()
    else:
        A_dense = np.asarray(A, dtype=float)

    m, n = A_dense.shape
    tol_default = max(m, n) * np.finfo(float).eps

    if method == 'svd':
        s = np.linalg.svd(A_dense, compute_uv=False)
        tol = tol_default * s[0] if s.size > 0 and s[0] > 0 else tol_default
        return int(np.sum(s > tol))

    elif method == 'qr':
        from scipy.linalg import qr
        _, R, _ = qr(A_dense, pivoting=True)
        r_diag = np.abs(np.diag(R))
        tol = tol_default * r_diag[0] if r_diag.size > 0 and r_diag[0] > 0 else tol_default
        return int(np.sum(r_diag > tol))

    else:
        raise ValueError(f"Unknown method '{method}'. Use 'svd' or 'qr'.")

import VeraGridEngine.api as vge
from VeraGridEngine.Utils.Symbolic.templates_common_functions import set_rms_model


def ensure_unique_device_names(grid) -> None:
    """Rename devices to ensure unique names within each category."""
    def _rename(devices, prefix: str) -> None:
        seen: dict[str, int] = {}
        for i, dev in enumerate(devices):
            base = str(dev.name).strip() if getattr(dev, "name", None) else f"{prefix}_{i}"
            if base not in seen:
                seen[base] = 0
                dev.name = base
            else:
                seen[base] += 1
                dev.name = f"{base}_{seen[base]}"

    _rename(list(grid.generators), "gen")
    _rename(list(grid.lines), "line")
    _rename(list(grid.transformers2w), "trafo")
    _rename(list(grid.loads), "load")
    _rename(list(grid.shunts), "shunt")


def _ideal_vsource_phasor_template(vfactory, name="IdealVSource"):
    """Ideal AC voltage source in phasor coordinates (Vr, Vi), no dynamics.

    Uses the bus Vr/Vi directly (no own algebraic vars) to avoid duplicate
    registration in the multilinear problem.
    """
    from VeraGridEngine.Devices.Dynamic.rms_template import RmsModelTemplate
    from VeraGridEngine.Utils.Symbolic.block import Block
    templ = RmsModelTemplate()
    templ.tpe = vge.DeviceType.ExternalGridDevice
    Vr = vfactory.add_var("Vr_src", vge.VarPowerFlowReferenceType.Vr)
    Vi = vfactory.add_var("Vi_src", vge.VarPowerFlowReferenceType.Vi)
    templ.block = Block(
        algebraic_eqs=[Vr - 1.0, Vi - 0.0],
        algebraic_vars=[],
    )
    templ.block.in_vars = [Vr, Vi]
    templ.block.name = name
    templ.block.external_mapping = {
        vge.VarPowerFlowReferenceType.Vr: Vr,
        vge.VarPowerFlowReferenceType.Vi: Vi,
    }
    return templ


def _ideal_vsource_dc_template(vfactory, name="IdealDCSource"):
    """Ideal DC voltage source, no dynamics. Imposes Vdc = 1.0."""
    from VeraGridEngine.Devices.Dynamic.rms_template import RmsModelTemplate
    from VeraGridEngine.Utils.Symbolic.block import Block
    templ = RmsModelTemplate()
    templ.tpe = vge.DeviceType.ExternalGridDevice
    Vdc = vfactory.add_var("Vdc_src", vge.VarPowerFlowReferenceType.Vdc)
    templ.block = Block(
        algebraic_eqs=[Vdc - 1.0],
        algebraic_vars=[],
    )
    templ.block.in_vars = [Vdc]
    templ.block.name = name
    templ.block.external_mapping = {
        vge.VarPowerFlowReferenceType.Vdc: Vdc,
    }
    return templ


def build_problems_RMS(grid_filename: str, grid=None):
    """Load grid, initialize RMS models, run power flow, and build the multilinear problem."""
    if grid is None:
        grid_path = project_base / "Grids_and_profiles" / "grids" / grid_filename
        grid = vge.open_file(str(grid_path))
    ensure_unique_device_names(grid)

    for bus in grid.buses:
        if bus.rms_model.empty():
            vge.initialize_bus_phasor_rms(bus, vf=grid.var_factory)

    for igen, gen in enumerate(grid.generators):
        if not gen.active:
            continue
        if not gen.rms_model.empty():
            continue
        if gen.bus.is_dc:
            from VeraGridEngine.Templates.Rms.dc_voltage_source import DCVoltageSource
            gen_mdl = DCVoltageSource(grid.var_factory, Vdc=gen.bus.rms_model.out_vars[0], name=gen.name).block
            gen_mdl = vge.to_implicit(gen_mdl, grid.var_factory)
            set_rms_model(device=gen, model=gen_mdl, var_factory=grid.var_factory)
            continue
        gen_mdl = vge.get_complete_generator_template_phasor(grid.var_factory, name=f"Gen{igen}").block
        grid.var_factory.add_connections([gen_mdl.in_vars[0]], [gen.bus.rms_model.out_vars[0]])
        grid.var_factory.add_connections([gen_mdl.in_vars[1]], [gen.bus.rms_model.out_vars[1]])
        gen_mdl = vge.to_implicit(gen_mdl, grid.var_factory)
        set_rms_model(device=gen, model=gen_mdl, var_factory=grid.var_factory)

    for line in grid.lines:
        if not line.active:
            continue
        if not line.rms_model.empty():
            continue
        line_mdl = vge.get_line_phasor_rms_template(grid.var_factory, name=line.name).block
        grid.var_factory.add_connections([line_mdl.in_vars[0]], [line.bus_from.rms_model.out_vars[0]])
        grid.var_factory.add_connections([line_mdl.in_vars[1]], [line.bus_from.rms_model.out_vars[1]])
        grid.var_factory.add_connections([line_mdl.in_vars[2]], [line.bus_to.rms_model.out_vars[0]])
        grid.var_factory.add_connections([line_mdl.in_vars[3]], [line.bus_to.rms_model.out_vars[1]])
        line_mdl = vge.to_implicit(line_mdl, grid.var_factory)
        set_rms_model(device=line, model=line_mdl, var_factory=grid.var_factory)

    for load in grid.loads:
        if not load.active:
            continue
        if not load.rms_model.empty():
            continue
        load_mdl = vge.get_load_phasor_current_rms_template(grid.var_factory, name=load.name).block
        grid.var_factory.add_connections([load_mdl.in_vars[0]], [load.bus.rms_model.out_vars[0]])
        grid.var_factory.add_connections([load_mdl.in_vars[1]], [load.bus.rms_model.out_vars[1]])
        set_rms_model(device=load, model=load_mdl, var_factory=grid.var_factory)

    for trafo in grid.transformers2w:
        if not trafo.active:
            continue
        if not trafo.rms_model.empty():
            continue
        trafo_mdl = vge.initialize_trafo_rms(trafo, grid.var_factory, use_phasor_template=True).block
        grid.var_factory.add_connections([trafo_mdl.in_vars[0]], [trafo.bus_from.rms_model.out_vars[0]])
        grid.var_factory.add_connections([trafo_mdl.in_vars[1]], [trafo.bus_from.rms_model.out_vars[1]])
        grid.var_factory.add_connections([trafo_mdl.in_vars[2]], [trafo.bus_to.rms_model.out_vars[0]])
        grid.var_factory.add_connections([trafo_mdl.in_vars[3]], [trafo.bus_to.rms_model.out_vars[1]])
        trafo_mdl = vge.to_implicit(trafo_mdl, grid.var_factory)
        set_rms_model(device=trafo, model=trafo_mdl, var_factory=grid.var_factory)

    for shunt in grid.shunts:
        if not shunt.active:
            continue
        if not shunt.rms_model.empty():
            continue
        shunt_mdl = vge.get_shunt_template(grid.var_factory, name=shunt.name, phasor=True).block
        grid.var_factory.add_connections([shunt_mdl.in_vars[0]], [shunt.bus.rms_model.out_vars[0]])
        grid.var_factory.add_connections([shunt_mdl.in_vars[1]], [shunt.bus.rms_model.out_vars[1]])
        shunt_mdl = vge.to_implicit(shunt_mdl, grid.var_factory)
        set_rms_model(device=shunt, model=shunt_mdl, var_factory=grid.var_factory)

    for eg in grid.external_grids:
        if not eg.active:
            continue
        if not eg.rms_model.empty():
            continue
        if eg.bus.is_dc:
            eg_mdl = _ideal_vsource_dc_template(grid.var_factory, name=eg.name).block
            grid.var_factory.add_connections([eg_mdl.in_vars[0]], [eg.bus.rms_model.out_vars[0]])
        else:
            eg_mdl = _ideal_vsource_phasor_template(grid.var_factory, name=eg.name).block
            grid.var_factory.add_connections([eg_mdl.in_vars[0]], [eg.bus.rms_model.out_vars[0]])
            grid.var_factory.add_connections([eg_mdl.in_vars[1]], [eg.bus.rms_model.out_vars[1]])
        eg_mdl = vge.to_implicit(eg_mdl, grid.var_factory)
        set_rms_model(device=eg, model=eg_mdl, var_factory=grid.var_factory)

    pf_results = vge.power_flow(grid, vge.PowerFlowOptions(solver_type=vge.SolverType.NR, tolerance=1e-5, max_iter=30))
    if not pf_results.converged:
        raise RuntimeError("Power flow did not converge")

    # Fix DC bus voltages: PF gives Vm=0 for DC buses, but we need Vdc=1.0
    for i, bus in enumerate(grid.buses):
        if bus.is_dc:
            pf_results.voltage[i] = 1.0 + 0.0j

    rms_options_ml = vge.RmsOptions(
        time_step=0.01,
        simulation_time=1.0,
        tolerance=1e-6,
        max_iter=20,
        problem_type=vge.RmsProblemTypes.Multilinear,
    )

    problem_ml = vge.RmsProblemMultilinear(grid=grid, options=rms_options_ml, pf_results=pf_results)
    return problem_ml, pf_results, rms_options_ml

# ---------------------------------------------------------------------------
# Model-loading helpers (ported from small_signal_analysis_main_fixed_Carlos.py)
# ---------------------------------------------------------------------------

PARAM_MAP = {
    # Machine reactances & time constants
    "H": "M",          # M = 2*H
    "D": "D",
    "ra": "Ra",
    "rs": "Rs",
    "xd": "Xd",
    "xq": "Xq",
    "xdp": "Xd_prime",
    "xqp": "Xq_prime",
    "xdpp": "Xd_2prime",
    "xqpp": "Xq_2prime",
    "xl": "Xl",
    "Td0p": "Td0_prime",
    "Tq0p": "Tq0_prime",
    "Td0pp": "Td0_2prime",
    "Tq0pp": "Tq0_2prime",
    # Governor
    "K": "K",
    "Kp": "Kp",
    "Ki": "Ki",
    "p0": "p0",
    "P0": "P0",
    "omega_ref": "omega_ref",
    "Pmax": "Pmax",
    "Pmin": "Pmin",
    "Uc": "Uc",
    "Uo": "Uo",
    "T_aux": "T_aux",
    "T1_gov": "T1",
    "T3_gov": "T3",
    # Stabilizer
    "Ks": "Ks",
    "VPssMaxPu": "VPssMaxPu",
    "VPssMinPu": "VPssMinPu",
    "SNom": "SNom",
    # Exciter
    "Ka": "Ka",
    "tA": "tA",
    "AEz": "AEz",
    "BEz": "BEz",
    "EfeMaxPu": "EfeMaxPu",
    "EfeMinPu": "EfeMinPu",
    "TolLi": "TolLi",
    "ToLLi": "ToLLi",
    "VaMaxPu": "VaMaxPu",
    "VaMinPu": "VaMinPu",
    "VeMinPu": "VeMinPu",
    "VfeMaxPu": "VfeMaxPu",
    "AEx": "AEx",
    "BEx": "BEx",
    "Se_threshold": "Se_threshold",
}

POLAR_VOLTAGE_REFS = frozenset({
    vge.VarPowerFlowReferenceType.Vm,
    vge.VarPowerFlowReferenceType.Va,
    vge.VarPowerFlowReferenceType.Vmf,
    vge.VarPowerFlowReferenceType.Vaf,
    vge.VarPowerFlowReferenceType.Vmt,
    vge.VarPowerFlowReferenceType.Vat,
})

PHASOR_VOLTAGE_REFS = frozenset({
    vge.VarPowerFlowReferenceType.Vr,
    vge.VarPowerFlowReferenceType.Vi,
    vge.VarPowerFlowReferenceType.Vrf,
    vge.VarPowerFlowReferenceType.Vif,
    vge.VarPowerFlowReferenceType.Vrt,
    vge.VarPowerFlowReferenceType.Vit,
    vge.VarPowerFlowReferenceType.V_complex,
    vge.VarPowerFlowReferenceType.Vf_complex,
    vge.VarPowerFlowReferenceType.Vt_complex,
    vge.VarPowerFlowReferenceType.URf,
    vge.VarPowerFlowReferenceType.UIf,
    vge.VarPowerFlowReferenceType.URt,
    vge.VarPowerFlowReferenceType.UIt,
})


def _extract_saved_device_parameters(device) -> dict[str, float]:
    """Extract parameters from device's EMT model or direct device properties."""
    params: dict[str, float] = {}
    emt_model = getattr(device, "emt_model", None)
    if emt_model is not None and not emt_model.empty():
        def _walk_block(blk):
            for var, expr in list(blk.event_dict.items()) + list(blk.parameters.items()):
                val = getattr(expr, "value", expr)
                if val is not None and isinstance(val, (int, float)):
                    params[var.name] = float(val)
            for child in blk.children:
                _walk_block(child)

        _walk_block(emt_model)

    for attr in ("H", "D", "ra", "rs", "xd", "xq", "xdp", "xqp", "xdpp", "xqpp", "xl",
                 "Td0p", "Tq0p", "Td0pp", "Tq0pp", "K", "Ks", "Ka"):
        if hasattr(device, attr):
            v = getattr(device, attr)
            if v is not None and isinstance(v, (int, float)):
                params[attr] = float(v)

    return params


def _apply_parameters_to_block(blk, param_values: dict[str, float]) -> None:
    """Recursively set parameter values in a block tree's event_dict and parameters."""
    from VeraGridEngine.Utils.Symbolic.symbolic import Const
    for var in list(blk.event_dict.keys()):
        if var.name in param_values:
            blk.event_dict[var] = Const(param_values[var.name])
    for var in list(blk.parameters.keys()):
        if var.name in param_values:
            blk.parameters[var] = Const(param_values[var.name])
    for child in blk.children:
        _apply_parameters_to_block(child, param_values)


def _collect_external_refs(block) -> set:
    """Collect all external mapping references declared in a block tree."""
    refs = set()
    for b in block.get_all_blocks():
        refs.update(b.external_mapping.keys())
    return refs


def _is_phasor_model(block) -> bool:
    """Return True if a saved block is a usable phasor RMS model.

    Editor-saved grids may contain polar models (``Vm``/``Va``) or stubs with
    only power-flow mappings. Those cannot be assembled by the phasor RMS
    problem, so they must be rebuilt even when the block is not "empty".
    """
    if block is None or block.empty():
        return False

    refs = _collect_external_refs(block)
    if any(ref in POLAR_VOLTAGE_REFS for ref in refs):
        return False

    return any(ref in PHASOR_VOLTAGE_REFS for ref in refs)


def set_models(grid) -> None:
    """Attach phasor RMS models to devices, preserving parameters from the grid/EMT models."""
    from VeraGridEngine.Utils.Symbolic.block import Block

    ensure_unique_device_names(grid)

    f_base = float(getattr(grid, "fBase", 60.0) or 60.0)

    for bus in grid.buses:
        if not _is_phasor_model(bus.rms_model):
            vge.initialize_bus_phasor_rms(bus, vf=grid.var_factory)

    for igen, gen in enumerate(grid.generators):
        if not gen.active or _is_phasor_model(gen.rms_model):
            continue
        if gen.bus.is_dc:
            from VeraGridEngine.Templates.Rms.dc_voltage_source import DCVoltageSource
            model = DCVoltageSource(grid.var_factory, Vdc=gen.bus.rms_model.out_vars[0], name=gen.name).block
            model = vge.to_implicit(model, grid.var_factory)
            set_rms_model(device=gen, model=model, var_factory=grid.var_factory)
            continue
        model = vge.get_complete_generator_template_phasor(grid.var_factory, name=f"Gen{igen}").block

        _apply_parameters_to_block(model, {
            "fn": f_base,
            "ws": 2.0 * np.pi * f_base,
        })

        saved_params = _extract_saved_device_parameters(gen)
        if saved_params:
            mapped_params = {}
            for k, v in saved_params.items():
                if k == "H":
                    mapped_params["M"] = 2.0 * v
                elif k in PARAM_MAP:
                    mapped_params[PARAM_MAP[k]] = v
                else:
                    mapped_params[k] = v
            _apply_parameters_to_block(model, mapped_params)

        model = vge.to_implicit(model, grid.var_factory)
        set_rms_model(device=gen, model=model, var_factory=grid.var_factory)

    for line in grid.lines:
        if not line.active or _is_phasor_model(line.rms_model):
            continue
        model = vge.get_line_phasor_rms_template(grid.var_factory, name=line.name).block
        denom = float(line.R ** 2 + line.X ** 2)
        if denom > 1e-15:
            g_val = float(line.R / denom)
            b_val = float(-line.X / denom)
            bsh_val = float(line.B)
            _apply_parameters_to_block(model, {"g": g_val, "b": b_val, "bsh": bsh_val})
        model = vge.to_implicit(model, grid.var_factory)
        set_rms_model(device=line, model=model, var_factory=grid.var_factory)

    for load in grid.loads:
        if not load.active or _is_phasor_model(load.rms_model):
            continue
        model = vge.get_load_phasor_current_rms_template(grid.var_factory, name=load.name).block
        set_rms_model(device=load, model=model, var_factory=grid.var_factory)

    for trafo in grid.transformers2w:
        if not trafo.active or _is_phasor_model(trafo.rms_model):
            continue
        trafo.rms_model = Block()
        model = vge.initialize_trafo_rms(trafo, grid.var_factory, use_phasor_template=True).block
        model = vge.to_implicit(model, grid.var_factory)
        set_rms_model(device=trafo, model=model, var_factory=grid.var_factory)

    for shunt in grid.shunts:
        if not shunt.active or _is_phasor_model(shunt.rms_model):
            continue
        model = vge.get_shunt_template(grid.var_factory, name=shunt.name, phasor=True).block
        model = vge.to_implicit(model, grid.var_factory)
        set_rms_model(device=shunt, model=model, var_factory=grid.var_factory)

    for eg in grid.external_grids:
        if not eg.active or _is_phasor_model(eg.rms_model):
            continue
        if eg.bus.is_dc:
            eg_mdl = _ideal_vsource_dc_template(grid.var_factory, name=eg.name).block
            grid.var_factory.add_connections([eg_mdl.in_vars[0]], [eg.bus.rms_model.out_vars[0]])
        else:
            eg_mdl = _ideal_vsource_phasor_template(grid.var_factory, name=eg.name).block
            grid.var_factory.add_connections([eg_mdl.in_vars[0]], [eg.bus.rms_model.out_vars[0]])
            grid.var_factory.add_connections([eg_mdl.in_vars[1]], [eg.bus.rms_model.out_vars[1]])
        eg_mdl = vge.to_implicit(eg_mdl, grid.var_factory)
        set_rms_model(device=eg, model=eg_mdl, var_factory=grid.var_factory)


def _load_grid_with_model_recovery(grid_filename: str):
    """Load a grid, rebuilding stale serialized symbolic data when needed."""
    from VeraGridEngine.basic_structures import Logger
    from VeraGridEngine.IO.veragrid.pack_unpack import parse_veragrid_data
    from VeraGridEngine.IO.veragrid.zip_interface import get_frames_from_zip

    grid_path = project_base / "Grids_and_profiles" / "grids" / grid_filename
    try:
        return vge.open_file(str(grid_path))
    except KeyError as ex:
        logger = Logger()
        data_dictionary, _, has_multiverse_data = get_frames_from_zip(file_name_zip=str(grid_path), logger=logger)
        if data_dictionary is None or has_multiverse_data or data_dictionary.get("symbolic_data") is None:
            raise
        print(f"Ignoring stale serialized symbolic data ({ex}); rebuilding RMS models from grid devices")
        data_dictionary["symbolic_data"] = {}
        return parse_veragrid_data(data=data_dictionary, logger=logger)


def _multilinearize_emt_models(grid) -> None:
    """Reformulate the EMT device models into the multi-affine form required by S/Phi.

    The stock EMT templates are valid DAE models but contain nonlinear functions
    such as ``heaviside``/``hard_sat`` (exciter and governor limits), ``exp``,
    ``abs`` and ``sqrt``. ``EmtProblemMultilinear`` can only extract ``S``/``Phi``
    after those functions have been lifted into auxiliary variables. The lift is
    exact and keeps every existing variable UID, so the model interfaces and
    initialization equations remain unchanged.
    """
    from VeraGridEngine.Utils.Symbolic.symbolic_ml import multilinearize_block

    collections = (
        grid.buses,
        grid.generators,
        grid.lines,
        grid.loads,
        grid.transformers2w,
        grid.shunts,
    )
    for collection in collections:
        for device in collection:
            model = getattr(device, "emt_model", None)
            if model is None or model.empty():
                continue
            device.emt_model = multilinearize_block(model, grid.var_factory)


def build_problems_EMT(grid_filename: str, grid=None):
    """Load grid, attach EMT models, run power flow, and build the EMT multilinear problem.

    Uses EMT model-loading/initialization flow (attach_emt_models, EMT power flow,
    EmtProblemMultilinear) so exported equations differ from the RMS phasor pipeline.
    """
    from VeraGridEngine.Simulations.EMT.problems.emt_problem_multilinear import EmtProblemMultilinear
    from VeraGridEngine.Simulations.PowerFlow3ph.power_flow_driver_3ph import PowerFlowDriver3Ph
    from VeraGridEngine.Simulations.PowerFlow.power_flow_driver import PowerFlowDriver
    from TensyGridEngine.emt.emt_ieee9 import attach_emt_models, build_emt_options, build_power_flow_options

    if grid is None:
        grid = _load_grid_with_model_recovery(grid_filename)

    ensure_unique_device_names(grid)

    has_all_emt_models = all(
        getattr(dev, "emt_model", None) is not None and not dev.emt_model.empty()
        for collection in (grid.buses, grid.generators, grid.lines, grid.loads, grid.transformers2w, grid.shunts)
        for dev in collection
    )
    if not has_all_emt_models:
        attach_emt_models(grid, skip_existing=True)

    # ``EmtProblemMultilinear`` extracts polynomial S/Phi matrices, so the
    # device equations must be multi-affine before the problem is constructed.
    _multilinearize_emt_models(grid)

    # 3ph PF requires finite, nonzero sequence impedances for grounded generators.
    for gen in grid.generators:
        r1 = float(getattr(gen, "R1", 0.0) or getattr(gen, "r1", 0.0) or 0.0)
        x1 = float(getattr(gen, "X1", 0.0) or getattr(gen, "x1", 0.0) or 0.0)
        z1_fallback_r, z1_fallback_x = (r1, x1) if abs(r1 + 1j * x1) > 1e-12 else (1e-4, 1e-4)
        for r_attr, x_attr in (("R0", "X0"), ("R2", "X2")):
            r = float(getattr(gen, r_attr, 0.0) or 0.0)
            x = float(getattr(gen, x_attr, 0.0) or 0.0)
            if abs(r + 1j * x) <= 1e-12:
                setattr(gen, r_attr, z1_fallback_r)
                setattr(gen, x_attr, z1_fallback_x)

    pf_options = build_power_flow_options()
    balanced_pf_driver = PowerFlowDriver(grid=grid, options=pf_options)
    balanced_pf_driver.run()
    pf3_driver = PowerFlowDriver3Ph(grid=grid, options=pf_options)
    pf3_driver.run()
    if not bool(balanced_pf_driver.results.converged):
        raise RuntimeError("Balanced power flow did not converge")
    if not bool(pf3_driver.results.converged):
        raise RuntimeError("Three-phase power flow did not converge")

    emt_options = build_emt_options()
    problem_ml = EmtProblemMultilinear(
        grid=grid,
        options=emt_options,
        pf_results_3ph=pf3_driver.results,
        pf_results=balanced_pf_driver.results,
    )
    return problem_ml, balanced_pf_driver.results, emt_options


@dataclass
class CpnSystem:
    """Result of CPN1 system processing.

    Attributes:
        S: Variable-to-monomial mapping (n_vars, n_mon)
        Phi: Equation coefficients (n_eqs, n_mon)
        vars_list: Variable names (possibly with uid suffixes for deduplication)
        eqs_list: Equation strings (for inspection/export)
        orig_keep_idx: Maps local variable indices back to original problem variables
        x0: Initial guess from power flow (full length)
        pinned_vars: Variables eliminated during simplification mapped to the
            constant value they were pinned to (e.g. {'Idc': 0.0, 'Vpv': 1.0}).
        raw_eqs_list: Equation strings before simplification (after parameter
            substitution and dx/dt=0), for reporting/documentation.
        var_source: Per-variable origin tag. For state+algebraic vars: ``base_state`` or
            ``algebraic``. For derivative vars (when kept), the name of the base state they derive from.
    """
    S: sparse.csc_matrix
    Phi: sparse.csr_matrix
    vars_list: list[str]
    eqs_list: list[str]
    orig_keep_idx: np.ndarray
    x0: np.ndarray
    pinned_vars: dict[str, float] = field(default_factory=dict)
    raw_eqs_list: list[str] = field(default_factory=list)
    var_source: list[str] = field(default_factory=list)


def _sanitize_var_name(name: str) -> str:
    """Remove leading/trailing underscores and collapse repeated underscores."""
    cleaned = re.sub(r"_+", "_", str(name)).strip("_")
    return cleaned or "var"


def _build_diff_var_name(dv, uid_to_name: dict[int, str], vars_list: list[str]) -> str:
    """Build a consistent sanitized derivative name ``dt_{var}`` from its base variable."""
    base = getattr(dv, "base_var", None)
    diff_order = int(getattr(dv, "diff_order", 1) or 1)
    prefix = "dt" if diff_order == 1 else f"dt{diff_order}"

    if base is not None:
        base_export_name = uid_to_name.get(base.uid, _sanitize_var_name(str(base)))
        name = _sanitize_var_name(f"{prefix}_{base_export_name}")
    else:
        raw_name = str(dv)
        own_uid_suffix = f"_{dv.uid}" if hasattr(dv, "uid") else ""
        if own_uid_suffix and raw_name.endswith(own_uid_suffix):
            raw_name = raw_name[:-len(own_uid_suffix)]
        dv_clean = _sanitize_var_name(raw_name)
        dv_clean = re.sub(r"^(?:dt_1_|dt_|d_)", "", dv_clean)
        name = _sanitize_var_name(f"{prefix}_{dv_clean}")

    if name in vars_list:
        uid_suffix = dv.uid if hasattr(dv, "uid") else len(vars_list)
        name = _sanitize_var_name(f"{name}_{uid_suffix}")
    return name


def add_state_derivative_terms(problem_ml) -> tuple[sparse.csc_matrix, sparse.csr_matrix, list]:
    """Return S, Phi and raw equations with each state row written as f(x) - dx/dt.

    VeraGrid stores state equations as right-hand sides only (dx/dt = f(x)),
    so problem_ml.Phi holds f(x) in the state rows and the solvers add the
    derivative themselves. The CPN export needs the complete residual, so the
    derivative monomial is added here, leaving problem_ml.S/Phi untouched.
    With dx/dt = 0 this reduces to the former f(x) = 0 rows.

    Returns:
        S: Basis (state, algebraic, derivative variables) x monomials
        Phi: Equations x monomials
        raw_eqs: Symbolic state equations (f - dx/dt) followed by algebraic equations
    """
    variables = problem_ml.state_and_algebraic_vars
    if callable(variables):
        variables = variables()
    n_sa = len(variables)
    state_vars = problem_ml.get_state_vars() if callable(getattr(problem_ml, "get_state_vars", None)) else list(getattr(problem_ml, "_state_vars", []))
    diff_vars = list(problem_ml._diff_vars)
    diff_by_base = {dv.base_var.uid: (k, dv) for k, dv in enumerate(diff_vars) if dv.base_var is not None}

    S = sparse.csc_matrix(problem_ml.S)
    Phi = sparse.lil_matrix(problem_ml.Phi)

    # Reuse an existing monomial that is exactly one derivative variable.
    single_deriv_col: dict[int, int] = {}
    for col in range(S.shape[1]):
        start, end = S.indptr[col], S.indptr[col + 1]
        if end - start == 1 and S.indices[start] >= n_sa and S.data[start] == 1.0:
            single_deriv_col.setdefault(int(S.indices[start]) - n_sa, col)

    new_cols: list[int] = []
    state_eqs_raw = problem_ml.get_state_eqs
    if callable(state_eqs_raw):
        state_eqs_raw = state_eqs_raw()
    state_eqs = list(state_eqs_raw)
    for i, var in enumerate(state_vars):
        entry = diff_by_base.get(var.uid)
        if entry is None:
            continue
        k, dv = entry
        col = single_deriv_col.get(k)
        if col is None:
            col = S.shape[1] + len(new_cols)
            single_deriv_col[k] = col
            new_cols.append(k)
            Phi.resize((Phi.shape[0], col + 1))
        Phi[i, col] = Phi[i, col] - 1.0
        state_eqs[i] = state_eqs[i] - dv

    if new_cols:
        extra = sparse.csc_matrix((np.ones(len(new_cols)), ([n_sa + k for k in new_cols], np.arange(len(new_cols)))),
                                  shape=(S.shape[0], len(new_cols)))
        S = sparse.hstack([S, extra], format="csc")

    Phi = Phi.tocsr()
    Phi.eliminate_zeros()
    alg_eqs = problem_ml.get_algebraic_eqs
    if callable(alg_eqs):
        alg_eqs = alg_eqs()
    return S, Phi, state_eqs + list(alg_eqs)


def build_var_names(problem_ml) -> tuple[list[str], dict[int, str]]:
    """Build unique variable names with uid-based suffixes for duplicates.

    Returns:
        vars_list: Ordered variable names
        uid_to_name: Mapping from variable uid to unique name
    """
    variables = problem_ml.state_and_algebraic_vars
    if callable(variables):
        variables = variables()
    vars_list: list[str] = []
    uid_to_name: dict[int, str] = {}
    name_seen: dict[str, int] = {}
    for var in variables:
        name = _sanitize_var_name(str(var))
        n = name_seen.get(name, 0)
        name_seen[name] = n + 1
        if n == 0:
            vars_list.append(name)
            uid_to_name[var.uid] = name
        else:
            uid_suffix = var.uid if hasattr(var, 'uid') else n
            suffixed = _sanitize_var_name(f"{name}_{uid_suffix}")
            vars_list.append(suffixed)
            uid_to_name[var.uid] = suffixed
    return vars_list, uid_to_name


def build_eqs_list(all_raw_eqs, uid_to_name, deduplicate=True):
    """Convert symbolic equations to strings with unique variable names.

    Args:
        all_raw_eqs: List of symbolic equations
        uid_to_name: Variable name mapping from build_var_names
        deduplicate: If True, remove equations with identical (expression, variables) signature

    Returns:
        eqs_list: List of equation strings
        keep_eq_mask: Boolean mask indicating which original equations were kept
    """
    eqs_list: list[str] = []
    keep_eq_mask = np.ones(len(all_raw_eqs), dtype=bool)

    if deduplicate:
        eq_sig_seen: set[tuple[str, frozenset[int]]] = set()
        for i, eq in enumerate(all_raw_eqs):
            eq_vars = eq.get_vars()
            var_uids = frozenset(v.uid for v in eq_vars)
            sig = (str(eq), var_uids)
            if sig in eq_sig_seen:
                keep_eq_mask[i] = False
                continue
            eq_sig_seen.add(sig)
            eq_str = _rename_vars_in_expr(eq, uid_to_name)
            eqs_list.append(eq_str)
    else:
        for eq in all_raw_eqs:
            eq_str = _rename_vars_in_expr(eq, uid_to_name)
            eqs_list.append(eq_str)

    return eqs_list, keep_eq_mask


def _rename_vars_in_expr(eq, uid_to_name: dict[int, str]) -> str:
    """Rename variables in an expression tree to unique names and return the string.

    Uses the expression tree's :meth:`subs` to avoid string-level ambiguity when
    multiple variables share the same ``str(v)`` (e.g. two buses both named ``Vr``).
    """
    from VeraGridEngine.Utils.Symbolic.symbolic import Var
    mapping = {}
    for v in eq.get_vars():
        new_name = uid_to_name.get(v.uid)
        if new_name is not None and new_name != v.name:
            mapping[v] = Var(name=new_name, reference=v.ref, uid=v.uid)
    if mapping:
        eq = eq.subs(mapping)
    return str(eq)


def regenerate_eqs_list(S, Phi, vars_list):
    """Rebuild equation strings from S, Phi, and vars_list.

    After the pipeline drops or substitutes variables, the original eqs_list
    strings can reference variables that no longer exist in S. This function
    reconstructs each equation as a sum of monomial terms directly from the
    sparse matrices, guaranteeing consistency with S and Phi.
    """
    S_csc = S.tocsc() if S.shape[1] > 0 else S.tocsc()
    n_eqs = Phi.shape[0]
    n_mon = S.shape[1]
    eqs = []

    for i in range(n_eqs):
        terms = []
        phi_row = Phi.getrow(i)
        mon_cols = phi_row.nonzero()[1]

        for j in mon_cols:
            phi_coeff = _clean_float(Phi[i, j])
            col_j = S_csc.getcol(j)
            var_rows = col_j.nonzero()[0]

            if len(var_rows) == 0:
                terms.append(f"({_format_coefficient(phi_coeff)})")
                continue

            factors = []
            for vr in var_rows:
                vname = vars_list[int(vr)]
                s_ij = _clean_float(col_j[vr, 0])
                if s_ij == 1.0:
                    factors.append(f"({vname})")
                elif s_ij == -1.0:
                    factors.append(f"(-{vname})")
                else:
                    alpha = _clean_float(1.0 - abs(s_ij))
                    factors.append(
                        f"({_format_coefficient(s_ij)}*{vname} + "
                        f"{_format_coefficient(alpha)})"
                    )

            mono_str = " * ".join(factors)
            terms.append(f"({_format_coefficient(phi_coeff)}) * {mono_str}")

        eqs.append(" + ".join(terms) if terms else "0")

    return eqs


def cleanup_system(S, Phi, vars_list, eqs_list, orig_keep_idx, var_source=None):
    """Remove orphaned monomial columns and variable rows iteratively.

    - Monomial columns with all-zero Phi rows (not in any equation)
    - Monomial columns with all-zero S rows (not used by any variable)
    - Variable rows with all-zero S rows (not in any monomial)

    Iterates because removing columns can orphan rows and vice-versa.
    """
    while True:
        changed = False
        S.eliminate_zeros()
        Phi.eliminate_zeros()

        empty_phi_cols = np.asarray(Phi.getnnz(axis=0)).flatten() == 0
        if np.any(empty_phi_cols):
            keep = np.where(~empty_phi_cols)[0]
            S = S[:, keep]
            Phi = Phi[:, keep]
            changed = True

        empty_s_cols_no_phi = (np.asarray(S.getnnz(axis=0)).flatten() == 0) & (np.asarray(Phi.getnnz(axis=0)).flatten() == 0)
        if np.any(empty_s_cols_no_phi):
            keep = np.where(~empty_s_cols_no_phi)[0]
            S = S[:, keep]
            Phi = Phi[:, keep]
            changed = True

        empty_s_rows = np.asarray(S.getnnz(axis=1)).flatten() == 0
        if np.any(empty_s_rows):
            keep = np.where(~empty_s_rows)[0]
            S = S[keep, :]
            vars_list = [vars_list[i] for i in keep]
            orig_keep_idx = orig_keep_idx[keep]
            if var_source is not None:
                var_source = [var_source[i] for i in keep]
            changed = True

        if not changed:
            break

    return S, Phi, vars_list, eqs_list, orig_keep_idx, var_source


def simplify_system(S, Phi, vars_list, eqs_list, orig_keep_idx, pinned=None, var_source=None):
    """Remove trivially satisfied or redundant equations iteratively.

    Detects and removes:
    - Bare variable names (= 0)
    - Negated variable names (= 0)
    - (Var) - (0...) patterns (= 0)
    - Bare numeric constants (trivially satisfied)
    - Empty Phi rows (no monomials)

    After removing equation rows, also removes orphaned monomial columns
    and variable rows that no longer participate in any monomial.

    Iterates up to 50 times since removing one equation can reveal others
    as trivial.

    Returns:
        Simplified S, Phi, vars_list, eqs_list, orig_keep_idx

    If ``pinned`` is a dict, every variable fixed to zero is recorded there
    as ``{variable_name: 0.0}``.
    """
    import re

    def _is_identifier(s):
        return s.isidentifier() if s else False

    def _extract_var_name(eq_str):
        s = eq_str.strip()
        m = re.match(r'^-?([A-Za-z_]\w*)$', s)
        if m:
            return m.group(1)
        m = re.match(r'^-?\(([A-Za-z_]\w*)\)$', s)
        if m:
            return m.group(1)
        if s.startswith('(') and ') - (0' in s and s.endswith(')'):
            return s.split(') - ')[0][1:]
        if s.startswith('-(') and ') - (0' in s and s.endswith(')'):
            return s.split(') - ')[0][2:]
        return None

    for _ in range(50):
        eq_drop: set[int] = set()
        var_drop: set[int] = set()

        for i, eq_str in enumerate(eqs_list):
            s = eq_str.strip()
            is_zero_var = False
            is_trivial = False

            if re.match(r'^[A-Za-z_]\w*$', s):
                is_zero_var = True
            elif re.match(r'^-[A-Za-z_]\w*$', s):
                is_zero_var = True
            elif re.match(r'^\(([A-Za-z_]\w*)\)$', s):
                is_zero_var = True
            elif re.match(r'^-\(([A-Za-z_]\w*)\)$', s):
                is_zero_var = True
            elif s.startswith('(') and ') - (0' in s and s.endswith(')'):
                vn = s.split(') - ')[0][1:]
                rp = s.split(' - (')[1][:-1]
                if (rp == '0' or rp.startswith('0.')) and _is_identifier(vn):
                    is_zero_var = True
            elif s.startswith('-(') and ') - (0' in s and s.endswith(')'):
                vn = s.split(') - ')[0][2:]
                rp = s.split(' - (')[1][:-1]
                if (rp == '0' or rp.startswith('0.')) and _is_identifier(vn):
                    is_zero_var = True
            elif re.match(r'^-?\d+\.?\d*(e[+-]?\d+)?$', s):
                is_trivial = True

            if is_zero_var:
                eq_drop.add(i)
                vn = _extract_var_name(eq_str)
                if vn and vn in vars_list:
                    vi = vars_list.index(vn)
                    var_drop.add(vi)
                    if pinned is not None:
                        pinned[vars_list[vi]] = 0.0
            elif is_trivial:
                eq_drop.add(i)

        zero_phi_rows = set(np.where(np.asarray(Phi.getnnz(axis=1)).flatten() == 0)[0])
        eq_drop |= zero_phi_rows

        if not eq_drop and not var_drop:
            break

        if eq_drop:
            eq_keep = np.array(sorted(set(range(Phi.shape[0])) - eq_drop))
            Phi = Phi[eq_keep, :]
            eqs_list = [eqs_list[i] for i in eq_keep]

        if var_drop:
            S_csc = S.tocsc()
            for vi in var_drop:
                monom_cols = S_csc.getrow(vi).nonzero()[1]
                for j in monom_cols:
                    s_ij = S_csc[vi, j]
                    alpha = 1.0 - abs(s_ij)
                    if alpha != 1.0:
                        Phi[:, j] = Phi[:, j] * alpha
            var_keep = np.array(sorted(set(range(S.shape[0])) - var_drop))
            S = S[var_keep, :]
            vars_list = [vars_list[i] for i in var_keep]
            orig_keep_idx = orig_keep_idx[var_keep]
            if var_source is not None:
                var_source = [var_source[i] for i in var_keep]

    return cleanup_system(S, Phi, vars_list, eqs_list, orig_keep_idx, var_source)


def substitute_pinned_constants(S, Phi, vars_list, eqs_list, orig_keep_idx, pinned=None, var_source=None):
    """Substitute variables pinned to constant values and remove their equations.

    Detects equations of the form ``var - constant`` (with or without parentheses,
    including negated forms like ``-(var) - (constant)``), substitutes the constant
    value into every monomial that contains the variable, and removes both the
    equation row (from Phi) and the variable row (from S).

    Returns:
        Updated S, Phi, vars_list, eqs_list, orig_keep_idx

    If ``pinned`` is a dict, every substituted variable is recorded there as
    ``{variable_name: constant_value}``.
    """
    import re

    _NUM = r'(-?\d+\.?\d*(?:e[+-]?\d+)?)'
    _VAR = r'([A-Za-z_]\w*)'

    patterns = [
        (re.compile(r'^' + _VAR + r'\s+-\s+' + _NUM + r'$'), 1),
        (re.compile(r'^\(' + _VAR + r'\)\s+-\s+\(' + _NUM + r'\)$'), 1),
        (re.compile(r'^\(' + _VAR + r'\)\s+-\s+' + _NUM + r'$'), 1),
        (re.compile(r'^-\(' + _VAR + r'\)\s+-\s+\(' + _NUM + r'\)$'), -1),
        (re.compile(r'^-\(' + _VAR + r'\)\s+-\s+' + _NUM + r'$'), -1),
    ]

    pins: list[tuple[int | None, float, int]] = []
    eq_only_drop: set[int] = set()

    for i, eq_str in enumerate(eqs_list):
        s = eq_str.strip()
        for pat, sign in patterns:
            m = pat.match(s)
            if m:
                var_name = m.group(1)
                const_val = sign * float(m.group(2))
                if var_name in vars_list:
                    var_idx = vars_list.index(var_name)
                    pins.append((var_idx, const_val, i))
                else:
                    eq_only_drop.add(i)
                break

    if not pins and not eq_only_drop:
        return S, Phi, vars_list, eqs_list, orig_keep_idx, var_source

    S_csc = S.tocsc()
    eq_rows_to_drop: set[int] = set()

    for var_idx, const_val, eq_idx in pins:
        if pinned is not None:
            pinned[vars_list[var_idx]] = float(const_val)
        monom_cols = S_csc.getrow(var_idx).nonzero()[1]
        for j in monom_cols:
            s_ij = S_csc[var_idx, j]
            alpha = s_ij * const_val + (1.0 - abs(s_ij))
            if alpha != 1.0:
                Phi[:, j] = Phi[:, j] * alpha
        eq_rows_to_drop.add(eq_idx)

    eq_rows_to_drop |= eq_only_drop

    eq_keep = np.array([i for i in range(Phi.shape[0]) if i not in eq_rows_to_drop])
    Phi = Phi[eq_keep, :]
    eqs_list = [eqs_list[i] for i in eq_keep]

    var_drop = {pv[0] for pv in pins}
    var_keep = np.array([i for i in range(S.shape[0]) if i not in var_drop])
    S = S[var_keep, :]
    vars_list = [vars_list[i] for i in var_keep]
    orig_keep_idx = orig_keep_idx[var_keep]
    if var_source is not None:
        var_source = [var_source[i] for i in var_keep]

    return cleanup_system(S, Phi, vars_list, eqs_list, orig_keep_idx, var_source)


def expand_affine_monomials(S, Phi):
    """Expand affine-factor monomials into fully developed binary monomials.

    Each affine column encodes:
        m_j(v) = prod_i (s_ij * v_i + (1 - |s_ij|))
    This is expanded into a sum of plain monomials:
        m_j(v) = sum_k c_k * prod_{i in I_k} v_i
    so the resulting S contains only 0/1 entries (variable present or not)
    and Phi absorbs the numeric coefficients. No affine factorization remains.

    Returns:
        S_new, Phi_new with binary S entries (0/1).
    """
    S_csc = S.tocsc()
    S_csc.sum_duplicates()
    Phi_csc = Phi.tocsc()
    Phi_csc.sum_duplicates()
    n_vars, n_mon = S_csc.shape
    n_eqs = Phi_csc.shape[0]

    new_s_rows: list[int] = []
    new_s_cols: list[int] = []
    new_phi_rows: list[int] = []
    new_phi_cols: list[int] = []
    new_phi_vals: list[float] = []
    monom_to_col: dict[tuple[int, ...], int] = {}
    n_new = 0

    for j in range(n_mon):
        start, end = S_csc.indptr[j], S_csc.indptr[j + 1]
        factors = [(int(S_csc.indices[p]), float(S_csc.data[p])) for p in range(start, end)]

        # Expand product of affine factors into polynomial over binary monomials.
        poly: dict[frozenset[int], float] = {frozenset(): 1.0}
        for i, s_ij in factors:
            a = 1.0 - abs(s_ij)
            new_poly: dict[frozenset[int], float] = {}
            for vset, coeff in poly.items():
                if a != 0.0:
                    c0 = coeff * a
                    if c0 != 0.0:
                        new_poly[vset] = new_poly.get(vset, 0.0) + c0
                if s_ij != 0.0:
                    c1 = coeff * s_ij
                    if c1 != 0.0:
                        v2 = vset | {i}
                        new_poly[v2] = new_poly.get(v2, 0.0) + c1
            poly = {k: v for k, v in new_poly.items() if abs(v) > 1e-18}
            if not poly:
                break
        if not poly:
            continue

        pstart, pend = Phi_csc.indptr[j], Phi_csc.indptr[j + 1]
        if pstart == pend:
            continue

        for vset, mcoeff in poly.items():
            if abs(mcoeff) <= 1e-18:
                continue
            key = tuple(sorted(vset))
            col = monom_to_col.get(key)
            if col is None:
                col = n_new
                monom_to_col[key] = col
                n_new += 1
                for vi in key:
                    new_s_rows.append(vi)
                    new_s_cols.append(col)
            for p in range(pstart, pend):
                val = float(Phi_csc.data[p]) * mcoeff
                if val != 0.0:
                    new_phi_rows.append(int(Phi_csc.indices[p]))
                    new_phi_cols.append(col)
                    new_phi_vals.append(val)

    S_new = sparse.csc_matrix(
        (np.ones(len(new_s_rows), dtype=float), (new_s_rows, new_s_cols)),
        shape=(n_vars, n_new),
    )
    Phi_new = sparse.coo_matrix(
        (new_phi_vals, (new_phi_rows, new_phi_cols)),
        shape=(n_eqs, n_new),
    ).tocsr()
    Phi_new.eliminate_zeros()
    return S_new, Phi_new


def merge_duplicate_monomials(S, Phi):
    """Merge monomial columns that share an identical S vector.

    After parameter substitution and variable pinning, several columns can
    represent the same monomial function of v (e.g. two different constant
    columns, or two columns left equal once a variable row is removed). They
    are combined by summing their Phi coefficients, which exposes algebraic
    cancellation that would otherwise stay hidden as separate columns, e.g.
    ``(-1000.0) + (1.0) * (Idc) + (1000.0)`` reduces to ``(1.0) * (Idc)``.

    Returns:
        S_new, Phi_new with identical monomial columns collapsed.
    """
    S_csc = S.tocsc()
    n_eqs = Phi.shape[0]
    n_mon = S.shape[1]

    sig_to_new: dict[bytes, int] = {}
    sig_to_col: dict[bytes, int] = {}
    col_map = np.empty(n_mon, dtype=np.int64)
    for j in range(n_mon):
        start = S_csc.indptr[j]
        end = S_csc.indptr[j + 1]
        sig = (S_csc.indices[start:end].tobytes(), S_csc.data[start:end].tobytes())
        new = sig_to_new.get(sig, -1)
        if new == -1:
            new = len(sig_to_new)
            sig_to_new[sig] = new
            sig_to_col[sig] = j
        col_map[j] = new

    n_new = len(sig_to_new)
    if n_new == n_mon:
        return S, Phi

    # Keep, for each signature, the ORIGINAL column where it was first seen.
    # This keeps S_new and Phi_new (built with col_map = new index) aligned:
    # S_new[:, k] holds the monomial of Phi_new[:, k].
    first_cols = [sig_to_col[sig] for sig in sig_to_new]
    S_new = S_csc[:, first_cols]

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    Phi_csc = Phi.tocsc()
    for j in range(n_mon):
        new_j = int(col_map[j])
        start = Phi_csc.indptr[j]
        end = Phi_csc.indptr[j + 1]
        for p in range(start, end):
            rows.append(int(Phi_csc.indices[p]))
            cols.append(new_j)
            data.append(Phi_csc.data[p])
    Phi_new = sparse.coo_matrix((data, (rows, cols)), shape=(n_eqs, n_new)).tocsr()
    Phi_new.eliminate_zeros()

    return S_new, Phi_new


def pin_vars_from_scaled_equations(S, Phi, vars_list, eqs_list, orig_keep_idx, pinned=None, var_source=None):
    """Pin to zero variables whose equation collapses to ``c * var = 0``.

    ``simplify_system`` detects ``var = 0`` only from explicit string patterns.
    Once duplicate monomials are merged, an equation may reduce to a single
    scaled variable (``(-1000.0) + (1.0) * (Idc) + (1000.0)`` -> ``Idc``) even
    though no raw string match exists. This step detects that case
    structurally: a Phi row with exactly one nonzero monomial whose S column
    contains a single variable with exponent +-1 fixes that variable to zero.

    Runs in a fixpoint because pinning one variable can collapse further
    equations (e.g. ``Pdc - Idc`` becomes ``Pdc`` once Idc = 0).

    Returns:
        Updated S, Phi, vars_list, eqs_list, orig_keep_idx

    If ``pinned`` is a dict, every variable fixed to zero here is recorded
    as ``{variable_name: 0.0}``.
    """
    for _ in range(50):
        pinned_idx: set[int] = set()
        eq_drop: set[int] = set()

        Phi = Phi.tocsr()
        S = S.tocsc()
        for i in range(Phi.shape[0]):
            row = Phi.getrow(i)
            nz = row.nonzero()[1]
            if len(nz) != 1:
                continue
            col = S.getcol(int(nz[0]))
            if col.getnnz() != 1:
                continue
            if abs(float(col.data[0])) != 1.0:
                continue
            vi = int(col.nonzero()[0][0])
            pinned_idx.add(vi)
            if pinned is not None:
                pinned[vars_list[vi]] = 0.0
            eq_drop.add(i)

        if not pinned_idx:
            break

        S_csc = S.tocsc()
        for vi in pinned_idx:
            for j in S_csc.getrow(vi).nonzero()[1]:
                s_ij = S_csc[vi, j]
                alpha = 1.0 - abs(s_ij)
                if alpha != 1.0:
                    Phi[:, j] = Phi[:, j] * alpha

        eq_keep = np.array([i for i in range(Phi.shape[0]) if i not in eq_drop])
        Phi = Phi[eq_keep, :]
        eqs_list = [eqs_list[i] for i in eq_keep]

        var_keep = np.array([i for i in range(S.shape[0]) if i not in pinned_idx])
        S = S[var_keep, :]
        vars_list = [vars_list[i] for i in var_keep]
        orig_keep_idx = orig_keep_idx[var_keep]
        if var_source is not None:
            var_source = [var_source[i] for i in var_keep]

    return cleanup_system(S, Phi, vars_list, eqs_list, orig_keep_idx, var_source)


def handle_free_variables(S, Phi, vars_list, eqs_list, orig_keep_idx, x0, pinned=None, var_source=None):
    """Handle variables that don't appear in any monomial (free variables).

    A variable is "free" if its row in S is all zeros — it doesn't participate
    in any monomial. These variables need to be pinned or removed:

    - Nonzero free variables: pinned to their x0 value by adding equations
      (var - x0[i] = 0) to the system
    - Zero free variables: removed from the system entirely

    Returns:
        Updated S, Phi, vars_list, eqs_list, orig_keep_idx

    If ``pinned`` is a dict, the handled variables are recorded there with
    the value they were fixed to (x0 value or 0.0).
    """
    free_mask = S.getnnz(axis=1) == 0
    free_local = np.where(free_mask)[0]
    zero_var_rows: set[int] = set()

    if len(free_local) > 0:
        nonzero_free = [li for li in free_local if not np.isclose(x0[orig_keep_idx[li]], 0)]

        if nonzero_free:
            S_csc = S.tocsc()
            const_col = next((j for j in range(S.shape[1]) if S_csc.indptr[j] == S_csc.indptr[j + 1]), None)
            if const_col is None:
                const_col = S.shape[1]
                S = sparse.hstack([S, sparse.csc_matrix((S.shape[0], 1))], format='csc')
                Phi = sparse.hstack([Phi, sparse.csr_matrix((Phi.shape[0], 1))], format='csr')

            for li in nonzero_free:
                oi = orig_keep_idx[li]
                var_name = vars_list[li]
                if pinned is not None:
                    pinned[var_name] = float(x0[oi])
                eq_col = S.shape[1]
                col_data = sparse.csc_matrix(([1.0], ([li], [0])), shape=(S.shape[0], 1))
                S = sparse.hstack([S, col_data], format='csc')
                Phi = sparse.hstack([Phi, sparse.csr_matrix((Phi.shape[0], 1))], format='csr')
                eq_row = sparse.csr_matrix(([1.0, -x0[oi]], ([0, 0], [eq_col, const_col])), shape=(1, S.shape[1]))
                Phi = sparse.vstack([Phi, eq_row], format='csr')
                eqs_list.append(f"{var_name} - {x0[oi]}")

        zero_var_rows = set(free_local) - set(nonzero_free)

    if zero_var_rows:
        for i in zero_var_rows:
            if pinned is not None:
                pinned[vars_list[i]] = 0.0
        keep = np.array([i for i in range(S.shape[0]) if i not in zero_var_rows])
        S = S[keep, :]
        vars_list = [vars_list[i] for i in keep]
        orig_keep_idx = orig_keep_idx[keep]
        if var_source is not None:
            var_source = [var_source[i] for i in keep]

    return cleanup_system(S, Phi, vars_list, eqs_list, orig_keep_idx, var_source)


def pin_vars_without_trivial_monomials(S, Phi, vars_list, eqs_list, orig_keep_idx, x0, pinned=None, var_source=None):
    """Substitute variables that lost their trivial monomial with their x0 value.

    After simplification, some variables may not have a trivial monomial (a
    monomial column where only that variable has a non-zero S entry). These
    variables are only constrained through shared product monomials, making
    the system underdetermined (n_vars > n_mon).

    This function pins those variables to their x0 value by substituting them
    into every monomial they participate in (scaling Phi columns), then removing
    the variable rows from S. This is the same approach as
    ``substitute_pinned_constants`` but triggered by structural analysis
    (missing trivial monomial) rather than equation pattern matching.

    If ``pinned`` is a dict, each substituted variable is recorded there with
    its x0 value.
    """
    n_vars, n_mon = S.shape
    if n_vars <= n_mon:
        return S, Phi, vars_list, eqs_list, orig_keep_idx, var_source

    S_csc = S.tocsc()

    has_trivial = np.zeros(n_vars, dtype=bool)
    for j in range(n_mon):
        start = S_csc.indptr[j]
        end = S_csc.indptr[j + 1]
        if end - start == 1:
            has_trivial[S_csc.indices[start]] = True

    orphaned = np.where(~has_trivial)[0]
    if len(orphaned) == 0:
        return S, Phi, vars_list, eqs_list, orig_keep_idx, var_source

    S_csc = S.tocsc()
    for vi in orphaned:
        const_val = float(x0[orig_keep_idx[vi]])
        if pinned is not None:
            pinned[vars_list[vi]] = const_val
        monom_cols = S_csc.getrow(vi).nonzero()[1]
        for j in monom_cols:
            s_ij = S_csc[vi, j]
            alpha = s_ij * const_val + (1.0 - abs(s_ij))
            if alpha != 1.0:
                Phi[:, j] = Phi[:, j] * alpha

    var_keep = np.array(sorted(set(range(n_vars)) - set(orphaned)))
    S = S[var_keep, :]
    vars_list = [vars_list[i] for i in var_keep]
    orig_keep_idx = orig_keep_idx[var_keep]
    if var_source is not None:
        var_source = [var_source[i] for i in var_keep]

    return cleanup_system(S, Phi, vars_list, eqs_list, orig_keep_idx, var_source)


def reduce_rank_qr(S, Phi, vars_list, eqs_list, orig_keep_idx, x0_full, var_source=None):
    """Remove linearly dependent equations using QR column pivoting.

    Uses QR decomposition with column pivoting on J^T to identify the
    maximum set of linearly independent equations. Removes all dependent
    equation rows from Phi regardless of whether n_eqs > n_vars or not,
    since rank deficiency is the real concern.

    Only removes equation rows from Phi — never removes variable rows from S,
    as that would change the monomial structure and alter the system.

    Returns:
        Updated S, Phi, vars_list, eqs_list, orig_keep_idx
    """
    n_eqs = Phi.shape[0]
    if n_eqs == 0:
        return S, Phi, vars_list, eqs_list, orig_keep_idx, var_source

    x0 = x0_full[orig_keep_idx]
    F = compute_jacobian_from_S(S, x0)
    J = (Phi @ F.T).toarray()

    _, R, P = scipy.linalg.qr(J.T, pivoting=True)
    rdiag = np.abs(np.diag(R))
    tol_rank = J.shape[0] * np.finfo(float).eps * rdiag[0] if rdiag[0] > 0 else 0.0
    rank = int(np.sum(rdiag > tol_rank))

    if rank >= n_eqs:
        return S, Phi, vars_list, eqs_list, orig_keep_idx, var_source

    keep_eq_rows = np.sort(P[:rank])
    Phi = Phi[keep_eq_rows, :]
    eqs_list = [eqs_list[i] for i in keep_eq_rows]

    return S, Phi, vars_list, eqs_list, orig_keep_idx, var_source


def process_cpn_system(problem_ml, jaume_flag=True, zero_derivatives=True, expand_monomials=False) -> CpnSystem:
    """Build and simplify the CPN1 system from a multilinear RMS problem.

    Pipeline:
        1. Build S, Phi matrices, substitute parameters and dx/dt=0
        2. Deduplicate equations
        3. Fixpoint: simplify (var=0) <-> pin constants (var=b) until stable
        4. Handle free variables
        5. Rank reduction: remove linearly dependent equations via QR
        6. Pin variables without trivial monomials (if over-determined)

    Args:
        problem_ml: RmsProblemMultilinear with built multilinear matrices
        jaume_flag: Enable equation dedup, simplification, and rank reduction
        zero_derivatives: Substitute dx/dt=0 for steady-state computation (state rows f(x) = 0);
            when False, state rows are exported as f(x) - dx/dt = 0
        expand_monomials: If True, expand affine-factor monomials into fully
            developed binary monomials (S entries in {0,1}, equations of the
            form c + a*x*y + ... with no affine factorization).

    Returns:
        CpnSystem with processed S, Phi, variable/equation lists
    """
    def _param_subs_map():
        subs = {}
        var_param_values = None
        if hasattr(problem_ml, '_variable_parameters_values'):
            var_param_values = problem_ml._variable_parameters_values
        elif hasattr(problem_ml, '_event_params_values'):
            var_param_values = problem_ml._event_params_values
        if hasattr(problem_ml, '_variable_parameters') and var_param_values is not None:
            for p, val in zip(problem_ml._variable_parameters, var_param_values):
                subs[p] = Const(float(val))

        const_param_values = None
        if hasattr(problem_ml, '_constant_params_values'):
            const_param_values = problem_ml._constant_params_values
        elif hasattr(problem_ml, '_constant_params'):
            const_param_values = problem_ml._constant_params
        if hasattr(problem_ml, '_constant_parameters') and const_param_values is not None:
            for p, val in zip(problem_ml._constant_parameters, const_param_values):
                subs[p] = Const(float(val))
        return subs

    variables = problem_ml.state_and_algebraic_vars
    if callable(variables):
        variables = variables()
    n_sa = len(variables)
    x0 = problem_ml.get_x0()
    x0_ext = np.asarray(x0, dtype=float).copy()

    vars_list, uid_to_name = build_var_names(problem_ml)
    orig_keep_idx = np.arange(n_sa)
    pinned_vars: dict[str, float] = {}

    # Build per-variable source tags (base_state / algebraic / <base_state_name> for derivatives)
    state_vars = problem_ml.get_state_vars() if callable(getattr(problem_ml, "get_state_vars", None)) else list(getattr(problem_ml, "_state_vars", []))
    state_uids = {v.uid for v in state_vars}
    var_source = ["base_state" if v.uid in state_uids else "algebraic" for v in variables]
    diff_base_name_by_uid = {}
    for dv in getattr(problem_ml, "_diff_vars", []):
        base = getattr(dv, "base_var", None)
        if base is not None:
            diff_base_name_by_uid[dv.uid] = uid_to_name.get(base.uid, _sanitize_var_name(str(base)))

    # State rows become f(x) - dx/dt; problem_ml.S/Phi only hold f(x).
    S_full, Phi_full, full_eqs = add_state_derivative_terms(problem_ml)

    if zero_derivatives:
        S_vars = S_full[:n_sa, :]
        diff_rows = S_full[n_sa:, :]
        deriv_cols = diff_rows.getnnz(axis=0) > 0
        keep_cols = np.where(~deriv_cols)[0]

        S = S_vars[:, keep_cols]
        Phi = Phi_full[:, keep_cols]
        Phi.eliminate_zeros()

        print(f"  deriv-filter: S={S.shape} Phi={Phi.shape} keep={len(keep_cols)}/{S_full.shape[1]}  n_sa={n_sa} n_eqs={Phi_full.shape[0]} n_diff={S_full.shape[0] - n_sa}")

        subs_map = {dvar: Const(0.0) for dvar in problem_ml._diff_vars}
        subs_map.update(_param_subs_map())
        all_raw_eqs = [eq.subs(subs_map).simplify() for eq in full_eqs]
    else:
        S = S_full
        Phi = Phi_full
        # Also include diff_vars in the variable list so S rows match
        diff_vars = list(problem_ml._diff_vars) if hasattr(problem_ml, '_diff_vars') else []
        for dv in diff_vars:
            # One name per S row: suffix duplicates as build_var_names does.
            name = _build_diff_var_name(dv, uid_to_name, vars_list)
            vars_list.append(name)
            uid_to_name[dv.uid] = name
            orig_keep_idx = np.append(orig_keep_idx, len(x0_ext))
            x0_ext = np.append(x0_ext, 0.0)
            var_source.append(diff_base_name_by_uid.get(dv.uid, "derivative"))
        subs_map = _param_subs_map()
        all_raw_eqs = [eq.subs(subs_map).simplify() for eq in full_eqs]

    eqs_list, keep_eq_mask = build_eqs_list(all_raw_eqs, uid_to_name, deduplicate=jaume_flag)
    raw_eqs_list = list(eqs_list)

    n_dropped_eqs = np.sum(~keep_eq_mask)
    print(f"  dedup: {len(eqs_list)} eqs from {len(all_raw_eqs)} raw (dropped {n_dropped_eqs} duplicates)")

    pre_const_mask = (np.asarray(S.getnnz(axis=0)).flatten() == 0) & (np.asarray(Phi.getnnz(axis=0)).flatten() > 0)

    if jaume_flag and not np.all(keep_eq_mask):
        keep_eq_idx = np.where(keep_eq_mask)[0]
        Phi = Phi[keep_eq_idx, :]
        S = S[keep_eq_idx, :]
        vars_list = [vars_list[i] for i in keep_eq_idx]
        orig_keep_idx = orig_keep_idx[keep_eq_idx]
        var_source = [var_source[i] for i in keep_eq_idx]

        post_const_mask = (np.asarray(S.getnnz(axis=0)).flatten() == 0) & (np.asarray(Phi.getnnz(axis=0)).flatten() > 0)
        phantom = post_const_mask & ~pre_const_mask
        if np.any(phantom):
            keep = np.where(~phantom)[0]
            S = S[:, keep]
            Phi = Phi[:, keep]
        print(f"  dedup-filter: S={S.shape} Phi={Phi.shape}")

    if jaume_flag:
        for iteration in range(100):
            n_eqs_before = Phi.shape[0]
            n_vars_before = S.shape[0]
            n_mon_before = S.shape[1]

            S, Phi = merge_duplicate_monomials(S, Phi)

            S, Phi, vars_list, eqs_list, orig_keep_idx, var_source = simplify_system(
                S, Phi, vars_list, eqs_list, orig_keep_idx, pinned=pinned_vars, var_source=var_source
            )

            S, Phi, vars_list, eqs_list, orig_keep_idx, var_source = substitute_pinned_constants(
                S, Phi, vars_list, eqs_list, orig_keep_idx, pinned=pinned_vars, var_source=var_source
            )

            # Pin variables whose equation reduces to c*var = 0 only AFTER
            # duplicate monomial columns (e.g. cancelling constants) are merged.
            S, Phi, vars_list, eqs_list, orig_keep_idx, var_source = pin_vars_from_scaled_equations(
                S, Phi, vars_list, eqs_list, orig_keep_idx, pinned=pinned_vars, var_source=var_source
            )

            n_eqs_after = Phi.shape[0]
            n_vars_after = S.shape[0]
            n_mon_after = S.shape[1]

            changed = (n_eqs_before != n_eqs_after or
                       n_vars_before != n_vars_after or
                       n_mon_before != n_mon_after)
            print(f"  fixpoint iter {iteration}: S={n_vars_before}->{n_vars_after} "
                  f"Phi={n_eqs_before}->{n_eqs_after} Mon={n_mon_before}->{n_mon_after}"
                  f"{' [converged]' if not changed else ''}")

            if not changed:
                break

        S, Phi, vars_list, eqs_list, orig_keep_idx, var_source = handle_free_variables(
            S, Phi, vars_list, eqs_list, orig_keep_idx, x0_ext, pinned=pinned_vars, var_source=var_source
        )
        print(f"  free-vars: S={S.shape} Phi={Phi.shape}")

        S, Phi, vars_list, eqs_list, orig_keep_idx, var_source = reduce_rank_qr(
            S, Phi, vars_list, eqs_list, orig_keep_idx, x0_ext, var_source=var_source
        )
        print(f"  rank-reduce: S={S.shape} Phi={Phi.shape}")

        S, Phi, vars_list, eqs_list, orig_keep_idx, var_source = pin_vars_without_trivial_monomials(
            S, Phi, vars_list, eqs_list, orig_keep_idx, x0_ext, pinned=pinned_vars, var_source=var_source
        )
        print(f"  pin-orphans: S={S.shape} Phi={Phi.shape}")

    # Fully expand affine factors into binary monomials (S in {0,1}, no factorization)
    # before rounding so intermediate products keep full floating-point precision.
    if expand_monomials:
        S, Phi = expand_affine_monomials(S, Phi)
        print(f"  expand: S={S.shape} Phi={Phi.shape} (binary monomials)")

    # Publish coefficients at six decimals to remove symbolic round-off noise
    # such as 0.9999999999999999 from the equations and the exported matrices.
    S = _round_sparse(S, CPN_DECIMALS)
    Phi = _round_sparse(Phi, CPN_DECIMALS)

    # Clean up any monomial columns or variable rows orphaned by expansion/rounding.
    S, Phi, vars_list, eqs_list, orig_keep_idx, var_source = cleanup_system(
        S, Phi, vars_list, eqs_list, orig_keep_idx, var_source
    )
    print(f"  cleanup: S={S.shape} Phi={Phi.shape}")

    eqs_list = regenerate_eqs_list(S, Phi, vars_list)

    x0_publish = np.round(x0_ext, CPN_DECIMALS)
    pinned_publish = {
        name: round(float(value), CPN_DECIMALS)
        for name, value in pinned_vars.items()
    }

    return CpnSystem(S=S, Phi=Phi, vars_list=vars_list, eqs_list=eqs_list,
                     orig_keep_idx=orig_keep_idx, x0=x0_publish,
                     pinned_vars=pinned_publish, raw_eqs_list=raw_eqs_list,
                     var_source=var_source)


def remove_numerically_satisfied(S, Phi, vars_list, eqs_list, orig_keep_idx, x0, tol=1e-10, var_source=None):
    """Remove equations whose residual Phi @ varphi(x0) is numerically zero.

    Catches cases the symbolic simplifier misses, e.g.
    ``-(-a*x) - a*x`` which evaluates to 0 but isn't simplified symbolically.

    Returns:
        Updated S, Phi, vars_list, eqs_list, orig_keep_idx
    """
    v = x0[orig_keep_idx]
    n_mon = S.shape[1]
    S_csc = S.tocsc()

    varphi = np.ones(n_mon, dtype=float)
    for j in range(n_mon):
        start = S_csc.indptr[j]
        end = S_csc.indptr[j + 1]
        prod = 1.0
        for p in range(start, end):
            i = S_csc.indices[p]
            s_ij = S_csc.data[p]
            prod *= (s_ij * v[i] + (1.0 - abs(s_ij)))
        varphi[j] = prod

    residual = np.asarray(Phi @ varphi).flatten()
    keep = np.abs(residual) > tol

    Phi = Phi[keep, :]
    eqs_list = [eqs_list[i] for i in np.where(keep)[0]]

    return cleanup_system(S, Phi, vars_list, eqs_list, orig_keep_idx, var_source)


def compute_jacobian_from_S(S: sparse.csc_matrix, v: np.ndarray) -> sparse.csc_matrix:
    """Compute the Jacobian of varphi(v) with respect to v.

    For each monomial j: varphi_j(v) = prod_p (s_{i_p,j} * v_{i_p} + (1 - |s_{i_p,j}|))

    The partial derivative d(varphi_j)/d(v_i) = s_ij * prod_{p != i} x_{i_p,j}
    where x_{i_p,j} = s_{i_p,j} * v_{i_p} + (1 - |s_{i_p,j}|)

    Handles the case where x_{i_p,j} = 0 (L'Hopital limit) by computing
    the product of the other factors directly.

    Args:
        S: Variable-to-monomial mapping (n_vars, n_mon)
        v: Current variable values

    Returns:
        F: Jacobian matrix (n_vars, n_mon) where F[i,j] = d(varphi_j)/d(v_i)
    """
    n_vars, n_mon = S.shape
    data = S.data
    indices = S.indices
    indptr = S.indptr

    col_prod = np.ones(n_mon, dtype=float)
    for j in range(n_mon):
        start = indptr[j]
        end = indptr[j + 1]
        prod = 1.0
        for p in range(start, end):
            i = indices[p]
            s_ij = data[p]
            prod *= (s_ij * v[i] + (1.0 - abs(s_ij)))
        col_prod[j] = prod

    f_row: list[int] = []
    f_col: list[int] = []
    f_val: list[float] = []

    for j in range(n_mon):
        start = indptr[j]
        end = indptr[j + 1]
        if start == end:
            continue

        zero_hits = 0
        zero_pos = -1
        for p in range(start, end):
            i = indices[p]
            s_ij = data[p]
            x_ij = s_ij * v[i] + (1.0 - abs(s_ij))
            if abs(x_ij) <= 1e-12:
                zero_hits += 1
                zero_pos = p

        for p in range(start, end):
            i = indices[p]
            s_ij = data[p]
            x_ij = s_ij * v[i] + (1.0 - abs(s_ij))

            if abs(x_ij) > 1e-12:
                val = s_ij * col_prod[j] / x_ij
                f_row.append(i)
                f_col.append(j)
                f_val.append(val)
            elif zero_hits == 1 and p == zero_pos:
                prod_other = 1.0
                for q in range(start, end):
                    if q == p:
                        continue
                    iq = indices[q]
                    s_iq = data[q]
                    x_iq = s_iq * v[iq] + (1.0 - abs(s_iq))
                    prod_other *= x_iq
                val = s_ij * prod_other
                f_row.append(i)
                f_col.append(j)
                f_val.append(val)

    return sparse.csc_matrix((f_val, (f_row, f_col)), shape=(n_vars, n_mon))


def compute_EABC(S: sparse.csc_matrix, Phi: sparse.csr_matrix, v: np.ndarray) -> sparse.csc_matrix:
    """Compute the full system Jacobian J = Phi @ F^T.

    This is the Jacobian of the residual f(v) = Phi @ varphi(v) with respect to v.

    Args:
        S: Variable-to-monomial mapping
        Phi: Equation coefficients
        v: Current variable values

    Returns:
        J: System Jacobian (n_eqs, n_vars)
    """
    F = compute_jacobian_from_S(S, v)
    return (Phi @ F.T).tocsc()
