#!/usr/bin/env python3
"""
Script per calcular contingències de xarxa elèctrica.
Desactiva un element (generator/line/transformer) i recalcula l'estabilitat.
No desa resultats a disc (és temporal).
"""

import sys
import json
import argparse
import numpy as np
from pathlib import Path

_real_stdout = sys.stdout
sys.stdout = sys.stderr

import os
project_base = Path(os.environ["TENSYGRID_PROJECT_ROOT"]) if os.environ.get("TENSYGRID_PROJECT_ROOT") else Path(__file__).resolve().parents[2]
src_path = project_base / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

import VeraGridEngine.api as vge
from small_signal_analysis_main import load_grid, set_models, run_small_signal_analysis


def _damping(re_: float, im: float) -> float:
    mag = np.sqrt(re_ * re_ + im * im)
    return -re_ / mag if mag > 1e-12 else 0.0


def _freq_hz(im: float) -> float:
    return abs(im) / (2 * np.pi)


def main():
    parser = argparse.ArgumentParser(description='Compute network contingencies')
    parser.add_argument('--grid', required=True, help='Nom del fitxer de xarxa')
    parser.add_argument('--type', required=True, choices=['generator', 'line', 'transformer'],
                       help='Element type to disconnect')
    parser.add_argument('--element', required=True, help='Element index (e.g., gen_0, line_2, transformer_1)')
    parser.add_argument('--study', default='RMS', type=str.upper, choices=['RMS', 'EMT', 'EMT_FAST'],
                       help='Study type to run')
    parser.add_argument('--output-json', default=None,
                       help='Optional file path where the JSON result will be written')
    args = parser.parse_args()
    is_emt = args.study in ('EMT', 'EMT_FAST')
    is_fast = args.study == 'EMT_FAST'
    if is_emt:
        import small_signal_analysis_main_emt as emt_main

    try:
        grid = emt_main.load_grid(args.grid) if is_emt else load_grid(args.grid)

        element_idx = int(args.element.split("_")[1])

        if args.type == "generator":
            gens = list(grid.generators)
            if element_idx >= len(gens):
                raise ValueError(f"Generator index {element_idx} out of range ({len(gens)} generators)")
            gens[element_idx].active = False
        elif args.type == "line":
            lines = list(grid.lines)
            if element_idx >= len(lines):
                raise ValueError(f"Line index {element_idx} out of range ({len(lines)} lines)")
            lines[element_idx].active = False
        elif args.type == "transformer":
            trafos = list(grid.transformers2w)
            if element_idx >= len(trafos):
                raise ValueError(f"Transformer index {element_idx} out of range ({len(trafos)} transformers)")
            trafos[element_idx].active = False

        if is_emt:
            results = emt_main.run_emt_small_signal_analysis(grid, fast=is_fast)
            pf_matrix = results["results"].participation_factors
        else:
            set_models(grid)
            results = run_small_signal_analysis(grid)
            pf_matrix = results["participation_factors"]

        eigenvalues = results["eigenvalues"]
        min_im = 1.0e-9 if is_emt else 0.1

        eigenvalues_list = [
            {"re": float(np.real(ev)), "im": float(np.imag(ev))}
            for ev in eigenvalues
        ]

        problem = results["problem"]
        var_to_device: dict[int, str] = {}
        get_device_vars_dict = getattr(problem, "get_device_vars_dict", None)
        if get_device_vars_dict is not None:
            for dev, var_list in get_device_vars_dict().items():
                dev_name = dev.name if hasattr(dev, "name") else type(dev).__name__
                for var in var_list:
                    var_to_device[var.uid] = dev_name

        if is_emt:
            # Match the variable order used by the Floquet driver, which may
            # append history states to the physical state variables.
            base_state_vars = list(problem.get_state_vars())
            diff_vars = list(problem.get_diff_vars())
            stat_names = [
                str(name) for name in getattr(results["results"], "stat_vars_array", [])
            ]
            if len(stat_names) == len(base_state_vars) + len(diff_vars):
                state_vars = base_state_vars + diff_vars
            elif len(stat_names) == len(base_state_vars):
                state_vars = base_state_vars
            else:
                state_vars = base_state_vars[:len(stat_names)]
            if not state_vars:
                state_vars = base_state_vars
        else:
            state_vars = list(problem.state_and_algebraic_vars)

        if is_emt and len(stat_names) == len(state_vars):
            state_var_names = stat_names
        else:
            state_var_names = [
                str(v.name) if hasattr(v, "name") else f"state_{i}"
                for i, v in enumerate(state_vars)
            ]

        critical_modes = []
        for i, ev in enumerate(eigenvalues):
            re, im = float(np.real(ev)), float(np.imag(ev))
            if abs(im) <= min_im:
                continue
            damping = float(_damping(re, im))

            participation = []
            if pf_matrix is not None and pf_matrix.ndim == 2:
                pf_col = pf_matrix[:, i]
                for j, var_name in enumerate(state_var_names):
                    if j < len(pf_col):
                        v = state_vars[j]
                        participation.append({
                            "variable": str(var_name),
                            "device": var_to_device.get(getattr(v, "uid", None), ""),
                            "value": float(pf_col[j]),
                        })

            top_participation = sorted(participation, key=lambda x: abs(x["value"]), reverse=True)[:5]

            critical_modes.append({
                "mode": i,
                "re": re,
                "im": im,
                "damping": damping,
                "freq_hz": float(_freq_hz(im)),
                "critical": bool(abs(damping) < 0.05),
                "participation_factors": top_participation,
            })
        critical_modes.sort(key=lambda m: m["damping"])

        result = {
            "grid_name": args.grid,
            "study": args.study,
            "build_type": results.get("build_type") if is_emt else None,
            "solver": results.get("solver") if is_emt else None,
            "stable": results["stable"],
            "status": results.get("status"),
            "margin": results["margin"],
            "margin_definition": results.get("margin_definition", "max_real_part" if is_emt else None),
            "unstable_threshold": results.get("unstable_threshold"),
            "period": results.get("period"),
            "has_zero_eigenvalue": results.get("has_zero_eigenvalue", False) if is_emt else False,
            "zero_eigenvalues": results.get("zero_eigenvalues", []) if is_emt else [],
            "warnings": results.get("warnings", []) if is_emt else [],
            "n_eigenvalues": len(eigenvalues),
            "n_state_vars": (problem.get_states_number() + problem.get_diff_var_number()
                             if is_emt else len(problem.get_x0())),
            "eigenvalues": eigenvalues_list,
            "critical_modes": critical_modes[:10],
            "grid_info": {
                "n_buses": len(list(grid.buses)),
                "n_generators": len([g for g in grid.generators if g.active]),
                "n_lines": len([l for l in grid.lines if l.active]),
                "n_loads": len(list(grid.loads)),
                "n_transformers": len(list(grid.transformers2w)),
            },
        }

        if result["has_zero_eigenvalue"]:
            result["status"] = "MARGINAL"
        elif result["status"] not in ("STABLE", "MARGINAL", "UNSTABLE"):
            if result["stable"]:
                result["status"] = "STABLE"
            elif result["margin"] < 0.001:
                result["status"] = "MARGINAL"
            else:
                result["status"] = "UNSTABLE"

        if args.output_json:
            Path(args.output_json).write_text(json.dumps(result), encoding="utf-8")

        sys.stdout = _real_stdout
        print(json.dumps(result))

    except Exception as e:
        err_payload = {"error": str(e)}
        if args.output_json:
            try:
                Path(args.output_json).write_text(json.dumps(err_payload), encoding="utf-8")
            except Exception:
                pass
        sys.stdout = _real_stdout
        print(json.dumps(err_payload), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
