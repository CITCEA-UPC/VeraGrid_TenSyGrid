#!/usr/bin/env python3
"""Parallel N-1 contingency scan powered by PyCOMPSs (with seamless local fallback).

Dispatches every active element (generators, lines, 2-winding transformers) as an
independent ``@compss_task(returns=1)`` so COMPSs distributes the entire N-1 study
across all allocated Slurm compute nodes and cores.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import os
project_base = Path(os.environ["TENSYGRID_PROJECT_ROOT"]) if os.environ.get("TENSYGRID_PROJECT_ROOT") else Path(__file__).resolve().parents[2]
src_path = project_base / "src"
tensygrid_path = Path(__file__).resolve().parent
for p in (str(src_path), str(tensygrid_path)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compss_compat import compss_task, compss_wait_on, is_compss_active


def _damping(re_: float, im: float) -> float:
    mag = float(np.sqrt(re_ * re_ + im * im))
    return -re_ / mag if mag > 1e-12 else 0.0


def _freq_hz(im: float) -> float:
    return float(abs(im) / (2 * np.pi))


@compss_task(returns=1)
def evaluate_single_contingency(
    grid_filename: str,
    contingency_type: str,
    element_id: str,
    element_name: str,
    study_type: str,
) -> dict[str, Any]:
    """Run one N-1 contingency on a COMPSs worker (or locally)."""
    t0 = time.perf_counter()
    worker = socket.gethostname().split(".")[0]
    is_emt = study_type in ("EMT", "EMT_FAST")
    is_fast = study_type == "EMT_FAST"

    try:
        from small_signal_analysis_main import load_grid, run_small_signal_analysis, set_models

        if is_emt:
            import small_signal_analysis_main_emt as emt_main
            grid = emt_main.load_grid(grid_filename)
        else:
            grid = load_grid(grid_filename)

        idx = int(element_id.split("_")[1])
        if contingency_type == "generator":
            gens = list(grid.generators)
            gens[idx].active = False
        elif contingency_type == "line":
            lines = list(grid.lines)
            lines[idx].active = False
        elif contingency_type == "transformer":
            trafos = list(grid.transformers2w)
            trafos[idx].active = False
        else:
            raise ValueError(f"Unsupported contingency type: {contingency_type}")

        if is_emt:
            res = emt_main.run_emt_small_signal_analysis(grid, fast=is_fast)
        else:
            set_models(grid)
            res = run_small_signal_analysis(grid)

        eigenvalues = res["eigenvalues"]
        margin = float(res["margin"]) if res.get("margin") is not None else float("nan")
        stable = bool(res.get("stable", False))
        status = res.get("status")
        if res.get("has_zero_eigenvalue"):
            status = "MARGINAL"
        elif status not in ("STABLE", "MARGINAL", "UNSTABLE"):
            if stable:
                status = "STABLE"
            elif margin < 0.001:
                status = "MARGINAL"
            else:
                status = "UNSTABLE"

        min_im = 1.0e-9 if is_emt else 0.1
        worst_damping = None
        for ev in eigenvalues:
            re_, im_ = float(np.real(ev)), float(np.imag(ev))
            if abs(im_) <= min_im:
                continue
            d = _damping(re_, im_)
            if worst_damping is None or d < worst_damping:
                worst_damping = d

        return {
            "contingency_type": contingency_type,
            "element_id": element_id,
            "element_name": element_name,
            "status": status,
            "stable": stable,
            "margin": margin if np.isfinite(margin) else None,
            "worst_damping": worst_damping,
            "n_eigenvalues": len(eigenvalues),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "worker": worker,
            "error": None,
        }
    except Exception as exc:
        return {
            "contingency_type": contingency_type,
            "element_id": element_id,
            "element_name": element_name,
            "status": "ERROR",
            "stable": False,
            "margin": None,
            "worst_damping": None,
            "n_eigenvalues": 0,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "worker": worker,
            "error": str(exc),
        }


def _enumerate_contingencies(grid_filename: str, study_type: str, types: list[str]) -> list[tuple[str, str, str]]:
    """Return list of (contingency_type, element_id, element_name) for active elements."""
    if study_type in ("EMT", "EMT_FAST"):
        import small_signal_analysis_main_emt as emt_main
        grid = emt_main.load_grid(grid_filename)
    else:
        from small_signal_analysis_main import load_grid
        grid = load_grid(grid_filename)

    items: list[tuple[str, str, str]] = []
    if "generator" in types:
        for i, g in enumerate(grid.generators):
            if getattr(g, "active", True):
                items.append(("generator", f"gen_{i}", getattr(g, "name", f"Gen {i}")))
    if "line" in types:
        for i, l in enumerate(grid.lines):
            if getattr(l, "active", True):
                items.append(("line", f"line_{i}", getattr(l, "name", f"Line {i}")))
    if "transformer" in types:
        for i, tr in enumerate(grid.transformers2w):
            if getattr(tr, "active", True):
                items.append(("transformer", f"transformer_{i}", getattr(tr, "name", f"Trafo {i}")))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel N-1 contingency scan with PyCOMPSs")
    parser.add_argument("--grid", required=True, help="Grid filename in Grids_and_profiles/grids")
    parser.add_argument("--study", default="RMS", type=str.upper, choices=["RMS", "EMT", "EMT_FAST"])
    parser.add_argument(
        "--types",
        default="generator,line,transformer",
        help="Comma-separated element types to include",
    )
    parser.add_argument("--output-json", default=None, help="Path to write JSON summary")
    args = parser.parse_args()

    t_start = time.perf_counter()
    selected_types = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    items = _enumerate_contingencies(args.grid, args.study, selected_types)

    futures = [
        evaluate_single_contingency(args.grid, ctype, eid, ename, args.study)
        for ctype, eid, ename in items
    ]
    results = [compss_wait_on(fut) for fut in futures]

    severity_rank = {"UNSTABLE": 0, "ERROR": 1, "MARGINAL": 2, "STABLE": 3}
    results.sort(
        key=lambda r: (
            severity_rank.get(r["status"], 4),
            -(r["margin"] if r["margin"] is not None else -1e9),
        )
    )

    workers_used = sorted({r["worker"] for r in results if r.get("worker")})
    payload = {
        "grid_name": args.grid,
        "study": args.study,
        "compss_active": is_compss_active(),
        "total_contingencies": len(results),
        "unstable_count": sum(1 for r in results if r["status"] == "UNSTABLE"),
        "marginal_count": sum(1 for r in results if r["status"] == "MARGINAL"),
        "stable_count": sum(1 for r in results if r["status"] == "STABLE"),
        "error_count": sum(1 for r in results if r["status"] == "ERROR"),
        "workers_used": workers_used,
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "contingencies": results,
    }

    text = json.dumps(payload)
    if args.output_json:
        Path(args.output_json).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
