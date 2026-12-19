#!/usr/bin/env python3
"""Streaming parallel N-1 contingency scan with PyCOMPSs and live priority queue.

Features:
- Dispatches N-1 contingencies (generators, lines, 2-winding transformers) across
  COMPSs workers in a sliding concurrency window so all cluster cores stay busy
  while still allowing the user to prioritize queued contingencies in real time.
- Writes incremental progress to ``<progress_dir>/progress.json`` and full
  per-contingency payloads (eigenvalues, critical modes, grid info) to
  ``<progress_dir>/partial/<element_id>.json`` so the GUI can display results as
  they arrive and open any completed contingency in the Inspect view.
- Reads ``<progress_dir>/priority.json`` before dispatching each next task so
  prioritized elements jump immediately to the front of the queue.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

project_base = (
    Path(os.environ["TENSYGRID_PROJECT_ROOT"])
    if os.environ.get("TENSYGRID_PROJECT_ROOT")
    else Path(__file__).resolve().parents[2]
)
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
    partial_dir_str: str = "",
) -> dict[str, Any]:
    """Run one N-1 contingency on a COMPSs worker (or locally) and write its full detail JSON."""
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
            pf_matrix = res["results"].participation_factors
        else:
            set_models(grid)
            res = run_small_signal_analysis(grid)
            pf_matrix = res["participation_factors"]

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
        eigenvalues_list = [
            {"re": float(np.real(ev)), "im": float(np.imag(ev))}
            for ev in eigenvalues
        ]

        problem = res["problem"]
        var_to_device: dict[int, str] = {}
        get_device_vars_dict = getattr(problem, "get_device_vars_dict", None)
        if get_device_vars_dict is not None:
            for dev, var_list in get_device_vars_dict().items():
                dev_name = dev.name if hasattr(dev, "name") else type(dev).__name__
                for var in var_list:
                    var_to_device[var.uid] = dev_name

        if is_emt:
            base_state_vars = list(problem.get_state_vars())
            diff_vars = list(problem.get_diff_vars())
            stat_names = [
                str(name) for name in getattr(res["results"], "stat_vars_array", [])
            ]
            if len(stat_names) == len(base_state_vars) + len(diff_vars):
                state_vars = base_state_vars + diff_vars
            elif len(stat_names) == len(base_state_vars):
                state_vars = base_state_vars
            else:
                state_vars = base_state_vars[:len(stat_names)] or base_state_vars
            state_var_names = (
                stat_names if len(stat_names) == len(state_vars)
                else [str(v.name) if hasattr(v, "name") else f"state_{i}" for i, v in enumerate(state_vars)]
            )
        else:
            state_vars = list(problem.state_and_algebraic_vars)
            state_var_names = [
                str(v.name) if hasattr(v, "name") else f"state_{i}"
                for i, v in enumerate(state_vars)
            ]

        critical_modes = []
        worst_damping = None
        for i, ev in enumerate(eigenvalues):
            re_, im_ = float(np.real(ev)), float(np.imag(ev))
            if abs(im_) <= min_im:
                continue
            damping = _damping(re_, im_)
            if worst_damping is None or damping < worst_damping:
                worst_damping = damping
            critical_modes.append({
                "mode": i,
                "re": re_,
                "im": im_,
                "damping": damping,
                "freq_hz": _freq_hz(im_),
                "critical": bool(abs(damping) < 0.05),
                "participation_factors": [],
            })
        critical_modes.sort(key=lambda m: m["damping"])
        critical_modes = critical_modes[:10]

        if pf_matrix is not None and pf_matrix.ndim == 2:
            state_var_devices = [
                var_to_device.get(getattr(v, "uid", None), "")
                for v in state_vars
            ]
            n_vars = len(state_var_names)
            for cm in critical_modes:
                i = cm["mode"]
                if i >= pf_matrix.shape[1]:
                    continue
                pf_col = pf_matrix[:, i]
                limit = min(n_vars, len(pf_col))
                if limit <= 0:
                    continue
                abs_col = np.abs(pf_col[:limit])
                top_k = min(5, limit)
                top_idx = np.argpartition(abs_col, -top_k)[-top_k:]
                top_idx = top_idx[np.argsort(abs_col[top_idx])[::-1]]
                cm["participation_factors"] = [
                    {
                        "variable": state_var_names[int(j)],
                        "device": state_var_devices[int(j)],
                        "value": float(pf_col[int(j)]),
                    }
                    for j in top_idx
                ]

        elapsed = round(time.perf_counter() - t0, 3)

        # Write full detail JSON for instant "Inspect" in GUI
        detail_written = False
        detail_error = None
        if partial_dir_str:
            try:
                pdir = Path(partial_dir_str)
                pdir.mkdir(parents=True, exist_ok=True)
                detail_payload = {
                    "grid_name": grid_filename,
                    "study": study_type,
                    "contingency_type": contingency_type,
                    "element_id": element_id,
                    "element_name": element_name,
                    "build_type": res.get("build_type") if is_emt else None,
                    "solver": res.get("solver") if is_emt else None,
                    "stable": stable,
                    "status": status,
                    "margin": margin if np.isfinite(margin) else None,
                    "margin_definition": res.get("margin_definition", "max_real_part" if is_emt else None),
                    "unstable_threshold": res.get("unstable_threshold"),
                    "period": res.get("period"),
                    "has_zero_eigenvalue": res.get("has_zero_eigenvalue", False) if is_emt else False,
                    "zero_eigenvalues": res.get("zero_eigenvalues", []) if is_emt else [],
                    "warnings": res.get("warnings", []) if is_emt else [],
                    "n_eigenvalues": len(eigenvalues),
                    "n_state_vars": (
                        problem.get_states_number() + problem.get_diff_var_number()
                        if is_emt else len(problem.get_x0())
                    ),
                    "eigenvalues": eigenvalues_list,
                    "critical_modes": critical_modes[:10],
                    "grid_info": {
                        "n_buses": len(list(grid.buses)),
                        "n_generators": len([g for g in grid.generators if g.active]),
                        "n_lines": len([l for l in grid.lines if l.active]),
                        "n_loads": len(list(grid.loads)),
                        "n_transformers": len(list(grid.transformers2w)),
                    },
                    "worker": worker,
                    "elapsed_seconds": elapsed,
                }
                tmp = pdir / f"{element_id}.json.tmp"
                dst = pdir / f"{element_id}.json"
                tmp.write_text(json.dumps(detail_payload), encoding="utf-8")
                tmp.replace(dst)
                detail_written = True
            except Exception as write_exc:
                detail_error = f"Failed to persist detail JSON: {write_exc}"

        return {
            "contingency_type": contingency_type,
            "element_id": element_id,
            "element_name": element_name,
            "status": status,
            "stable": stable,
            "margin": margin if np.isfinite(margin) else None,
            "worst_damping": worst_damping,
            "n_eigenvalues": len(eigenvalues),
            "elapsed_seconds": elapsed,
            "worker": worker,
            "has_detail": detail_written,
            "error": detail_error,
        }
    except Exception as exc:
        err_summary = {
            "grid_name": grid_filename,
            "study": study_type,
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
            "has_detail": False,
            "error": str(exc),
        }
        if partial_dir_str:
            try:
                pdir = Path(partial_dir_str)
                pdir.mkdir(parents=True, exist_ok=True)
                tmp = pdir / f"{element_id}.json.tmp"
                dst = pdir / f"{element_id}.json"
                tmp.write_text(json.dumps(err_summary), encoding="utf-8")
                tmp.replace(dst)
            except Exception:
                pass
        return {
            "contingency_type": contingency_type,
            "element_id": element_id,
            "element_name": element_name,
            "status": "ERROR",
            "stable": False,
            "margin": None,
            "worst_damping": None,
            "n_eigenvalues": 0,
            "elapsed_seconds": err_summary["elapsed_seconds"],
            "worker": worker,
            "has_detail": False,
            "error": str(exc),
        }


def _enumerate_contingencies(grid_filename: str, study_type: str, types: list[str]) -> list[dict[str, str]]:
    """Return list of {contingency_type, element_id, element_name} for active elements."""
    if study_type in ("EMT", "EMT_FAST"):
        import small_signal_analysis_main_emt as emt_main
        grid = emt_main.load_grid(grid_filename)
    else:
        from small_signal_analysis_main import load_grid
        grid = load_grid(grid_filename)

    items: list[dict[str, str]] = []
    if "generator" in types:
        for i, g in enumerate(grid.generators):
            if getattr(g, "active", True):
                items.append({
                    "contingency_type": "generator",
                    "element_id": f"gen_{i}",
                    "element_name": getattr(g, "name", f"Gen {i}"),
                })
    if "line" in types:
        for i, l in enumerate(grid.lines):
            if getattr(l, "active", True):
                items.append({
                    "contingency_type": "line",
                    "element_id": f"line_{i}",
                    "element_name": getattr(l, "name", f"Line {i}"),
                })
    if "transformer" in types:
        for i, tr in enumerate(grid.transformers2w):
            if getattr(tr, "active", True):
                items.append({
                    "contingency_type": "transformer",
                    "element_id": f"transformer_{i}",
                    "element_name": getattr(tr, "name", f"Trafo {i}"),
                })
    return items


def _read_priority_list(priority_file: Path) -> list[str]:
    if not priority_file.exists():
        return []
    try:
        data = json.loads(priority_file.read_text(encoding="utf-8"))
        return [str(x) for x in data] if isinstance(data, list) else []
    except Exception:
        return []


def _pop_next_item(pending: list[dict[str, str]], priority_ids: list[str]) -> dict[str, str]:
    """Pop the highest-priority item from pending if any match priority_ids, else FIFO."""
    for pid in priority_ids:
        for idx, item in enumerate(pending):
            if item["element_id"] == pid:
                return pending.pop(idx)
    return pending.pop(0)


def _write_progress(
    progress_file: Path,
    *,
    grid_name: str,
    study: str,
    total: int,
    completed: list[dict[str, Any]],
    running_items: list[dict[str, str]],
    pending_items: list[dict[str, str]],
    priority_ids: list[str],
    t_start: float,
) -> dict[str, Any]:
    severity_rank = {"UNSTABLE": 0, "ERROR": 1, "MARGINAL": 2, "STABLE": 3}
    sorted_done = sorted(
        completed,
        key=lambda r: (
            severity_rank.get(r["status"], 4),
            -(r["margin"] if r["margin"] is not None else -1e9),
        ),
    )
    prio_set = set(priority_ids)
    # Order queued items with prioritized ones first
    ordered_pending = sorted(
        pending_items,
        key=lambda it: (0 if it["element_id"] in prio_set else 1),
    )

    workers_used = sorted({r["worker"] for r in sorted_done if r.get("worker")})
    payload = {
        "grid_name": grid_name,
        "study": study,
        "compss_active": is_compss_active(),
        "total_contingencies": total,
        "completed_count": len(sorted_done),
        "running_count": len(running_items),
        "queued_count": len(ordered_pending),
        "unstable_count": sum(1 for r in sorted_done if r["status"] == "UNSTABLE"),
        "marginal_count": sum(1 for r in sorted_done if r["status"] == "MARGINAL"),
        "stable_count": sum(1 for r in sorted_done if r["status"] == "STABLE"),
        "error_count": sum(1 for r in sorted_done if r["status"] == "ERROR"),
        "workers_used": workers_used,
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "contingencies": sorted_done,
        "running_items": running_items,
        "queued_items": ordered_pending,
        "priority_ids": [p for p in priority_ids if any(it["element_id"] == p for it in ordered_pending)],
    }

    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = progress_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(progress_file)
    except Exception:
        pass
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming parallel N-1 contingency scan with PyCOMPSs")
    parser.add_argument("--grid", required=True, help="Grid filename in Grids_and_profiles/grids")
    parser.add_argument("--study", default="RMS", type=str.upper, choices=["RMS", "EMT", "EMT_FAST"])
    parser.add_argument(
        "--types",
        default="generator,line,transformer",
        help="Comma-separated element types to include",
    )
    parser.add_argument("--output-json", default=None, help="Path to write final JSON summary")
    parser.add_argument("--progress-dir", default=None, help="Directory for progress.json, priority.json, and partial/")
    parser.add_argument("--window", type=int, default=0, help="Max concurrent in-flight tasks per wave (0 = auto)")
    args = parser.parse_args()

    t_start = time.perf_counter()
    selected_types = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    all_items = _enumerate_contingencies(args.grid, args.study, selected_types)
    total = len(all_items)

    if args.progress_dir:
        prog_dir = Path(args.progress_dir)
    elif args.output_json:
        prog_dir = Path(args.output_json).parent
    else:
        prog_dir = Path.cwd()
    prog_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = prog_dir / "partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    progress_file = prog_dir / "progress.json"
    priority_file = prog_dir / "priority.json"

    # Determine concurrency wave size:
    # - Local mode: 1 at a time so progress.json and priority.json update after every single contingency.
    # - COMPSs mode: wave sized to saturate worker cores while still checking priority.json between waves.
    if args.window > 0:
        wave_size = args.window
    elif is_compss_active():
        wave_size = max(4, min(16, total))
    else:
        wave_size = 1

    pending = list(all_items)
    completed: list[dict[str, Any]] = []

    # Resume support: if partial/<element_id>.json already exists in prog_dir (same grid & study),
    def _load_partial_summary(pfile: Path) -> dict[str, Any] | None:
        try:
            d = json.loads(pfile.read_text(encoding="utf-8"))
            if d.get("grid_name") != args.grid or d.get("study") != args.study:
                return None
            eid = d.get("element_id")
            if not eid:
                return None
            if d.get("status") == "ERROR":
                return {
                    "contingency_type": d.get("contingency_type", ""),
                    "element_id": eid,
                    "element_name": d.get("element_name", eid),
                    "status": "ERROR",
                    "stable": False,
                    "margin": None,
                    "worst_damping": None,
                    "n_eigenvalues": 0,
                    "elapsed_seconds": d.get("elapsed_seconds"),
                    "worker": d.get("worker", "cached"),
                    "has_detail": False,
                    "error": d.get("error", "Unknown error"),
                }
            cm = d.get("critical_modes") or []
            worst_damping = min((m["damping"] for m in cm if "damping" in m), default=None)
            return {
                "contingency_type": d.get("contingency_type", ""),
                "element_id": eid,
                "element_name": d.get("element_name", eid),
                "status": d.get("status", "STABLE"),
                "stable": bool(d.get("stable", False)),
                "margin": d.get("margin"),
                "worst_damping": worst_damping,
                "n_eigenvalues": d.get("n_eigenvalues", 0),
                "elapsed_seconds": d.get("elapsed_seconds"),
                "worker": d.get("worker", "cached"),
                "has_detail": True,
                "error": None,
            }
        except Exception:
            return None

    # Resume support: preload completed (non-ERROR) partial/<element_id>.json files
    # restricted strictly to the current grid, study, and selected element IDs.
    valid_eids = {it["element_id"] for it in all_items}
    completed_by_id: dict[str, dict[str, Any]] = {}
    for pfile in sorted(partial_dir.glob("*.json")):
        try:
            raw_meta = json.loads(pfile.read_text(encoding="utf-8"))
        except Exception:
            raw_meta = None
        if not isinstance(raw_meta, dict):
            continue
        if (raw_meta.get("grid_name") and raw_meta.get("grid_name") != args.grid) or (
            raw_meta.get("study") and raw_meta.get("study") != args.study
        ):
            continue
        rec = _load_partial_summary(pfile)
        if not rec:
            continue
        if rec["element_id"] not in valid_eids:
            continue
        if rec["status"] != "ERROR" and rec["element_id"] not in completed_by_id:
            completed_by_id[rec["element_id"]] = rec
        elif rec["status"] == "ERROR":
            try:
                pfile.unlink(missing_ok=True)
            except Exception:
                pass
    if completed_by_id:
        pending = [it for it in pending if it["element_id"] not in completed_by_id]

    def _publish(running_items: list[dict[str, str]]) -> dict[str, Any]:
        done_list = list(completed_by_id.values())
        return _write_progress(
            progress_file,
            grid_name=args.grid,
            study=args.study,
            total=total,
            completed=done_list,
            running_items=running_items,
            pending_items=pending,
            priority_ids=_read_priority_list(priority_file),
            t_start=t_start,
        )

    # Publish initial full queue immediately (second 0)
    _publish([])

    if not is_compss_active():
        # Local sequential execution (respects live priority.json on every item)
        while pending:
            priority_ids = _read_priority_list(priority_file)
            it = _pop_next_item(pending, priority_ids)
            _publish([it])
            res = evaluate_single_contingency(
                args.grid,
                it["contingency_type"],
                it["element_id"],
                it["element_name"],
                args.study,
                str(partial_dir),
            )
            completed_by_id[res["element_id"]] = res
            _publish([])
    else:
        # True continuous sliding window: as soon as ANY worker finishes ANY task
        # and atomically writes partial/<eid>.json, we immediately collect its future
        # and dispatch the next pending/prioritized contingency (zero wave barrier!).
        # If no partial file appears for an extended interval (e.g. shared-FS write
        # failure or worker termination), fall back to compss_wait_on on the oldest
        # in-flight future so the coordinator never polls forever.
        in_flight: dict[str, tuple[dict[str, str], Any]] = {}
        last_activity = time.monotonic()
        while pending or in_flight:
            dispatched = False
            priority_ids = _read_priority_list(priority_file)
            while pending and len(in_flight) < wave_size:
                it = _pop_next_item(pending, priority_ids)
                eid = it["element_id"]
                # Remove any stale partial file for this eid before dispatching
                try:
                    (partial_dir / f"{eid}.json").unlink(missing_ok=True)
                except Exception:
                    pass
                fut = evaluate_single_contingency(
                    args.grid,
                    it["contingency_type"],
                    eid,
                    it["element_name"],
                    args.study,
                    str(partial_dir),
                )
                in_flight[eid] = (it, fut)
                dispatched = True

            if dispatched:
                _publish([pair[0] for pair in in_flight.values()])

            if not in_flight:
                break

            # Poll partial/*.json for any completed task in in_flight
            finished_eids: list[str] = []
            for eid in list(in_flight.keys()):
                if (partial_dir / f"{eid}.json").exists():
                    finished_eids.append(eid)

            idle_s = time.monotonic() - last_activity
            fallback_timeout = 10.0 if not pending else 60.0
            if not finished_eids and idle_s >= fallback_timeout:
                # Observe runtime completion directly on the oldest in-flight future
                finished_eids.append(next(iter(in_flight.keys())))

            if finished_eids:
                for eid in finished_eids:
                    it_meta, fut = in_flight.pop(eid)
                    try:
                        res = compss_wait_on(fut)
                    except Exception as wait_exc:
                        res = {
                            "contingency_type": it_meta.get("contingency_type", ""),
                            "element_id": eid,
                            "element_name": it_meta.get("element_name", eid),
                            "status": "ERROR",
                            "stable": False,
                            "margin": None,
                            "worst_damping": None,
                            "n_eigenvalues": 0,
                            "elapsed_seconds": None,
                            "worker": "compss",
                            "has_detail": False,
                            "error": f"COMPSs task failed: {wait_exc}",
                        }
                    completed_by_id[res["element_id"]] = res
                last_activity = time.monotonic()
                _publish([pair[0] for pair in in_flight.values()])
            else:
                time.sleep(0.5)

    final_payload = _publish([])

    text = json.dumps(final_payload)
    if args.output_json:
        Path(args.output_json).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
