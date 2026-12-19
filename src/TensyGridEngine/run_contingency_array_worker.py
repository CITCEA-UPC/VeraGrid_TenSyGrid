# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

"""Slurm Job Array worker for N-1 contingency scanning.

Each Slurm array task atomically claims the next highest-priority contingency
using POSIX/NFS-safe ``os.mkdir(claims/<element_id>)``, marks itself in
``running/<element_id>.json``, runs ``evaluate_single_contingency`` (reusing
the exact solver & detail JSON format), atomically writes
``partial/<element_id>.json``, and removes ``running/<element_id>.json``.

Zero COMPSs JVM startup overhead, zero wave barriers, and native heterogeneous
Slurm scheduling via ``sbatch --array=1-N%MAX_PARALLEL -c CORES --mem=RAMG``.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path


def _build_cont_job_name(grid_name: str, study: str, cont_id: int) -> str:
    stem = Path(grid_name or "").stem
    m = re.search(r"(?:ieee[\s_-]*|case[\s_-]*)(\d+)", stem, re.IGNORECASE)
    if not m:
        m = re.search(r"(\d+)[\s_-]*bus", stem, re.IGNORECASE)
    bus_tag = m.group(1) if m else "TG"
    mode_tag = "EMTF" if (study or "").upper() == "EMT_FAST" else (study or "RMS").upper()
    return f"{bus_tag}_{mode_tag}_N-1_{cont_id}"

project_base = (
    Path(os.environ["TENSYGRID_PROJECT_ROOT"])
    if os.environ.get("TENSYGRID_PROJECT_ROOT")
    else Path(__file__).resolve().parents[2]
)
src_path = project_base / "src"
tensy_path = src_path / "TensyGridEngine"
for p in (str(src_path), str(tensy_path)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_contingency_batch_compss import (  # noqa: E402
    _enumerate_contingencies,
    _read_priority_list,
    evaluate_single_contingency,
)


def _claim_next_item(
    queue: list[dict[str, str]],
    priority_file: Path,
    claims_dir: Path,
) -> dict[str, str] | None:
    """Atomically claim the next unclaimed item, honoring priority.json first."""
    priority_ids = _read_priority_list(priority_file)
    prio_rank = {pid: idx for idx, pid in enumerate(priority_ids)}
    ordered = sorted(
        queue,
        key=lambda it: (0, prio_rank[it["element_id"]]) if it["element_id"] in prio_rank else (1, 0),
    )
    for it in ordered:
        eid = it["element_id"]
        try:
            os.mkdir(claims_dir / eid)
            return it
        except FileExistsError:
            continue
        except OSError:
            continue
    return None


def cmd_init(args: argparse.Namespace) -> None:
    """Enumerate active contingencies, write queue.json, and pre-claim completed partials."""
    run_dir = Path(args.run_dir)
    partial_dir = run_dir / "partial"
    running_dir = run_dir / "running"
    claims_dir = run_dir / "claims"
    for d in (partial_dir, running_dir, claims_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Clear stale running markers from any previously paused/cancelled array
    for rf in running_dir.glob("*.json"):
        try:
            rf.unlink(missing_ok=True)
        except Exception:
            pass

    selected_types = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    raw_items = _enumerate_contingencies(args.grid, args.study, selected_types)
    items = [
        {"id": idx + 1, **it}
        for idx, it in enumerate(raw_items)
    ]
    valid_eids = {it["element_id"] for it in items}

    # Only preserve prev_elapsed and cached partials if the existing queue.json
    # matches the exact same grid and study (prevent cross-grid/cross-study reuse).
    prev_elapsed = 0.0
    same_study = False
    qfile = run_dir / "queue.json"
    if qfile.exists():
        try:
            old_q = json.loads(qfile.read_text(encoding="utf-8"))
            same_study = (
                old_q.get("grid_name") == args.grid
                and old_q.get("study") == args.study
            )
            if same_study:
                old_start = float(old_q.get("t_start", 0.0))
                old_prev = float(old_q.get("prev_elapsed", 0.0))
                pfiles = list(partial_dir.glob("*.json"))
                last_t = max((p.stat().st_mtime for p in pfiles), default=old_start)
                prev_elapsed = old_prev + max(0.0, last_t - old_start)
        except Exception:
            same_study = False
            prev_elapsed = 0.0

    # Preserve completed (non-ERROR) partial results belonging to this grid/study/queue
    done_ids: set[str] = set()
    for pfile in partial_dir.glob("*.json"):
        try:
            d = json.loads(pfile.read_text(encoding="utf-8"))
            eid = d.get("element_id")
            p_grid = d.get("grid_name")
            p_study = d.get("study")
            meta_ok = same_study and (not p_grid or p_grid == args.grid) and (not p_study or p_study == args.study)
            if meta_ok and eid in valid_eids and d.get("status") != "ERROR":
                done_ids.add(eid)
            else:
                pfile.unlink(missing_ok=True)
        except Exception:
            try:
                pfile.unlink(missing_ok=True)
            except Exception:
                pass

    # Reset claims dir so only truly completed items are claimed
    for c in claims_dir.iterdir():
        if c.name not in done_ids:
            try:
                c.rmdir()
            except Exception:
                pass
    for eid in done_ids:
        try:
            os.mkdir(claims_dir / eid)
        except FileExistsError:
            pass

    queue_payload = {
        "grid_name": args.grid,
        "study": args.study,
        "total": len(items),
        "remaining": sum(1 for it in items if it["element_id"] not in done_ids),
        "t_start": time.time(),
        "prev_elapsed": round(prev_elapsed, 2),
        "items": items,
    }
    tmp = run_dir / "queue.json.tmp"
    dst = run_dir / "queue.json"
    tmp.write_text(json.dumps(queue_payload), encoding="utf-8")
    tmp.replace(dst)
    print(json.dumps({"total": len(items), "done": len(done_ids), "remaining": queue_payload["remaining"]}))


def cmd_work(args: argparse.Namespace) -> None:
    """Claim one contingency from queue.json and evaluate it."""
    run_dir = Path(args.run_dir)
    queue_file = run_dir / "queue.json"
    priority_file = run_dir / "priority.json"
    partial_dir = run_dir / "partial"
    running_dir = run_dir / "running"
    claims_dir = run_dir / "claims"
    for d in (partial_dir, running_dir, claims_dir):
        d.mkdir(parents=True, exist_ok=True)

    qdata = json.loads(queue_file.read_text(encoding="utf-8"))
    grid_name = qdata["grid_name"]
    study = qdata["study"]
    items = qdata["items"]

    item = _claim_next_item(items, priority_file, claims_dir)
    if item is None:
        print("No remaining contingencies to claim.")
        return

    eid = item["element_id"]
    cont_id = item.get("id")
    worker = socket.gethostname().split(".")[0]

    # Best-effort rename of this Slurm array task to <BUS>_<MODE>_N-1_<id>
    if cont_id is not None:
        slurm_jid = os.environ.get("SLURM_JOB_ID", "")
        if slurm_jid:
            try:
                jname = _build_cont_job_name(grid_name, study, cont_id)
                subprocess.run(
                    ["scontrol", "update", f"JobId={slurm_jid}", f"JobName={jname}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except Exception:
                pass

    run_marker = running_dir / f"{eid}.json"
    try:
        tmp = running_dir / f"{eid}.json.tmp"
        tmp.write_text(
            json.dumps({
                "id": cont_id,
                "contingency_type": item["contingency_type"],
                "element_id": eid,
                "element_name": item["element_name"],
                "worker": worker,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                "started_at": time.time(),
            }),
            encoding="utf-8",
        )
        tmp.replace(run_marker)
    except Exception:
        pass

    try:
        res = evaluate_single_contingency(
            grid_name,
            item["contingency_type"],
            eid,
            item["element_name"],
            study,
            str(partial_dir),
        )
        print(
            f"[{worker}] {eid} ({item['element_name']}): "
            f"{res.get('status')} margin={res.get('margin')} elapsed={res.get('elapsed_seconds')}s"
        )
    finally:
        try:
            run_marker.unlink(missing_ok=True)
        except Exception:
            pass


def _evaluate_on_loaded_grid(
    grid,
    grid_filename: str,
    contingency_type: str,
    element_id: str,
    element_name: str,
    study_type: str,
    partial_dir_str: str,
) -> dict:
    """Evaluate one N-1 contingency reusing an already-loaded ``grid`` (with RMS/EMT models attached).

    Temporarily disables the target element and swaps its dynamic model host with an empty
    host so the multilinear/EMT problem matches a fresh load bit-for-bit, then restores both
    in ``finally`` so the persistent worker can immediately evaluate the next contingency.
    """
    import numpy as np
    from run_contingency_batch_compss import _damping, _freq_hz

    t0 = time.perf_counter()
    worker = socket.gethostname().split(".")[0]
    is_emt = study_type in ("EMT", "EMT_FAST")
    is_fast = study_type == "EMT_FAST"

    idx = int(element_id.split("_")[1])
    if contingency_type == "generator":
        elm = list(grid.generators)[idx]
    elif contingency_type == "line":
        elm = list(grid.lines)[idx]
    elif contingency_type == "transformer":
        elm = list(grid.transformers2w)[idx]
    else:
        raise ValueError(f"Unsupported contingency type: {contingency_type}")

    orig_active = getattr(elm, "active", True)
    model_attr = "emt_model" if is_emt else "rms_model"
    orig_model = getattr(elm, model_attr, None)

    elm.active = False
    if orig_model is not None:
        try:
            setattr(elm, model_attr, type(orig_model)())
        except Exception:
            pass

    try:
        if is_emt:
            import small_signal_analysis_main_emt as emt_main
            res = emt_main.run_emt_small_signal_analysis(grid, fast=is_fast)
            pf_matrix = res["results"].participation_factors
        else:
            from small_signal_analysis_main import run_small_signal_analysis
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
            stat_names = [str(name) for name in getattr(res["results"], "stat_vars_array", [])]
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
            state_var_devices = [var_to_device.get(getattr(v, "uid", None), "") for v in state_vars]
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

        if partial_dir_str:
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
            "has_detail": bool(partial_dir_str),
            "error": None,
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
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
            "elapsed_seconds": elapsed,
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
        return err_summary
    finally:
        elm.active = orig_active
        if orig_model is not None:
            try:
                setattr(elm, model_attr, orig_model)
            except Exception:
                pass


def cmd_work_loop(args: argparse.Namespace) -> None:
    """Persistent Slurm worker: load grid & models ONCE, then claim & solve until queue is empty."""
    run_dir = Path(args.run_dir)
    queue_file = run_dir / "queue.json"
    priority_file = run_dir / "priority.json"
    partial_dir = run_dir / "partial"
    running_dir = run_dir / "running"
    claims_dir = run_dir / "claims"
    for d in (partial_dir, running_dir, claims_dir):
        d.mkdir(parents=True, exist_ok=True)

    qdata = json.loads(queue_file.read_text(encoding="utf-8"))
    grid_name = qdata["grid_name"]
    study = qdata["study"]
    items = qdata["items"]
    is_emt = study in ("EMT", "EMT_FAST")
    worker = socket.gethostname().split(".")[0]

    # Load grid + attach RMS/EMT models ONCE per persistent worker (eliminates ~15s/task overhead!)
    t_boot = time.perf_counter()
    if is_emt:
        import small_signal_analysis_main_emt as emt_main
        grid = emt_main.load_grid(grid_name)
    else:
        from small_signal_analysis_main import load_grid, set_models
        grid = load_grid(grid_name)
        set_models(grid)
    print(f"[{worker}] Persistent worker ready for {grid_name} ({study}) in {time.perf_counter() - t_boot:.2f}s")

    solved = 0
    while True:
        item = _claim_next_item(items, priority_file, claims_dir)
        if item is None:
            print(f"[{worker}] Queue empty; exiting after {solved} contingencies.")
            break

        eid = item["element_id"]
        cont_id = item.get("id")
        if cont_id is not None:
            slurm_jid = os.environ.get("SLURM_JOB_ID", "")
            if slurm_jid:
                try:
                    jname = _build_cont_job_name(grid_name, study, cont_id)
                    subprocess.run(
                        ["scontrol", "update", f"JobId={slurm_jid}", f"JobName={jname}"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        check=False,
                    )
                except Exception:
                    pass

        run_marker = running_dir / f"{eid}.json"
        try:
            tmp = running_dir / f"{eid}.json.tmp"
            tmp.write_text(
                json.dumps({
                    "id": cont_id,
                    "contingency_type": item["contingency_type"],
                    "element_id": eid,
                    "element_name": item["element_name"],
                    "worker": worker,
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                    "started_at": time.time(),
                }),
                encoding="utf-8",
            )
            tmp.replace(run_marker)
        except Exception:
            pass

        res = None
        try:
            res = _evaluate_on_loaded_grid(
                grid,
                grid_name,
                item["contingency_type"],
                eid,
                item["element_name"],
                study,
                str(partial_dir),
            )
            solved += 1
            print(
                f"[{worker}] #{cont_id} {eid} ({item['element_name']}): "
                f"{res.get('status')} margin={res.get('margin')} elapsed={res.get('elapsed_seconds')}s"
            )
        finally:
            res = None
            try:
                run_marker.unlink(missing_ok=True)
            except Exception:
                pass
            # Reclaim Python + SuperLU C heap pages immediately so persistent
            # EMT/EMT_FAST workers do not accumulate RSS across contingencies.
            gc.collect()
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Slurm Job Array worker for N-1 contingencies")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--run-dir", required=True)
    p_init.add_argument("--grid", required=True)
    p_init.add_argument("--study", default="RMS", type=str.upper, choices=["RMS", "EMT", "EMT_FAST"])
    p_init.add_argument("--types", default="generator,line,transformer")

    p_work = sub.add_parser("work")
    p_work.add_argument("--run-dir", required=True)

    p_loop = sub.add_parser("work-loop")
    p_loop.add_argument("--run-dir", required=True)

    args = parser.parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "work-loop":
        cmd_work_loop(args)
    else:
        cmd_work(args)


if __name__ == "__main__":
    main()
