"""Tests for N-1 array worker resume filtering, Slurm array completion, and COMPSs fallback."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import run_contingency_array_worker as array_worker
from cluster import compss_runner


def _seed_partial(run_dir: Path, eid: str, status: str, grid: str, study: str) -> None:
    pdir = run_dir / "partial"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / f"{eid}.json").write_text(
        json.dumps(
            {
                "grid_name": grid,
                "study": study,
                "element_id": eid,
                "element_name": eid,
                "contingency_type": "generator" if eid.startswith("gen") else "line",
                "status": status,
                "stable": status == "STABLE",
            }
        ),
        encoding="utf-8",
    )


def test_array_worker_cmd_init_preserves_matching_partials_and_drops_errors(tmp_path: Path) -> None:
    # Seed previous queue.json for the SAME grid & study
    (tmp_path / "queue.json").write_text(
        json.dumps(
            {
                "grid_name": "IEEE118.veragrid",
                "study": "EMT_FAST",
                "t_start": 100.0,
                "prev_elapsed": 12.5,
                "items": [],
            }
        ),
        encoding="utf-8",
    )
    _seed_partial(tmp_path, "gen_1", "STABLE", "IEEE118.veragrid", "EMT_FAST")
    _seed_partial(tmp_path, "gen_2", "ERROR", "IEEE118.veragrid", "EMT_FAST")
    _seed_partial(tmp_path, "line_1", "UNSTABLE", "IEEE118.veragrid", "EMT_FAST")

    fake_items = [
        {"contingency_type": "generator", "element_id": "gen_1", "element_name": "G1"},
        {"contingency_type": "generator", "element_id": "gen_2", "element_name": "G2"},
    ]
    args = argparse.Namespace(
        run_dir=str(tmp_path),
        grid="IEEE118.veragrid",
        study="EMT_FAST",
        types="generator",
    )
    with patch.object(array_worker, "_enumerate_contingencies", return_value=fake_items):
        array_worker.cmd_init(args)

    q = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    # gen_1 preserved, gen_2 (ERROR) removed, line_1 (outside selected types) removed!
    assert q["total"] == 2
    assert q["remaining"] == 1
    assert q["prev_elapsed"] >= 12.5
    assert (tmp_path / "partial" / "gen_1.json").exists()
    assert not (tmp_path / "partial" / "gen_2.json").exists()
    assert not (tmp_path / "partial" / "line_1.json").exists()
    assert (tmp_path / "claims" / "gen_1").is_dir()
    assert not (tmp_path / "claims" / "gen_2").exists()
    assert not (tmp_path / "claims" / "line_1").exists()


def test_array_worker_cmd_init_invalidates_partials_on_different_grid_or_study(tmp_path: Path) -> None:
    # Seed previous queue.json for a DIFFERENT study (RMS)
    (tmp_path / "queue.json").write_text(
        json.dumps(
            {
                "grid_name": "IEEE118.veragrid",
                "study": "RMS",
                "t_start": 100.0,
                "prev_elapsed": 99.0,
                "items": [],
            }
        ),
        encoding="utf-8",
    )
    _seed_partial(tmp_path, "gen_1", "STABLE", "IEEE118.veragrid", "RMS")

    fake_items = [
        {"contingency_type": "generator", "element_id": "gen_1", "element_name": "G1"},
    ]
    args = argparse.Namespace(
        run_dir=str(tmp_path),
        grid="IEEE118.veragrid",
        study="EMT_FAST",
        types="generator",
    )
    with patch.object(array_worker, "_enumerate_contingencies", return_value=fake_items):
        array_worker.cmd_init(args)

    q = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    assert q["remaining"] == 1, "Cross-study partial must NOT be pre-claimed!"
    assert q["prev_elapsed"] == 0.0
    assert not (tmp_path / "partial" / "gen_1.json").exists()


def test_poll_slurm_array_marks_early_exit_as_incomplete() -> None:
    job = compss_runner.RemoteJob(
        job_id="88999",
        kind="contingency_array",
        host="iocex.upc.edu",
        port=1022,
        username="tester",
        partition="all",
        run_dir="/home/tester/tensygrid_compss/runs/n1_test",
        remote_app="/home/tester/tensygrid_compss/app",
        label="IEEE118 (EMT_FAST)",
        num_nodes=4,
        cores_per_node=3,
        node_memory_mb=12288,
        ram_gb=12,
        grid_filename="IEEE118.veragrid",
        study_type="EMT_FAST",
    )

    incomplete_progress = {
        "total_contingencies": 10,
        "completed_count": 4,
        "contingencies": [
            {"element_id": f"gen_{i}", "status": "UNSTABLE"} for i in range(4)
        ],
        "running_items": [],
        "running_count": 0,
        "error_count": 0,
    }
    fake_out = f"===SQ===\n===PROG===\n{json.dumps(incomplete_progress)}\n"
    fake_client = MagicMock()

    with (
        patch.object(compss_runner, "open_ssh_client", return_value=fake_client),
        patch.object(compss_runner, "run_remote_command", return_value=(0, fake_out, "")),
    ):
        res = compss_runner._poll_slurm_array_job(job)

    assert res["status"] == "failed"
    assert res["slurm_state"] == "INCOMPLETE"
    assert "4/10" in res["stderr"]
    assert res["data"] is not None


def test_glibc_malloc_trim_runs_cleanly_on_linux() -> None:
    gc.collect()
    libc = ctypes.CDLL("libc.so.6")
    rc = libc.malloc_trim(0)
    assert rc in (0, 1)
