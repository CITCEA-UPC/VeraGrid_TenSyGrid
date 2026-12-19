"""FastAPI dashboard backend tests (grid normalization, multi-job tracking, N-1 completion)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

import dashboard
from cluster.compss_runner import RemoteJob


def _make_remote_job(job_id: str, study: str = "RMS", kind: str = "simulation") -> RemoteJob:
    return RemoteJob(
        job_id=job_id,
        kind=kind,
        host="iocex.upc.edu",
        port=1022,
        username="tester",
        partition="all",
        run_dir=f"/home/tester/tensygrid_compss/runs/{kind}_{job_id}",
        remote_app="/home/tester/tensygrid_compss/app",
        label=f"IEEE118.veragrid ({study})",
        num_nodes=1,
        cores_per_node=8,
        node_memory_mb=24576,
        ram_gb=24,
        grid_filename="IEEE118.veragrid",
        study_type=study,
    )


@pytest.fixture(autouse=True)
def _reset_dashboard_globals():
    """Ensure every test starts and ends with clean dashboard module state."""
    dashboard._running_process = None
    dashboard._running_remote_job = None
    dashboard._running_remote_jobs.clear()
    dashboard._local_grid = None
    dashboard._local_study = None
    dashboard._remote_grid = None
    dashboard._remote_study = None
    dashboard._run_queue.clear()
    dashboard._batch_process = None
    dashboard._batch_local_procs = []
    dashboard._batch_remote_job = None
    dashboard._last_batch_remote_job = None
    dashboard._batch_local_dir = None
    dashboard._last_batch_local_dir = None
    dashboard._batch_info = None
    yield
    dashboard._running_remote_jobs.clear()
    dashboard._running_remote_job = None
    dashboard._batch_remote_job = None
    dashboard._batch_local_procs = []


def test_dashboard_defaults_to_loopback_host() -> None:
    src = (Path(dashboard.__file__).resolve()).read_text(encoding="utf-8")
    assert 'os.environ.get("TENSYGRID_HOST", "127.0.0.1")' in src
    assert 'host="0.0.0.0"' not in src


def test_grid_filename_normalization_all_four_endpoints(tmp_path: Path) -> None:
    grids_dir = tmp_path / "grids"
    grids_dir.mkdir()
    (grids_dir / "IEEE118.veragrid").write_text("dummy")

    fake_cluster = dashboard.ClusterConfigPayload(username="tester")

    with (
        patch.object(dashboard, "GRIDS_DIR", grids_dir),
        patch.object(
            dashboard,
            "submit_sbatch_job",
            side_effect=lambda **kw: (_make_remote_job("701", kw["study_type"]), {"job_id": "701"}),
        ) as mock_sbatch,
        patch.object(
            dashboard,
            "submit_slurm_array_batch",
            side_effect=lambda **kw: (
                _make_remote_job("702", kw["study_type"], kind="contingency_array"),
                {"job_id": "702", "run_dir": "/tmp/r"},
            ),
        ) as mock_arr,
    ):
        # 1. /api/run: accepts bare name without .veragrid and strips path prefix
        res1 = asyncio.run(
            dashboard.run_simulation(
                dashboard.RunRequest(
                    grid_filename="../../some/dir/IEEE118",
                    study_type="RMS",
                    execution_mode="cluster",
                    cluster=fake_cluster,
                )
            )
        )
        assert res1["grid"] == "IEEE118.veragrid"
        assert mock_sbatch.call_args.kwargs["grid_filename"] == "IEEE118.veragrid"

        # 2. /api/run-all-modes: same normalization
        res2 = asyncio.run(
            dashboard.run_all_modes(
                dashboard.RunBatchModesRequest(
                    grid_filename="/abs/path/IEEE118",
                    study_types=["RMS", "EMT_FAST"],
                    execution_mode="cluster",
                    cluster=fake_cluster,
                )
            )
        )
        assert res2["grid"] == "IEEE118.veragrid"

        # 3. /api/contingency: same normalization
        res3 = asyncio.run(
            dashboard.run_contingency(
                dashboard.ContingencyRequest(
                    grid_filename="IEEE118",
                    contingency_type="generator",
                    contingency_element="gen_1",
                    study_type="RMS",
                    execution_mode="cluster",
                    cluster=fake_cluster,
                )
            )
        )
        assert res3["status"] == "started"

        # 4. /api/contingency-batch: same normalization
        res4 = asyncio.run(
            dashboard.run_contingency_batch(
                dashboard.BatchContingencyRequest(
                    grid_filename="/weird/IEEE118",
                    study_type="EMT_FAST",
                    execution_mode="cluster",
                    cluster=fake_cluster,
                )
            )
        )
        assert res4["status"] == "started"
        assert mock_arr.call_args.kwargs["grid_filename"] == "IEEE118.veragrid"

        # Missing grid -> clean 404 (clear active batch slot first)
        dashboard._batch_remote_job = None
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                dashboard.run_contingency_batch(
                    dashboard.BatchContingencyRequest(
                        grid_filename="nonexistent_grid",
                        study_type="RMS",
                        execution_mode="cluster",
                        cluster=fake_cluster,
                    )
                )
            )
        assert exc_info.value.status_code == 404


def test_all_modes_tracks_polls_and_cancels_all_remote_jobs(tmp_path: Path) -> None:
    grids_dir = tmp_path / "grids"
    grids_dir.mkdir()
    (grids_dir / "IEEE118.veragrid").write_text("dummy")

    fake_cluster = dashboard.ClusterConfigPayload(username="tester")
    next_id = iter(["801", "802", "803"])

    def fake_submit(**kw):
        jid = next(next_id)
        return _make_remote_job(jid, kw["study_type"]), {"job_id": jid}

    with (
        patch.object(dashboard, "GRIDS_DIR", grids_dir),
        patch.object(dashboard, "submit_sbatch_job", side_effect=fake_submit),
    ):
        res = asyncio.run(
            dashboard.run_all_modes(
                dashboard.RunBatchModesRequest(
                    grid_filename="IEEE118.veragrid",
                    study_types=["RMS", "EMT", "EMT_FAST"],
                    execution_mode="cluster",
                    cluster=fake_cluster,
                )
            )
        )

    assert len(res["submitted"]) == 3
    assert set(dashboard._running_remote_jobs.keys()) == {"801", "802", "803"}

    # Poll /api/status: 801 completes, 802 and 803 still running -> all 3 polled, 801 removed
    polled_ids: list[str] = []

    def fake_poll(job: RemoteJob, _precomp):
        polled_ids.append(job.job_id)
        if job.job_id == "801":
            return {"status": "completed", "job_id": job.job_id, "grid": job.grid_filename}
        return {"status": "running", "job_id": job.job_id, "slurm_state": "RUNNING"}

    with patch.object(dashboard, "poll_compss_job", side_effect=fake_poll):
        st = asyncio.run(dashboard.get_status())

    assert set(polled_ids) == {"801", "802", "803"}
    assert st["cluster"]["status"] == "running"
    assert st["cluster"]["active_count"] == 2
    assert set(dashboard._running_remote_jobs.keys()) == {"802", "803"}

    # Cancel cluster -> must cancel BOTH remaining jobs (802 AND 803)
    cancelled_ids: list[str] = []
    with patch.object(
        dashboard, "cancel_compss_job", side_effect=lambda j: cancelled_ids.append(j.job_id)
    ):
        cancel_res = asyncio.run(dashboard.cancel_simulation(mode="cluster"))

    assert set(cancelled_ids) == {"802", "803"}
    assert len(cancel_res["cancelled"]) == 2
    assert dashboard._running_remote_jobs == {}


def test_local_n1_batch_status_reports_incomplete_as_failed(tmp_path: Path) -> None:
    # Create a local batch dir with 3 queued cases, only 1 completed
    partial_dir = tmp_path / "partial"
    running_dir = tmp_path / "running"
    partial_dir.mkdir()
    running_dir.mkdir()
    queue = {
        "grid_name": "IEEE118.veragrid",
        "study": "RMS",
        "total": 3,
        "t_start": 1000.0,
        "prev_elapsed": 0.0,
        "items": [
            {"id": 1, "contingency_type": "generator", "element_id": "gen_1", "element_name": "G1"},
            {"id": 2, "contingency_type": "generator", "element_id": "gen_2", "element_name": "G2"},
            {"id": 3, "contingency_type": "generator", "element_id": "gen_3", "element_name": "G3"},
        ],
    }
    (tmp_path / "queue.json").write_text(json.dumps(queue), encoding="utf-8")
    (partial_dir / "gen_1.json").write_text(
        json.dumps({"element_id": "gen_1", "status": "STABLE", "stable": True, "elapsed_seconds": 1.0}),
        encoding="utf-8",
    )

    exited_proc = MagicMock()
    exited_proc.poll.return_value = 1

    dashboard._batch_local_procs = [exited_proc]
    dashboard._batch_local_dir = tmp_path
    dashboard._last_batch_local_dir = tmp_path
    dashboard._batch_info = "IEEE118.veragrid (RMS)"

    st = asyncio.run(dashboard.get_contingency_batch_status())
    assert st["status"] == "failed", "Incomplete N-1 scan must NOT report completed!"
    assert "1/3" in st["stderr"]
    assert dashboard._last_batch_local_dir == tmp_path  # resumable!

    # Now finish the remaining 2 cases -> must report completed
    for eid in ("gen_2", "gen_3"):
        (partial_dir / f"{eid}.json").write_text(
            json.dumps({"element_id": eid, "status": "STABLE", "stable": True, "elapsed_seconds": 1.0}),
            encoding="utf-8",
        )
    dashboard._batch_local_procs = [exited_proc]
    st2 = asyncio.run(dashboard.get_contingency_batch_status())
    assert st2["status"] == "completed"
