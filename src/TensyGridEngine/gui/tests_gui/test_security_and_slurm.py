"""Security, SSH, remote sync, and Slurm #SBATCH generation tests."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import paramiko
import pytest

from cluster import compss_runner, remote_env, ssh_manager


# ---------------------------------------------------------------------------
# 1. Slurm directive injection & naming validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_partition",
    ["all\nrm -rf /", "all\rid", "all;id", "all $(id)", "all`id`", "all\x00x", ""],
)
def test_rejects_malicious_partition(bad_partition: str) -> None:
    with pytest.raises(ValueError):
        compss_runner._validate_slurm_directive(
            bad_partition, compss_runner._SAFE_PARTITION_RE, "partition"
        )


@pytest.mark.parametrize(
    "bad_node",
    ["cetus\necho pwn", "dops-b05\rid", "node;id", "node $(whoami)", "a b"],
)
def test_rejects_malicious_node_names(bad_node: str) -> None:
    with pytest.raises(ValueError):
        compss_runner._validate_slurm_node_list([bad_node], "selected_node")


@pytest.mark.parametrize(
    "bad_email",
    [
        "user@upc.edu\nrm -rf /",
        "user@upc.edu\r#SBATCH",
        "user@upc.edu;id",
        "not-an-email",
        "a@b",
    ],
)
def test_rejects_malicious_email(bad_email: str) -> None:
    with pytest.raises(ValueError):
        compss_runner._validate_slurm_email(bad_email)


def test_accepts_valid_slurm_directives() -> None:
    assert (
        compss_runner._validate_slurm_directive(
            "all", compss_runner._SAFE_PARTITION_RE, "partition"
        )
        == "all"
    )
    assert compss_runner._validate_slurm_node_list(["cetus", "dops-b05"]) == [
        "cetus",
        "dops-b05",
    ]
    assert compss_runner._validate_slurm_email("alex@upc.edu") == "alex@upc.edu"
    assert compss_runner._validate_slurm_email("  ") == ""


def test_slurm_job_name_convention_and_sanitization() -> None:
    assert (
        compss_runner._slurm_job_name(
            "00_IEEE118busNREL_balanced_REE_EMT.veragrid", "RMS", "simulation"
        )
        == "118_RMS_BASE"
    )
    assert (
        compss_runner._slurm_job_name(
            "00_IEEE118busNREL_balanced_REE_EMT.veragrid", "EMT", "simulation"
        )
        == "118_EMT_BASE"
    )
    assert (
        compss_runner._slurm_job_name(
            "00_IEEE118busNREL_balanced_REE_EMT.veragrid", "EMT_FAST", "simulation"
        )
        == "118_EMTF_BASE"
    )
    assert (
        compss_runner._slurm_job_name(
            "IEEE 9 Bus EMT.veragrid", "EMT_FAST", "contingency", suffix="gen_1"
        )
        == "9_EMTF_N-1_gen_1"
    )
    # Injected newline/shell chars in suffix must be sanitized and capped at 64 chars
    evil = compss_runner._slurm_job_name(
        "IEEE 118.veragrid", "RMS", "contingency", suffix="gen_1\nrm -rf /; " + "x" * 80
    )
    assert "\n" not in evil and "\r" not in evil and ";" not in evil and " " not in evil
    assert len(evil) <= 64


# ---------------------------------------------------------------------------
# 2. submit_sbatch_job & submit_slurm_array_batch script generation
# ---------------------------------------------------------------------------

class _FakeSFTPFile(io.StringIO):
    def __init__(self, store: dict[str, str], path: str) -> None:
        super().__init__()
        self._store = store
        self._path = path

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._store[self._path] = self.getvalue()


class _FakeSFTP:
    def __init__(self, store: dict[str, str]) -> None:
        self.store = store
        self.uploaded: list[tuple[str, str]] = []

    def file(self, path: str, mode: str = "r"):
        return _FakeSFTPFile(self.store, path)

    def put(self, local: str, remote: str) -> None:
        self.uploaded.append((local, remote))

    def close(self) -> None:
        pass


def _make_fake_client(store: dict[str, str]) -> MagicMock:
    client = MagicMock()
    client.open_sftp.side_effect = lambda: _FakeSFTP(store)
    return client


def _fake_inspect_nodes() -> dict:
    return {
        "nodes": [
            {"name": "cetus", "cpus_idle": 40, "cpus_total": 40, "memory_mb": 60000},
            {"name": "dops-b05", "cpus_idle": 6, "cpus_total": 6, "memory_mb": 29000},
            {"name": "dops-b06", "cpus_idle": 6, "cpus_total": 6, "memory_mb": 29000},
            {"name": "psi", "cpus_idle": 128, "cpus_total": 128, "memory_mb": 240000},
        ],
        "summary": {"effective_ram_mb": 24576, "ram_adjustment_note": None},
    }


def _fake_env_info() -> dict:
    return {
        "remote_base": "/home/u/tensygrid_compss",
        "remote_venv": "/home/u/tensygrid_compss/.venv",
        "remote_app": "/home/u/tensygrid_compss/app",
        "venv_installed": False,
        "code_synced": False,
        "grid_synced": False,
    }


def test_submit_sbatch_unique_run_dirs_multi_node_and_omp(tmp_path: Path) -> None:
    (tmp_path / "Grids_and_profiles" / "grids").mkdir(parents=True)
    (tmp_path / "Grids_and_profiles" / "grids" / "IEEE118.veragrid").write_text("grid")

    store: dict[str, str] = {}
    fake_client = _make_fake_client(store)

    def fake_run_cmd(_client, cmd: str, timeout: int = 30):
        if cmd.startswith("sbatch "):
            return 0, "Submitted batch job 90001\n", ""
        return 0, "", ""

    with (
        patch.object(compss_runner, "ensure_remote_env", return_value=_fake_env_info()),
        patch.object(compss_runner, "inspect_cluster", return_value=_fake_inspect_nodes()),
        patch.object(compss_runner, "open_ssh_client", return_value=fake_client),
        patch.object(compss_runner, "run_remote_command", side_effect=fake_run_cmd),
        patch.object(compss_runner, "get_excluded_nodes", return_value=[]),
        patch.object(compss_runner.time, "time", return_value=1700000000.0),
    ):
        # Two submissions in the EXACT same second -> must have unique run_dirs!
        job1, _ = compss_runner.submit_sbatch_job(
            kind="simulation",
            script_rel_path="small_signal_analysis_main_emt.py",
            script_args=["IEEE118.veragrid", "--fast"],
            label="EMT_FAST",
            grid_filename="IEEE118.veragrid",
            study_type="EMT_FAST",
            project_root=tmp_path,
            host="iocex.upc.edu",
            port=1022,
            username="tester",
            partition="all",
            cores_per_node=8,
            ram_gb=24,
            selected_nodes=["cetus", "psi"],
            auto_scale_cores=False,
        )
        job2, _ = compss_runner.submit_sbatch_job(
            kind="simulation",
            script_rel_path="small_signal_analysis_main.py",
            script_args=["IEEE118.veragrid"],
            label="RMS",
            grid_filename="IEEE118.veragrid",
            study_type="RMS",
            project_root=tmp_path,
            host="iocex.upc.edu",
            port=1022,
            username="tester",
            partition="all",
            cores_per_node=4,
            ram_gb=8,
            selected_nodes=["cetus"],
            auto_scale_cores=False,
        )

    assert job1.run_dir != job2.run_dir, "Same-second submissions collided on run_dir!"

    sbatch1 = store[f"{job1.run_dir}/run.sbatch"]
    # >1 selected nodes -> must NOT emit --nodelist=cetus,psi; must exclude unselected nodes
    assert "#SBATCH --nodelist=" not in sbatch1
    assert "#SBATCH --exclude=dops-b05,dops-b06" in sbatch1
    # EMT_FAST must pin BLAS/OMP threads to 1
    assert "export OMP_NUM_THREADS=1\n" in sbatch1
    assert "export OPENBLAS_NUM_THREADS=1\n" in sbatch1
    assert "export MKL_NUM_THREADS=1\n" in sbatch1

    sbatch2 = store[f"{job2.run_dir}/run.sbatch"]
    # 1 selected node -> must pin directly via --nodelist=cetus
    assert "#SBATCH --nodelist=cetus\n" in sbatch2
    # RMS uses all allocated cores for BLAS/OMP (cetus has 40 idle cores in full-node mode)
    assert "export OMP_NUM_THREADS=40\n" in sbatch2


def test_submit_slurm_array_multi_node_uses_exclude_not_nodelist(tmp_path: Path) -> None:
    (tmp_path / "Grids_and_profiles" / "grids").mkdir(parents=True)
    (tmp_path / "Grids_and_profiles" / "grids" / "IEEE118.veragrid").write_text("grid")

    store: dict[str, str] = {}
    fake_client = _make_fake_client(store)

    def fake_run_cmd(_client, cmd: str, timeout: int = 30):
        if "python3 -c" in cmd:
            return 0, '{"total": 2, "done": 0, "remaining": 2, "prev_elapsed": 0.0}\n', ""
        if cmd.startswith("sbatch "):
            return 0, "Submitted batch job 90050\n", ""
        return 0, "", ""

    fake_items = [
        {"contingency_type": "generator", "element_id": "gen_1", "element_name": "G1"},
        {"contingency_type": "line", "element_id": "line_1", "element_name": "L1"},
    ]

    with (
        patch.object(compss_runner, "ensure_remote_env", return_value=_fake_env_info()),
        patch.object(compss_runner, "inspect_cluster", return_value=_fake_inspect_nodes()),
        patch.object(compss_runner, "open_ssh_client", return_value=fake_client),
        patch.object(compss_runner, "run_remote_command", side_effect=fake_run_cmd),
        patch.object(compss_runner, "get_excluded_nodes", return_value=[]),
        patch("run_contingency_batch_compss._enumerate_contingencies", return_value=fake_items),
        patch.object(compss_runner.time, "time", return_value=1700000001.0),
    ):
        job_a, _ = compss_runner.submit_slurm_array_batch(
            grid_filename="IEEE118.veragrid",
            study_type="EMT_FAST",
            types_csv="generator,line",
            label="N-1 A",
            project_root=tmp_path,
            host="iocex.upc.edu",
            port=1022,
            username="tester",
            partition="all",
            max_parallel=4,
            cores_per_task=3,
            ram_per_task_gb=12,
            selected_nodes=["dops-b05", "dops-b06"],
        )
        job_b, _ = compss_runner.submit_slurm_array_batch(
            grid_filename="IEEE118.veragrid",
            study_type="EMT_FAST",
            types_csv="generator,line",
            label="N-1 B",
            project_root=tmp_path,
            host="iocex.upc.edu",
            port=1022,
            username="tester",
            partition="all",
            max_parallel=4,
            cores_per_task=3,
            ram_per_task_gb=12,
            selected_nodes=["dops-b05", "dops-b06"],
        )

    assert job_a.run_dir != job_b.run_dir, "Same-second N-1 array submissions collided!"
    arr_script = store[f"{job_a.run_dir}/run_array.sbatch"]
    assert "#SBATCH --nodelist=" not in arr_script
    assert "#SBATCH --exclude=cetus,psi" in arr_script
    assert "export OMP_NUM_THREADS=1\n" in arr_script
    assert "export OPENBLAS_NUM_THREADS=1\n" in arr_script
    assert "export MKL_NUM_THREADS=1\n" in arr_script


# ---------------------------------------------------------------------------
# 3. SSH RejectPolicy & Pool race condition
# ---------------------------------------------------------------------------

def test_ssh_uses_reject_policy_and_explains_unknown_host(tmp_path: Path) -> None:
    fake_ssh_client = MagicMock()
    policies_seen: list[object] = []
    fake_ssh_client.set_missing_host_key_policy.side_effect = lambda p: policies_seen.append(p)
    fake_ssh_client.connect.side_effect = paramiko.SSHException(
        "Server 'evil.example' not found in known_hosts"
    )

    with (
        patch.object(ssh_manager, "_ssh_dir", return_value=tmp_path),
        patch.object(ssh_manager, "find_local_private_keys", return_value=[]),
        patch.object(ssh_manager.paramiko, "SSHClient", return_value=fake_ssh_client),
    ):
        with pytest.raises(paramiko.SSHException, match="Unknown SSH host key"):
            ssh_manager.open_ssh_client(
                host="evil.example", port=22, username="tester", password="secret"
            )

    assert len(policies_seen) == 1
    assert isinstance(policies_seen[0], paramiko.RejectPolicy)


def test_ssh_pool_reuses_existing_healthy_client_on_race(tmp_path: Path) -> None:
    key = ("race-host.example", 22, "tester")
    existing_client = MagicMock()
    existing_transport = MagicMock()
    existing_transport.is_active.return_value = True
    existing_client.get_transport.return_value = existing_transport

    new_client = MagicMock()
    new_transport = MagicMock()
    new_transport.is_active.return_value = True
    new_client.get_transport.return_value = new_transport

    # Simulate another thread inserting existing_client into _SSH_POOL during connect()
    def publish_existing(**_kwargs):
        with ssh_manager._SSH_POOL_LOCK:
            ssh_manager._SSH_POOL[key] = existing_client

    new_client.connect.side_effect = publish_existing

    with (
        patch.object(ssh_manager, "_ssh_dir", return_value=tmp_path),
        patch.object(ssh_manager, "find_local_private_keys", return_value=[]),
        patch.object(ssh_manager.paramiko, "SSHClient", return_value=new_client),
    ):
        try:
            with ssh_manager._SSH_POOL_LOCK:
                ssh_manager._SSH_POOL.pop(key, None)
            pooled = ssh_manager.open_ssh_client(
                host="race-host.example", port=22, username="tester"
            )
            # Must keep existing_client alive and close the duplicate new_client!
            assert pooled._client is existing_client
            existing_client.close.assert_not_called()
            new_client.close.assert_called_once()
        finally:
            with ssh_manager._SSH_POOL_LOCK:
                ssh_manager._SSH_POOL.pop(key, None)


# ---------------------------------------------------------------------------
# 4. Remote grid sync by SHA-256 (not file size)
# ---------------------------------------------------------------------------

def test_remote_grid_sync_detects_same_size_content_change(tmp_path: Path) -> None:
    grids_dir = tmp_path / "Grids_and_profiles" / "grids"
    grids_dir.mkdir(parents=True)
    grid_file = grids_dir / "test.veragrid"
    grid_file.write_bytes(b"PARAM=1.00")
    old_sha = hashlib.sha256(b"PARAM=2.00").hexdigest()  # same length (10 bytes), different content!
    new_sha = hashlib.sha256(b"PARAM=1.00").hexdigest()

    fake_sftp = _FakeSFTP({})
    fake_client = MagicMock()
    fake_client.open_sftp.return_value = fake_sftp

    def _run_with_remote_sha(remote_sha: str):
        def fake_cmd(_client, cmd: str, timeout: int = 30):
            if "printf '%s' \"$HOME\"" in cmd:
                return 0, "/home/tester", ""
            if "venv/bin/python3" in cmd or ".venv/bin/python3" in cmd:
                return 0, "OK", ""
            if ".app_hash" in cmd:
                return 0, "SAME_APP_HASH", ""
            if "sha256sum" in cmd:
                return 0, remote_sha, ""
            return 0, "", ""

        with (
            patch.object(remote_env, "open_ssh_client", return_value=fake_client),
            patch.object(remote_env, "run_remote_command", side_effect=fake_cmd),
            patch.object(remote_env, "_compute_src_hash", return_value="SAME_APP_HASH"),
        ):
            return remote_env.ensure_remote_env(
                host="iocex.upc.edu",
                port=1022,
                username="tester",
                project_root=tmp_path,
                grid_filename="test.veragrid",
            )

    # Case 1: same file size, different SHA-256 -> MUST upload
    res_diff = _run_with_remote_sha(old_sha)
    assert res_diff["grid_synced"] is True
    assert len(fake_sftp.uploaded) == 1

    # Case 2: identical SHA-256 -> MUST skip upload
    res_same = _run_with_remote_sha(new_sha)
    assert res_same["grid_synced"] is False
    assert len(fake_sftp.uploaded) == 1
