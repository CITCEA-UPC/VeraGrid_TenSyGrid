"""Remote COMPSs job submission, monitoring, cancellation, and result retrieval."""

from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .remote_env import MODULE_INIT_SNIPPET, REMOTE_BASE_DIR_NAME, ensure_remote_env
from .slurm_inspector import compute_safe_node_memory_mb, inspect_cluster
from .ssh_manager import open_ssh_client, run_remote_command


@dataclass
class RemoteJob:
    job_id: str
    kind: str  # "simulation" | "contingency" | "contingency_batch"
    host: str
    port: int
    username: str
    partition: str
    run_dir: str
    remote_app: str
    label: str
    num_nodes: int
    cores_per_node: int
    node_memory_mb: int
    started_at: float = field(default_factory=time.time)
    result_json_remote: Optional[str] = None
    study_type: str = "RMS"
    grid_filename: str = ""


def _parse_slurm_job_id(output: str) -> Optional[str]:
    """Extract the Slurm job ID from enqueue_compss output."""
    patterns = [
        r"Submitted batch job\s+(\d+)",
        r"Job\s+ID[:\s]+(\d+)",
        r"\bjob_id[=:\s]+(\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, output, re.IGNORECASE)
        if m:
            return m.group(1)
    # Fallback: last standalone integer on a line mentioning "submitted" or "job"
    for line in reversed(output.splitlines()):
        if "job" in line.lower() or "submit" in line.lower():
            nums = re.findall(r"\b(\d{3,})\b", line)
            if nums:
                return nums[-1]
    return None


def _select_node_count(
    max_machines: int,
    cores_per_node: int,
    ram_gb: int,
    host: str,
    port: int,
    username: str,
    partition: str,
) -> tuple[int, int, Optional[str]]:
    """Determine (num_nodes, safe_ram_mb, ram_note) based on live Slurm availability."""
    requested_nodes = max(1, int(max_machines))
    try:
        info = inspect_cluster(
            host=host,
            port=port,
            username=username,
            partition=partition,
            requested_cores=cores_per_node,
            requested_ram_gb=ram_gb,
        )
        safe_ram_mb = info["summary"]["effective_ram_mb"]
        ram_note = info["summary"]["ram_adjustment_note"]
        matching = info["summary"]["matching_nodes"]
        if matching > 0:
            chosen_nodes = min(requested_nodes, matching)
        else:
            # If all matching nodes are currently busy, submit with requested_nodes (capped to total)
            total = max(1, info["summary"]["total_nodes"])
            chosen_nodes = min(requested_nodes, total)
        return chosen_nodes, safe_ram_mb, ram_note
    except Exception:
        safe_ram_mb, ram_note = compute_safe_node_memory_mb(ram_gb, [])
        return requested_nodes, safe_ram_mb, ram_note


def submit_compss_job(
    *,
    kind: str,
    script_rel_path: str,
    script_args: list[str],
    label: str,
    grid_filename: str,
    study_type: str,
    project_root: Path,
    host: str,
    port: int,
    username: str,
    partition: str = "dops",
    max_machines: int = 5,
    cores_per_node: int = 4,
    ram_gb: int = 16,
    exec_time_min: int = 30,
    result_json_name: Optional[str] = None,
    selected_nodes: Optional[list[str]] = None,
) -> tuple[RemoteJob, dict[str, Any]]:
    """Bootstrap remote venv/code and submit a PyCOMPSs job via enqueue_compss."""
    env_info = ensure_remote_env(
        host=host,
        port=port,
        username=username,
        project_root=project_root,
        grid_filename=grid_filename,
    )
    clean_selected = [n.strip() for n in (selected_nodes or []) if n and n.strip()]
    num_nodes, safe_ram_mb, ram_note = _select_node_count(
        max_machines=len(clean_selected) if clean_selected else max_machines,
        cores_per_node=cores_per_node,
        ram_gb=ram_gb,
        host=host,
        port=port,
        username=username,
        partition=partition,
    )
    if clean_selected:
        num_nodes = len(clean_selected)

    remote_base = env_info["remote_base"]
    remote_venv = env_info["remote_venv"]
    remote_app = env_info["remote_app"]
    stamp = f"{kind}_{int(time.time())}"
    run_dir = f"{remote_base}/runs/{stamp}"
    remote_script = f"{remote_app}/src/TensyGridEngine/{script_rel_path}"
    result_json_remote = f"{run_dir}/{result_json_name}" if result_json_name else None

    # On 1 node, worker shares master node; on >=2 nodes, dedicate master for coordination (per Multivac docs)
    worker_in_master_cpus = cores_per_node if num_nodes == 1 else 0
    worker_in_master_mem_flag = (
        f"--worker_in_master_memory={int(safe_ram_mb)} "
        if worker_in_master_cpus > 0 else ""
    )
    python_bin = f"{remote_venv}/bin/python3"
    py_path = (
        f"{remote_app}/src:"
        f"{remote_app}/src/TensyGridEngine:"
        "/opt/compss/4.0.0/runtime/Bindings/python/3"
    )
    job_name = f"tg-{kind[:6]}"

    full_args = list(script_args)
    if result_json_remote:
        full_args.extend(["--output-json", result_json_remote])

    # Write a tiny wrapper script in run_dir so:
    # 1) filenames with spaces (e.g. "IEEE 9 Bus EMT PV bus1_bus2.veragrid") are never split by enqueue_compss/sbatch
    # 2) TENSYGRID_PROJECT_ROOT and __file__ point to remote_app instead of pycompss/runtime/launch.py
    wrapper_script_path = f"{run_dir}/compss_entry.py"
    wrapper_source = (
        "import os, runpy, sys\n"
        f"os.environ['TENSYGRID_PROJECT_ROOT'] = {remote_app!r}\n"
        f"os.environ['TENSYGRID_USE_COMPSS'] = '1'\n"
        f"for p in ({remote_app + '/src'!r}, {remote_app + '/src/TensyGridEngine'!r}):\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        f"sys.argv = [{remote_script!r}] + {full_args!r}\n"
        f"runpy.run_path({remote_script!r}, run_name='__main__')\n"
    )

    nodelist_export = (
        f"export SBATCH_NODELIST={shlex.quote(','.join(clean_selected))} && "
        if clean_selected else ""
    )

    # Snapshot existing precomputed files before run so we know which .tensygrid file was created
    submit_cmd = (
        f"mkdir -p {shlex.quote(run_dir)} && "
        f"cd {shlex.quote(run_dir)} && "
        f"{MODULE_INIT_SNIPPET} && "
        f"export PYTHONPATH={shlex.quote(py_path)} && "
        f"export TENSYGRID_PROJECT_ROOT={shlex.quote(remote_app)} && "
        "export TENSYGRID_USE_COMPSS=1 && "
        "export MPLBACKEND=Agg && "
        "export QT_QPA_PLATFORM=offscreen && "
        f"{nodelist_export}"
        "enqueue_compss "
        f"--queue={shlex.quote(partition)} "
        f"--job_name={shlex.quote(job_name)} "
        f"--num_nodes={int(num_nodes)} "
        f"--cpus_per_node={int(cores_per_node)} "
        f"--node_memory={int(safe_ram_mb)} "
        f"--exec_time={int(max(2, exec_time_min))} "
        f"--worker_in_master_cpus={int(worker_in_master_cpus)} "
        f"{worker_in_master_mem_flag}"
        "--lang=python "
        f"--python_interpreter={shlex.quote(python_bin)} "
        f"--pythonpath={shlex.quote(py_path)} "
        f"--job_execution_dir={shlex.quote(run_dir)} "
        f"--log_dir={shlex.quote(run_dir)} "
        f"{shlex.quote(wrapper_script_path)}"
    )

    client = open_ssh_client(host=host, port=port, username=username, timeout=15)
    try:
        run_remote_command(client, f"mkdir -p {shlex.quote(run_dir)}", timeout=15)
        sftp = client.open_sftp()
        try:
            with sftp.file(wrapper_script_path, "w") as f:
                f.write(wrapper_source)
        finally:
            sftp.close()
        rc, out, err = run_remote_command(client, submit_cmd, timeout=60)
        combined = f"{out}\n{err}".strip()
        if rc != 0:
            raise RuntimeError(f"enqueue_compss ha fallat (rc={rc}):\n{combined[-1500:]}")
        job_id = _parse_slurm_job_id(combined)
        if not job_id:
            raise RuntimeError(f"No s'ha pogut llegir el Job ID de Slurm:\n{combined[-1000:]}")
    finally:
        try:
            client.close()
        except Exception:
            pass

    job = RemoteJob(
        job_id=job_id,
        kind=kind,
        host=host,
        port=port,
        username=username,
        partition=partition,
        run_dir=run_dir,
        remote_app=remote_app,
        label=label,
        num_nodes=num_nodes,
        cores_per_node=cores_per_node,
        node_memory_mb=safe_ram_mb,
        result_json_remote=result_json_remote,
        study_type=study_type,
        grid_filename=grid_filename,
    )
    meta = {
        "job_id": job_id,
        "num_nodes": num_nodes,
        "cores_per_node": cores_per_node,
        "node_memory_mb": safe_ram_mb,
        "ram_adjustment_note": ram_note,
        "venv_installed": env_info["venv_installed"],
        "code_synced": env_info["code_synced"],
        "run_dir": run_dir,
    }
    return job, meta


def poll_compss_job(
    job: RemoteJob,
    local_precomputed_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Poll Slurm status for a running RemoteJob and fetch results once finished."""
    client = open_ssh_client(host=job.host, port=job.port, username=job.username, timeout=12)
    try:
        # 1. Check active Slurm queue
        _, sq_out, _ = run_remote_command(
            client,
            f"squeue -h -j {shlex.quote(job.job_id)} -o '%T|%M|%D|%R' 2>/dev/null || true",
            timeout=15,
        )
        sq_line = sq_out.strip().splitlines()[0] if sq_out.strip() else ""
        if sq_line:
            parts = sq_line.split("|")
            slurm_state = parts[0] if len(parts) > 0 else "RUNNING"
            elapsed = parts[1] if len(parts) > 1 else ""
            nodes = parts[2] if len(parts) > 2 else str(job.num_nodes)
            reason = parts[3] if len(parts) > 3 else ""
            return {
                "status": "running",
                "slurm_state": slurm_state,
                "job_id": job.job_id,
                "elapsed": elapsed,
                "nodes": nodes,
                "reason": reason,
                "grid": job.grid_filename,
                "info": job.label,
            }

        # 2. Job left squeue -> inspect sacct and logs
        _, sa_out, _ = run_remote_command(
            client,
            f"sacct -n -P -X -j {shlex.quote(job.job_id)} -o 'State,ExitCode' 2>/dev/null | head -n 1 || true",
            timeout=15,
        )
        sa_line = sa_out.strip()
        slurm_state = "COMPLETED"
        exit_code = 0
        if sa_line and "|" in sa_line:
            st_raw, ec_raw = sa_line.split("|", 1)
            slurm_state = st_raw.strip().split()[0].upper()
            if slurm_state in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "STAGE_OUT"):
                return {
                    "status": "running",
                    "slurm_state": slurm_state,
                    "job_id": job.job_id,
                    "elapsed": "",
                    "nodes": str(job.num_nodes),
                    "reason": "",
                    "grid": job.grid_filename,
                    "info": job.label,
                }
            try:
                exit_code = int(ec_raw.strip().split(":")[0])
            except ValueError:
                exit_code = 0 if slurm_state == "COMPLETED" else 1

        # Read remote stdout / stderr logs
        log_cmd = (
            f"OUT_FILE=$(ls -t {shlex.quote(job.run_dir)}/*{shlex.quote(job.job_id)}*.out "
            f"{shlex.quote(job.run_dir)}/compss-*.out 2>/dev/null | head -n 1); "
            f"ERR_FILE=$(ls -t {shlex.quote(job.run_dir)}/*{shlex.quote(job.job_id)}*.err "
            f"{shlex.quote(job.run_dir)}/compss-*.err 2>/dev/null | head -n 1); "
            "echo '===STDOUT==='; [ -n \"$OUT_FILE\" ] && tail -n 120 \"$OUT_FILE\" 2>/dev/null || true; "
            "echo '===STDERR==='; [ -n \"$ERR_FILE\" ] && tail -n 120 \"$ERR_FILE\" 2>/dev/null || true"
        )
        _, log_out, _ = run_remote_command(client, log_cmd, timeout=20)
        stdout_txt, stderr_txt = "", ""
        if "===STDOUT===" in log_out and "===STDERR===" in log_out:
            _, rest = log_out.split("===STDOUT===", 1)
            stdout_txt, stderr_txt = rest.split("===STDERR===", 1)
            stdout_txt = stdout_txt.strip()
            stderr_txt = stderr_txt.strip()

        succeeded = slurm_state == "COMPLETED" and exit_code == 0

        # 3. Download result artifacts
        downloaded_file = None
        parsed_data = None

        if job.result_json_remote:
            _, json_out, _ = run_remote_command(
                client,
                f"cat {shlex.quote(job.result_json_remote)} 2>/dev/null || true",
                timeout=20,
            )
            if json_out.strip():
                try:
                    parsed_data = json.loads(json_out)
                except json.JSONDecodeError:
                    parsed_data = None

        if parsed_data is None and job.kind in ("contingency", "contingency_batch") and succeeded:
            # Fallback: try extracting JSON from stdout
            for m in re.finditer(r"\{.*\}", stdout_txt, re.DOTALL):
                try:
                    cand = json.loads(m.group(0))
                    if isinstance(cand, dict) and ("grid_name" in cand or "contingencies" in cand or "status" in cand):
                        parsed_data = cand
                        break
                except Exception:
                    continue

        if job.kind == "simulation" and succeeded and local_precomputed_dir is not None:
            # Check job-local run_dir/precomputed_builds first, then shared app precomputed_builds
            run_precomp = f"{job.run_dir}/precomputed_builds"
            remote_precomp = f"{job.remote_app}/src/TensyGridEngine/precomputed_builds"
            _, newest_out, _ = run_remote_command(
                client,
                f"ls -t {shlex.quote(run_precomp)}/*.tensygrid {shlex.quote(remote_precomp)}/*.tensygrid 2>/dev/null | head -n 1 || true",
                timeout=15,
            )
            remote_res = newest_out.strip()
            if remote_res:
                local_precomputed_dir.mkdir(parents=True, exist_ok=True)
                local_dest = local_precomputed_dir / Path(remote_res).name
                sftp = client.open_sftp()
                try:
                    sftp.get(remote_res, str(local_dest))
                    downloaded_file = local_dest.name
                finally:
                    sftp.close()

        return {
            "status": "completed" if succeeded else "failed",
            "slurm_state": slurm_state,
            "job_id": job.job_id,
            "returncode": exit_code,
            "grid": job.grid_filename,
            "info": job.label,
            "downloaded_result": downloaded_file,
            "data": parsed_data,
            "stdout": stdout_txt[-2500:],
            "stderr": stderr_txt[-2500:],
        }
    finally:
        try:
            client.close()
        except Exception:
            pass


def cancel_compss_job(job: RemoteJob) -> dict[str, Any]:
    """Cancel a running Slurm/COMPSs job via scancel."""
    client = open_ssh_client(host=job.host, port=job.port, username=job.username, timeout=12)
    try:
        rc, out, err = run_remote_command(
            client,
            f"scancel {shlex.quote(job.job_id)}",
            timeout=15,
        )
        return {
            "status": "cancelled" if rc == 0 else "error",
            "job_id": job.job_id,
            "message": (err or out).strip(),
        }
    finally:
        try:
            client.close()
        except Exception:
            pass


def generate_gos_xml(
    host: str,
    port: int,
    username: str,
    num_nodes: int = 5,
    cores_per_node: int = 4,
    ram_mb: int = 16384,
    exec_time_min: int = 30,
    remote_home: str = "",
) -> dict[str, str]:
    """Generate COMPSs GOS resources.xml and project.xml for users who also have local COMPSs 4.0.0."""
    home = remote_home or f"/home/users/{username}"
    resources_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<ResourcesList>
  <ComputingCluster Name="{host}">
    <Adaptors>
      <Adaptor Name="es.bsc.compss.gos.master.GOSAdaptor">
        <SubmissionSystem>
          <Batch>
            <Queue>slurm</Queue>
            <BatchProperties>
              <Port>{int(port)}</Port>
              <MaxExecTime>{int(exec_time_min)}</MaxExecTime>
              <FileCFG>multivac.cfg</FileCFG>
            </BatchProperties>
          </Batch>
        </SubmissionSystem>
        <BrokerAdaptor>sshtrilead</BrokerAdaptor>
      </Adaptor>
    </Adaptors>
    <ClusterNode Name="dops_node">
      <MaxNumNodes>{int(num_nodes)}</MaxNumNodes>
      <Processor Name="MainProcessor">
        <ComputingUnits>{int(cores_per_node)}</ComputingUnits>
        <Type>CPU</Type>
      </Processor>
      <Memory>
        <Size>{round(ram_mb / 1024.0, 1)}</Size>
      </Memory>
    </ClusterNode>
  </ComputingCluster>
</ResourcesList>
"""
    project_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Project>
  <MasterNode/>
  <ComputingCluster Name="{host}">
    <LimitOfTasks>{int(num_nodes) * int(cores_per_node)}</LimitOfTasks>
    <Adaptors>
      <Adaptor Name="es.bsc.compss.gos.master.GOSAdaptor">
        <SubmissionSystem>
          <Batch>
            <Queue>slurm</Queue>
            <BatchProperties>
              <Port>{int(port)}</Port>
              <MaxExecTime>{int(exec_time_min)}</MaxExecTime>
              <FileCFG>multivac.cfg</FileCFG>
            </BatchProperties>
          </Batch>
        </SubmissionSystem>
        <BrokerAdaptor>sshtrilead</BrokerAdaptor>
      </Adaptor>
    </Adaptors>
    <InstallDir>/opt/compss/4.0.0/runtime</InstallDir>
    <WorkingDir>{home}/{REMOTE_BASE_DIR_NAME}/runs</WorkingDir>
    <User>{username}</User>
    <Application>
      <AppDir>{home}/{REMOTE_BASE_DIR_NAME}/app/src/TensyGridEngine</AppDir>
      <Pythonpath>{home}/{REMOTE_BASE_DIR_NAME}/app/src:{home}/{REMOTE_BASE_DIR_NAME}/app/src/TensyGridEngine</Pythonpath>
      <EnvironmentScript>{home}/{REMOTE_BASE_DIR_NAME}/env.sh</EnvironmentScript>
    </Application>
    <ClusterNode Name="dops_node">
      <NumberOfNodes>{int(num_nodes)}</NumberOfNodes>
    </ClusterNode>
  </ComputingCluster>
</Project>
"""
    return {"resources_xml": resources_xml, "project_xml": project_xml}
