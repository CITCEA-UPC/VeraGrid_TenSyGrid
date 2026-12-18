"""Remote COMPSs job submission, monitoring, cancellation, auto-retry failover, and result retrieval."""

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


# Session-level excluded nodes per cluster host (populated automatically on node/network failures)
_SESSION_EXCLUDED_NODES: dict[str, set[str]] = {}


def get_excluded_nodes(host: str) -> list[str]:
    return sorted(_SESSION_EXCLUDED_NODES.get(host, set()))


def mark_excluded_nodes(host: str, nodes: list[str]) -> list[str]:
    bucket = _SESSION_EXCLUDED_NODES.setdefault(host, set())
    for n in nodes:
        if n and n.strip():
            bucket.add(n.strip())
    return sorted(bucket)


def clear_excluded_nodes(host: str) -> list[str]:
    _SESSION_EXCLUDED_NODES.pop(host, None)
    return []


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
    # Context retained for automatic failover retries on node/master failures
    script_rel_path: str = ""
    script_args: list[str] = field(default_factory=list)
    project_root: Optional[Path] = None
    max_machines: int = 5
    ram_gb: int = 16
    exec_time_min: int = 1440
    result_json_name: Optional[str] = None
    selected_nodes: list[str] = field(default_factory=list)
    excluded_nodes: list[str] = field(default_factory=list)
    attempt: int = 1
    max_retries: int = 2
    last_retry_reason: Optional[str] = None
    notify_email: str = ""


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
    for line in reversed(output.splitlines()):
        if "job" in line.lower() or "submit" in line.lower():
            nums = re.findall(r"\b(\d{3,})\b", line)
            if nums:
                return nums[-1]
    return None


def _expand_first_slurm_node(nodelist: str) -> Optional[str]:
    """Extract the first (master) hostname from a Slurm nodelist string like 'cetus,dops-b[18-20]'."""
    if not nodelist:
        return None
    first = nodelist.strip().split(",")[0].strip()
    if not first or first.startswith("("):
        return None
    m = re.match(r"^([A-Za-z0-9._-]+)\[(\d+)", first)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return first


def _detect_node_failure(
    slurm_state: str,
    err_text: str,
    runtime_log: str,
    nodelist: str,
) -> tuple[bool, list[str], str]:
    """Detect infrastructure/node/network failures that warrant automatic retry on other nodes.

    Returns ``(is_node_failure, faulty_nodes, human_reason)``.
    Never triggers on Python application errors (ValueError, ModuleNotFoundError, etc.).
    """
    combined = f"{err_text}\n{runtime_log}"
    master_node = _expand_first_slurm_node(nodelist)

    # Also check slurmstepd-<host> if nodelist wasn't populated
    if not master_node:
        m_step = re.search(r"slurmstepd-([A-Za-z0-9._-]+):", combined)
        if m_step:
            master_node = m_step.group(1)

    failed_workers: list[str] = []
    # Pattern 1: UnresolvedAddressException -> RemoteAddress: <host>/<unresolved>
    for m in re.finditer(r"RemoteAddress:\s*([A-Za-z0-9._-]+)/<unresolved>", combined):
        h = m.group(1)
        if h not in failed_workers:
            failed_workers.append(h)

    # Pattern 2: InitNodeException / START_CMD_ERROR in resource <host>
    for m in re.finditer(r"started NIO worker in resource\s+([A-Za-z0-9._-]+)", combined):
        h = m.group(1).rstrip(".")
        if h not in failed_workers:
            failed_workers.append(h)

    # Pattern 3: initiating worker <host>
    for m in re.finditer(r"initiating worker\s+([A-Za-z0-9._-]+)", combined):
        h = m.group(1).rstrip(".")
        if h not in failed_workers:
            failed_workers.append(h)

    has_dns_error = "UnresolvedAddressException" in combined
    has_start_error = "InitNodeException" in combined or "START_CMD_ERROR" in combined

    # Slurm node failure (master or allocated node crashed/rebooted)
    if slurm_state in ("NODE_FAIL", "BOOT_FAIL"):
        culprits = [master_node] if master_node else failed_workers
        reason = f"Slurm reported {slurm_state}" + (f" on {master_node}" if master_node else "")
        return True, culprits, reason

    if has_dns_error or has_start_error:
        # If multiple workers failed to connect from the same master, or DNS resolution failed on master,
        # blame the master node (e.g. cetus unable to resolve dops-b*) AND any specifically named worker.
        culprits: list[str] = []
        if has_dns_error and master_node:
            culprits.append(master_node)
            reason = (
                f"Master node {master_node} could not resolve worker(s) "
                f"{', '.join(failed_workers) or 'unknown'} (UnresolvedAddressException)"
            )
            return True, culprits, reason

        if len(failed_workers) >= 2 and master_node:
            culprits.append(master_node)
            reason = f"Master node {master_node} failed to start multiple workers ({', '.join(failed_workers)})"
            return True, culprits, reason

        if failed_workers:
            culprits.extend(failed_workers)
            reason = f"Worker node(s) {', '.join(failed_workers)} failed to start COMPSs NIO worker"
            return True, culprits, reason

        if master_node:
            culprits.append(master_node)
            reason = f"COMPSs startup failed on master node {master_node}"
            return True, culprits, reason

        return True, [], "COMPSs node startup/connection error"

    return False, [], ""


def _select_node_count(
    max_machines: int,
    cores_per_node: int,
    ram_gb: int,
    host: str,
    port: int,
    username: str,
    partition: str,
    excluded_nodes: Optional[list[str]] = None,
) -> tuple[int, int, Optional[str]]:
    """Determine (num_nodes, safe_ram_mb, ram_note) based on live Slurm availability."""
    requested_nodes = max(1, int(max_machines))
    excl = set(excluded_nodes or [])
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
        eligible_nodes = [n for n in info["nodes"] if n["name"] not in excl]
        matching = sum(1 for n in eligible_nodes if n["fits_request"])
        if matching > 0:
            chosen_nodes = min(requested_nodes, matching)
        else:
            total = max(1, len(eligible_nodes))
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
    partition: str = "all",
    max_machines: int = 5,
    cores_per_node: int = 4,
    ram_gb: int = 12,
    exec_time_min: int = 10080,
    result_json_name: Optional[str] = None,
    selected_nodes: Optional[list[str]] = None,
    excluded_nodes: Optional[list[str]] = None,
    attempt: int = 1,
    max_retries: int = 2,
    retry_reason: Optional[str] = None,
    notify_email: str = "",
    reuse_run_dir: Optional[str] = None,
) -> tuple[RemoteJob, dict[str, Any]]:
    """Bootstrap remote venv/code and submit a PyCOMPSs job via enqueue_compss."""
    env_info = ensure_remote_env(
        host=host,
        port=port,
        username=username,
        project_root=project_root,
        grid_filename=grid_filename,
    )

    merged_excluded = sorted(set(get_excluded_nodes(host)) | set(excluded_nodes or []))
    excl_set = set(merged_excluded)
    clean_selected = [
        n.strip() for n in (selected_nodes or [])
        if n and n.strip() and n.strip() not in excl_set
    ]

    num_nodes, safe_ram_mb, ram_note = _select_node_count(
        max_machines=len(clean_selected) if clean_selected else max_machines,
        cores_per_node=cores_per_node,
        ram_gb=ram_gb,
        host=host,
        port=port,
        username=username,
        partition=partition,
        excluded_nodes=merged_excluded,
    )
    if clean_selected:
        num_nodes = len(clean_selected)

    remote_base = env_info["remote_base"]
    remote_venv = env_info["remote_venv"]
    remote_app = env_info["remote_app"]
    stamp = f"{kind}_{int(time.time())}_a{attempt}"
    run_dir = reuse_run_dir if reuse_run_dir else f"{remote_base}/runs/{stamp}"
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

    script_module_name = Path(script_rel_path).stem
    wrapper_script_path = f"{run_dir}/compss_entry.py"
    wrapper_source = (
        "import importlib, os, sys\n"
        f"os.environ['TENSYGRID_PROJECT_ROOT'] = {remote_app!r}\n"
        f"os.environ['TENSYGRID_USE_COMPSS'] = '1'\n"
        f"for p in ({remote_app + '/src'!r}, {remote_app + '/src/TensyGridEngine'!r}):\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        f"sys.argv = [{remote_script!r}] + {full_args!r}\n"
        f"_mod = importlib.import_module({script_module_name!r})\n"
        "if hasattr(_mod, 'main'):\n"
        "    _mod.main()\n"
    )

    nodelist_export = (
        f"export SBATCH_NODELIST={shlex.quote(','.join(clean_selected))} && "
        if clean_selected else ""
    )
    exclude_export = (
        f"export SBATCH_EXCLUDE={shlex.quote(','.join(merged_excluded))} && "
        if merged_excluded else ""
    )
    clean_email = (notify_email or "").strip()
    mail_export = (
        f"export SBATCH_MAIL_TYPE=END,FAIL && export SBATCH_MAIL_USER={shlex.quote(clean_email)} && "
        if clean_email else ""
    )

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
        f"{exclude_export}"
        f"{mail_export}"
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
            raise RuntimeError(f"enqueue_compss failed (rc={rc}):\n{combined[-1500:]}")
        job_id = _parse_slurm_job_id(combined)
        if not job_id:
            raise RuntimeError(f"Could not parse Slurm Job ID:\n{combined[-1000:]}")
        _write_remote_job_meta(client, run_dir, {
            "job_id": job_id,
            "kind": kind,
            "engine": "compss",
            "grid_filename": grid_filename,
            "study_type": study_type,
            "label": label,
            "num_nodes": int(num_nodes),
            "cores_per_node": int(cores_per_node),
            "node_memory_mb": int(safe_ram_mb),
            "result_json_name": result_json_name,
            "started_at": time.time(),
        })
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
        script_rel_path=script_rel_path,
        script_args=list(script_args),
        project_root=project_root,
        max_machines=max_machines,
        ram_gb=ram_gb,
        exec_time_min=exec_time_min,
        result_json_name=result_json_name,
        selected_nodes=clean_selected,
        excluded_nodes=merged_excluded,
        attempt=attempt,
        max_retries=max_retries,
        last_retry_reason=retry_reason,
        notify_email=clean_email,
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
        "attempt": attempt,
        "max_retries": max_retries,
        "excluded_nodes": merged_excluded,
    }
    return job, meta


def _attempt_failover_retry(
    job: RemoteJob,
    faulty_nodes: list[str],
    reason: str,
) -> Optional[dict[str, Any]]:
    """Cancel a node-failed job, exclude the faulty node(s), and resubmit automatically."""
    if job.project_root is None or not job.script_rel_path:
        return None
    if job.attempt > job.max_retries:
        return None

    try:
        cancel_compss_job(job)
    except Exception:
        pass

    updated_excluded = mark_excluded_nodes(job.host, faulty_nodes)
    next_attempt = job.attempt + 1
    retry_msg = (
        f"{reason}. Excluded {', '.join(faulty_nodes) or 'faulty node'}; "
        f"retrying on healthy nodes (attempt {next_attempt}/{job.max_retries + 1})."
    )
    new_job, meta = submit_compss_job(
        kind=job.kind,
        script_rel_path=job.script_rel_path,
        script_args=job.script_args,
        label=job.label,
        grid_filename=job.grid_filename,
        study_type=job.study_type,
        project_root=job.project_root,
        host=job.host,
        port=job.port,
        username=job.username,
        partition=job.partition,
        max_machines=job.max_machines,
        cores_per_node=job.cores_per_node,
        ram_gb=job.ram_gb,
        exec_time_min=job.exec_time_min,
        result_json_name=job.result_json_name,
        selected_nodes=[n for n in job.selected_nodes if n not in set(updated_excluded)],
        excluded_nodes=updated_excluded,
        attempt=next_attempt,
        max_retries=job.max_retries,
        retry_reason=retry_msg,
        notify_email=job.notify_email,
    )
    return {
        "status": "running",
        "slurm_state": f"RETRYING ({next_attempt}/{job.max_retries + 1})",
        "job_id": new_job.job_id,
        "elapsed": "0:00",
        "nodes": str(new_job.num_nodes),
        "reason": retry_msg,
        "retry_reason": retry_msg,
        "excluded_nodes": updated_excluded,
        "grid": new_job.grid_filename,
        "info": new_job.label,
        "new_job": new_job,
        **meta,
    }


def poll_compss_job(
    job: RemoteJob,
    local_precomputed_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Poll Slurm status for a running RemoteJob, auto-retrying on node/master failures."""
    client = open_ssh_client(host=job.host, port=job.port, username=job.username, timeout=12)
    try:
        # 1. Check active Slurm queue
        _, sq_out, _ = run_remote_command(
            client,
            f"squeue -h -j {shlex.quote(job.job_id)} -o '%T|%M|%D|%N|%R' 2>/dev/null || true",
            timeout=15,
        )
        sq_line = sq_out.strip().splitlines()[0] if sq_out.strip() else ""
        if sq_line:
            parts = sq_line.split("|")
            slurm_state = parts[0] if len(parts) > 0 else "RUNNING"
            elapsed = parts[1] if len(parts) > 1 else ""
            nodes = parts[2] if len(parts) > 2 else str(job.num_nodes)
            nodelist = parts[3] if len(parts) > 3 else ""
            reason = parts[4] if len(parts) > 4 else ""

            # Early detection while RUNNING: check if COMPSs hit a node/network startup failure
            # so we cancel & retry in ~10s instead of waiting until Slurm TIME LIMIT.
            if slurm_state == "RUNNING" and job.attempt <= job.max_retries:
                probe_cmd = (
                    f"ERR_FILE=$(ls -t {shlex.quote(job.run_dir)}/*{shlex.quote(job.job_id)}*.err "
                    f"{shlex.quote(job.run_dir)}/compss-*.err 2>/dev/null | head -n 1); "
                    f"RT_FILE=$(ls -t {shlex.quote(job.run_dir)}/.COMPSs/*/runtime.log 2>/dev/null | head -n 1); "
                    "echo '===ERR==='; [ -n \"$ERR_FILE\" ] && grep -E 'InitNodeException|START_CMD_ERROR|UnresolvedAddressException' \"$ERR_FILE\" 2>/dev/null | head -n 10 || true; "
                    "echo '===RT==='; [ -n \"$RT_FILE\" ] && grep -E 'UnresolvedAddressException|RemoteAddress:.*<unresolved>' \"$RT_FILE\" 2>/dev/null | head -n 10 || true"
                )
                _, probe_out, _ = run_remote_command(client, probe_cmd, timeout=12)
                err_snip, rt_snip = "", ""
                if "===ERR===" in probe_out and "===RT===" in probe_out:
                    _, rest = probe_out.split("===ERR===", 1)
                    err_snip, rt_snip = rest.split("===RT===", 1)
                is_fail, faulty, fail_reason = _detect_node_failure(
                    slurm_state=slurm_state,
                    err_text=err_snip,
                    runtime_log=rt_snip,
                    nodelist=nodelist,
                )
                if is_fail:
                    client.close()
                    retry_res = _attempt_failover_retry(job, faulty, fail_reason)
                    if retry_res is not None:
                        return retry_res

            progress_data = None
            live_log = ""
            if job.kind == "contingency_batch":
                _, prog_out, _ = run_remote_command(
                    client,
                    f"cat {shlex.quote(job.run_dir + '/progress.json')} 2>/dev/null || true",
                    timeout=10,
                )
                if prog_out.strip():
                    try:
                        progress_data = json.loads(prog_out)
                    except Exception:
                        progress_data = None
            elif job.kind == "simulation" and slurm_state == "RUNNING":
                _, log_tail, _ = run_remote_command(
                    client,
                    (
                        f"OUT_FILE=$(ls -t {shlex.quote(job.run_dir)}/*{shlex.quote(job.job_id)}*.out "
                        f"{shlex.quote(job.run_dir)}/sbatch-*.out {shlex.quote(job.run_dir)}/compss-*.out 2>/dev/null | head -n 1); "
                        f"ERR_FILE=$(ls -t {shlex.quote(job.run_dir)}/*{shlex.quote(job.job_id)}*.err "
                        f"{shlex.quote(job.run_dir)}/sbatch-*.err {shlex.quote(job.run_dir)}/compss-*.err 2>/dev/null | head -n 1); "
                        f"STAT=$(sstat -n -P -j {shlex.quote(job.job_id)}.batch --format=MaxRSS,AveCPU 2>/dev/null | head -n 1 || true); "
                        f"echo \"[Slurm #{job.job_id} | node={nodelist or '?'} | elapsed={elapsed or '?'} | MaxRSS/AveCPU=${{STAT:-collecting}}]\"; "
                        "[ -n \"$OUT_FILE\" ] && [ -s \"$OUT_FILE\" ] && tail -n 35 \"$OUT_FILE\" 2>/dev/null || echo '(waiting for stdout flush...)'; "
                        "[ -n \"$ERR_FILE\" ] && [ -s \"$ERR_FILE\" ] && { echo '--- stderr ---'; tail -n 15 \"$ERR_FILE\" 2>/dev/null; } || true"
                    ),
                    timeout=10,
                )
                live_log = log_tail.strip()

            return {
                "status": "running",
                "slurm_state": slurm_state,
                "job_id": job.job_id,
                "elapsed": elapsed,
                "nodes": nodes,
                "nodelist": nodelist,
                "reason": reason,
                "retry_reason": job.last_retry_reason,
                "attempt": job.attempt,
                "excluded_nodes": get_excluded_nodes(job.host),
                "progress": progress_data,
                "live_log": live_log,
                "grid": job.grid_filename,
                "info": job.label,
            }

        # 2. Job left squeue -> inspect sacct and logs
        _, sa_out, _ = run_remote_command(
            client,
            f"sacct -n -P -X -j {shlex.quote(job.job_id)} -o 'State,ExitCode,NodeList' 2>/dev/null | head -n 1 || true",
            timeout=15,
        )
        sa_line = sa_out.strip()
        slurm_state = "COMPLETED"
        exit_code = 0
        nodelist = ""
        if sa_line and "|" in sa_line:
            sa_parts = sa_line.split("|")
            slurm_state = sa_parts[0].strip().split()[0].upper()
            ec_raw = sa_parts[1] if len(sa_parts) > 1 else "0:0"
            nodelist = sa_parts[2].strip() if len(sa_parts) > 2 else ""
            if slurm_state in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "STAGE_OUT"):
                return {
                    "status": "running",
                    "slurm_state": slurm_state,
                    "job_id": job.job_id,
                    "elapsed": "",
                    "nodes": str(job.num_nodes),
                    "nodelist": nodelist,
                    "reason": "",
                    "retry_reason": job.last_retry_reason,
                    "attempt": job.attempt,
                    "excluded_nodes": get_excluded_nodes(job.host),
                    "grid": job.grid_filename,
                    "info": job.label,
                }
            try:
                exit_code = int(ec_raw.strip().split(":")[0])
            except ValueError:
                exit_code = 0 if slurm_state == "COMPLETED" else 1

        # Read remote stdout / stderr / runtime logs
        log_cmd = (
            f"OUT_FILE=$(ls -t {shlex.quote(job.run_dir)}/*{shlex.quote(job.job_id)}*.out "
            f"{shlex.quote(job.run_dir)}/compss-*.out {shlex.quote(job.run_dir)}/sbatch-*.out 2>/dev/null | head -n 1); "
            f"ERR_FILE=$(ls -t {shlex.quote(job.run_dir)}/*{shlex.quote(job.job_id)}*.err "
            f"{shlex.quote(job.run_dir)}/compss-*.err {shlex.quote(job.run_dir)}/sbatch-*.err 2>/dev/null | head -n 1); "
            f"RT_FILE=$(ls -t {shlex.quote(job.run_dir)}/.COMPSs/*/runtime.log 2>/dev/null | head -n 1); "
            "echo '===STDOUT==='; [ -n \"$OUT_FILE\" ] && tail -n 120 \"$OUT_FILE\" 2>/dev/null || true; "
            "echo '===STDERR==='; [ -n \"$ERR_FILE\" ] && tail -n 120 \"$ERR_FILE\" 2>/dev/null || true; "
            "echo '===RT==='; [ -n \"$RT_FILE\" ] && grep -E 'UnresolvedAddressException|RemoteAddress:.*<unresolved>|InitNodeException' \"$RT_FILE\" 2>/dev/null | head -n 10 || true"
        )
        _, log_out, _ = run_remote_command(client, log_cmd, timeout=20)
        stdout_txt, stderr_txt, rt_txt = "", "", ""
        if "===STDOUT===" in log_out and "===STDERR===" in log_out:
            _, rest = log_out.split("===STDOUT===", 1)
            stdout_txt, rest2 = rest.split("===STDERR===", 1)
            if "===RT===" in rest2:
                stderr_txt, rt_txt = rest2.split("===RT===", 1)
            else:
                stderr_txt = rest2
            stdout_txt = stdout_txt.strip()
            stderr_txt = stderr_txt.strip()
            rt_txt = rt_txt.strip()

        succeeded = slurm_state == "COMPLETED" and exit_code == 0

        # Post-failure failover retry if a node/master crashed before our RUNNING probe caught it
        if not succeeded and job.attempt <= job.max_retries:
            is_fail, faulty, fail_reason = _detect_node_failure(
                slurm_state=slurm_state,
                err_text=stderr_txt,
                runtime_log=rt_txt,
                nodelist=nodelist,
            )
            if is_fail:
                client.close()
                retry_res = _attempt_failover_retry(job, faulty, fail_reason)
                if retry_res is not None:
                    return retry_res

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
            for m in re.finditer(r"\{.*\}", stdout_txt, re.DOTALL):
                try:
                    cand = json.loads(m.group(0))
                    if isinstance(cand, dict) and ("grid_name" in cand or "contingencies" in cand or "status" in cand):
                        parsed_data = cand
                        break
                except Exception:
                    continue

        if job.kind == "simulation" and succeeded and local_precomputed_dir is not None:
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
            "attempt": job.attempt,
            "retry_reason": job.last_retry_reason,
            "excluded_nodes": get_excluded_nodes(job.host),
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


def recommend_single_node_cores(
    grid_path: Path,
    available_nodes: list[dict[str, Any]],
    user_cores: int = 4,
    max_cores_cap: int = 30,
) -> int:
    """Choose recommended CPU cores (4..30) for single-node Run Analysis based on grid size and cluster availability."""
    try:
        size_mb = grid_path.stat().st_size / (1024.0 * 1024.0)
    except OSError:
        size_mb = 0.0

    if size_mb < 5.0:
        desired = max(4, user_cores)
    elif size_mb < 35.0:
        desired = max(8, user_cores)
    else:
        desired = max(16, user_cores)
    desired = min(desired, max_cores_cap)

    idle_caps = [
        int(n.get("cpus_idle", 0))
        for n in available_nodes
        if n.get("available") and int(n.get("cpus_idle", 0)) > 0
    ]
    if idle_caps:
        max_avail = max(idle_caps)
        return max(1, min(desired, max_avail, max_cores_cap))
    return max(1, min(desired, max_cores_cap))


def submit_sbatch_job(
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
    partition: str = "all",
    cores_per_node: int = 4,
    ram_gb: int = 12,
    exec_time_min: int = 10080,
    result_json_name: Optional[str] = None,
    selected_nodes: Optional[list[str]] = None,
    excluded_nodes: Optional[list[str]] = None,
    auto_scale_cores: bool = True,
    notify_email: str = "",
) -> tuple[RemoteJob, dict[str, Any]]:
    """Submit a fast single-node job directly via Slurm sbatch (no COMPSs JVM/NIO overhead)."""
    env_info = ensure_remote_env(
        host=host,
        port=port,
        username=username,
        project_root=project_root,
        grid_filename=grid_filename,
    )
    merged_excluded = sorted(set(get_excluded_nodes(host)) | set(excluded_nodes or []))
    excl_set = set(merged_excluded)
    clean_selected = [
        n.strip() for n in (selected_nodes or [])
        if n and n.strip() and n.strip() not in excl_set
    ]

    chosen_cores = max(1, min(int(cores_per_node), 30))
    safe_ram_mb = max(2048, int(ram_gb) * 1024)
    ram_note = None
    try:
        info = inspect_cluster(
            host=host,
            port=port,
            username=username,
            partition=partition,
            requested_cores=chosen_cores,
            requested_ram_gb=ram_gb,
        )
        safe_ram_mb = info["summary"]["effective_ram_mb"]
        ram_note = info["summary"]["ram_adjustment_note"]
        eligible_nodes = [n for n in info["nodes"] if n["name"] not in excl_set]
        if len(clean_selected) == 1:
            # User explicitly picked a single node (e.g. psi): use all idle CPUs and allocatable RAM minus 2 GB headroom
            target_node = next((n for n in eligible_nodes if n["name"] == clean_selected[0]), None)
            if target_node is not None:
                chosen_cores = max(1, int(target_node.get("cpus_idle") or target_node.get("cpus_total") or chosen_cores))
                node_mem = int(target_node.get("memory_mb") or safe_ram_mb)
                safe_ram_mb = max(2048, (node_mem // 1024) * 1024)
                ram_note = f"Full-node mode on {clean_selected[0]}: using {chosen_cores} cores and {safe_ram_mb // 1024} GB RAM."
        else:
            if clean_selected:
                sel_set = set(clean_selected)
                eligible_nodes = [n for n in eligible_nodes if n["name"] in sel_set] or eligible_nodes
            if auto_scale_cores:
                grid_path = project_root / "Grids_and_profiles" / "grids" / grid_filename
                chosen_cores = recommend_single_node_cores(
                    grid_path=grid_path,
                    available_nodes=eligible_nodes,
                    user_cores=chosen_cores,
                    max_cores_cap=30,
                )
    except Exception:
        pass

    remote_base = env_info["remote_base"]
    remote_venv = env_info["remote_venv"]
    remote_app = env_info["remote_app"]
    stamp = f"{kind}_{int(time.time())}_sbatch"
    run_dir = f"{remote_base}/runs/{stamp}"
    remote_script = f"{remote_app}/src/TensyGridEngine/{script_rel_path}"
    result_json_remote = f"{run_dir}/{result_json_name}" if result_json_name else None

    full_args = list(script_args)
    if result_json_remote:
        full_args.extend(["--output-json", result_json_remote])

    python_bin = f"{remote_venv}/bin/python3"
    py_path = f"{remote_app}/src:{remote_app}/src/TensyGridEngine"
    quoted_args = " ".join(shlex.quote(a) for a in full_args)
    # Do not set #SBATCH --time so Slurm uses the partition's default (infinite on Multivac)
    job_name = f"tg-{kind[:6]}"

    nodelist_line = f"#SBATCH --nodelist={clean_selected[0]}\n" if len(clean_selected) == 1 else ""
    exclude_line = f"#SBATCH --exclude={','.join(merged_excluded)}\n" if merged_excluded else ""
    clean_email = (notify_email or "").strip()
    mail_lines = (
        f"#SBATCH --mail-type=END,FAIL\n#SBATCH --mail-user={clean_email}\n"
        if clean_email else ""
    )

    sbatch_script = (
        "#!/bin/bash\n"
        f"#SBATCH --job-name={job_name}\n"
        f"#SBATCH --partition={partition}\n"
        "#SBATCH --nodes=1\n"
        "#SBATCH --ntasks=1\n"
        f"#SBATCH --cpus-per-task={int(chosen_cores)}\n"
        f"#SBATCH --mem={int(safe_ram_mb)}M\n"
        f"#SBATCH --output={run_dir}/sbatch-%j.out\n"
        f"#SBATCH --error={run_dir}/sbatch-%j.err\n"
        f"{nodelist_line}"
        f"{exclude_line}"
        f"{mail_lines}"
        "\n"
        f"cd {shlex.quote(run_dir)}\n"
        f"export PYTHONPATH={shlex.quote(py_path)}\n"
        f"export TENSYGRID_PROJECT_ROOT={shlex.quote(remote_app)}\n"
        "export TENSYGRID_USE_COMPSS=0\n"
        "export PYTHONUNBUFFERED=1\n"
        "export MPLBACKEND=Agg\n"
        "export QT_QPA_PLATFORM=offscreen\n"
        f"export OMP_NUM_THREADS={int(chosen_cores)}\n"
        f"export OPENBLAS_NUM_THREADS={int(chosen_cores)}\n"
        f"exec {shlex.quote(python_bin)} -u {shlex.quote(remote_script)} {quoted_args}\n"
    )
    sbatch_path = f"{run_dir}/run.sbatch"

    client = open_ssh_client(host=host, port=port, username=username, timeout=15)
    try:
        run_remote_command(client, f"mkdir -p {shlex.quote(run_dir)}", timeout=15)
        sftp = client.open_sftp()
        try:
            with sftp.file(sbatch_path, "w") as f:
                f.write(sbatch_script)
        finally:
            sftp.close()
        rc, out, err = run_remote_command(client, f"sbatch {shlex.quote(sbatch_path)}", timeout=30)
        combined = f"{out}\n{err}".strip()
        if rc != 0:
            raise RuntimeError(f"sbatch failed (rc={rc}):\n{combined[-1500:]}")
        job_id = _parse_slurm_job_id(combined)
        if not job_id:
            raise RuntimeError(f"Could not parse Slurm Job ID from sbatch:\n{combined[-1000:]}")
        _write_remote_job_meta(client, run_dir, {
            "job_id": job_id,
            "kind": kind,
            "engine": "sbatch",
            "grid_filename": grid_filename,
            "study_type": study_type,
            "label": label,
            "num_nodes": 1,
            "cores_per_node": int(chosen_cores),
            "node_memory_mb": int(safe_ram_mb),
            "result_json_name": result_json_name,
            "started_at": time.time(),
        })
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
        num_nodes=1,
        cores_per_node=chosen_cores,
        node_memory_mb=safe_ram_mb,
        result_json_remote=result_json_remote,
        study_type=study_type,
        grid_filename=grid_filename,
        script_rel_path=script_rel_path,
        script_args=list(script_args),
        project_root=project_root,
        max_machines=1,
        ram_gb=ram_gb,
        exec_time_min=exec_time_min,
        result_json_name=result_json_name,
        selected_nodes=clean_selected[:1],
        excluded_nodes=merged_excluded,
        attempt=1,
        max_retries=1,
    )
    meta = {
        "job_id": job_id,
        "engine": "sbatch",
        "num_nodes": 1,
        "cores_per_node": chosen_cores,
        "node_memory_mb": safe_ram_mb,
        "ram_adjustment_note": ram_note,
        "venv_installed": env_info["venv_installed"],
        "code_synced": env_info["code_synced"],
        "run_dir": run_dir,
    }
    return job, meta


def prioritize_remote_contingency(job: RemoteJob, element_id: str) -> list[str]:
    """Append an element_id to $RUN_DIR/priority.json on the cluster so the master dispatches it next."""
    prio_path = f"{job.run_dir}/priority.json"
    client = open_ssh_client(host=job.host, port=job.port, username=job.username, timeout=10)
    try:
        _, cur_txt, _ = run_remote_command(client, f"cat {shlex.quote(prio_path)} 2>/dev/null || echo '[]'", timeout=10)
        try:
            items = json.loads(cur_txt)
            if not isinstance(items, list):
                items = []
        except Exception:
            items = []
        if element_id not in items:
            items.insert(0, element_id)
        tmp_path = f"{prio_path}.tmp"
        sftp = client.open_sftp()
        try:
            with sftp.file(tmp_path, "w") as f:
                f.write(json.dumps(items))
        finally:
            sftp.close()
        run_remote_command(client, f"mv -f {shlex.quote(tmp_path)} {shlex.quote(prio_path)}", timeout=10)
        return items
    finally:
        try:
            client.close()
        except Exception:
            pass


def read_remote_partial_contingency(job: RemoteJob, element_id: str) -> Optional[dict[str, Any]]:
    """Read a completed individual contingency detail JSON from $RUN_DIR/partial/<element_id>.json."""
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "", element_id)
    partial_path = f"{job.run_dir}/partial/{safe_id}.json"
    client = open_ssh_client(host=job.host, port=job.port, username=job.username, timeout=10)
    try:
        _, out, _ = run_remote_command(client, f"cat {shlex.quote(partial_path)} 2>/dev/null || true", timeout=15)
        if not out.strip():
            return None
        return json.loads(out)
    except Exception:
        return None
    finally:
        try:
            client.close()
        except Exception:
            pass


def _write_remote_job_meta(client: Any, run_dir: str, meta: dict[str, Any]) -> None:
    """Persist job_meta.json inside run_dir so runs can be resumed or downloaded in future sessions."""
    try:
        sftp = client.open_sftp()
        try:
            with sftp.file(f"{run_dir}/job_meta.json", "w") as f:
                f.write(json.dumps(meta))
        finally:
            sftp.close()
    except Exception:
        pass


def list_remote_runs(
    host: str,
    port: int,
    username: str,
    local_precomputed_dir: Optional[Path] = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """List recent runs stored in ~/tensygrid_compss/runs/ with live Slurm status and artifacts."""
    client = open_ssh_client(host=host, port=port, username=username, timeout=12)
    try:
        py_probe = (
            "import glob, json, os, re, subprocess\n"
            f"base = os.path.expanduser('~/{REMOTE_BASE_DIR_NAME}/runs')\n"
            "if not os.path.isdir(base):\n"
            "    print('[]'); raise SystemExit(0)\n"
            "active = {}\n"
            "try:\n"
            "    out = subprocess.check_output(['squeue', '-h', '-u', os.environ.get('USER', ''), '-o', '%i|%T|%M|%D'], text=True, stderr=subprocess.DEVNULL)\n"
            "    for line in out.splitlines():\n"
            "        p = line.strip().split('|')\n"
            "        if len(p) >= 2: active[p[0]] = p[1]\n"
            "except Exception: pass\n"
            f"entries = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))], key=lambda d: os.path.getmtime(os.path.join(base, d)), reverse=True)[:{int(limit)}]\n"
            "rows = []\n"
            "for d in entries:\n"
            "    p = os.path.join(base, d)\n"
            "    meta = {}\n"
            "    mp = os.path.join(p, 'job_meta.json')\n"
            "    if os.path.isfile(mp):\n"
            "        try: meta = json.load(open(mp))\n"
            "        except Exception: meta = {}\n"
            "    tg = sorted(glob.glob(os.path.join(p, 'precomputed_builds', '*.tensygrid')), key=os.path.getmtime, reverse=True)\n"
            "    bj = os.path.join(p, 'batch_n1_result.json')\n"
            "    pj = os.path.join(p, 'progress.json')\n"
            "    job_id = str(meta.get('job_id') or '')\n"
            "    if not job_id:\n"
            "        for lf in glob.glob(os.path.join(p, '*.out')):\n"
            "            m = re.search(r'(?:compss|sbatch)-(\\d+)\\.out$', lf)\n"
            "            if m: job_id = m.group(1); break\n"
            "    kind = meta.get('kind') or ('contingency_batch' if (os.path.isfile(bj) or os.path.isfile(pj) or d.startswith('contingency_batch')) else ('contingency' if d.startswith('contingency') else 'simulation'))\n"
            "    state = active.get(job_id, '')\n"
            "    if not state:\n"
            "        if tg or os.path.isfile(bj): state = 'COMPLETED'\n"
            "        elif os.path.isfile(pj): state = 'PARTIAL'\n"
            "        else: state = 'FINISHED'\n"
            "    grid = meta.get('grid_filename') or ''\n"
            "    study = meta.get('study_type') or ''\n"
            "    if not grid and os.path.isfile(pj):\n"
            "        try:\n"
            "            pd = json.load(open(pj)); grid = pd.get('grid_name', ''); study = pd.get('study', '')\n"
            "        except Exception: pass\n"
            "    if not grid and tg: grid = os.path.basename(tg[0])\n"
            "    rows.append({\n"
            "        'run_id': d,\n"
            "        'run_dir': p,\n"
            "        'job_id': job_id,\n"
            "        'kind': kind,\n"
            "        'engine': meta.get('engine', 'compss'),\n"
            "        'grid_filename': grid,\n"
            "        'study_type': study or 'RMS',\n"
            "        'slurm_state': state,\n"
            "        'tensygrid_path': tg[0] if tg else None,\n"
            "        'tensygrid_name': os.path.basename(tg[0]) if tg else None,\n"
            "        'has_batch_json': os.path.isfile(bj) or os.path.isfile(pj),\n"
            "        'modified': os.path.getmtime(p),\n"
            "        'num_nodes': meta.get('num_nodes', 1),\n"
            "        'cores_per_node': meta.get('cores_per_node', 4),\n"
            "    })\n"
            "print(json.dumps(rows))\n"
        )
        rc, out, err = run_remote_command(client, f"python3 -c {shlex.quote(py_probe)}", timeout=20)
        if rc != 0 or not out.strip():
            raise RuntimeError(f"Failed to list remote runs: {err.strip() or out.strip()}")
        rows = json.loads(out)
        for r in rows:
            tg_name = r.get("tensygrid_name")
            r["already_downloaded"] = bool(
                tg_name and local_precomputed_dir is not None and (local_precomputed_dir / tg_name).exists()
            )
        return rows
    finally:
        try:
            client.close()
        except Exception:
            pass


def download_remote_run_result(
    host: str,
    port: int,
    username: str,
    run_id: str,
    local_precomputed_dir: Path,
) -> dict[str, Any]:
    """Download a simulation .tensygrid or load an N-1 batch JSON from ~/tensygrid_compss/runs/<run_id>."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError("Invalid run_id")
    client = open_ssh_client(host=host, port=port, username=username, timeout=15)
    try:
        rc, home_out, _ = run_remote_command(client, "printf '%s' \"$HOME\"", timeout=10)
        if rc != 0 or not home_out.strip():
            raise RuntimeError("Could not resolve remote $HOME")
        remote_home = home_out.strip()
        run_dir = f"{remote_home}/{REMOTE_BASE_DIR_NAME}/runs/{run_id}"
        remote_app = f"{remote_home}/{REMOTE_BASE_DIR_NAME}/app"

        # Check for simulation .tensygrid first
        _, tg_out, _ = run_remote_command(
            client,
            f"ls -t {shlex.quote(run_dir + '/precomputed_builds')}/*.tensygrid 2>/dev/null | head -n 1 || true",
            timeout=10,
        )
        tg_remote = tg_out.strip()
        if tg_remote:
            local_precomputed_dir.mkdir(parents=True, exist_ok=True)
            fname = Path(tg_remote).name
            local_dest = local_precomputed_dir / fname
            sftp = client.open_sftp()
            try:
                sftp.get(tg_remote, str(local_dest))
            finally:
                sftp.close()
            return {"kind": "simulation", "filename": fname, "run_id": run_id}

        # Otherwise check for N-1 batch JSON (batch_n1_result.json or progress.json)
        _, json_out, _ = run_remote_command(
            client,
            f"cat {shlex.quote(run_dir + '/batch_n1_result.json')} 2>/dev/null || cat {shlex.quote(run_dir + '/progress.json')} 2>/dev/null || true",
            timeout=20,
        )
        if json_out.strip():
            data = json.loads(json_out)
            job_stub = RemoteJob(
                job_id="",
                kind="contingency_batch",
                host=host,
                port=port,
                username=username,
                partition="all",
                run_dir=run_dir,
                remote_app=remote_app,
                label=f"Loaded {run_id}",
                num_nodes=1,
                cores_per_node=4,
                node_memory_mb=12288,
                grid_filename=data.get("grid_name", ""),
                study_type=data.get("study", "RMS"),
            )
            return {"kind": "contingency_batch", "data": data, "run_id": run_id, "job": job_stub}

        raise FileNotFoundError(f"No downloadable result found in {run_id}")
    finally:
        try:
            client.close()
        except Exception:
            pass


def build_resume_job(
    host: str,
    port: int,
    username: str,
    run_id: str,
) -> RemoteJob:
    """Reconstruct a RemoteJob from ~/tensygrid_compss/runs/<run_id>/job_meta.json to resume polling."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError("Invalid run_id")
    client = open_ssh_client(host=host, port=port, username=username, timeout=12)
    try:
        rc, home_out, _ = run_remote_command(client, "printf '%s' \"$HOME\"", timeout=10)
        if rc != 0 or not home_out.strip():
            raise RuntimeError("Could not resolve remote $HOME")
        remote_home = home_out.strip()
        run_dir = f"{remote_home}/{REMOTE_BASE_DIR_NAME}/runs/{run_id}"
        remote_app = f"{remote_home}/{REMOTE_BASE_DIR_NAME}/app"
        _, meta_txt, _ = run_remote_command(client, f"cat {shlex.quote(run_dir + '/job_meta.json')} 2>/dev/null || echo '{{}}'", timeout=10)
        meta = json.loads(meta_txt or "{}")
        job_id = str(meta.get("job_id") or "")
        if not job_id:
            raise ValueError(f"No Slurm job_id recorded in {run_id}")
        res_name = meta.get("result_json_name")
        return RemoteJob(
            job_id=job_id,
            kind=meta.get("kind", "simulation"),
            host=host,
            port=port,
            username=username,
            partition="all",
            run_dir=run_dir,
            remote_app=remote_app,
            label=meta.get("label", run_id),
            num_nodes=int(meta.get("num_nodes", 1)),
            cores_per_node=int(meta.get("cores_per_node", 4)),
            node_memory_mb=int(meta.get("node_memory_mb", 12288)),
            result_json_remote=f"{run_dir}/{res_name}" if res_name else None,
            study_type=meta.get("study_type", "RMS"),
            grid_filename=meta.get("grid_filename", ""),
        )
    finally:
        try:
            client.close()
        except Exception:
            pass


def delete_remote_run(host: str, port: int, username: str, run_id: str) -> dict[str, Any]:
    """Delete a run directory under ~/tensygrid_compss/runs/<run_id> (cancelling its Slurm job if still active)."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError("Invalid run_id")
    client = open_ssh_client(host=host, port=port, username=username, timeout=12)
    try:
        rc, home_out, _ = run_remote_command(client, "printf '%s' \"$HOME\"", timeout=10)
        if rc != 0 or not home_out.strip():
            raise RuntimeError("Could not resolve remote $HOME")
        run_dir = f"{home_out.strip()}/{REMOTE_BASE_DIR_NAME}/runs/{run_id}"
        # Cancel job if job_meta.json has an active job_id
        _, meta_txt, _ = run_remote_command(client, f"cat {shlex.quote(run_dir + '/job_meta.json')} 2>/dev/null || echo '{{}}'", timeout=10)
        try:
            jid = str(json.loads(meta_txt or "{}").get("job_id") or "")
            if jid.isdigit():
                run_remote_command(client, f"scancel {jid} 2>/dev/null || true", timeout=10)
        except Exception:
            pass
        rc, _, err = run_remote_command(client, f"rm -rf {shlex.quote(run_dir)}", timeout=20)
        if rc != 0:
            raise RuntimeError(f"Failed to delete remote run: {err.strip()}")
        return {"status": "deleted", "run_id": run_id}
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
    exec_time_min: int = 10080,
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
