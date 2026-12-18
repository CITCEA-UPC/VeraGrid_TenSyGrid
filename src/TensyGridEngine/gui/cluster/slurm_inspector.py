"""Slurm cluster inspection helpers (available nodes, CPUs, memory, user jobs)."""

from __future__ import annotations

import shlex
from typing import Any

from .ssh_manager import open_ssh_client, run_remote_command


def _normalize_state(raw_state: str) -> str:
    s = raw_state.strip().lower().rstrip("*~#")
    if s.startswith("idle"):
        return "idle"
    if s.startswith("mix"):
        return "mix"
    if s.startswith("alloc") or s.startswith("comp"):
        return "alloc"
    if "drain" in s or "down" in s or "fail" in s or "maint" in s:
        return "down"
    return s or "unknown"


def compute_safe_node_memory_mb(
    requested_ram_gb: int,
    nodes: list[dict[str, Any]],
) -> tuple[int, str | None]:
    """Return a Slurm-safe --node_memory value in MB and an optional explanation.

    On Multivac's ``dops`` partition, the 20 ``dops-b*`` compute nodes report
    ``30855`` MB (~30.1 GiB) to Slurm. Requesting ``32768`` MB (32 GiB) would
    exclude all ``dops-b*`` nodes. When the requested RAM is slightly above the
    actual Slurm-reported memory of available nodes, clamp cleanly to a safe
    value (e.g. 30000 MB).
    """
    requested_mb = max(2048, int(requested_ram_gb) * 1024)
    # COMPSs 4.0.0 launch_compss computes (node_memory / 1024 - 4) when node_memory != DEFAULT_NODE_MEMORY (2048).
    # Values between 2049 and 5119 MB produce Size <= 0 in resources.xml. Snap <=4 GB to 2048 MB or >=5120 MB.
    if 2048 < requested_mb < 5120:
        requested_mb = 5120
    if not nodes:
        # Multivac dops-b* safe default when requesting 32 GB without live probe
        if requested_ram_gb == 32:
            return 30000, "Ajustat automàticament de 32 GB a 30.000 MB per compatibilitat amb nodes dops-b* (30.855 MB reals a Slurm)."
        return requested_mb, None

    valid_mems = [n["memory_mb"] for n in nodes if n.get("memory_mb", 0) > 0 and n.get("state") != "down"]
    if not valid_mems:
        return requested_mb, None

    # Check if there are nodes with memory within 10% below requested_mb (e.g., 30855 vs 32768)
    exact_fit = [m for m in valid_mems if m >= requested_mb]
    near_fit = [m for m in valid_mems if int(requested_mb * 0.90) <= m < requested_mb]

    if near_fit and len(near_fit) > len(exact_fit):
        safe_mb = (min(near_fit) // 1000) * 1000  # e.g., 30855 -> 30000
        return safe_mb, (
            f"Ajustat automàticament de {requested_ram_gb} GB ({requested_mb} MB) a {safe_mb} MB "
            f"per encaixar amb la memòria real de Slurm dels nodes ({min(near_fit)} MB)."
        )

    return requested_mb, None


def inspect_cluster(
    host: str,
    port: int,
    username: str,
    partition: str = "dops",
    requested_cores: int = 4,
    requested_ram_gb: int = 16,
) -> dict[str, Any]:
    """Query Slurm via SSH to retrieve live node availability and user jobs."""
    client = open_ssh_client(host=host, port=port, username=username, timeout=12)
    try:
        part_flag = f"-p {shlex.quote(partition)}" if partition else ""
        cmd = (
            "echo '===PARTITIONS==='; "
            "sinfo -h -o '%P' 2>/dev/null | sed 's/\\*//g' | sort -u; "
            "echo '===NODES==='; "
            f"sinfo -h -N {part_flag} -o '%N|%P|%t|%c|%m|%C' 2>/dev/null; "
            "echo '===JOBS==='; "
            f"squeue -h -u {shlex.quote(username)} -o '%i|%j|%T|%D|%M|%R' 2>/dev/null"
        )
        rc, out, err = run_remote_command(client, cmd, timeout=20)
        if rc != 0 and "===NODES===" not in out:
            raise RuntimeError(f"Error consultant Slurm: {err.strip() or out.strip()}")

        section = None
        partitions: list[str] = []
        raw_nodes: dict[str, dict[str, Any]] = {}
        user_jobs: list[dict[str, Any]] = []

        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            if line == "===PARTITIONS===":
                section = "partitions"
                continue
            if line == "===NODES===":
                section = "nodes"
                continue
            if line == "===JOBS===":
                section = "jobs"
                continue

            if section == "partitions":
                if line not in partitions:
                    partitions.append(line)
            elif section == "nodes":
                parts = line.split("|")
                if len(parts) < 6:
                    continue
                name, part, raw_state, cpus_str, mem_str, cpu_aiot = parts[:6]
                state = _normalize_state(raw_state)
                try:
                    cpus_total = int(cpus_str.rstrip("+"))
                except ValueError:
                    cpus_total = 0
                try:
                    memory_mb = int(mem_str.rstrip("+"))
                except ValueError:
                    memory_mb = 0
                aiot = cpu_aiot.split("/")
                try:
                    cpus_alloc = int(aiot[0])
                    cpus_idle = int(aiot[1])
                except (IndexError, ValueError):
                    cpus_alloc = 0 if state == "idle" else cpus_total
                    cpus_idle = cpus_total if state == "idle" else 0

                # Deduplicate if node appears in multiple partitions
                if name not in raw_nodes:
                    raw_nodes[name] = {
                        "name": name,
                        "partition": part.rstrip("*"),
                        "state": state,
                        "raw_state": raw_state,
                        "cpus_total": cpus_total,
                        "cpus_alloc": cpus_alloc,
                        "cpus_idle": cpus_idle,
                        "memory_mb": memory_mb,
                        "memory_gb": round(memory_mb / 1024.0, 1),
                    }
            elif section == "jobs":
                parts = line.split("|")
                if len(parts) >= 6:
                    user_jobs.append({
                        "job_id": parts[0],
                        "name": parts[1],
                        "state": parts[2],
                        "nodes": parts[3],
                        "time": parts[4],
                        "reason_or_nodelist": parts[5],
                    })

        nodes = sorted(raw_nodes.values(), key=lambda n: n["name"])
        safe_ram_mb, ram_note = compute_safe_node_memory_mb(requested_ram_gb, nodes)

        for n in nodes:
            n["available"] = n["state"] in ("idle", "mix") and n["cpus_idle"] > 0
            n["fits_request"] = (
                n["state"] in ("idle", "mix")
                and n["cpus_idle"] >= int(requested_cores)
                and n["memory_mb"] >= safe_ram_mb
            )

        idle_nodes = sum(1 for n in nodes if n["state"] == "idle")
        mix_nodes = sum(1 for n in nodes if n["state"] == "mix")
        alloc_nodes = sum(1 for n in nodes if n["state"] == "alloc")
        down_nodes = sum(1 for n in nodes if n["state"] == "down")
        available_nodes = sum(1 for n in nodes if n["available"])
        matching_nodes = sum(1 for n in nodes if n["fits_request"])
        total_idle_cpus = sum(n["cpus_idle"] for n in nodes if n["state"] in ("idle", "mix"))

        return {
            "host": host,
            "port": port,
            "username": username,
            "partition": partition,
            "partitions": partitions,
            "summary": {
                "total_nodes": len(nodes),
                "idle_nodes": idle_nodes,
                "mix_nodes": mix_nodes,
                "alloc_nodes": alloc_nodes,
                "down_nodes": down_nodes,
                "available_nodes": available_nodes,
                "matching_nodes": matching_nodes,
                "total_idle_cpus": total_idle_cpus,
                "requested_cores": int(requested_cores),
                "requested_ram_gb": int(requested_ram_gb),
                "effective_ram_mb": safe_ram_mb,
                "ram_adjustment_note": ram_note,
            },
            "nodes": nodes,
            "user_jobs": user_jobs,
        }
    finally:
        try:
            client.close()
        except Exception:
            pass
