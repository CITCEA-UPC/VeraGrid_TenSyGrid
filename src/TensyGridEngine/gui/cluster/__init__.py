"""Cluster integration package for running TenSyGridEngine on Slurm with COMPSs."""

from .ssh_manager import (
    ClusterConnectionConfig,
    check_ssh_status,
    get_or_create_local_key,
    open_ssh_client,
    run_remote_command,
    setup_ssh_key,
)
from .slurm_inspector import inspect_cluster, compute_safe_node_memory_mb
from .remote_env import check_remote_env, ensure_remote_env
from .compss_runner import (
    RemoteJob,
    cancel_compss_job,
    generate_gos_xml,
    poll_compss_job,
    submit_compss_job,
)

__all__ = [
    "ClusterConnectionConfig",
    "check_ssh_status",
    "get_or_create_local_key",
    "open_ssh_client",
    "run_remote_command",
    "setup_ssh_key",
    "inspect_cluster",
    "compute_safe_node_memory_mb",
    "check_remote_env",
    "ensure_remote_env",
    "RemoteJob",
    "submit_compss_job",
    "poll_compss_job",
    "cancel_compss_job",
    "generate_gos_xml",
]
