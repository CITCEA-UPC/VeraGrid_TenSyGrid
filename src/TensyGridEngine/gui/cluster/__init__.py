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
    build_resume_job,
    cancel_compss_job,
    clear_excluded_nodes,
    delete_remote_run,
    download_remote_run_result,
    generate_gos_xml,
    get_excluded_nodes,
    list_remote_runs,
    mark_excluded_nodes,
    poll_compss_job,
    prioritize_remote_contingency,
    read_remote_partial_contingency,
    submit_compss_job,
    submit_sbatch_job,
    submit_slurm_array_batch,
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
    "submit_sbatch_job",
    "submit_slurm_array_batch",
    "poll_compss_job",
    "cancel_compss_job",
    "generate_gos_xml",
    "get_excluded_nodes",
    "mark_excluded_nodes",
    "clear_excluded_nodes",
    "prioritize_remote_contingency",
    "read_remote_partial_contingency",
    "list_remote_runs",
    "download_remote_run_result",
    "build_resume_job",
    "delete_remote_run",
]
