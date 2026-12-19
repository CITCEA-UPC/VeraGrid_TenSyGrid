import asyncio
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from cluster import (
    RemoteJob,
    build_resume_job,
    cancel_compss_job,
    check_remote_env,
    check_ssh_status,
    clear_excluded_nodes,
    delete_remote_run,
    download_remote_run_result,
    ensure_remote_env,
    generate_gos_xml,
    get_excluded_nodes,
    get_or_create_local_key,
    inspect_cluster,
    list_remote_runs,
    poll_compss_job,
    prioritize_remote_contingency,
    read_remote_partial_contingency,
    setup_ssh_key,
    submit_compss_job,
    submit_sbatch_job,
    submit_slurm_array_batch,
)

app = FastAPI(title="TenSyGrid Stability Monitor")
app.mount("/resources", StaticFiles(directory=Path(__file__).parent / "resources"), name="resources")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TENSYGRID_DIR = Path(__file__).resolve().parents[1]
GRIDS_DIR = PROJECT_ROOT / "Grids_and_profiles" / "grids"
PRECOMPUTED_DIR = TENSYGRID_DIR / "precomputed_builds"
SCRIPT_PATH = TENSYGRID_DIR / "small_signal_analysis_main.py"
EMT_SCRIPT_PATH = TENSYGRID_DIR / "small_signal_analysis_main_emt.py"
CONTINGENCY_SCRIPT_PATH = TENSYGRID_DIR / "run_contingency.py"
CONTINGENCY_BATCH_SCRIPT_PATH = TENSYGRID_DIR / "run_contingency_batch_compss.py"
CONTINGENCY_ARRAY_WORKER_PATH = TENSYGRID_DIR / "run_contingency_array_worker.py"

EMT_STUDY_TYPES = ("EMT", "EMT_FAST")
STUDY_TYPES = ("RMS",) + EMT_STUDY_TYPES


def _find_venv_python() -> Path:
    """Find the venv Python executable, searching several candidate locations.

    Handles Windows (Scripts/python.exe) and Unix (bin/python3 or bin/python),
    and tolerates the venv being one directory above or below PROJECT_ROOT.
    Falls back to the current interpreter if nothing is found.
    """
    # Candidate venv root directories (the repo root, one level up, one level down)
    search_roots = [
        PROJECT_ROOT,
        PROJECT_ROOT.parent,
        PROJECT_ROOT / "venv",   # venv directly as a subfolder named venv
        PROJECT_ROOT / ".venv",  # .venv directly as a subfolder named .venv
    ]
    # Also add every direct child dir of PROJECT_ROOT named *venv* or *.venv*
    try:
        for child in PROJECT_ROOT.iterdir():
            if child.is_dir() and "venv" in child.name.lower():
                search_roots.append(child)
    except Exception:
        pass

    # Relative paths inside a venv root that point to the interpreter
    candidates_rel = [
        Path("venv") / "Scripts" / "python.exe",   # Windows
        Path("venv") / "bin" / "python3",           # Linux / macOS
        Path("venv") / "bin" / "python",            # fallback
        Path("Scripts") / "python.exe",             # if root IS the venv
        Path("bin") / "python3",
        Path("bin") / "python",
    ]

    for root in search_roots:
        for rel in candidates_rel:
            candidate = root / rel
            if candidate.exists():
                return candidate

    # Last resort: use the interpreter that is running this script
    return Path(sys.executable)


VENV_PYTHON = _find_venv_python()

_running_process: Optional[subprocess.Popen] = None
_running_remote_job: Optional[RemoteJob] = None
_running_remote_jobs: dict[str, RemoteJob] = {}
_local_grid: Optional[str] = None
_local_study: Optional[str] = None
_remote_grid: Optional[str] = None
_remote_study: Optional[str] = None
_running_logs: Optional[tuple[Path, Path]] = None
_run_queue: list[dict] = []

_contingency_process: Optional[subprocess.Popen] = None
_contingency_remote_job: Optional[RemoteJob] = None
_contingency_info: Optional[str] = None
_contingency_logs: Optional[tuple[Path, Path]] = None

_batch_process: Optional[subprocess.Popen] = None
_batch_local_procs: list[subprocess.Popen] = []
_batch_remote_job: Optional[RemoteJob] = None
_batch_info: Optional[str] = None
_batch_logs: Optional[tuple[Path, Path]] = None
_batch_local_dir: Optional[Path] = None
_last_batch_remote_job: Optional[RemoteJob] = None
_last_batch_local_dir: Optional[Path] = None


class ClusterConfigPayload(BaseModel):
    host: str = "iocex.upc.edu"
    port: int = 1022
    username: str = ""
    partition: str = "all"
    max_machines: int = 5
    cores_per_node: int = 4
    ram_per_core_gb: int = 3
    ram_gb: int = 12
    exec_time_min: int = 1440
    notify_email: str = ""
    selected_nodes: list[str] = []


class PrioritizeRequest(BaseModel):
    element_id: str


class ClusterRunActionRequest(BaseModel):
    host: str = "iocex.upc.edu"
    port: int = 1022
    username: str
    run_id: str


class SSHSetupRequest(BaseModel):
    host: str = "iocex.upc.edu"
    port: int = 1022
    username: str
    password: str


class RunRequest(BaseModel):
    grid_filename: str
    study_type: str = "RMS"
    execution_mode: str = "local"
    cluster: Optional[ClusterConfigPayload] = None


class RunBatchModesRequest(BaseModel):
    grid_filename: str
    study_types: list[str] = ["RMS", "EMT", "EMT_FAST"]
    execution_mode: str = "local"
    cluster: Optional[ClusterConfigPayload] = None


class ContingencyRequest(BaseModel):
    grid_filename: str
    contingency_type: str
    contingency_element: str
    study_type: str = "RMS"
    execution_mode: str = "local"
    cluster: Optional[ClusterConfigPayload] = None


class BatchContingencyRequest(BaseModel):
    grid_filename: str
    study_type: str = "RMS"
    types: list[str] = ["generator", "line", "transformer"]
    execution_mode: str = "local"
    cluster: Optional[ClusterConfigPayload] = None
    resume_previous: bool = False
    max_parallel: int = 12
    cores_per_task: int = 1
    ram_per_task_gb: int = 3


def _new_log_paths(prefix: str) -> tuple[Path, Path]:
    """Create a pair of temporary log files for a child process.

    Child output must never go through an unread ``subprocess.PIPE``: if the
    process writes more than the OS pipe buffer, it blocks before finishing and
    the parent waits for it forever. Temporary files avoid that deadlock.
    """
    log_dir = Path(tempfile.gettempdir()) / "tensygrid_dashboard"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{os.getpid()}_{time.time_ns()}"
    return (
        log_dir / f"{prefix}_{stamp}_stdout.log",
        log_dir / f"{prefix}_{stamp}_stderr.log",
    )


def _read_log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _read_process_logs(logs: Optional[tuple[Path, Path]]) -> tuple[str, str]:
    if logs is None:
        return "", ""
    stdout = _read_log(logs[0])
    stderr = _read_log(logs[1])
    _remove_logs(logs)
    return stdout, stderr


def _remove_logs(logs: Optional[tuple[Path, Path]]) -> None:
    if logs is None:
        return
    for path in logs:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _spawn_logged(command: list[str],
                  prefix: str,
                  cwd: Path,
                  env: Optional[dict[str, str]] = None) -> tuple[subprocess.Popen, tuple[Path, Path]]:
    """Start a child process with unbuffered output redirected to temporary files."""
    logs = _new_log_paths(prefix)
    child_env = dict(os.environ if env is None else env)
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    with open(logs[0], "w", encoding="utf-8") as stdout_file, \
            open(logs[1], "w", encoding="utf-8") as stderr_file:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=child_env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
        )
    return process, logs


def _infer_study_type(data: dict, filename: str) -> str:
    """Read the study type, falling back to the result filename for old files."""
    study = data.get("study")
    if study:
        return str(study).upper()

    stem = Path(filename).stem
    if "_emt_fast_" in stem:
        return "EMT_FAST"
    if "_emt_" in stem:
        return "EMT"
    return "RMS"


# Continuous-exponent tolerance (1/s) used to flag a structural zero eigenvalue
# (Floquet multiplier mu = 1) in older result files.
ZERO_EIGENVALUE_TOLERANCE = 1.0e-6


def _assess_result(data: dict, study: str) -> dict:
    """Normalise margin, stability status and zero-eigenvalue metadata.

    New EMT results already carry ``status``, ``margin_definition`` and
    ``has_zero_eigenvalue``. This helper keeps older files (dimensionless
    ``rho - 1`` margin, no status) coherent with the dominant eigenvalue and
    makes sure a zero eigenvalue always forces the MARGINAL status.
    """
    is_emt = study in EMT_STUDY_TYPES
    eigen_pairs = [
        (float(ev.get("re", 0.0)), float(ev.get("im", 0.0)))
        for ev in (data.get("eigenvalues") or [])
        if isinstance(ev, dict)
    ]

    # A single near-zero exponent (unit Floquet multiplier) is the structural
    # periodicity mode that every periodic orbit carries. Only additional zero
    # eigenvalues make the equilibrium non-hyperbolic.
    n_zero = data.get("n_zero_eigenvalues")
    if n_zero is None:
        if is_emt and eigen_pairs:
            n_zero = sum(
                1 for re_, im_ in eigen_pairs
                if abs(complex(re_, im_)) <= ZERO_EIGENVALUE_TOLERANCE
            )
        elif is_emt and data.get("has_zero_eigenvalue"):
            n_zero = 1
        else:
            n_zero = 0
    has_zero = bool(is_emt and int(n_zero) > 1)

    # Ignore the single structural mode when deriving the margin and status.
    stability_pairs = eigen_pairs
    if is_emt and int(n_zero) == 1:
        stability_pairs = [
            (re_, im_) for re_, im_ in eigen_pairs
            if abs(complex(re_, im_)) > ZERO_EIGENVALUE_TOLERANCE
        ]

    margin = data.get("margin")
    margin_definition = data.get("margin_definition")

    # Legacy EMT files stored the dimensionless rho - 1. Recompute the margin
    # as the dominant continuous eigenvalue (1/s), matching the eigen plot and
    # the unstable threshold axis.
    if is_emt and stability_pairs and margin_definition != "max_real_part":
        margin = max(re_ for re_, _ in stability_pairs)
        margin_definition = "max_real_part"

    if margin is not None:
        margin = float(margin)
        if not math.isfinite(margin):
            margin = None

    stable = data.get("stable")
    if stable is None and stability_pairs:
        if is_emt and data.get("unstable_threshold") is not None:
            stable = max(re_ for re_, _ in stability_pairs) <= float(data["unstable_threshold"])
        else:
            stable = max(re_ for re_, _ in stability_pairs) <= 0.0

    warnings = list(data.get("warnings") or [])
    if is_emt and has_zero and not warnings:
        warnings.append(
            "Zero eigenvalue detected (Floquet multiplier |mu| ≈ 1). The "
            "equilibrium is non-hyperbolic, so the Hartman-Grobman theorem may "
            "not apply and the linear stability assessment is indeterminate."
        )
    elif is_emt and not has_zero:
        # Older files warned about the structural mode; do not surface it.
        warnings = [w for w in warnings if not re.search(r"zero|hartman", w, re.IGNORECASE)]

    status = data.get("status")
    if is_emt and has_zero:
        status = "MARGINAL"
    elif is_emt and status == "MARGINAL":
        # Older files forced MARGINAL for the single structural zero.
        status = "STABLE" if stable else "UNSTABLE"
    elif status not in ("STABLE", "MARGINAL", "UNSTABLE"):
        if stable:
            status = "STABLE"
        elif margin is not None and margin < 0.001:
            status = "MARGINAL"
        else:
            status = "UNSTABLE"

    return {
        "stable": bool(stable) if stable is not None else False,
        "status": status,
        "margin": margin,
        "margin_definition": margin_definition,
        "has_zero_eigenvalue": bool(has_zero),
        "warnings": warnings,
    }


def get_available_grids() -> list[dict]:
    grids = []
    if not GRIDS_DIR.exists():
        return grids
    
    for f in sorted(GRIDS_DIR.iterdir()):
        if f.suffix in ('.gridcal', '.veragrid'):
            grids.append({
                'filename': f.name,
                'name': f.name,
                'size_kb': round(f.stat().st_size / 1024, 1),
            })
    return grids


_PRECOMPUTED_CACHE: dict[str, tuple[float, dict]] = {}


def get_precomputed_results() -> list[dict]:
    results = []
    if not PRECOMPUTED_DIR.exists():
        return results

    seen: set[str] = set()
    for f in sorted(PRECOMPUTED_DIR.iterdir()):
        if f.suffix == '.tensygrid':
            seen.add(f.name)
            try:
                mtime = f.stat().st_mtime
                cached = _PRECOMPUTED_CACHE.get(f.name)
                if cached is not None and cached[0] == mtime:
                    results.append(cached[1])
                    continue
                with open(f, 'rb') as fp:
                    data = pickle.load(fp)
                study = _infer_study_type(data, f.name)
                assessment = _assess_result(data, study)
                entry = {
                    'filename': f.name,
                    'grid_name': data.get('grid_name', f.stem),
                    'study': study,
                    'build_type': data.get('build_type'),
                    'solver': data.get('solver'),
                    'stable': assessment['stable'],
                    'status': assessment['status'],
                    'has_zero_eigenvalue': assessment['has_zero_eigenvalue'],
                    'margin': assessment['margin'],
                    'margin_definition': assessment['margin_definition'],
                    'n_eigenvalues': data.get('n_eigenvalues', 0),
                    'modified': mtime,
                    'elapsed_seconds': data.get('elapsed_seconds'),
                }
                _PRECOMPUTED_CACHE[f.name] = (mtime, entry)
                results.append(entry)
            except Exception as e:
                results.append({
                    'filename': f.name,
                    'grid_name': f.stem,
                    'study': 'RMS',
                    'error': str(e),
                    'modified': f.stat().st_mtime,
                })
    for stale in list(_PRECOMPUTED_CACHE.keys()):
        if stale not in seen:
            _PRECOMPUTED_CACHE.pop(stale, None)
    results.sort(key=lambda r: r.get('modified', 0.0), reverse=True)
    return results


def load_result(filename: str) -> dict:
    filepath = PRECOMPUTED_DIR / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Result file not found")
    
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        study = _infer_study_type(data, filename)
        assessment = _assess_result(data, study)
        result = {
            'grid_name': data.get('grid_name', 'Unknown'),
            'study': study,
            'build_type': data.get('build_type'),
            'solver': data.get('solver'),
            'stable': assessment['stable'],
            'status': assessment['status'],
            'margin': assessment['margin'],
            'margin_definition': assessment['margin_definition'],
            'unstable_threshold': data.get('unstable_threshold'),
            'period': data.get('period'),
            'rho': data.get('rho'),
            'dominant_eigenvalue': data.get('dominant_eigenvalue'),
            'has_zero_eigenvalue': assessment['has_zero_eigenvalue'],
            'zero_eigenvalues': data.get('zero_eigenvalues', []),
            'warnings': assessment['warnings'],
            'n_eigenvalues': data.get('n_eigenvalues', 0),
            'n_state_vars': data.get('n_state_vars', 0),
            'eigenvalues': data.get('eigenvalues', []),
            'critical_modes': data.get('critical_modes', []),
            'bus_voltages': data.get('bus_voltages', []),
            'grid_info': data.get('grid_info', {}),
            'matches': data.get('matches', 0),
            'op_hash': data.get('op_hash', ''),
            'timestamp': filepath.stat().st_mtime,
            'elapsed_seconds': data.get('elapsed_seconds'),
        }

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading result: {str(e)}")


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/grids")
async def list_grids():
    return get_available_grids()


@app.get("/api/results")
async def list_results():
    return get_precomputed_results()


@app.get("/api/results/{filename}")
async def get_result(filename: str):
    return load_result(filename)


@app.post("/api/cluster/ssh/status")
async def cluster_ssh_status(cfg: ClusterConfigPayload):
    return await asyncio.to_thread(check_ssh_status, cfg.host, cfg.port, cfg.username)


@app.post("/api/cluster/ssh/setup")
async def cluster_ssh_setup(req: SSHSetupRequest):
    try:
        return await asyncio.to_thread(setup_ssh_key, req.host, req.port, req.username, req.password)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/cluster/ssh/public-key")
async def cluster_ssh_public_key():
    priv_path, pub_key = await asyncio.to_thread(get_or_create_local_key)
    return {"key_path": str(priv_path), "public_key": pub_key}


@app.post("/api/cluster/nodes")
async def cluster_nodes(cfg: ClusterConfigPayload):
    if not cfg.username:
        raise HTTPException(status_code=400, detail="Cluster username is required.")
    try:
        info = await asyncio.to_thread(
            inspect_cluster,
            cfg.host,
            cfg.port,
            cfg.username,
            cfg.partition,
            cfg.cores_per_node,
            cfg.ram_gb,
        )
        info["excluded_nodes"] = get_excluded_nodes(cfg.host)
        return info
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/cluster/excluded/clear")
async def cluster_clear_excluded(cfg: ClusterConfigPayload):
    return {"excluded_nodes": clear_excluded_nodes(cfg.host)}


@app.post("/api/cluster/runs")
async def cluster_list_runs(cfg: ClusterConfigPayload):
    if not cfg.username:
        raise HTTPException(status_code=400, detail="Cluster username is required.")
    try:
        return await asyncio.to_thread(
            list_remote_runs,
            cfg.host,
            cfg.port,
            cfg.username,
            PRECOMPUTED_DIR,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/cluster/runs/load")
async def cluster_load_run(req: ClusterRunActionRequest):
    global _last_batch_remote_job, _last_batch_local_dir
    try:
        res = await asyncio.to_thread(
            download_remote_run_result,
            req.host,
            req.port,
            req.username,
            req.run_id,
            PRECOMPUTED_DIR,
        )
        if res["kind"] == "contingency_batch":
            _last_batch_remote_job = res.pop("job", None)
            _last_batch_local_dir = None
        return res
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cluster/runs/resume")
async def cluster_resume_run(req: ClusterRunActionRequest):
    global _running_remote_job, _remote_grid, _remote_study, _batch_remote_job, _last_batch_remote_job, _batch_info
    try:
        job = await asyncio.to_thread(
            build_resume_job,
            req.host,
            req.port,
            req.username,
            req.run_id,
        )
        if job.kind in ("contingency_batch", "contingency_array"):
            _batch_remote_job = job
            _last_batch_remote_job = job
            _batch_info = job.label
        else:
            _running_remote_jobs[job.job_id] = job
            _running_remote_job = job
            _remote_grid = job.grid_filename
            _remote_study = job.study_type
        return {
            "status": "resumed",
            "kind": job.kind,
            "job_id": job.job_id,
            "grid": job.grid_filename,
            "study": job.study_type,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cluster/runs/delete")
async def cluster_delete_run(req: ClusterRunActionRequest):
    try:
        return await asyncio.to_thread(
            delete_remote_run,
            req.host,
            req.port,
            req.username,
            req.run_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cluster/env/status")
async def cluster_env_status(cfg: ClusterConfigPayload):
    if not cfg.username:
        raise HTTPException(status_code=400, detail="Cluster username is required.")
    try:
        return await asyncio.to_thread(check_remote_env, cfg.host, cfg.port, cfg.username)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/cluster/env/bootstrap")
async def cluster_env_bootstrap(cfg: ClusterConfigPayload):
    if not cfg.username:
        raise HTTPException(status_code=400, detail="Cluster username is required.")
    try:
        return await asyncio.to_thread(
            ensure_remote_env,
            cfg.host,
            cfg.port,
            cfg.username,
            PROJECT_ROOT,
            None,
            False,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cluster/gos-xml")
async def cluster_gos_xml(cfg: ClusterConfigPayload):
    if not cfg.username:
        raise HTTPException(status_code=400, detail="Cluster username is required.")
    safe_ram_mb = 30000 if cfg.ram_gb == 32 else max(1024, cfg.ram_gb * 1024)
    return generate_gos_xml(
        host=cfg.host,
        port=cfg.port,
        username=cfg.username,
        num_nodes=cfg.max_machines,
        cores_per_node=cfg.cores_per_node,
        ram_mb=safe_ram_mb,
        exec_time_min=cfg.exec_time_min,
    )


async def _start_single_run(request: RunRequest) -> dict:
    global _running_process, _running_remote_job, _local_grid, _local_study, _remote_grid, _remote_study, _running_logs

    clean_grid_name = Path(request.grid_filename).name
    grid_path = GRIDS_DIR / clean_grid_name
    if not grid_path.exists() and not clean_grid_name.endswith(".veragrid"):
        alt = GRIDS_DIR / f"{clean_grid_name}.veragrid"
        if alt.exists():
            clean_grid_name = alt.name
            grid_path = alt
    if not grid_path.exists():
        raise HTTPException(status_code=404, detail=f"Grid file not found: {request.grid_filename}")
    request.grid_filename = clean_grid_name

    study_type = request.study_type.upper()
    if study_type not in STUDY_TYPES:
        raise HTTPException(status_code=400, detail=f"Unknown study type: {request.study_type}")

    if study_type in EMT_STUDY_TYPES:
        script_path = EMT_SCRIPT_PATH
        extra_args = ["--fast"] if study_type == "EMT_FAST" else []
    else:
        script_path = SCRIPT_PATH
        extra_args = []

    if request.execution_mode == "cluster":
        if request.cluster is None or not request.cluster.username:
            raise HTTPException(status_code=400, detail="Cluster username must be configured before running.")
        cfg = request.cluster
        try:
            job, meta = await asyncio.to_thread(
                submit_sbatch_job,
                kind="simulation",
                script_rel_path=script_path.name,
                script_args=[request.grid_filename, *extra_args],
                label=f"{request.grid_filename} ({study_type})",
                grid_filename=request.grid_filename,
                study_type=study_type,
                project_root=PROJECT_ROOT,
                host=cfg.host,
                port=cfg.port,
                username=cfg.username,
                partition=cfg.partition,
                cores_per_node=cfg.cores_per_node,
                ram_gb=cfg.ram_gb,
                exec_time_min=cfg.exec_time_min,
                selected_nodes=cfg.selected_nodes,
                auto_scale_cores=True,
                notify_email=cfg.notify_email,
            )
            _running_remote_jobs[job.job_id] = job
            _running_remote_job = job
            _remote_grid = request.grid_filename
            _remote_study = study_type
            return {
                "status": "started",
                "mode": "cluster",
                "grid": request.grid_filename,
                "study": study_type,
                "queue_length": len(_run_queue),
                **meta,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    _local_grid = request.grid_filename
    _local_study = study_type
    _remove_logs(_running_logs)
    _running_process, _running_logs = _spawn_logged(
        [str(VENV_PYTHON), str(script_path), request.grid_filename, *extra_args],
        prefix="simulation",
        cwd=TENSYGRID_DIR,
    )

    return {
        "status": "started",
        "mode": "local",
        "grid": request.grid_filename,
        "study": study_type,
        "pid": _running_process.pid,
        "queue_length": len(_run_queue),
    }


def _queue_summary() -> list[dict]:
    return [
        {
            "grid_filename": item["request"].grid_filename,
            "study_type": item["request"].study_type,
            "execution_mode": item["request"].execution_mode,
        }
        for item in _run_queue
    ]


async def _start_next_queued_if_any() -> Optional[dict]:
    if not _run_queue:
        return None
    next_item = _run_queue.pop(0)
    try:
        return await _start_single_run(next_item["request"])
    except Exception:
        return None


@app.post("/api/run")
async def run_simulation(request: RunRequest):
    # Cluster runs submit independently to Slurm and never block or get blocked by local runs.
    if request.execution_mode == "cluster":
        return await _start_single_run(request)

    local_busy = _running_process is not None and _running_process.poll() is None
    if local_busy:
        grid_path = GRIDS_DIR / request.grid_filename
        if not grid_path.exists():
            raise HTTPException(status_code=404, detail="Grid file not found")
        study_type = request.study_type.upper()
        if study_type not in STUDY_TYPES:
            raise HTTPException(status_code=400, detail=f"Unknown study type: {request.study_type}")
        req_copy = RunRequest(
            grid_filename=request.grid_filename,
            study_type=study_type,
            execution_mode="local",
            cluster=None,
        )
        _run_queue.append({"request": req_copy})
        return {
            "status": "queued",
            "mode": "local",
            "grid": request.grid_filename,
            "study": study_type,
            "queue_length": len(_run_queue),
            "queue": _queue_summary(),
        }
    return await _start_single_run(request)


@app.post("/api/run-all-modes")
async def run_all_modes(request: RunBatchModesRequest):
    global _running_remote_job, _remote_grid, _remote_study
    clean_grid_name = Path(request.grid_filename).name
    grid_path = GRIDS_DIR / clean_grid_name
    if not grid_path.exists() and not clean_grid_name.endswith(".veragrid"):
        alt = GRIDS_DIR / f"{clean_grid_name}.veragrid"
        if alt.exists():
            clean_grid_name = alt.name
            grid_path = alt
    if not grid_path.exists():
        raise HTTPException(status_code=404, detail=f"Grid file not found: {request.grid_filename}")
    request.grid_filename = clean_grid_name
    valid_studies = [s.upper() for s in request.study_types if s.upper() in STUDY_TYPES]
    if not valid_studies:
        raise HTTPException(status_code=400, detail="No valid study types provided")

    # In cluster mode, submit all studies directly to Slurm so Slurm runs/queues them independently!
    if request.execution_mode == "cluster":
        if request.cluster is None or not request.cluster.username:
            raise HTTPException(status_code=400, detail="Cluster username must be configured before running.")
        cfg = request.cluster
        submitted = []
        for idx, st in enumerate(valid_studies):
            script_path = EMT_SCRIPT_PATH if st in EMT_STUDY_TYPES else SCRIPT_PATH
            extra_args = ["--fast"] if st == "EMT_FAST" else []
            job, meta = await asyncio.to_thread(
                submit_sbatch_job,
                kind="simulation",
                script_rel_path=script_path.name,
                script_args=[request.grid_filename, *extra_args],
                label=f"{request.grid_filename} ({st})",
                grid_filename=request.grid_filename,
                study_type=st,
                project_root=PROJECT_ROOT,
                host=cfg.host,
                port=cfg.port,
                username=cfg.username,
                partition=cfg.partition,
                cores_per_node=cfg.cores_per_node,
                ram_gb=cfg.ram_gb,
                exec_time_min=cfg.exec_time_min,
                selected_nodes=cfg.selected_nodes,
                auto_scale_cores=True,
                notify_email=cfg.notify_email,
            )
            submitted.append({"study": st, "job_id": job.job_id, **meta})
            _running_remote_jobs[job.job_id] = job
            if idx == 0:
                _running_remote_job = job
                _remote_grid = request.grid_filename
                _remote_study = st
        return {
            "status": "started",
            "mode": "cluster",
            "grid": request.grid_filename,
            "submitted": submitted,
        }

    # Local mode: start first immediately if local slot is idle, queue the rest
    first_res = None
    for st in valid_studies:
        r = RunRequest(
            grid_filename=request.grid_filename,
            study_type=st,
            execution_mode="local",
            cluster=None,
        )
        res = await run_simulation(r)
        if first_res is None:
            first_res = res
    return {
        "status": "started",
        "mode": "local",
        "grid": request.grid_filename,
        "studies": valid_studies,
        "queue_length": len(_run_queue),
        "queue": _queue_summary(),
        "first": first_res,
    }


@app.post("/api/queue/clear")
async def clear_run_queue():
    _run_queue.clear()
    return {"status": "cleared", "queue_length": 0, "queue": []}


@app.get("/api/status")
async def get_status():
    global _running_process, _running_remote_job, _local_grid, _local_study, _remote_grid, _remote_study, _running_logs

    # 1. Poll ALL active Cluster simulation jobs independently (so All-modes
    #    and concurrent submissions are all polled, auto-downloaded, and cancellable)
    cluster_state: dict = {"status": "idle", "mode": "cluster", "grid": None, "study": None, "jobs": [], "active_count": 0}
    if _running_remote_jobs:
        polled_jobs: list[dict] = []
        primary_running: Optional[dict] = None
        last_finished: Optional[dict] = None
        for jid, job in list(_running_remote_jobs.items()):
            try:
                res = await asyncio.to_thread(poll_compss_job, job, PRECOMPUTED_DIR)
                res["mode"] = "cluster"
                res["grid"] = res.get("grid") or job.grid_filename
                res["study"] = job.study_type
                res["job_id"] = res.get("job_id") or job.job_id
                new_job = res.pop("new_job", None)
                if new_job is not None:
                    _running_remote_jobs.pop(jid, None)
                    _running_remote_jobs[new_job.job_id] = new_job
                    if _running_remote_job is job:
                        _running_remote_job = new_job
                elif res["status"] in ("completed", "failed"):
                    _running_remote_jobs.pop(jid, None)
                    last_finished = res
                else:
                    if primary_running is None:
                        primary_running = res
                polled_jobs.append(res)
            except Exception as exc:
                err_res = {
                    "status": "running",
                    "mode": "cluster",
                    "grid": job.grid_filename,
                    "study": job.study_type,
                    "job_id": job.job_id,
                    "slurm_state": f"SSH retry: {exc}",
                }
                if primary_running is None:
                    primary_running = err_res
                polled_jobs.append(err_res)

        if _running_remote_jobs:
            first_active = next(iter(_running_remote_jobs.values()))
            _running_remote_job = first_active
            _remote_grid = first_active.grid_filename
            _remote_study = first_active.study_type
        else:
            _running_remote_job = None
            _remote_grid = None
            _remote_study = None

        chosen = primary_running or last_finished or cluster_state
        cluster_state = {
            **chosen,
            "jobs": polled_jobs,
            "active_count": len(_running_remote_jobs),
        }

    # 2. Poll Local slot independently
    local_state: dict = {"status": "idle", "mode": "local", "grid": None, "study": None}
    if _running_process is None:
        if _run_queue:
            started = await _start_next_queued_if_any()
            if started is not None:
                local_state = {
                    "status": "running",
                    "mode": "local",
                    "grid": _local_grid,
                    "study": _local_study,
                }
    else:
        poll = _running_process.poll()
        if poll is None:
            live_log = ""
            if _running_logs is not None:
                out_txt = _read_log(_running_logs[0])
                err_txt = _read_log(_running_logs[1])
                combined = (out_txt + ("\n" + err_txt if err_txt.strip() else "")).strip()
                live_log = "\n".join(combined.splitlines()[-35:]) if combined else ""
            local_state = {
                "status": "running",
                "mode": "local",
                "grid": _local_grid,
                "study": _local_study,
                "pid": _running_process.pid,
                "live_log": live_log,
            }
        else:
            stdout, stderr = _read_process_logs(_running_logs)
            _running_logs = None
            local_state = {
                "status": "completed" if poll == 0 else "failed",
                "mode": "local",
                "grid": _local_grid,
                "study": _local_study,
                "returncode": poll,
                "stdout": stdout[-2000:] if stdout else "",
                "stderr": stderr[-2000:] if stderr else "",
            }
            _running_process = None
            _local_grid = None
            _local_study = None
            next_started = await _start_next_queued_if_any()
            if next_started is not None:
                local_state["next_started"] = next_started

    # Backward-compatible top-level summary
    primary = local_state if local_state["status"] != "idle" else cluster_state
    return {
        **primary,
        "local": local_state,
        "cluster": cluster_state,
        "queue": _queue_summary(),
    }


@app.post("/api/cancel")
async def cancel_simulation(mode: Optional[str] = None):
    global _running_process, _running_remote_job, _local_grid, _local_study, _remote_grid, _remote_study, _running_logs

    cancelled = []
    if mode in (None, "cluster") and _running_remote_jobs:
        jobs_to_cancel = list(_running_remote_jobs.values())
        _running_remote_jobs.clear()
        _running_remote_job = None
        _remote_grid = None
        _remote_study = None
        for job in jobs_to_cancel:
            await asyncio.to_thread(cancel_compss_job, job)
            cancelled.append({"mode": "cluster", "grid": job.grid_filename, "study": job.study_type, "job_id": job.job_id})

    if mode in (None, "local") and _running_process is not None and _running_process.poll() is None:
        _running_process.terminate()
        try:
            _running_process.wait(timeout=5)
        except Exception:
            _running_process.kill()
        grid = _local_grid
        _running_process = None
        _local_grid = None
        _local_study = None
        _remove_logs(_running_logs)
        _running_logs = None
        cancelled.append({"mode": "local", "grid": grid})

    if not cancelled:
        raise HTTPException(status_code=404, detail="No simulation running")

    return {"status": "cancelled", "cancelled": cancelled, **cancelled[0]}


@app.post("/api/cancel-contingency")
async def cancel_contingency():
    global _contingency_process, _contingency_remote_job, _contingency_info, _contingency_logs

    if _contingency_remote_job is not None:
        job = _contingency_remote_job
        info = _contingency_info
        _contingency_remote_job = None
        _contingency_info = None
        await asyncio.to_thread(cancel_compss_job, job)
        return {"status": "cancelled", "mode": "cluster", "info": info, "job_id": job.job_id}

    if _contingency_process is None or _contingency_process.poll() is not None:
        raise HTTPException(status_code=404, detail="No contingency running")

    _contingency_process.terminate()
    try:
        _contingency_process.wait(timeout=5)
    except Exception:
        _contingency_process.kill()

    info = _contingency_info
    _contingency_process = None
    _contingency_info = None
    _remove_logs(_contingency_logs)
    _contingency_logs = None
    return {"status": "cancelled", "mode": "local", "info": info}



@app.delete("/api/results/{filename}")
async def delete_result(filename: str):
    filepath = PRECOMPUTED_DIR / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Result file not found")
    
    filepath.unlink()
    return {"status": "deleted", "filename": filename}


@app.post("/api/run-contingency")
async def run_contingency(request: ContingencyRequest):
    global _contingency_process, _contingency_remote_job, _contingency_info, _contingency_logs

    if (_contingency_process is not None and _contingency_process.poll() is None) or _contingency_remote_job is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Contingency already running: {_contingency_info}"
        )

    clean_grid_name = Path(request.grid_filename).name
    grid_path = GRIDS_DIR / clean_grid_name
    if not grid_path.exists() and not clean_grid_name.endswith(".veragrid"):
        alt = GRIDS_DIR / f"{clean_grid_name}.veragrid"
        if alt.exists():
            clean_grid_name = alt.name
            grid_path = alt
    if not grid_path.exists():
        raise HTTPException(status_code=404, detail=f"Grid file not found: {request.grid_filename}")
    request.grid_filename = clean_grid_name

    study_type = request.study_type.upper()
    if study_type not in STUDY_TYPES:
        raise HTTPException(status_code=400, detail=f"Unknown study type: {request.study_type}")

    _contingency_info = f"{request.contingency_type}:{request.contingency_element} on {request.grid_filename}"

    if request.execution_mode == "cluster":
        if request.cluster is None or not request.cluster.username:
            _contingency_info = None
            raise HTTPException(status_code=400, detail="Cluster username must be configured before running.")
        cfg = request.cluster
        try:
            job, meta = await asyncio.to_thread(
                submit_sbatch_job,
                kind="contingency",
                script_rel_path=CONTINGENCY_SCRIPT_PATH.name,
                script_args=[
                    "--grid", request.grid_filename,
                    "--type", request.contingency_type,
                    "--element", request.contingency_element,
                    "--study", study_type,
                ],
                label=_contingency_info,
                grid_filename=request.grid_filename,
                study_type=study_type,
                project_root=PROJECT_ROOT,
                host=cfg.host,
                port=cfg.port,
                username=cfg.username,
                partition=cfg.partition,
                cores_per_node=cfg.cores_per_node,
                ram_gb=cfg.ram_gb,
                exec_time_min=cfg.exec_time_min,
                result_json_name="contingency_result.json",
                selected_nodes=cfg.selected_nodes[:1] if cfg.selected_nodes else [],
                auto_scale_cores=True,
                notify_email=cfg.notify_email,
            )
            _contingency_remote_job = job
            return {
                "status": "started",
                "mode": "cluster",
                "info": _contingency_info,
                **meta,
            }
        except Exception as exc:
            _contingency_info = None
            raise HTTPException(status_code=500, detail=str(exc))

    _remove_logs(_contingency_logs)
    _contingency_process, _contingency_logs = _spawn_logged(
        [
            str(VENV_PYTHON),
            str(CONTINGENCY_SCRIPT_PATH),
            "--grid", request.grid_filename,
            "--type", request.contingency_type,
            "--element", request.contingency_element,
            "--study", study_type,
        ],
        prefix="contingency",
        cwd=TENSYGRID_DIR,
    )

    return {
        "status": "started",
        "mode": "local",
        "info": _contingency_info,
        "pid": _contingency_process.pid,
    }


@app.get("/api/contingency-status")
async def get_contingency_status():
    global _contingency_process, _contingency_remote_job, _contingency_info, _contingency_logs

    if _contingency_remote_job is not None:
        try:
            res = await asyncio.to_thread(poll_compss_job, _contingency_remote_job, None)
        except Exception as exc:
            return {
                "status": "running",
                "mode": "cluster",
                "info": _contingency_info,
                "job_id": _contingency_remote_job.job_id,
                "slurm_state": f"SSH retry: {exc}",
            }
        res["mode"] = "cluster"
        new_job = res.pop("new_job", None)
        if new_job is not None:
            _contingency_remote_job = new_job
        elif res["status"] in ("completed", "failed"):
            _contingency_remote_job = None
            _contingency_info = None
        return res

    if _contingency_process is None:
        return {"status": "idle", "info": None}
    
    poll = _contingency_process.poll()
    
    if poll is None:
        return {
            "status": "running",
            "info": _contingency_info,
            "pid": _contingency_process.pid,
        }

    stdout, stderr = _read_process_logs(_contingency_logs)
    _contingency_logs = None

    if poll == 0:
        try:
            data = None
            combined = (stdout or "") + "\n" + (stderr or "")
            # Try greedy from end to find largest JSON object
            for m in re.finditer(r'\{.*\}', combined, re.DOTALL):
                try:
                    candidate = m.group(0)
                    data = json.loads(candidate)
                    if isinstance(data, dict) and ("grid_name" in data or "error" in data or "status" in data):
                        break
                except Exception:
                    data = None
                    continue
            if data is None:
                raise json.JSONDecodeError("No JSON found", "", 0)
            result = {
                "status": "completed",
                "info": _contingency_info,
                "returncode": poll,
                "data": data,
            }
        except json.JSONDecodeError:
            result = {
                "status": "failed",
                "info": _contingency_info,
                "returncode": poll,
                "stdout": stdout[-2000:] if stdout else "",
                "stderr": "Failed to parse results: " + stderr[-1000:] if stderr else "Failed to parse results",
            }
    else:
        result = {
            "status": "failed",
            "info": _contingency_info,
            "returncode": poll,
            "stdout": stdout[-2000:] if stdout else "",
            "stderr": stderr[-2000:] if stderr else "",
        }
    
    _contingency_process = None
    _contingency_info = None

    return result


def _aggregate_local_array_progress(local_dir: Path, workers_alive: bool) -> Optional[dict]:
    """Aggregate queue.json + partial/*.json + running/*.json + priority.json locally."""
    qfile = local_dir / "queue.json"
    if not qfile.exists():
        return None
    try:
        q = json.loads(qfile.read_text(encoding="utf-8"))
    except Exception:
        return None
    items = q.get("items", [])
    id_by_eid = {it["element_id"]: it.get("id") for it in items}
    prio: list[str] = []
    pfile = local_dir / "priority.json"
    if pfile.exists():
        try:
            prio = [str(x) for x in json.loads(pfile.read_text(encoding="utf-8"))]
        except Exception:
            prio = []

    done: list[dict] = []
    done_ids: set[str] = set()
    pdir = local_dir / "partial"
    if pdir.exists():
        for pf in pdir.glob("*.json"):
            try:
                d = json.loads(pf.read_text(encoding="utf-8"))
                eid = d.get("element_id")
                if not eid or eid in done_ids:
                    continue
                done_ids.add(eid)
                st = d.get("status", "STABLE")
                cid = id_by_eid.get(eid)
                if st == "ERROR":
                    done.append({
                        "id": cid, "contingency_type": d.get("contingency_type", ""),
                        "element_id": eid, "element_name": d.get("element_name", eid),
                        "status": "ERROR", "stable": False, "margin": None,
                        "worst_damping": None, "n_eigenvalues": 0,
                        "elapsed_seconds": d.get("elapsed_seconds"),
                        "worker": d.get("worker", "local"), "has_detail": False,
                        "error": d.get("error", "Error"),
                    })
                else:
                    cm = d.get("critical_modes") or []
                    wd = min((m["damping"] for m in cm if "damping" in m), default=None)
                    done.append({
                        "id": cid, "contingency_type": d.get("contingency_type", ""),
                        "element_id": eid, "element_name": d.get("element_name", eid),
                        "status": st, "stable": bool(d.get("stable", False)),
                        "margin": d.get("margin"), "worst_damping": wd,
                        "n_eigenvalues": d.get("n_eigenvalues", 0),
                        "elapsed_seconds": d.get("elapsed_seconds"),
                        "worker": d.get("worker", "local"), "has_detail": True, "error": None,
                    })
            except Exception:
                pass

    running: list[dict] = []
    running_ids: set[str] = set()
    rdir = local_dir / "running"
    if workers_alive and rdir.exists():
        for rf in rdir.glob("*.json"):
            try:
                rd = json.loads(rf.read_text(encoding="utf-8"))
                eid = rd.get("element_id")
                if eid and eid not in done_ids:
                    running_ids.add(eid)
                    running.append({
                        "id": rd.get("id", id_by_eid.get(eid)),
                        "contingency_type": rd.get("contingency_type", ""),
                        "element_id": eid, "element_name": rd.get("element_name", eid),
                        "worker": rd.get("worker", "local"),
                    })
            except Exception:
                pass

    sev = {"UNSTABLE": 0, "ERROR": 1, "MARGINAL": 2, "STABLE": 3}
    done.sort(key=lambda r: (sev.get(r["status"], 4), -(r["margin"] if r["margin"] is not None else -1e9)))
    prio_set = set(prio)
    queued = [it for it in items if it["element_id"] not in done_ids and it["element_id"] not in running_ids]
    queued.sort(key=lambda it: (0 if it["element_id"] in prio_set else 1))
    workers = sorted({r["worker"] for r in done if r.get("worker")} | {r["worker"] for r in running if r.get("worker")})

    return {
        "grid_name": q.get("grid_name", ""),
        "study": q.get("study", "RMS"),
        "compss_active": False,
        "total_contingencies": len(items),
        "completed_count": len(done),
        "running_count": len(running),
        "queued_count": len(queued),
        "unstable_count": sum(1 for r in done if r["status"] == "UNSTABLE"),
        "marginal_count": sum(1 for r in done if r["status"] == "MARGINAL"),
        "stable_count": sum(1 for r in done if r["status"] == "STABLE"),
        "error_count": sum(1 for r in done if r["status"] == "ERROR"),
        "workers_used": workers,
        "elapsed_seconds": round(float(q.get("prev_elapsed", 0.0)) + max(0.0, time.time() - float(q.get("t_start", time.time()))), 2),
        "contingencies": done,
        "running_items": running,
        "queued_items": queued,
        "priority_ids": [p for p in prio if any(it["element_id"] == p for it in queued)],
    }


@app.post("/api/run-contingency-batch")
async def run_contingency_batch(request: BatchContingencyRequest):
    global _batch_process, _batch_local_procs, _batch_remote_job, _batch_info, _batch_logs
    global _batch_local_dir, _last_batch_remote_job, _last_batch_local_dir

    local_alive = any(p.poll() is None for p in _batch_local_procs) or (_batch_process is not None and _batch_process.poll() is None)
    if local_alive or _batch_remote_job is not None:
        raise HTTPException(status_code=409, detail=f"Batch N-1 scan already running: {_batch_info}")

    clean_grid_name = Path(request.grid_filename).name
    grid_path = GRIDS_DIR / clean_grid_name
    if not grid_path.exists() and not clean_grid_name.endswith(".veragrid"):
        alt = GRIDS_DIR / f"{clean_grid_name}.veragrid"
        if alt.exists():
            clean_grid_name = alt.name
            grid_path = alt
    if not grid_path.exists():
        raise HTTPException(status_code=404, detail=f"Grid file not found: {request.grid_filename}")
    request.grid_filename = clean_grid_name

    study_type = request.study_type.upper()
    if study_type not in STUDY_TYPES:
        raise HTTPException(status_code=400, detail=f"Unknown study type: {request.study_type}")

    types_csv = ",".join(t.strip().lower() for t in request.types if t.strip()) or "generator,line,transformer"
    _batch_info = f"N-1 ({types_csv}) on {request.grid_filename}"

    if request.execution_mode == "cluster":
        if request.cluster is None or not request.cluster.username:
            _batch_info = None
            raise HTTPException(status_code=400, detail="Cluster username must be configured before running.")
        cfg = request.cluster
        n_nodes_req = len(cfg.selected_nodes) or cfg.max_machines
        worker_nodes = 1 if n_nodes_req == 1 else max(1, n_nodes_req - 1)
        window = max(4, min(128, worker_nodes * max(1, cfg.cores_per_node)))
        reuse_dir = (
            _last_batch_remote_job.run_dir
            if (request.resume_previous and _last_batch_remote_job is not None
                and _last_batch_remote_job.grid_filename == request.grid_filename
                and _last_batch_remote_job.study_type == study_type)
            else None
        )
        try:
            job, meta = await asyncio.to_thread(
                submit_slurm_array_batch,
                grid_filename=request.grid_filename,
                study_type=study_type,
                types_csv=types_csv,
                label=_batch_info,
                project_root=PROJECT_ROOT,
                host=cfg.host,
                port=cfg.port,
                username=cfg.username,
                partition=cfg.partition,
                max_parallel=request.max_parallel,
                cores_per_task=request.cores_per_task,
                ram_per_task_gb=request.ram_per_task_gb,
                selected_nodes=cfg.selected_nodes,
                notify_email=cfg.notify_email,
                reuse_run_dir=reuse_dir,
            )
            _batch_remote_job = job
            _last_batch_remote_job = job
            _batch_local_dir = None
            _last_batch_local_dir = None
            return {
                "status": "started",
                "mode": "cluster",
                "info": _batch_info,
                **meta,
            }
        except Exception as exc:
            _batch_info = None
            raise HTTPException(status_code=500, detail=str(exc))

    _remove_logs(_batch_logs)
    if request.resume_previous and _last_batch_local_dir is not None and _last_batch_local_dir.exists():
        local_dir = _last_batch_local_dir
    else:
        local_dir = Path(tempfile.gettempdir()) / "tensygrid_dashboard" / f"batch_{int(time.time())}"
        local_dir.mkdir(parents=True, exist_ok=True)
    _batch_local_dir = local_dir
    _last_batch_local_dir = local_dir
    _last_batch_remote_job = None

    # Initialize local queue.json & pre-claim completed partials
    init_res = await asyncio.to_thread(
        subprocess.run,
        [
            str(VENV_PYTHON),
            str(CONTINGENCY_ARRAY_WORKER_PATH),
            "init",
            "--run-dir", str(local_dir),
            "--grid", request.grid_filename,
            "--study", study_type,
            "--types", types_csv,
        ],
        cwd=TENSYGRID_DIR,
        capture_output=True,
        text=True,
    )
    if init_res.returncode != 0:
        _batch_info = None
        raise HTTPException(status_code=500, detail=f"Failed to initialize local N-1 queue: {(init_res.stderr or init_res.stdout)[-1000:]}")

    counts = {"remaining": 1}
    for line in reversed((init_res.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                counts = json.loads(line)
                break
            except Exception:
                pass

    # Default local parallelism: 70% of available CPU cores (at least 1)
    n_cpu = os.cpu_count() or 4
    n_workers = max(1, int(n_cpu * 0.70))
    n_workers = min(n_workers, max(1, int(counts.get("remaining", 1))))

    worker_env = os.environ.copy()
    worker_env["PYTHONUNBUFFERED"] = "1"
    worker_env["OMP_NUM_THREADS"] = "1"
    worker_env["OPENBLAS_NUM_THREADS"] = "1"
    worker_env["MKL_NUM_THREADS"] = "1"

    _batch_local_procs = []
    for _ in range(n_workers):
        p = subprocess.Popen(
            [
                str(VENV_PYTHON), "-u",
                str(CONTINGENCY_ARRAY_WORKER_PATH),
                "work-loop",
                "--run-dir", str(local_dir),
            ],
            cwd=TENSYGRID_DIR,
            env=worker_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _batch_local_procs.append(p)
    _batch_process = None

    return {
        "status": "started",
        "mode": "local",
        "info": _batch_info,
        "local_workers": n_workers,
        "total_cpus": n_cpu,
    }


@app.get("/api/contingency-batch-status")
async def get_contingency_batch_status():
    global _batch_process, _batch_local_procs, _batch_remote_job, _batch_info, _batch_logs, _last_batch_remote_job

    if _batch_remote_job is not None:
        try:
            res = await asyncio.to_thread(poll_compss_job, _batch_remote_job, None)
        except Exception as exc:
            return {
                "status": "running",
                "mode": "cluster",
                "info": _batch_info,
                "job_id": _batch_remote_job.job_id,
                "slurm_state": f"SSH retry: {exc}",
            }
        res["mode"] = "cluster"
        new_job = res.pop("new_job", None)
        if new_job is not None:
            _batch_remote_job = new_job
            _last_batch_remote_job = new_job
        elif res["status"] in ("completed", "failed"):
            _last_batch_remote_job = _batch_remote_job
            _batch_remote_job = None
            _batch_info = None
        return res

    if _batch_local_procs and _batch_local_dir is not None:
        alive_count = sum(1 for p in _batch_local_procs if p.poll() is None)
        progress_data = _aggregate_local_array_progress(_batch_local_dir, workers_alive=(alive_count > 0))
        if alive_count > 0:
            return {
                "status": "running",
                "mode": "local",
                "info": _batch_info,
                "local_workers": alive_count,
                "progress": progress_data,
            }
        _batch_local_procs = []
        info = _batch_info
        _batch_info = None
        total_cases = int(progress_data.get("total_contingencies", progress_data.get("total", 0))) if progress_data is not None else 0
        done_cases = int(progress_data.get("completed_count", 0)) if progress_data is not None else 0
        all_done = progress_data is not None and (total_cases == 0 or done_cases >= total_cases)
        return {
            "status": "completed" if all_done else "failed",
            "mode": "local",
            "info": info,
            "data": progress_data,
            "stderr": (
                "" if all_done else (
                    f"Local N-1 workers exited before finishing all queued cases ({done_cases}/{total_cases} completed). Click 'Continue N-1' to resume."
                    if progress_data is not None else "Local N-1 workers exited without results"
                )
            ),
        }

    if _batch_process is None:
        return {"status": "idle", "info": None}

    progress_data = None
    if _batch_local_dir is not None:
        pfile = _batch_local_dir / "progress.json"
        if pfile.exists():
            try:
                progress_data = json.loads(pfile.read_text(encoding="utf-8"))
            except Exception:
                progress_data = None

    poll = _batch_process.poll()
    if poll is None:
        return {
            "status": "running",
            "mode": "local",
            "info": _batch_info,
            "pid": _batch_process.pid,
            "progress": progress_data,
        }

    stdout, stderr = _read_process_logs(_batch_logs)
    _batch_logs = None
    data = progress_data
    if poll == 0 and _batch_local_dir is not None:
        out_file = _batch_local_dir / "batch_n1_result.json"
        if out_file.exists():
            try:
                data = json.loads(out_file.read_text(encoding="utf-8"))
            except Exception:
                pass
    if poll == 0 and data is None:
        for m in re.finditer(r'\{.*\}', stdout or "", re.DOTALL):
            try:
                cand = json.loads(m.group(0))
                if isinstance(cand, dict) and "contingencies" in cand:
                    data = cand
                    break
            except Exception:
                continue

    result = {
        "status": "completed" if (poll == 0 and data is not None) else "failed",
        "mode": "local",
        "info": _batch_info,
        "returncode": poll,
        "data": data,
        "stdout": stdout[-2000:] if stdout else "",
        "stderr": stderr[-2000:] if stderr else "",
    }
    _batch_process = None
    _batch_info = None
    return result


@app.post("/api/contingency-batch/prioritize")
async def prioritize_batch_contingency(req: PrioritizeRequest):
    element_id = req.element_id.strip()
    if not element_id:
        raise HTTPException(status_code=400, detail="element_id is required")

    if _batch_remote_job is not None:
        try:
            items = await asyncio.to_thread(prioritize_remote_contingency, _batch_remote_job, element_id)
            return {"status": "ok", "priority_ids": items}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    if _batch_local_dir is not None:
        prio_file = _batch_local_dir / "priority.json"
        try:
            items = json.loads(prio_file.read_text(encoding="utf-8")) if prio_file.exists() else []
            if not isinstance(items, list):
                items = []
        except Exception:
            items = []
        if element_id not in items:
            items.insert(0, element_id)
        tmp = prio_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items), encoding="utf-8")
        tmp.replace(prio_file)
        return {"status": "ok", "priority_ids": items}

    raise HTTPException(status_code=404, detail="No active batch N-1 scan to prioritize")


@app.get("/api/contingency-batch/detail/{element_id}")
async def get_batch_contingency_detail(element_id: str):
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "", element_id)
    if not safe_id:
        raise HTTPException(status_code=400, detail="Invalid element_id")

    remote_job = _batch_remote_job or _last_batch_remote_job
    if remote_job is not None:
        data = await asyncio.to_thread(read_remote_partial_contingency, remote_job, safe_id)
        if data is not None:
            return data

    local_dir = _batch_local_dir or _last_batch_local_dir
    if local_dir is not None:
        p = local_dir / "partial" / f"{safe_id}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))

    raise HTTPException(status_code=404, detail=f"Detailed result for {safe_id} not available yet")


@app.post("/api/cancel-contingency-batch")
async def cancel_contingency_batch():
    global _batch_process, _batch_local_procs, _batch_remote_job, _batch_info, _batch_logs, _last_batch_remote_job

    if _batch_remote_job is not None:
        job = _batch_remote_job
        info = _batch_info
        _last_batch_remote_job = job
        _batch_remote_job = None
        _batch_info = None
        await asyncio.to_thread(cancel_compss_job, job)
        return {"status": "paused", "mode": "cluster", "info": info, "job_id": job.job_id, "can_resume": True}

    if _batch_local_procs:
        for p in _batch_local_procs:
            if p.poll() is None:
                p.terminate()
        for p in _batch_local_procs:
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        info = _batch_info
        _batch_local_procs = []
        _batch_info = None
        return {"status": "paused", "mode": "local", "info": info, "can_resume": True}

    if _batch_process is None or _batch_process.poll() is not None:
        raise HTTPException(status_code=404, detail="No batch contingency scan running")

    _batch_process.terminate()
    try:
        _batch_process.wait(timeout=5)
    except Exception:
        _batch_process.kill()

    info = _batch_info
    _batch_process = None
    _batch_info = None
    _remove_logs(_batch_logs)
    _batch_logs = None
    return {"status": "paused", "mode": "local", "info": info, "can_resume": True}


@app.post("/api/clear-contingency-batch")
async def clear_contingency_batch():
    """Stop any running N-1 scan and clear saved/paused N-1 state and partial files."""
    global _batch_process, _batch_local_procs, _batch_remote_job, _last_batch_remote_job, _batch_info, _batch_logs, _batch_local_dir, _last_batch_local_dir

    if _batch_remote_job is not None:
        job = _batch_remote_job
        _batch_remote_job = None
        try:
            await asyncio.to_thread(cancel_compss_job, job)
        except Exception:
            pass

    for p in _batch_local_procs:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
    _batch_local_procs = []

    if _batch_process is not None and _batch_process.poll() is None:
        _batch_process.terminate()
        try:
            _batch_process.wait(timeout=5)
        except Exception:
            _batch_process.kill()
    _batch_process = None
    _remove_logs(_batch_logs)
    _batch_logs = None
    _last_batch_remote_job = None
    _batch_info = None

    for d in (_batch_local_dir, _last_batch_local_dir):
        if d is not None and d.exists():
            for fname in ("progress.json", "priority.json", "batch_n1_result.json"):
                try:
                    (d / fname).unlink(missing_ok=True)
                except Exception:
                    pass
            pdir = d / "partial"
            if pdir.exists():
                for pf in pdir.glob("*.json"):
                    try:
                        pf.unlink(missing_ok=True)
                    except Exception:
                        pass
    _batch_local_dir = None
    _last_batch_local_dir = None

    return {"status": "cleared"}


if __name__ == "__main__":
    # Bind to loopback by default so SSH-backed cluster endpoints are not exposed
    # on the local network unless explicitly opted in via TENSYGRID_HOST.
    _host = os.environ.get("TENSYGRID_HOST", "127.0.0.1")
    _port = int(os.environ.get("TENSYGRID_PORT", "8550"))
    uvicorn.run(app, host=_host, port=_port)
