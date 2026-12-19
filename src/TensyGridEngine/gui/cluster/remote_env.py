"""Remote cluster environment management (~/tensygrid_compss/.venv and code sync)."""

from __future__ import annotations

import hashlib
import io
import os
import shlex
import tarfile
from pathlib import Path
from typing import Optional

from .ssh_manager import open_ssh_client, run_remote_command


REMOTE_BASE_DIR_NAME = "tensygrid_compss"

# Headless compute requirements for VeraGridEngine + TenSyGridEngine + PyCOMPSs on Slurm nodes.
# Excludes desktop/GUI packages (PySide6, opencv-python) to keep cluster venv fast and clean.
CLUSTER_REQUIREMENTS = """\
dill>=0.3.8
psutil>=5.9.0
numpy>=2.2.0
scipy>=1.10.0
sympy>=1.13.0
numba>=0.61
networkx>=3.4
pandas>=2.2.3
matplotlib>=3.9.0
autograd>=1.7.0
openpyxl>=3.1.5
xlrd>=2.0.2
xlwt>=1.3.0
chardet>=5.2.0
scikit-learn>=1.5.0
h5py>=3.12
highspy>=1.8.0
pyproj>=3.7.2
geopy>=2.4.1
packaging>=25.0
requests>=2.32.0
Pillow>=11.0.0
pulp>=2.8.0
pyarrow>=18.0.0
rdflib>=7.0.0
brotli>=1.1.0
cryptography>=44.0.0
Pygments>=2.18.0
windpowerlib>=0.2.2
pvlib>=0.11.0
pymoo>=0.6
fmpy>=0.3.26
fastparquet>=2024
"""

_EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "_archive",
    "images",
    "precomputed_builds",
    "legacy tests",
    "legacy_rms_problem",
    "system identification data",
    "jaume_proposals",
    "node_modules",
    "plots",
    "benchmark_results",
}

_EXCLUDE_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".mat",
    ".tensygrid",
    ".npz",
    ".xmp",
    ".zip",
}

MODULE_INIT_SNIPPET = (
    "source /etc/profile >/dev/null 2>&1 || true; "
    "source /etc/profile.d/modules.sh >/dev/null 2>&1 || true; "
    "module load compss/4.0.0 >/dev/null 2>&1"
)


def _req_hash() -> str:
    return hashlib.sha256(CLUSTER_REQUIREMENTS.encode("utf-8")).hexdigest()[:16]


def _compute_src_hash(project_root: Path) -> str:
    """Fast stat-only hash of src/VeraGridEngine and src/TensyGridEngine (~20ms)."""
    src_dir = project_root / "src"
    hasher = hashlib.sha256()
    for pkg in ("VeraGridEngine", "TensyGridEngine"):
        pkg_root = src_dir / pkg
        if not pkg_root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(pkg_root):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _EXCLUDE_DIR_NAMES and not d.startswith(".")
            )
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() in _EXCLUDE_SUFFIXES:
                    continue
                rel = fpath.relative_to(project_root).as_posix()
                st = fpath.stat()
                hasher.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return hasher.hexdigest()[:16]


def _build_src_tarball(project_root: Path) -> tuple[bytes, str]:
    """Create an in-memory .tar.gz of src/VeraGridEngine and src/TensyGridEngine."""
    src_dir = project_root / "src"
    buf = io.BytesIO()
    hasher = hashlib.sha256()

    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for pkg in ("VeraGridEngine", "TensyGridEngine"):
            pkg_root = src_dir / pkg
            if not pkg_root.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(pkg_root):
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in _EXCLUDE_DIR_NAMES and not d.startswith(".")
                )
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    if fpath.suffix.lower() in _EXCLUDE_SUFFIXES:
                        continue
                    rel = fpath.relative_to(project_root).as_posix()
                    tar.add(fpath, arcname=rel)
                    st = fpath.stat()
                    hasher.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))

    return buf.getvalue(), hasher.hexdigest()[:16]


def check_remote_env(host: str, port: int, username: str) -> dict:
    """Check whether ~/tensygrid_compss/.venv and synced code exist on the cluster."""
    client = open_ssh_client(host=host, port=port, username=username, timeout=12)
    try:
        cmd = (
            f"BASE=\"$HOME/{REMOTE_BASE_DIR_NAME}\"; "
            "echo \"HOME=$HOME\"; "
            "echo \"VENV=$([ -x \"$BASE/.venv/bin/python3\" ] && echo 1 || echo 0)\"; "
            "echo \"REQ_HASH=$(cat \"$BASE/.req_hash\" 2>/dev/null || echo '')\"; "
            "echo \"APP_HASH=$(cat \"$BASE/.app_hash\" 2>/dev/null || echo '')\"; "
            f"{MODULE_INIT_SNIPPET}; "
            "if [ -x \"$BASE/.venv/bin/python3\" ]; then "
            "  PYTHONPATH=\"$BASE/app/src:/opt/compss/4.0.0/runtime/Bindings/python/3\" "
            "  \"$BASE/.venv/bin/python3\" -c 'import pycompss, numpy, scipy; print(\"IMPORTS_OK=1\")' 2>/dev/null || echo 'IMPORTS_OK=0'; "
            "else echo 'IMPORTS_OK=0'; fi"
        )
        rc, out, err = run_remote_command(client, cmd, timeout=25)
        kv = {}
        for line in out.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        venv_ready = kv.get("VENV") == "1" and kv.get("IMPORTS_OK") == "1"
        return {
            "remote_home": kv.get("HOME", ""),
            "remote_base": f"{kv.get('HOME', '~')}/{REMOTE_BASE_DIR_NAME}",
            "venv_exists": kv.get("VENV") == "1",
            "imports_ok": kv.get("IMPORTS_OK") == "1",
            "req_up_to_date": kv.get("REQ_HASH") == _req_hash(),
            "app_hash": kv.get("APP_HASH", ""),
            "ready": venv_ready,
            "stderr": err.strip() if rc != 0 else "",
        }
    finally:
        try:
            client.close()
        except Exception:
            pass


def ensure_remote_env(
    host: str,
    port: int,
    username: str,
    project_root: Path,
    grid_filename: Optional[str] = None,
    force_reinstall: bool = False,
) -> dict:
    """Ensure ~/tensygrid_compss/.venv exists, dependencies are installed, and code/grid are synced."""
    client = open_ssh_client(host=host, port=port, username=username, timeout=15)
    try:
        rc, home_out, err = run_remote_command(client, "printf '%s' \"$HOME\"", timeout=10)
        if rc != 0 or not home_out.strip():
            raise RuntimeError(f"No s'ha pogut obtenir $HOME al clúster: {err.strip()}")
        remote_home = home_out.strip()
        remote_base = f"{remote_home}/{REMOTE_BASE_DIR_NAME}"
        remote_venv = f"{remote_base}/.venv"
        remote_app = f"{remote_base}/app"
        remote_grids = f"{remote_app}/Grids_and_profiles/grids"

        run_remote_command(
            client,
            f"mkdir -p {shlex.quote(remote_app)} {shlex.quote(remote_grids)} {shlex.quote(remote_base + '/runs')}",
            timeout=15,
        )

        # 1. Ensure venv + dependencies inside ~/tensygrid_compss/.venv
        expected_req_hash = _req_hash()
        _, cur_req_hash, _ = run_remote_command(
            client,
            f"cat {shlex.quote(remote_base + '/.req_hash')} 2>/dev/null || true",
            timeout=10,
        )
        _, venv_ok, _ = run_remote_command(
            client,
            f"[ -x {shlex.quote(remote_venv + '/bin/python3')} ] && echo 1 || echo 0",
            timeout=10,
        )

        venv_installed = False
        if force_reinstall or venv_ok.strip() != "1" or cur_req_hash.strip() != expected_req_hash:
            sftp = client.open_sftp()
            try:
                req_remote_path = f"{remote_base}/requirements_cluster.txt"
                with sftp.file(req_remote_path, "w") as f:
                    f.write(CLUSTER_REQUIREMENTS)
            finally:
                sftp.close()

            # Use Python 3.13 (same minor version as compss/4.0.0 venv) to create ~/tensygrid_compss/.venv
            bootstrap_cmd = (
                f"{MODULE_INIT_SNIPPET} && "
                "BASE_PY=$(command -v python3.13 || echo /usr/bin/python3) && "
                f"if [ ! -x {shlex.quote(remote_venv + '/bin/python3')} ] || [ {1 if force_reinstall else 0} -eq 1 ]; then "
                f"  rm -rf {shlex.quote(remote_venv)} && \"$BASE_PY\" -m venv {shlex.quote(remote_venv)}; "
                "fi && "
                f"{shlex.quote(remote_venv + '/bin/python3')} -m pip install --upgrade pip wheel && "
                f"{shlex.quote(remote_venv + '/bin/python3')} -m pip install -r {shlex.quote(remote_base + '/requirements_cluster.txt')} && "
                f"printf '%s' {shlex.quote(expected_req_hash)} > {shlex.quote(remote_base + '/.req_hash')}"
            )
            rc, out, err = run_remote_command(client, bootstrap_cmd, timeout=600)
            if rc != 0:
                raise RuntimeError(
                    f"Error creant el venv remot a {remote_venv}:\n{(err or out)[-1500:]}"
                )
            venv_installed = True

        # 2. Sync src/VeraGridEngine and src/TensyGridEngine only if changed (fast stat hash first!)
        local_app_hash = _compute_src_hash(project_root)
        _, remote_app_hash, _ = run_remote_command(
            client,
            f"cat {shlex.quote(remote_base + '/.app_hash')} 2>/dev/null || true",
            timeout=10,
        )
        code_synced = False
        if remote_app_hash.strip() != local_app_hash:
            tar_bytes, local_app_hash = _build_src_tarball(project_root)
            remote_tar = f"{remote_base}/app_sync.tar.gz"
            sftp = client.open_sftp()
            try:
                with sftp.file(remote_tar, "wb") as f:
                    f.write(tar_bytes)
            finally:
                sftp.close()

            extract_cmd = (
                f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_app)} && "
                f"rm -f {shlex.quote(remote_tar)} && "
                f"mkdir -p {shlex.quote(remote_app + '/src/TensyGridEngine/precomputed_builds')} && "
                f"printf '%s' {shlex.quote(local_app_hash)} > {shlex.quote(remote_base + '/.app_hash')}"
            )
            rc, out, err = run_remote_command(client, extract_cmd, timeout=120)
            if rc != 0:
                raise RuntimeError(f"Error sincronitzant el codi al clúster: {(err or out)[-1000:]}")
            code_synced = True

        # 3. Sync requested grid file if needed (compare SHA-256 content hash, not size)
        grid_synced = False
        if grid_filename:
            local_grid = project_root / "Grids_and_profiles" / "grids" / grid_filename
            if not local_grid.exists():
                raise FileNotFoundError(f"Fitxer de xarxa no trobat: {local_grid}")
            local_sha = hashlib.sha256(local_grid.read_bytes()).hexdigest()
            remote_grid = f"{remote_grids}/{grid_filename}"
            _, rsha_out, _ = run_remote_command(
                client,
                f"sha256sum {shlex.quote(remote_grid)} 2>/dev/null | awk '{{print $1}}'",
                timeout=15,
            )
            if rsha_out.strip() != local_sha:
                sftp = client.open_sftp()
                try:
                    sftp.put(str(local_grid), remote_grid)
                finally:
                    sftp.close()
                grid_synced = True

        return {
            "ready": True,
            "remote_home": remote_home,
            "remote_base": remote_base,
            "remote_venv": remote_venv,
            "remote_app": remote_app,
            "venv_installed": venv_installed,
            "code_synced": code_synced,
            "grid_synced": grid_synced,
        }
    finally:
        try:
            client.close()
        except Exception:
            pass
