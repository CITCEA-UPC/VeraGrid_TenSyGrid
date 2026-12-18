# TenSyGrid GUI — Local & Cluster (Slurm / COMPSs) Context

## Overview

The TenSyGrid Stability Monitor web dashboard (`src/TensyGridEngine/gui/`) supports running small-signal stability studies (**RMS**, **EMT Floquet**, **EMT_FAST / BIRAM**) and **N-1 contingency scans** either **locally** (inside the project's `.venv`) or on a **remote Slurm cluster** (tested on UPC Multivac, `iocex.upc.edu:1022`, with **COMPSs 4.0.0**).

Start the GUI locally:
```bash
bash src/TensyGridEngine/gui/start.sh
# Opens http://localhost:8550
```

---

## Architecture & File Map

| Path | Responsibility |
|---|---|
| `src/TensyGridEngine/gui/dashboard.py` | FastAPI backend: local subprocesses, Run Queue, Slurm/COMPSs endpoints, N-1 streaming/prioritization/inspect, and Cluster Runs manager. |
| `src/TensyGridEngine/gui/index.html` | Single-page web UI: Local/Cluster toggle, interactive Slurm node grid, `localStorage` persistence, live log streaming, stacked N-1 progress bar, toasts, and Cluster Runs card. |
| `src/TensyGridEngine/gui/cluster/ssh_manager.py` | Thread-safe persistent Paramiko SSH pool (`keepalive=20s`), `known_hosts` management, and one-time-password Ed25519 SSH key automation (`~/.ssh/id_ed25519_tensygrid`). |
| `src/TensyGridEngine/gui/cluster/slurm_inspector.py` | Live `sinfo` / `squeue` inspection, native Slurm state parsing (`idle`, `mix`, `alloc`, `drain`/`down`), and Slurm-safe memory clamping. |
| `src/TensyGridEngine/gui/cluster/remote_env.py` | Bootstraps and maintains `~/tensygrid_compss/.venv` on the cluster (Python 3.13.5 matching `module load compss/4.0.0`) and hash-based incremental code/grid sync. |
| `src/TensyGridEngine/gui/cluster/compss_runner.py` | Dual execution engine (`submit_sbatch_job` for single-node Run Analysis; `submit_compss_job` for multi-node PyCOMPSs N-1), automatic node/master failover (`SBATCH_EXCLUDE`), live log tailing, remote prioritization, and Cluster Runs (`list`, `resume`, `load`, `delete`). |
| `src/TensyGridEngine/compss_compat.py` | Runtime-aware PyCOMPSs adapter: uses real `pycompss.api` when `TENSYGRID_USE_COMPSS=1` inside COMPSs, or transparently delegates to `pycompss_dummies` locally. |
| `src/TensyGridEngine/pycompss_dummies/` | Official BSC dummy package (same convention as `CITCEA-UPC/probabilistic_contingencies`) so local users never need `pycompss` installed. |
| `src/TensyGridEngine/run_contingency_batch_compss.py` | Streaming parallel N-1 scanner with sliding concurrency window, live `progress.json`, `priority.json` queue reordering, and full per-case `partial/<element_id>.json` for instant `Inspect`. |
| `src/TensyGridEngine/PolynomialMatrixBuilder.py` | Dispatches symbolic equation chunks via `@compss_task` when `is_compss_active()` is True, falling back to local `ProcessPoolExecutor` otherwise. |

---

## Execution Strategy (Cluster Mode)

1. **Single-Grid `Run Analysis` & Single Contingency → Direct `sbatch` (1 node)**
   - Single-grid EMT Floquet spends ~85% of its time in sequential time-domain limit-cycle capture, so starting multi-node COMPSs JVM/NIO (~45–50 s overhead) hurts latency.
   - `submit_sbatch_job` submits directly to Slurm in ~1–2 s, always running inside `~/tensygrid_compss/.venv/bin/python3`.
   - **Auto-sizing**: scales cores (4–30) based on grid file size and node availability when no specific node is pinned; if the user clicks **1 specific machine** (e.g. `psi`), it allocates the full node's idle CPUs and Slurm-allocatable RAM.
   - **All modes (`RMS + EMT + EMT_FAST`)**: submits all 3 jobs directly to Slurm (queued sequentially if 1 node is pinned, or in parallel across multiple nodes).
2. **Parallel N-1 Contingency Scan → Multi-Node `enqueue_compss`**
   - Uses `module load compss/4.0.0` with `--python_interpreter="$HOME/tensygrid_compss/.venv/bin/python3"` and `compss_entry.py` (using `importlib.import_module` to preserve spaces in grid filenames and worker task imports).
   - Streams completed contingencies live to the *Contingencies* tab with `Inspect` (full eigenvalues/modes) and `⬆ Prioritize` (real-time queue promotion via `priority.json`).
3. **Failover & Auto-Retry**
   - `poll_compss_job` monitors `squeue`/`sacct` and probes `compss-*.err` + `runtime.log` for infrastructure errors (`UnresolvedAddressException`, `InitNodeException`, `START_CMD_ERROR`, `NODE_FAIL`).
   - On node/master network failure, it cancels the stalled job (`scancel`), excludes the faulty node via `SBATCH_EXCLUDE`, and automatically retries (up to 2 times) on healthy nodes. Never retries Python/grid errors.
4. **Session Persistence (`Cluster Runs & Pending Results`)**
   - Every cluster run writes `job_meta.json` inside `~/tensygrid_compss/runs/<run_id>/`.
   - Even if the local laptop sleeps or `dashboard.py` restarts, Slurm finishes the job and the GUI can **Resume** active jobs, **Download & Open** finished `.tensygrid` / N-1 tables, or **Delete** old runs.

---

## Cluster Environment Details (`iocex.upc.edu` / Multivac)

- **SSH**: `ssh -p 1022 <user>@iocex.upc.edu` (keys stored locally in `~/.ssh/`, never committed to git).
- **Default Slurm partition**: `all` (28 nodes ranging from `dops-a1/a2` 4c/14.5 GiB, `dops-b*` 6c/30.1 GiB, `dops-gpu1` 16c/124 GiB, `cetus` 40c/60.6 GiB, to `psi` 128c/247 GiB).
- **Default resources**: 5 machines, 4 cores/machine, 3 GB/core (12 GB/machine) — compatible with 100% of nodes in `all`.
- **Slurm email notifications**: optional `Notify Email` field passes `--mail-type=END,FAIL --mail-user=<email>` (uses Multivac's `/bin/mail`).
- **COMPSs 4.0.0 quirk handled automatically**: `launch_compss` computes `(node_memory / 1024 - 4)` when `node_memory != 2048`; `slurm_inspector.py` ensures `--node_memory` is always `2048` or `>= 5120` MB.

---

## Recommended Next Optimizations

1. **Reuse Base-Case `(S, Phi)` Multilinear Tensors for RMS N-1 Contingencies**: instead of symbolically rebuilding/recompiling `RmsProblemMultilinear` for every contingency, encode branch switches $u_k \in \{0, 1\}$ or patch `Phi` coefficients from the precomputed base case, re-running only the fast Power Flow + Jacobian evaluation.
2. **Optional Local COMPSs GOS Execution**: `POST /api/cluster/gos-xml` already generates `project.xml` and `resources.xml` for users who also install COMPSs 4.0.0 locally.
