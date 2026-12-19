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
| `src/TensyGridEngine/gui/cluster/compss_runner.py` | Multi-engine cluster runner (`submit_sbatch_job` for single-node Run Analysis; `submit_slurm_array_batch` for native Slurm Job Array N-1 scans; `submit_compss_job` for optional multi-node PyCOMPSs), strict `#SBATCH` directive validation, live log tailing, remote prioritization, and Cluster Runs (`list`, `resume`, `load`, `delete`). |
| `src/TensyGridEngine/run_contingency_array_worker.py` | Persistent Slurm Job Array / local N-1 worker: loads the `.veragrid` model once per worker, claims contingencies atomically via `mkdir` over NFS, calls `gc.collect()` + `malloc_trim(0)` between cases, and writes live `partial/<element_id>.json` for instant `Inspect`. |
| `src/TensyGridEngine/compss_compat.py` | Runtime-aware PyCOMPSs adapter: uses real `pycompss.api` when `TENSYGRID_USE_COMPSS=1` inside COMPSs, or transparently delegates to `pycompss_dummies` locally. |
| `src/TensyGridEngine/pycompss_dummies/` | Official BSC dummy package (same convention as `CITCEA-UPC/probabilistic_contingencies`) so local users never need `pycompss` installed. |
| `src/TensyGridEngine/run_contingency_batch_compss.py` | Optional PyCOMPSs streaming parallel N-1 scanner (and shared contingency enumeration / single-contingency evaluator used by `run_contingency_array_worker.py`). |
| `src/TensyGridEngine/PolynomialMatrixBuilder.py` | Dispatches symbolic equation chunks via `@compss_task` when `is_compss_active()` is True, falling back to local `ProcessPoolExecutor` otherwise. |

---

## Execution Strategy (Cluster Mode)

1. **Single-Grid `Run Analysis` & Single Contingency → Direct `sbatch` (1 node)**
   - Single-grid EMT Floquet spends ~85% of its time in sequential time-domain limit-cycle capture, so starting multi-node COMPSs JVM/NIO (~45–50 s overhead) hurts latency.
   - `submit_sbatch_job` submits directly to Slurm in ~1–2 s, always running inside `~/tensygrid_compss/.venv/bin/python3`.
   - **Auto-sizing**: scales cores (4–30) based on grid file size and node availability when no specific node is pinned; if the user clicks **1 specific machine** (e.g. `psi`), it allocates the full node's idle CPUs and Slurm-allocatable RAM.
   - **All modes (`RMS + EMT + EMT_FAST`)**: submits all 3 jobs directly to Slurm (queued sequentially if 1 node is pinned, or in parallel across multiple nodes).
2. **Parallel N-1 Contingency Scan → Native Slurm Job Array (`submit_slurm_array_batch`)**
   - The GUI's `Scan All N-1 (Cluster)` path calls `submit_slurm_array_batch`, launching persistent workers (`run_contingency_array_worker.py work-loop`) via `sbatch --array=1-W`.
   - Each worker loads the grid and models once, claims pending contingencies atomically via `mkdir` over NFS, respects live `⬆ Prioritize` (`priority.json`), and streams full per-case results to `partial/<element_id>.json` for instant `Inspect`.
   - Eliminates PyCOMPSs JVM/NIO startup overhead and wave barriers, and supports `Pause / Stop N-1` + `▶ Continue N-1` with accumulated wall time.
   - An optional PyCOMPSs scanner (`run_contingency_batch_compss.py` via `submit_compss_job` / `enqueue_compss`) remains available for standalone COMPSs workflows.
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

## Exact Low-Rank Pencil Reduction for Large RMS DAE Eigenproblems (Mathematical Notes)

### Motivation (IEEE 118-Bus Benchmark)
Profiling `00_IEEE118busNREL_balanced_REE_EMT.veragrid` (118 buses, 53 generators) revealed that constructing `RmsProblemMultilinear` and its sparse `(S, Phi)` matrices takes only **1.72 s** (`S: 10460 × 16337, nnz = 24166`; `Phi: 8870 × 16337, nnz = 27343`).
However, `run_dense_small_signal_stability` in `small_signal_driver.py` converted the full $N \times N$ ($N = 8870$) sparse generalized pencil $(A, -E)$ to dense arrays and called LAPACK QZ (`scipy.linalg.eig(A_dense, -E_matrix)`), requiring **$O(N^3)$** operations, **~5.1 GB RAM**, and **4,229 s (~70 min)** on `cetus`.

Because $\widetilde{E} := -E_{\text{raw}}$ has only $r = 1378 \ll N$ nonzero rows (the remaining $7492$ equations are purely algebraic constraints), we can reduce the $N \times N$ generalized eigenproblem **exactly** to an $r \times r$ standard eigenproblem.

---

### Mathematical Derivation

Consider the linearized DAE generalized eigenvalue problem:
$$A v = \lambda \widetilde{E} v, \qquad A, \widetilde{E} \in \mathbb{R}^{N \times N}, \quad \widetilde{E} := -E_{\text{raw}}.$$

#### 1. Shift-and-Invert Transformation
Choose a real shift $\sigma \in \mathbb{R}$ (in code we try $\sigma \in \{0.37, 1.37, -0.37, 0.01, 10^{-4}\}$) such that $A_\sigma := A - \sigma \widetilde{E}$ is nonsingular. Choosing an $O(1)$ non-integer shift like $\sigma = 0.37$ stays safely away from both the structural $\lambda = 0$ slack-angle mode and common integer real poles (e.g. $-1, -10, -50$), keeping $\kappa(A_\sigma)$ small (roughly $3{,}000\times$ better conditioned than $\sigma = 10^{-5}$). Subtracting $\sigma \widetilde{E} v$ from both sides:
$$(A - \sigma \widetilde{E}) v = (\lambda - \sigma) \widetilde{E} v \iff A_\sigma^{-1} \widetilde{E} v = \mu v, \qquad \mu := \frac{1}{\lambda - \sigma}.$$
Finite eigenvalues $\lambda \neq \sigma$ correspond bijectively to nonzero eigenvalues $\mu \neq 0$ of $T := A_\sigma^{-1} \widetilde{E}$, while infinite (algebraic) eigenvalues map to $\mu = 0$.

#### 2. Exact Low-Rank Reduction via Row Extraction
Let $\mathcal{I} = \{i_1, \dots, i_r\} \subset \{1, \dots, N\}$ be the set of indices of nonzero rows of $\widetilde{E}$ (for IEEE 118-bus, $r = 1378$, $N = 8870$). Then $\widetilde{E}$ admits the exact factorization:
$$\widetilde{E} = P_r E_{\text{small}},$$
where $P_r \in \mathbb{R}^{N \times r}$ is the canonical column-injection matrix ($P_r e_j = e_{i_j}$) and $E_{\text{small}} = P_r^T \widetilde{E} \in \mathbb{R}^{r \times N}$ contains the $r$ nonzero rows of $\widetilde{E}$.

Define:
$$Y := A_\sigma^{-1} P_r \in \mathbb{R}^{N \times r}, \qquad M := E_{\text{small}} Y = E_{\text{small}} (A - \sigma \widetilde{E})^{-1} P_r \in \mathbb{R}^{r \times r}.$$
Note that $T = A_\sigma^{-1} \widetilde{E} = Y E_{\text{small}} \in \mathbb{R}^{N \times N}$, whereas $M = E_{\text{small}} Y \in \mathbb{R}^{r \times r}$.

**Theorem (Nonzero Spectrum Equivalence).** *For any $Y \in \mathbb{R}^{N \times r}$ and $E_{\text{small}} \in \mathbb{R}^{r \times N}$, the matrices $T = Y E_{\text{small}}$ and $M = E_{\text{small}} Y$ have the exact same nonzero eigenvalues, with identical algebraic and geometric multiplicities (and identical Jordan block structure for $\mu \neq 0$).*

Consequently, all finite eigenvalues of $(A, \widetilde{E})$ are recovered exactly via:
$$\lambda_k = \sigma + \frac{1}{\mu_k}, \qquad \mu_k \in \sigma(M) \setminus \{0\}.$$
Notice that unlike a block Schur complement on $A_{\text{alg,alg}}$, this formulation **does not require** the differential rows and differential columns to have equal cardinality (indeed, on IEEE 118-bus `diff_rows = 1378` while `diff_cols = 1590`, so $A_{\text{alg,alg}}$ is rectangular $7492 \times 7280$, whereas $A_\sigma$ is always square $N \times N$).

#### 3. Exact Right and Left Eigenvectors & Transpose-Free Participation Factors
- **Right eigenvectors**: Let $M u_R = \mu u_R$ with $\mu \neq 0$, and set $v := Y u_R \in \mathbb{C}^N$. Then:
  $$T v = Y E_{\text{small}} Y u_R = Y M u_R = \mu Y u_R = \mu v \implies A v = (\sigma + \mu^{-1}) \widetilde{E} v = \lambda \widetilde{E} v.$$
- **Left eigenvectors**: Let $u_L^T M = \mu u_L^T$ (note: `scipy.linalg.eig(M, left=True)` returns $u_{L,\text{raw}}$ satisfying $u_{L,\text{raw}}^H M = \mu u_{L,\text{raw}}^H$, so $u_L = \overline{u_{L,\text{raw}}}$) with $\mu \neq 0$, and set $z := A_\sigma^{-T} E_{\text{small}}^T u_L \in \mathbb{C}^N$ (i.e. $z^T = u_L^T E_{\text{small}} A_\sigma^{-1}$). Then:
  $$z^T \widetilde{E} = u_L^T E_{\text{small}} A_\sigma^{-1} P_r E_{\text{small}} = u_L^T M E_{\text{small}} = \mu \, u_L^T E_{\text{small}},$$
  $$z^T A_\sigma = u_L^T E_{\text{small}} = \mu^{-1} z^T \widetilde{E} \implies z^T A = (\sigma + \mu^{-1}) z^T \widetilde{E} = \lambda z^T \widetilde{E}.$$
- **Transpose-free identity for generalized participation factors**: VeraGrid's `compute_participation_factors_generalized(v, w, E)` computes $p_{ki} = |v_{ki} (w_i^T E)_k|$ normalized by $w_i^T E v_i = 1$, which depends on $w_i$ **only** through $w_i^T E$. Define the sparse-injected vector $w_{\text{proj}} := P_r u_L \in \mathbb{C}^N$ (equal to $u_L$ on $\mathcal{I}$ and $0$ elsewhere). Because $P_r^T P_r = I_r$:
  $$w_{\text{proj}}^T \widetilde{E} = u_L^T P_r^T P_r E_{\text{small}} = u_L^T E_{\text{small}} = \mu^{-1} z^T \widetilde{E}.$$
  The nonzero scalar $\mu^{-1}$ cancels identically in the normalization $\frac{(w^T E)_k}{w^T E v}$. Hence $w_{\text{proj}} = P_r u_L$ yields the **exact** generalized participation factors without ever solving $A_\sigma^T z = E_{\text{small}}^T u_L$.

#### 4. Implementation & Edge Cases (`_solve_reduced_pencil_eigenproblem`)
Implemented in `src/VeraGridEngine/Simulations/SmallSignalStabilityRms/small_signal_driver.py` and invoked automatically by `run_dense_small_signal_stability` when $N \ge 150$ and $0 < r < 0.75 N$:
- **Shift selection & fallback**: Tries $\sigma \in (0.37, 1.37, -0.37, 0.01, 10^{-4})$ without altering `reference_row`; if sparse LU fails for all shifts, seamlessly falls back to dense `scipy.linalg.eig`.
- **Infinite-mode filtering**: Spurious numerical noise around $\mu = 0$ (corresponding to $\lambda = \infty$) is filtered by $|\mu| > \max(10^{-12} \max_j |\mu_j|, 10^{-10})$.

#### 5. Complexity & Verified Benchmarks
- **IEEE 9-Bus (`IEEE 9 Bus EMT PV bus1_bus2.veragrid`, $N = 492, r = 78$)**:
  - All 78 eigenvalues matched 1-to-1 against dense `la.eig`: median $|\lambda_{\text{ref}} - \lambda_{\text{new}}| = 6.26 \times 10^{-14}$.
  - Generalized participation factors across all 40 simple modes: $\max |P_{\text{ref}} - P_{\text{new}}| = 2.95 \times 10^{-11}$.
- **IEEE 118-Bus (`00_IEEE118busNREL_balanced_REE_EMT.veragrid`, $N = 8870, r = 1378$)**:
  - **Original dense QZ (`la.eig` on $8870 \times 8870$)**: $O(N^3)$, ~5.1 GB RAM, **4,229.34 s** (1 h 10 min) on `cetus`.
  - **Exact low-rank pencil reduction (local)**: **16.22 s** end-to-end (**6.34 s** for power flow + multilinear assembly + eigensolver + participation factors; `< 300 MB` RAM) — **261× end-to-end speedup**, **~1,400× solver speedup**.
  - **Accuracy**: `n_finite = 1378` (exact match), dominant eigenvalue `margin = 1.157297095055` vs dense reference `1.157297095055` (**diff = `4.51e-14`**, 14 significant digits!), median eigenvalue diff = **`6.12e-14`**.

---

## EMT Floquet Acceleration & Upstream AD Bug Report (Mathematical Notes for Review)

This section documents the exact mathematical equivalence of our EMT Floquet optimizations and an upstream Jacobian bug discovered in VeraGrid's generated AD backend during finite-difference verification, so that the math/engine reviewers (Carlos & Pablo) can independently validate every step.

### 1. Compact AD Tape (`_HEAVISIDE`) & Upstream `jit_compiler.py` Jacobian Bug

#### Problem & Fix (`src/VeraGridEngine/Simulations/EMT/solvers/structural_ad_tape.py`)
VeraGrid's `StructuralVectorizedSolver` (`EmtSolverTypes.StructuralAD`) attempts to compile the residual and colored Jacobian into a size-independent Numba instruction tape (`build_structural_ad_tape`), avoiding LLVM compilation of a single ~100,000-line generated Python function. On IEEE 9-bus and IEEE 118-bus EMT grids, the **only** AST node rejected by `build_structural_ad_tape` was `Func('heaviside')` (used inside exciter `hard_sat` limiters), causing an unconditional fallback to the generated LLVM backend (> 52 min compile time on IEEE 118-bus).

Adding `_HEAVISIDE` with the exact piecewise-smooth semantics:
$$H(u) = \begin{cases} 1, & u > 0 \\ 0, & u \le 0 \end{cases}, \qquad H'(u) = 0 \text{ (a.e.)}$$
yields for `hard_sat(y, y_{\min}, y_{\max}) = y_{\min} + (y - y_{\min}) H(y - y_{\min}) - (y - y_{\max}) H(y - y_{\max})`:
$$\frac{\partial}{\partial y}\text{hard\_sat}(y, y_{\min}, y_{\max}) = H(y - y_{\min}) - H(y - y_{\max}) = \begin{cases} 1, & y_{\min} < y < y_{\max} \\ 0, & \text{saturated}. \end{cases}$$
With this 3-line addition (and raising the tape tangent memory cap from `128 MiB` to `512 MiB`), IEEE 118-bus compiles in **`0.28 s`** (`79,485` ops × `14` graph colors = `8.9 MB` RAM, **> 10,000× faster** than `StructuralCompiled`).

#### Upstream Bug Discovered in Generated AD (`jit_compiler.py` / `StructuralCompiled`)
Comparing the full `363 × 363` (`131,769` entries) Jacobian on `IEEE 9 Bus EMT PV bus1_bus2.veragrid` at a trajectory point ($t = 10h$) against central finite differences ($\varepsilon = 10^{-6}$):
- **Residual**: `max|r_tape - r_notape| = 5.40e-13` (identical equations).
- **Full Jacobian `J_tape` vs Central FD**: `max_abs = 2.013e-05`, **`max_rel = 3.119e-08`** across all `131,769` entries.
- **Bug in old generated AD (`J_notape` / `StructuralCompiled`)**:
  - `J[101, 100]` (`y_exciter4 = 1.3218`, interior of `(-2.0, V_max)`): **`FD = -2.000000`**, **`J_tape = -2.000000`**, old **`J_notape = 0.000000`** (wrong!).
  - `J[302, 121]` (`Efe - hard_sat(y_exciter4)` at `y_exciter4 = 4.0822`): **`FD = -1.000000`**, **`J_tape = -1.000000`**, old **`J_notape = 0.000000`** (wrong!).
- **Physical impact**: The old generated AD erroneously zeroed out $\partial\,\text{hard\_sat}(y_{\text{exciter4}})/\partial y_{\text{exciter4}}$, severing the linearized exciter-to-field-voltage feedback loop in the Floquet monodromy Jacobian. Restoring the exact derivative via `StructuralADTape` shifts IEEE 9-bus `rho` from `1.000071915` to `1.000072288` (both `EMT` normal and `EMT_FAST` agree to `4.4e-10`) and IEEE 118-bus dominant exponent from `6.6438 1/s` to `5.8872 1/s` (still `UNSTABLE`).

---

### 2. Exact Multicore SuperLU Factorization & Zero-Copy Monodromy Propagation (`emt_floquet_operator.py`)

1. **Parallel Stepwise Sparse LU (`_precompute_from_jit`)**:
   - At each period step $k = 1, \dots, N_T$ ($N_T = 1200$), `jac_evaluator` mutates a single reusable CSC buffer in place. When `n_workers > 1`, each step's matrix is snapshotted via `J_sparse.copy()` into a bounded chunk (`chunk_size = max(8, 2 * n_workers)`) and factorized concurrently via `ThreadPoolExecutor.map(spla.splu, j_chunk)` (SuperLU's C `dgstrf` releases the Python GIL). When `n_workers == 1`, `spla.splu(J_sparse)` is called immediately without copying.
   - **Exactness**: Verified bit-exact (`max|1t - 8t| = 0.000e+00`) on `EmtFloquetOperator` (`EMT` normal, IEEE 9-bus) and on synthetic `3000 × 3000` sparse matrices.
   - **Performance**: All `1,200` sparse LU factorizations (`6991 × 6991`) on IEEE 118-bus complete in **`9.30 s`** on 16 cores.
2. **Column-Partitioned Block Propagation (`BlockEmtFloquetOperator._matmat`)**:
   - Because the monodromy operator $\Phi(T, 0)$ acts linearly and independently on each column of the BIRAM Krylov block $X = [X^{(1)}, \dots, X^{(q)}] \in \mathbb{R}^{n_s \times p}$, we partition $X$ across threads once outside the $N_T$-step loop (`_propagate_block`), avoiding $N_T$ thread-synchronization barriers. `n_workers` respects `SLURM_CPUS_PER_TASK` / `OMP_NUM_THREADS` capped at `16` (benchmarking `22` vs `16` threads on `psi` showed `68.9 s` vs `48.1 s` per `_matmat` due to DRAM bandwidth saturation during sparse triangular solves), and balances columns evenly per thread (`cols_per_thread = ceil(p / max_workers)`, e.g. `11` threads × `2` cols for `p = 22`).
3. **Algebraically Identical Direct-Indexing Trapezoidal RHS & Fortran Layout**:
   - In `_structural_mass_matrices`, `mass_derivative` is the canonical injection $I_{n_d}$ into rows $0 \dots n_d - 1$, and `mass_state` maps `base_indices` into `valid_diff`. Replacing `(2/h)(M_s X_{\text{prev}}) + (1/h)(M_d \eta_{\text{prev}})` with in-place row slicing on a Fortran-contiguous (`order='F'`) `rhs_block` eliminates $2 N_T$ sparse matrix multiplications and $N_T$ C-to-Fortran copies inside `SuperLU.solve` per block call while remaining algebraically identical (verified `diff = 3.5e-13` on IEEE 9-bus).

---

## Recommended Next Optimizations

1. ~~**Integrate Exact Low-Rank Pencil Reduction into `run_dense_small_signal_stability`**~~ — **DONE** (`src/VeraGridEngine/Simulations/SmallSignalStabilityRms/small_signal_driver.py`), verified on IEEE 9-bus and IEEE 118-bus (~1,400× solver speedup).
2. ~~**Persistent Slurm Job Array Workers + Model-Host Swap for N-1 Contingencies**~~ — **DONE** (`run_contingency_array_worker.py` `work-loop` + `submit_slurm_array_batch`):
   - Profiling IEEE 118-bus RMS contingencies showed `load_grid()` took **9.88 s (61%)** vs `power_flow` (1.18 s) + `RmsProblemMultilinear` (2.07 s) + reduced-pencil eigensolver (2.45 s).
   - Note on pure $(S, \Phi)$ branch-switch patching ($u_k \in \{0,1\}$): while setting $u_k = 0$ cleanly zeros the 4 branch rows in $\Phi$, post-contingency steady-state equilibrium in power systems is defined by the AC power flow (holding PV $|V|$ and $P_g$ constant while the slack absorbs loss changes, which shifts generator steady-state parameters $P_m, V_{\text{ref}}$), not by holding base-case $P_m$ fixed.
   - Instead, each persistent Slurm worker loads the `.veragrid` grid and attaches RMS/EMT models **once**, then loops claiming contingencies atomically (`os.mkdir(claims/<eid>)`), temporarily swapping `elm.active = False` and `elm.rms_model = DynamicModelHost()` to match a fresh rebuild bit-for-bit (`gen_0`: `1.157328216`, `line_0`: `1.157247454`, `trafo_0`: `1.155810736`) in **~5 s/case** (~5–6× faster end-to-end on the cluster, working for generators, lines, transformers, RMS and EMT).
3. ~~**EMT Floquet Monodromy Multicore SuperLU & Block Propagation + StructuralAD Tape**~~ — **DONE** (`emt_floquet_operator.py`, `structural_ad_tape.py`, `emt_ieee9.py`):
   - **Compact AD Tape (`structural_ad_tape.py`)**: Added `_HEAVISIDE` (`1.0 if x > 0.0 else 0.0`, derivative `0.0`) and raised the tape buffer limit to `512 MiB`, enabling `StructuralAD` (`StructuralVectorizedSolver`) on grids with exciter `hard_sat`/`heaviside` limiters. On IEEE 118-bus, `build_emt_solver` dropped from **> 52 min** (LLVM JIT compiling ~100k lines) to **`0.28 s`** (`79,485` ops × `14` colors = `8.9 MB` RAM, **> 10,000× faster**).
   - **Upstream `jit_compiler.py` AD bug discovered & bypassed**: Verifying the full `363 × 363` IEEE 9-bus Jacobian against central finite differences (`FD`) showed `StructuralADTape` matches `FD` to `max_rel = 3.12e-08` (`J[101,100] = -2.0`, `J[302,121] = -1.0` on `y_exciter4`), whereas the old generated AD (`jit_compiler` / `StructuralCompiled`) erroneously returned `0.0` for those `hard_sat`/`heaviside` derivatives, severing the exciter-to-field-voltage coupling in the Floquet Jacobian.
   - **Multicore SuperLU & Block Propagation (`emt_floquet_operator.py`)**: Parallelized the 1,200 sparse LU factorizations (`spla.splu`) in `_precompute_from_jit` for both `EmtFloquetOperator` (`EMT` normal) and `BlockEmtFloquetOperator` (`EMT_FAST`) via chunked `ThreadPoolExecutor` (9.3 s for 1,200 6991×6991 LUs on 16 cores), and parallelized `BlockEmtFloquetOperator._matmat` across up to 24 threads (respecting `SLURM_CPUS_PER_TASK` / `OMP_NUM_THREADS`, so 22-column BIRAM runs in 1 wave on ≥ 22 cores).
   - **IEEE 118-Bus `EMT_FAST` Base Case Benchmark (`dops-gpu1`, 8 cores, job `88513`)**: dropped from **`99 min 42 s` (`5,982 s`)** to **`3 min 17 s` (`197 s`)** (**30.4× end-to-end speedup**, `MaxRSS = 5.03 GB`). Switched `build_emt_options()` in `src/TensyGridEngine/emt/emt_ieee9.py` to `EmtSolverTypes.StructuralAD`.
   - **IEEE 118-Bus `EMT_FAST` Full N-1 Scan (239 contingencies, `n1_1797687624`, job `88700`)**: completed **239 / 239** cases (**`233 UNSTABLE`**, **`6 Convergence Errors`** — exact match with the RMS N-1 distribution) across 31 persistent Slurm array workers (`3–4 cores / 17 GB`, **0 OOMs** with `gc.collect()` + `malloc_trim(0)`). **Sum of Cases = `21.30 h` (`76,671.6 s`)**, median `4 min 57 s` (`296.6 s`/case; min `2.5 s`, max `11 min 51 s`) — vs ~400 h sequential pre-optimization.
