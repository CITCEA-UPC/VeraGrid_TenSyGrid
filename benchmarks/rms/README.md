# RMS and small-signal benchmarks

## Layout

- `primary_benchmarks/`: current Jacobian, descriptor, SSA, grid-size, and time-domain comparisons.
- [`experiments/`](experiments/README.md): experimental scripts grouped by topic.
- `helpers/`: shared model builders, adapters, and a frozen pre-optimization ML implementation.
- `data/`: serialized grid fixture and upstream source provenance; ignored SQLite caches go in `data/cache/`.
- `results/`: saved JSON measurements, trajectories, and logs; binary profiler output is ignored.

Engine implementations remain under `src/VeraGridEngine/Simulations/Rms/` and
`src/VeraGridEngine/Simulations/SmallSignalStabilityRms/`.

## Running primary benchmarks

Use a Python environment with the project dependencies and `threadpoolctl`.
From the repository root:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_zero_diff_direct.py
python benchmarks/rms/primary_benchmarks/benchmark_descriptor_assembly.py
```

| Script in `primary_benchmarks/` | Purpose |
| --- | --- |
| `benchmark_zero_diff_direct.py` | Normal phasor RMS versus ML: Jacobian, reduction, eigensolve, and SSA postprocessing with zero derivative inputs. |
| `benchmark_descriptor_assembly.py` | Cached versus rebuilt E/A assembly on IEEE 9 with real derivative inputs; includes Jacobian evaluation. |
| `benchmark_large_grids.py` | IEEE 39/118 timing and matrix comparisons. |
| `benchmark_controlled_pipeline.py` | Controlled generator DAE versus ML pipeline comparison. |
| `benchmark_optimized_ssa.py` | Matched SSA comparison including the frozen pre-optimization ML implementation. |
| `benchmark_complete_grid.py` | IEEE 39 network with ten complete machine/governor/AVR/PSS templates: DAE versus ML RHS-only and disturbed transient timing, with residual/Jacobian/trajectory checks. |
| `benchmark_multilinear_rhs_reuse.py` | Paired IEEE 39 ML RHS timing: previous allocation/SciPy path versus fused native evaluation with reusable buffers. |
| `benchmark_time_simulation.py` | Time-domain phasor versus ML timing and trajectories. |

All scripts write their outputs to `results/`. Existing JSON files are historical
measurements; rerunning a script replaces its corresponding output. Experiment
names such as `fixed_structure` and `sparse_buffers` identify earlier stages, but
most scripts import the current engine, so rerunning them measures current code.
Only the explicitly frozen baseline preserves the earlier implementation.

Scripts explicitly comparing the upstream checkout expect a sibling `VeraGrid/`
directory, including its referenced IEEE 14 fixture and helper module. Other paths
are derived from the script location. Warm measurements exclude initial JIT and
connectivity-plan preparation. Some benchmark fixtures select local limiter
branches or use simplified dynamic models; inspect each script's reported scope
before comparing results between cases.

Run the complete-controller scaling benchmark with:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_complete_grid.py
```

This uses the IEEE 39 static network and standard complete controller templates,
not a validated IEEE 39 dynamic parameter dataset. It keeps all controller
branches active. DAE adds equivalent polar bus coordinates and P/Q port identities.
RHS timings use changing candidates with fixed parameters; transient timings
include the initial projection, load-event coefficient refresh, and lazy setup.
One warmup pair is excluded from the three paired median measurements.

To compare both optimized execution paths on the same full-controller network:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_complete_grid.py --native-dae
```

The native-DAE experiment splits the existing normal RHS and Jacobian filler
into kernels of up to 64 equation writes, compiles them with Numba
(`fastmath=False`), checks their numerical agreement with Python,
and leaves the production compiler configuration unchanged. Native compilation
(or cache loading) is reported separately and included in `total_s`;
`simulation_s` excludes that compilation. Results use a separate `_native` file.

The upstream native RMS implementations can be compared against local ML with:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_numba_comp_grid.py --backend scalar
python benchmarks/rms/primary_benchmarks/benchmark_numba_comp_grid.py --backend fullvec
python benchmarks/rms/primary_benchmarks/benchmark_numba_comp_grid.py --backend ml
python benchmarks/rms/primary_benchmarks/benchmark_numba_comp_grid.py --compare
```

Each command runs in a clean process, selecting the sibling `VeraGrid` checkout
for upstream variants and this checkout for ML. All read
`data/complete_IEEE39.veragrid`. The upstream source is unchanged: benchmark-only
subclasses seed the equivalent P/Q and polar-coordinate adapters, redirect the
source cache to a writable path, and dispatch the shared upstream integrator to
the existing native residual/Newton APIs. Upstream uses its chord/factorization
reuse policy; ML uses this checkout's optimized Backward Euler implementation.
RHS-only timing calls the raw `evaluate_equations` interface with changing
candidates, including each backend's normal parameter checks and input gathers.
Results include independently generated symbolic RHS checks, native Newton
directional finite differences, and comparison of all shared trajectory variables.
Worker compilation (where exposed), total preparation, and warmed solve times
are recorded separately. Cold compilation can take several minutes.

For this rectangular fixture, FullVec's category assembly does not execute
bus-owned coordinate equations. Its benchmark adapter relocates those exact
identities onto connected devices without changing variables or expressions.
A symbolic reference and finite differences validate the resulting assembly
before any timing is accepted. The comparison records both the common raw-RHS
API and FullVec's fused native API (equal to raw RHS here because all states
are implicit), plus each backend's solver policy and exact source hashes.

For an IEEE 9 comparison with three complete controlled generators, run:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_complete_grid.py --grid 'IEEE 9 Bus.gridcal' --ssa
```

This compares local PowerBalance DAE, symbolic Phasor and ML on the same
device models. The DAE adds equivalent polar and P/Q equations. The report
includes fixed-parameter RHS calls, transient RHS/Newton assembly/linear solve
timers, and separate descriptor and dense eigenvalue timings at the initial
operating point. Phasor and ML use the same coordinates so their descriptor
matrices can be checked directly. DAE is compared by finite eigenvalues and
shared trajectory variables. Use `--native-dae` to repeat with the experimental
native DAE RHS and Newton filler.

The IEEE 9 copy-elimination experiment uses the same fresh Newton loop and
SuperLU for both runs. Run the matched ML benchmark once with and once without
`--copy-elimination`:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_numba_comp_grid.py --case IEEE9 --backend ml --matched-newton
python benchmarks/rms/primary_benchmarks/benchmark_numba_comp_grid.py --case IEEE9 --backend ml --matched-newton --copy-elimination
```

The experiment reduces the assembled Newton matrix, checks the recovered
correction against the full linear residual, and records LU fill and timing.

For direct reduced assembly, add `--direct-copy` to the copy-elimination run.
The direct path is used only when the copy residuals are zero. Otherwise the
experiment assembles and reduces the full matrix to include the RHS adjustment.

Compare native Phasor against ML on the identical IEEE 9 equations:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_complete_grid.py --grid 'IEEE 9 Bus.gridcal' --ssa --phasor-numba
```

The variant uses Numba batches for generated Phasor RHS and symbolic Jacobian
fillers. An empty `NUMBA_CACHE_DIR` measures first-use preparation. The
`native_compilation_s` field includes creation of the independent symbolic
partials and compilation or cache loading of the kernels exercised by the run.

Run the experimental native ML RHS and parameter refresh comparison with:

```bash
python benchmarks/rms/primary_benchmarks/benchmark_complete_grid.py --grid 'IEEE 9 Bus.gridcal' --experimental-native-ml
```

Native batches consume the current Phi data. Parameter refresh re-extracts only
affected rows and updates the existing coefficient slots and Jacobian weights.
A new factor or slot triggers the normal full rebuild. The benchmark records
both first RHS preparation and an isolated reverse load change.

Add `--phasor-numba` to that command to run native Phasor, baseline ML,
refresh-only ML, and native RHS plus refresh ML on identical equations in
the same benchmark. The comparison checks variable ordering and trajectories
for all four configurations.
