# RMS and small-signal benchmarks

## Layout

- `primary_benchmarks/`: current Jacobian, descriptor, SSA, grid-size, and time-domain comparisons.
- `experiments/`: earlier benchmark stages, upstream comparisons, probes, and profiling scripts.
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
