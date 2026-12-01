# RMS experiments

| Folder | Scope |
| --- | --- |
| [jacobian](jacobian/) | IEEE 39 model-specific ML Jacobian and single-call Phasor Numba comparison. |
| [linear_solver](linear_solver/) | Matrix-free Newton corrections, reused LU, and copy elimination. |
| [pipelines](pipelines/) | Earlier DAE and ML pipeline comparisons and phase profiles. |
| [rhs](rhs/) | Isolated RHS timing, native ML RHS generation, and coefficient refresh. |
| [small_signal](small_signal/) | Sparse descriptor construction, profiling, and the IEEE 39 dense SSA comparison. |
| [transient](transient/) | Transient profiling and solver-stage timing. |
| [upstream](upstream/) | Historical comparisons against the sibling VeraGrid checkout. |
| [zero_derivative](zero_derivative/) | Models with zero derivative inputs, local branch probes, and sparse-buffer measurements. |

Run entry-point scripts from the repository root with the usual benchmark
environment. For example:

```bash
python benchmarks/rms/experiments/linear_solver/benchmark_ieee39_matrix_free.py
```

[Primary benchmarks](../primary_benchmarks/) use some of the experimental
implementations through explicit options. See [findings](../FINDINGS.md) for
the measurements and [results](../results/) for saved outputs.
