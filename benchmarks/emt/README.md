# EMT multilinear reuse benchmark

Run from the repository root:

```bash
python benchmarks/emt/benchmark_multilinear_reuse.py
```

This compares the former sparse-differentiation/product/slicing approach with the
shared RMS numerical Jacobian plan and cached EMT Floquet projection. It uses a
synthetic bilinear DAE with 128 states, 128 algebraic variables and 128 derivative
inputs. It checks complete discrete Jacobian agreement at changing points before
reporting seven warmed timing batches. It is a Jacobian microbenchmark, not a
physical-grid or complete time-simulation benchmark.

The port also adds parameter-aware S/Phi caching and the shared raw RHS and
steady-state descriptor evaluation APIs to `EmtProblemMultilinear`. Existing EMT
time-domain solver backends keep their own compiled discrete residual kernels;
they are not automatically switched to the new raw RHS evaluator.

Equation or embedded-literal edits require
`problem.build_multilinear_matrices(force_rebuild=True)`. Changes to runtime or
constant parameter values refresh coefficients automatically. Recreate a Floquet
evaluator after changing the variable layout or derivative mapping. Returned
Floquet Jacobians borrow reusable buffers; copy them if retaining snapshots.

## Complete IEEE 9 EMT grid

```bash
python benchmarks/emt/benchmark_grid_multilinear.py
```

Uses the saved `IEEE 9 Bus EMT Multilinear.veragrid`: nine buses and three
complete generator/governor/exciter/stabilizer models. Applies exact multilinear
auxiliary-variable reformulation to both independently owned problems. The
matched system has 606 unknowns, 159 states and 159 derivative inputs. No limiter
branches are frozen or selected for the benchmark.

The default capture is 20 ms with trapezoidal integration at 50 microseconds.
Both captures use the compiled-symbolic solver; their complete trajectories are
checked. S/Phi and compiled-symbolic discrete Jacobians are compared at every
captured step before five alternating warmed timing batches. The initial S/Phi
setup time is reported separately. The ML time-domain solver is not changed by
this benchmark, so capture timing should be essentially equal.

The non-ML reference is the compiled-symbolic Jacobian. A diagnostic run with
StructuralCompiled/AD disagreed with direct symbolic differentiation in several
lifted exciter limiter derivatives (maximum absolute discrepancy about 39.85).
It is therefore not used as the correctness reference here. This benchmark does
not fix that separate structural-AD discrepancy, nor assert that the captured
trajectory is a converged periodic orbit for Floquet eigenvalue analysis.

## Full monodromy and multiplier pipeline

```bash
python benchmarks/emt/benchmark_grid_floquet.py
```

Captures exactly one 60 Hz period (400 steps), checks orbit closure after wrapping
absolute rotor phases, constructs the consistent DAE tangent, factors each
step's discrete Jacobian, propagates a full tangent basis through the period,
and computes the complete 120-dimensional monodromy spectrum. Symbolic and ML
monodromy matrices are compared after aligning their tangent bases; multiplier
sets are matched by minimum-cost assignment.

The default closure threshold is 1e-3 in component-scaled units. The current
orbit closes to about 2.9e-4; these are approximate-orbit timing and equivalence
results, not a converged stability verdict. Initial S/Phi setup is reported
separately from warmed capture/Floquet timings. Initial compilation and problem
assembly are reported by the underlying grid benchmark rather than included in
the warmed pipeline total.

The consistent-tangent calculation equilibrates algebraic equation rows and
refines the algebraic sensitivities against the original equations. The physical
constraint residual acceptance threshold is unchanged; the scaling prevents
large limiter coefficients from degrading the rank calculation and solve.
