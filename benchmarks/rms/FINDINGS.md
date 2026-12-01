# RMS multilinear benchmark findings

## Conclusions

- **Generic ML is quick to prepare.** It extracts a sparse structure matrix `S` and coefficient matrix `Phi`, then uses shared native kernels and reusable buffers. The default RMS problem is Power Balance (`RmsProblemDae`). Current Balance selects standard `RmsProblemPhasor`, and Multilinear selects generic `RmsProblemMultilinear`. Phasor Numba and the model-specific ML Jacobian were explicitly selected for experiments.
- **Phasor can fill Jacobian values faster once prepared.** Moving its 102 batch calls into one compiled caller reversed the warm kernel result. The ordinary Phasor and single-call Phasor timings describe different paths.
- **Changing coefficients can be cheap in ML.** Refreshing the affected rows in place saved substantially more time in the disturbed transient than specializing the derivative arithmetic. This requires the updated terms to fit the existing sparsity pattern. Full rebuilds remain the fallback.
- **Solving dominates after setup.** For transients, test how often LU needs to be refreshed. For SSA, compare solvers with the same mode request. Dense and sparse SSA timings below deliver different spectra.

## Matched benchmarks

The complete-controller IEEE fixtures use the saved network and template dynamics. IEEE 39 had 1,766 variables and 300 independent derivative inputs. The matched transients used a 0.5 s run, a 1 ms step, and a 1% load change. Timings below are historical and rounded. Cross-check model dimensions and solver policy before comparing separate runs.

| Transient timing | IEEE 9 ML + refresh | IEEE 9 Phasor Numba | IEEE 39 ML + refresh | IEEE 39 Phasor Numba |
| --- | ---: | ---: | ---: | ---: |
| Warm isolated RHS | 6.47 µs | 4.46 µs | 16.68 µs | 13.09 µs |
| RHS during transient | 24.0 ms | 16.9 ms | 51.9 ms | 31.6 ms |
| Jacobian evaluation and assembly | 84.2 ms | 91.6 ms | 121.4 ms | 158.0 ms |
| Linear solve | 295.1 ms | 288.0 ms | 771.3 ms | 815.2 ms |
| Total transient | 498.4 ms | 488.3 ms | 1,085.4 ms | 1,149.7 ms |
| Total with preparation | 874.9 ms | 1,274.4 ms | 2,352.6 ms | 4,658.4 ms |

The refresh reduced the isolated IEEE 39 parameter update from 265 ms to 0.99 ms. The maximum ML versus Phasor trajectory difference was 2.98e-13 on IEEE 9 and 1.79e-13 on IEEE 39. IEEE 9 transient timing includes the first ML Jacobian plan build. IEEE 39 times the first Jacobian separately and includes it in the total with preparation. Isolated RHS timings exclude preparation and parameter changes.

| IEEE 39 preparation through first Jacobian | ML + refresh | Phasor Numba |
| --- | ---: | ---: |
| Fresh cache | 1.96 s | 103.54 s |
| Populated cache, fresh problem | 1.26 s | 3.51 s |

The Phasor fresh-cache run spent 51.69 s on the first RHS call and 50.00 s on the first Jacobian call. A populated Numba disk cache saves native compilation. Each fresh problem still assembles its model and loads the compiled kernels. Reusing the initialized problem also avoids per-instance setup. The upstream scalar DAE `numba_comp` experiments used a different model formulation. The IEEE 39 run measured 357 s cold and 14 s cached for total preparation. The IEEE 9 run recorded 41.5 s of worker compilation out of 56.2 s cold preparation, versus 2.50 s cached preparation. Upstream already dispatches its AD batches from a compiled coordinator.

## Jacobian and SSA experiments

| IEEE 39 Jacobian value fill | Warm time per call | Cold setup in the specialization experiment |
| --- | ---: | ---: |
| Generic ML | 18.65 µs | 1.05 s |
| Model-specific ML | 9.95 µs | 113.27 s first call + 0.17 s source generation |
| Phasor Numba, one compiled caller | 4.76 µs | 66.37 s first partials + 3.71 s caller |

In the separate dispatch experiment, the same Phasor batches went from 52.3 µs with Python dispatch to 5.1 µs with a compiled caller, with identical values. This includes any compiler optimization enabled by the new caller. Specialized ML matched generic ML exactly across 64 perturbed inputs. The largest absolute difference from Phasor was 5.68e-14. At 8.7 µs saved per fill, specialization needs about 13 million fills to recover its cold setup cost against generic ML. The end-to-end tables use the original Phasor batch caller.

| IEEE 39 SSA timing | ML | Phasor Numba |
| --- | ---: | ---: |
| Sparse, 12 modes, problem preparation | 153 ms | 1,829 ms |
| Sparse, first descriptor assembly | 341 ms | 1,894 ms |
| Sparse eigensolve and modal postprocessing | 49 ms | 45 ms |
| Sparse total | 554 ms | 3,829 ms |
| Dense total to first spectrum | 7.59 s | 9.11 s |
| Warm descriptor assembly in the dense benchmark | 0.067 ms | 0.650 ms |

The sparse driver benchmark returned 12 near-zero modes, agreeing within 1.48e-12. The dense benchmark obtained 260 finite modes, with exact agreement for `E`, maximum error 2.84e-14 for `A`, and maximum matched finite-mode error 1.05e-6. Small mode requests had been forced through the dense route by a Phasor type check that also caught ML. The routing experiment removed that override and verified the sparse path. A full repeated sparse solve on the same initialized problem remains unmeasured.

Earlier work also isolated zero-derivative models, sparse descriptor assembly and buffer reuse, and IEEE 39/118 matrix agreement. Those smaller or differently configured models provide regression checks and should be reported separately from the complete-controller transient. [Zero-derivative comparison](results/zero_diff_both_results.json) · [Descriptor assembly](results/descriptor_assembly_results.json) · [IEEE 39/118 matrix construction](results/large_grid_results.json)

## Solver and assembly experiments

The IEEE 39 LU-reuse control compared direct LU on every Newton correction with GMRES using a reused LU preconditioner. The assembled variant applies the current sparse Newton matrix. The matrix-free variant applies the current Newton matrix through `S` and `Phi`.

| Solver | Transient | Jacobian and solve | LU factorizations |
| --- | ---: | ---: | ---: |
| Direct LU | 1.433 s | 0.957 s | 881 |
| Assembled GMRES | 1.297 s | 0.823 s | 1 |
| Matrix-free GMRES | 1.274 s | 0.818 s | 1 |

Both GMRES variants used 2,439 Krylov iterations, with zero direct fallbacks. Their trajectories agreed with direct LU within about 2e-11. The matrix-free product agreed with the assembled product within 2.91e-11. The control suggests that reusing LU explains most of the gain on this case. The additional matrix-free improvement was small in this run.

For SSA at one operating point, shift-invert already reuses the numerical LU factors throughout the mode search for a given shift. Reusing factors across nearby operating points is a separate, unmeasured experiment. It would have to check shifted linear residuals and both left and right eigenpairs.

TenSyGrid D1.1 uses the same factor-and-coefficient idea and proposes a compact exchange format. Saving assembled `S` and `Phi` could reduce repeat preparation. The installed MTI Toolbox also composes reusable model blocks with `dmss.append` and `dmss.connect`. A VeraGrid experiment could extract device-local blocks once, map them to global signal indices, and add network constraints. Neither approach has a measured preparation or RHS speedup here. Signal remapping must preserve multilinearity, including when a connection would identify two factors of the same term. [TenSyGrid D1.1](https://tensygrid.eu/wp-content/uploads/2025/12/D1.1-Hybrid-Implicit-Multilinear_Final.pdf#page=19)

## Raw run identifiers

These names identify the local JSON snapshots in `benchmarks/rms/results/` used above. The tables record the relevant results for readers without those snapshots.

- Transient and preparation runs — `complete_IEEE_9_Bus_refresh_only_ml_phasor_numba_results.json` and `complete_IEEE39_refresh_only_ml_phasor_numba_jacobian_setup_results.json`.
- SSA runs — `complete_IEEE39_matched_sparse_ssa_12_results.json` and `complete_IEEE39_matched_ssa_results.json`.
- Jacobian runs — `complete_IEEE39_matched_jacobian_dispatch_results.json` and `complete_IEEE39_matched_specialized_jacobian_results.json`.
- Solver runs — `complete_IEEE39_matrix_free_control_results.json` and `complete_IEEE39_matrix_free_results.json`.
- Upstream scalar DAE runs — `numba_comp_scalar_cold_results.json` and `numba_comp_ieee9_matched_comparison_results.json`.
