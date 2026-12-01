# Explicit GFL EMT demos

The four top-level Python scripts are the runnable examples. From the
repository root, install the dependencies with
`python -m pip install -r requirements.txt`, then run a module with
`PYTHONPATH=src python -m` plus its
module path. You can also run any of the four scripts directly by file path.
Each uses VeraGrid's native `.simulate()` method.

| Script | Simulation |
| --- | --- |
| `standalone_gfl_ode.py` | One prescribed-input GFL ODE with a current-limiter event. |
| `standalone_gfl_ode_ieee9.py` | The existing commented IEEE-9 initialized GFL ODE example, comparing prescribed voltage disturbances. The grid supplies the operating point. |
| `two_gfl_kcl_ode.py` | Two GFL converters on a two-bus resistive network; KCL is substituted into the ODE. |
| `ieee9_full_explicit.py` | The complete 103-state charge-reduced IEEE-9 ODE with dynamic π lines, a grid `EmtEvent` at 0.05 s, and a native 0.2 s simulation. |

The two-bus demo runs a power flow on the source bus and both converter buses
with nonzero active-power injections. It maps solved voltage and current
phasors into converter, source, and network-copy initial states, and checks
pre-event currents against the power-flow sinusoidal waveforms. Its resistive
network KCL is then substituted into the ODE for time integration.

For example:

```bash
PYTHONPATH=src python -m TensyGridEngine.emt.emt_explicit_converter_demo.ieee9_full_explicit
```

`ieee9_full_explicit.py` modifies the three zero-charging IEEE-9 lines to
`B=0.1` so the bus capacitance matrix is invertible. This is a controlled
variant of IEEE-9, not the original parameter set. Its explicit Euler default step is 0.1 µs (2,000,001 samples for 0.2 s).
The old implicit-solver step of 50 µs is unstable with Euler: the initial
Jacobian gives a forward-Euler stability limit of approximately 0.18 µs.
The standalone converter demos use 1 µs. The two-bus demo uses 0.04 µs to keep its pre-event current error below
`2e-4` pu. These small steps produce larger trace files. The reduced ODE is multi-affine in all 103 states.

- `utils/` holds converter builders, IEEE-9 assembly, polynomial extraction,
  and the native reduced-model adapter.
- `experiments/` holds alternative reductions, rank checks, noise comparisons,
  initialization diagnostics, and runs using other solvers.
- `tensor_decompositions/` holds CP and tensor-train studies.
- `simulation_data/<demo>/` holds each demo's plot and MATLAB-readable
  `S.mat`, `Phi.mat`, `inputs.mat`, and `states.mat`. The latter two contain
  aligned `time` rows and name arrays. The IEEE-9 event demo also saves
  `timeseries.npz`.

All four runnable ODE demos use `EmtSolverTypes.ExplicitEuler` and
`EmtOptions(explicit=True)` for matrix
extraction. Their `S.mat` rows are states followed by exposed inputs and event
references (named in `basis_names`); no unused derivative rows appear. The
source oscillator and bus voltages that are already states appear only once.
`S`/`Phi` can therefore be evaluated with changing prescribed inputs or event
references. Fixed physical parameters remain coefficients in `Phi`.
The full IEEE-9 example assembles and reduces the grid once, retaining the
first GFL's `P_ref` symbolically. Its single `S.mat`/`Phi.mat` pair applies
throughout the simulation; the event changes only the input value.

The standalone IEEE-9 demo stores each voltage-disturbance variant in its
own folder under `simulation_data/standalone_gfl_ode_ieee9/`.

The solver lives in `VeraGridEngine/Simulations/EMT/solvers/explicit_euler.py`.
It evaluates continuous input-aware S/Phi at the left endpoint and advances
`x[k+1] = x[k] + h*f(x[k], u[k])`. It requires an explicit multilinear ODE
without algebraic variables or a network boundary updater. The interval must
contain an integer number of steps; scheduled changes should land on that grid.

The saved matrices now represent the **discrete next-state map**, not dx/dt:

```text
S_d   = [S_c, [I; 0_inputs]]
Phi_d = [h*Phi_c, I]
x[k+1] = Phi_d * monomials(S_d, [x[k]; u[k]])
```

An identity monomial is appended for each state. Existing monomials in S
keep their incidence entries; only their Phi coefficients are scaled by h.
Duplicate singleton monomials are allowed and their contributions add.
`sample_time` and `representation="next_state"` are saved with both matrices.
Inputs and states remain aligned at time[k], including the final endpoint;
the final input row has no following state in the saved trace.
The random-voltage demo saves inputs actually sampled during integration,
rather than drawing new random inputs after the run.

The exporter changes copies of the matrices; the problem's cached S/Phi
continue to represent the continuous right-hand side. No CP decomposition
is used by this solver.
