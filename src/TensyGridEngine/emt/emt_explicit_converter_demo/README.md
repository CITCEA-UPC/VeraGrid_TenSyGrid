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
| `ieee9_rms_dq_explicit.py` | The RMS (synchronous dq) counterpart of the same IEEE-9 case: a 68-state explicit ODE with a STAMP-style dynamic network, the same P_ref event at 0.5 s, and a native 5 s implicit simulation at 1 ms steps. |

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

## RMS dq version of the IEEE-9 case

`ieee9_rms_dq_explicit.py` sets the network up like STAMP's RMS model: every
line current, bus-capacitor voltage and load current is a q-d state in a
frame rotating at the 50 Hz base, so the model is an explicit ODE with no
algebraic variables. It is built from the same `extract()` call as
`ieee9_full_explicit.py` (`utils/ieee9_rms_dq.py`):

- the EMT network rows are linear and every abc coupling block is balanced,
  so each block is replaced by its positive-sequence coefficient plus the
  frame-rotation terms `-ω_b Q` / `+ω_b D`;
- the rotating slack oscillator becomes a constant source phasor;
- each GFL keeps the `vsc_gfl_ode` equations, with its filter current as a
  grid-frame dq state and three synchronized cos/sin pairs of the PLL angle
  relative to the grid frame (these rotate at the slip frequency only).

The result has 68 states (EMT: 103) and stays multi-affine. In abc,
`x_a = D cos(ω_b t) + Q sin(ω_b t)`; `--validate` integrates both ODEs over
0.2 s with tight Radau settings and checks this reconstruction (worst
relative mismatch about 5e-10).

Steady state is constant in dq, so implicit solvers can use millisecond
steps: the default run is VeraGrid's native trapezoidal solver at 1 ms for
5 s, within about 2.5e-4 of the state scale of a tight Radau reference. The
network still has its fast modes (the 1000 pu Norton slack source gives
|λ| ≈ 6.3e6 1/s), so forward Euler needs `h < 0.31 µs`, as in EMT; use
`--solver-type ExplicitEuler --step 2.5e-7` only for short windows.

Its `S.mat`/`Phi.mat` are continuous-time (`representation="continuous_rhs"`:
`dx/dt = Phi * monomials(S, [x; u])`), not the forward-Euler next-state map
used by the EMT demos, and the traces are saved at the solver step.

