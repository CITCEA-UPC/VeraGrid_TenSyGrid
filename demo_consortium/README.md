# Consortium: compact multilinear EMT and RMS demos

Two physical benchmark topologies, each supplied as an EMT and an RMS grid with actual symbolic models embedded in the `.veragrid` file:

| Case | Network | Generation mix | Default run |
| --- | --- | --- | --- |
| IEEE9 | 9 buses, 6 lines, 3 transformers; 100 MVA, 60 Hz | 2 classical synchronous generators + 1 averaged grid-forming inverter (85 MW scheduled) | RMS: 2 s / 2 ms; EMT: 0.2 s / 100 µs |
| Kundur two-area | 11 buses, 14 lines, 4 transformers; 100 MVA, 50 Hz | 3 classical synchronous generators + 1 averaged grid-forming inverter (420 MW scheduled) | RMS: 2 s / 2 ms; EMT: 0.2 s / 100 µs |

The event is a **2% increase in the first load's active conductance at 0.05 s**. Its inductive element is unchanged. Both formulations start from the same power-flow point. RMS uses a rectangular, quasi-steady network; EMT retains balanced abc line/filter transients. Neither converter uses PWM.

## Run

From the repository root, using the VeraGrid Python environment:

```sh
PYTHONPATH=src:. MPLBACKEND=Agg python -m demo_consortium.run
PYTHONPATH=src:. MPLBACKEND=Agg python -m demo_consortium.limiter_demo
PYTHONPATH=src:. MPLBACKEND=Agg python -m pytest -q demo_consortium/tests src/tests/RMS/test_ml_auxiliary_noise.py
```

Use `--case ieee9|kundur11` and `--formulation emt|rms` to run an individual variant. Durations and steps are configurable; the normal duration must exceed the load event. `--output PATH` keeps alternative results separate. EMT initialization caches are stored under the output's `.cache` directory, not versioned.

## Open the supplied grids and plots

| Case | Grid | Response |
| --- | --- | --- |
| IEEE9 RMS | [grid.veragrid](results/ieee9/rms/grid.veragrid) | [frequency / P / Q](results/ieee9/rms/response.png) |
| IEEE9 EMT | [grid.veragrid](results/ieee9/emt/grid.veragrid) | [frequency / P / Q](results/ieee9/emt/response.png) |
| Kundur RMS | [grid.veragrid](results/kundur11/rms/grid.veragrid) | [frequency / P / Q](results/kundur11/rms/response.png) |
| Kundur EMT | [grid.veragrid](results/kundur11/emt/grid.veragrid) | [frequency / P / Q](results/kundur11/emt/response.png) |

Each folder also contains `traces.npz` and `summary.json`, including convergence, initial algebraic residual, actual final time, variable count, timing and sine/cosine manifold error. The scripts select the appropriate rectangular RMS or abc EMT formulation; opening the grid in a GUI does not select the simulator configuration automatically.

## What “multilinear” means here

These are **reduced-order educational models**, not detailed manufacturer models or the original Kundur controller dataset. The source topologies are `hackathon_files/grids/ieee9_rms_transformers.veragrid` and `hackathon_files/grids/kundur_rms_60.veragrid`; the latter is explicitly the existing **60%-dispatch** case. Electrical topology/dispatch are retained. The last generator is replaced by an averaged virtual-synchronous grid-forming source. Conventional sources use classical swing dynamics; the inverter uses virtual inertia, droop, a power actuator and Q/voltage droop behind an RL filter. There is no PLL, PWM, detailed DC link or hardware current-limiting controller.

Angles are represented by dynamic sine/cosine pairs. Runtime equations use distinct-variable products rather than `sin(angle)` / `cos(angle)`. `audit.py` checks the actual state/algebraic equations and ports for repeated unknown factors, unknown denominators and nonlinear functions. Initialization may use trigonometry and square roots to establish the physical branch. Numerical integration does not enforce the sine/cosine manifold exactly; its measured drift is reported.

RMS uses the native backward-Euler integrator to damp algebraic step chatter. The rectangular RMS path uses the scalar solver. EMT uses the native structural-compiled trapezoidal solver for smooth averaged models. The specialized multilinear/MTI problem compiler is not required: the provided device equations themselves are multilinear and are integrated as native DAEs.

## Actual uninterrupted `ml_hard` example

[Limiter plot](results/ml_hard/limiter_demo.png) · [comparison and validation](results/ml_hard/comparison.json) · [model with command events](results/ml_hard/multilinear/grid.veragrid)

`limiter_demo.py` constructs **one IEEE9 RMS problem and calls integration once**, for 1.6 s at 2 ms. The inverter active-drive-power command requests upper limiting, release, lower limiting and release at 0.2, 0.6, 0.8 and 1.2 s. This is a command/dispatch-window limiter, not a claim of hardware current-limit performance.

The model uses the real `symbolic_ml.ml_hard_sat` positive-part/complementarity equations. There are **zero segmented restarts or algebraic branch reinitializations**. `numpy.clip` is used only to validate the solved output. The ordinary `hard_sat` reference runs through the same network and events separately.

As requested, the RMS BE solver now perturbs only the **initial Newton guesses** of the eight `u_plus1_`, `u_plus2_`, `u_minus1_`, `u_minus2_` algebraic factors at every local integration step. Default Gaussian standard deviation is `1e-3`, seed `0`. Accepted history and physical states are not directly perturbed, no noise is added to the equations, and the existing residual tolerance is unchanged. `ml_auxiliary_noise=0` disables it; `ml_auxiliary_seed=None` selects a nondeterministic stream. Models without these auxiliaries are unchanged.

```sh
PYTHONPATH=src:. MPLBACKEND=Agg python -m demo_consortium.limiter_demo --noise 0.001 --seed 42 --output /tmp/consortium_seed42
```

Measured results:

- Seeds **0, 1 and 42** complete all 800 steps without restart. Maximum clipping errors are respectively **4.12e-10, 3.46e-9 and 3.00e-10 pu**.
- Seed 0's network-frequency difference from the ordinary hard-clip reference is **6.53e-9 Hz**.
- With noise disabled, the same uninterrupted ML case **fails at the first upper-limit transition**, retaining a trajectory only through **0.2 s**. Its summary is saved under `results/ml_hard/no_noise`; it is explicitly invalid, not a successful result.

Noise addresses the zero-factor Newton starting point in these tested cases. It is not a mathematical guarantee for arbitrary scales, seeds or limiter configurations. The earlier event-by-event branch-reinitialization experiment has been removed from the demo code and is not evidence for the results above.

The scalar RMS backward-Euler solver also reads `RmsOptions(use_noise=True)`
(the default). Set `use_noise=False` to disable auxiliary perturbations regardless
of the solver noise scale. This option currently applies only to scalar RMS
backward Euler. Auxiliary selection uses the algebraic variable name prefixes
`u_plus1_`, `u_plus2_`, `u_minus1_`, and `u_minus2_`, mapped to vector indices by UID.

### Run the saved hard-saturation case in the GUI

1. Open [the IEEE9 limiter grid](results/ml_hard/multilinear/grid.veragrid).
   The file includes the four dispatch-command events.
2. In the Power Flow settings, choose Newton–Raphson, turn off reactive power
   limit control, and run Power Flow.
3. In the RMS settings, choose **RmsProblemPhasor** (rectangular current
   balance), **Explicit** initialization, and **DAE_BackEuler**. Set the time
   step to **0.002 s**, the duration to **1.6 s**, and the tolerance exponent
   to **8** (`1e-8`).
4. Run the RMS simulation. Select **Dispatch command limiter exercise** in
   the RMS results and inspect the inverter's `p_limited` signal.

The scalar solver enables auxiliary-guess noise by default. The run was verified
with the Qt GUI using the saved file and produced 801 finite samples.

For **RMS Small Signal Stability**, keep the same solved power flow and
**RmsProblemPhasor** selection. Set the SSA assessment time to **0 s**.
The current-balance analysis computes the full finite spectrum of the
generalized Jacobian pencil. The limiter case has 21 finite modes at startup.
