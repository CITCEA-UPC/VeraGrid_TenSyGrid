"""Run the RMS (synchronous dq) IEEE-9 explicit ODE over a long horizon.

This is the RMS counterpart of ``ieee9_full_explicit.py``: same grid, power
flow, π-line charging, loads, Norton slack source, two GFL converters and the
same gen 1 P_ref step. Following STAMP's RMS network, every line current, bus
capacitor voltage and load current is a dq state in a frame rotating at the
base frequency, so the model is an explicit ODE (no algebraic variables).

Beginner's map
--------------
1. MODEL: ``extract`` assembles the EMT grid exactly as in
   ``ieee9_full_explicit``. ``build_rms_dq_polynomial`` in
   ``utils/ieee9_rms_dq.py`` projects its balanced abc network onto dq and
   rewrites both GFLs in the same frame: 68 states instead of 103.
2. EVENT: the same grid ``EmtEvent`` raises gen 1's P_ref.
3. SOLVE: in steady state every dq state is constant, so an implicit solver
   can take millisecond steps. The network keeps its fast modes (the Norton
   slack source gives |λ| ≈ 6e6 1/s), so forward Euler would still need
   h < 0.31 µs; use ``--solver-type ExplicitEuler`` only for short windows.
4. SAVE: ``simulation_data/ieee9_rms_dq_explicit`` holds the continuous-time
   input-aware S/Phi (dx/dt = Phi * monomials(S, [x; u])), dq state and input
   traces, and a plot. abc waveforms are x_a = D cos(ω_b t) + Q sin(ω_b t).
5. CHECK: ``--validate`` integrates the EMT and dq ODEs over 0.2 s with the
   same tight Radau settings and compares the dq result in abc.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.io import savemat

from TensyGridEngine.emt.emt_explicit_converter_demo.experiments.ieee9_pi_charge_event_timeseries import (
    compile_terms, polynomial_rhs,
)
from TensyGridEngine.emt.emt_explicit_converter_demo.utils.explicit_input_events import ExplicitInputEvents
from TensyGridEngine.emt.emt_explicit_converter_demo.utils.ieee9_pi_charge_native import build_native_problem
from TensyGridEngine.emt.emt_explicit_converter_demo.utils.ieee9_pi_charge_polynomial import (
    extract, specialize_inputs,
)
from TensyGridEngine.emt.emt_explicit_converter_demo.utils.ieee9_rms_dq import (
    build_rms_dq_polynomial, emt_coordinate_names, inverse_park,
)
from TensyGridEngine.emt.emt_explicit_converter_demo.utils.simulation_data import case_dir
from VeraGridEngine.enumerations import DynamicIntegrationMethod, EmtSolverTypes


def _piecewise_radau(rows, y0, inputs, event_time, end_time, sample_times):
    """Tight reference solution with the input switched at event_time."""
    values, y = [], np.asarray(y0, dtype=float)
    for (start, stop), input_values in (((0.0, event_time), inputs[0]),
                                        ((event_time, end_time), inputs[1])):
        terms = compile_terms(specialize_inputs(rows, input_values))
        solution = solve_ivp(lambda _, z: polynomial_rhs(z, *terms), (start, stop), y,
                             method="Radau", rtol=1e-10, atol=1e-12, dense_output=True)
        if not solution.success:
            raise RuntimeError(solution.message)
        mask = (sample_times > start if start > 0.0 else sample_times >= start) & (sample_times <= stop)
        values.append(solution.sol(sample_times[mask]).T)
        y = solution.y[:, -1]
    return np.vstack(values)


def validate_against_emt(full, output, dynamic, z0, rows, y0, abc_map, omega,
                         nominal, stepped, *, event_time=0.05, end_time=0.2):
    """Return the worst relative abc mismatch between the EMT and dq ODEs."""
    sample_times = np.linspace(0.0, end_time, int(round(end_time / 1e-4)) + 1)
    inputs = ((nominal,), (stepped,))
    emt = _piecewise_radau(output, z0, inputs, event_time, end_time, sample_times)
    dq = _piecewise_radau(rows, y0, inputs, event_time, end_time, sample_times)
    names = emt_coordinate_names(full, dynamic)
    worst, worst_label = 0.0, None
    for label, d_index, q_index in abc_map:
        if label.startswith("v_"):
            first = names.index(label + "_A")
        elif label.startswith("i_line_"):
            first = names.index(f"i_network_{label[len('i_line_'):]}_A")
        else:
            first = int(label.rsplit("_", 1)[1])
        reference = emt[:, first:first + 3]
        candidate = inverse_park(dq[:, d_index], dq[:, q_index], sample_times, omega)
        error = np.max(np.abs(candidate - reference)) / max(np.max(np.abs(reference)), 1e-9)
        if error > worst:
            worst, worst_label = float(error), label
    return worst, worst_label


def main(*, event_time=0.5, end_time=5.0, power_step=0.10, step=1e-3,
         solver_type="Symbolic", integration_method="DaeTrapezoidal",
         validate=False, output_dir=None):
    if not 0 < event_time < end_time or step <= 0 or power_step == 0:
        raise ValueError("Require 0 < event_time < end_time, positive step, nonzero event")
    if not np.isclose(round(event_time / step) * step, event_time, atol=1e-12):
        raise ValueError("Choose a step that lands exactly on the event")
    output_dir = Path(output_dir) if output_dir is not None else case_dir("ieee9_rms_dq_explicit")
    output_dir.mkdir(parents=True, exist_ok=True)

    # MODEL: assemble the same EMT grid, keeping gen 1's P_ref symbolic.
    events = ExplicitInputEvents("first_gfl_P_reference_step")
    nominal_power = 1.63  # IEEE-9 gen 1 active power, pu on the grid base.
    stepped_power = nominal_power * (1.0 + power_step)
    events.add_event_to_inputs(generator="gen 1", parameter="P_ref", time=event_time,
                               value=stepped_power, name="first GFL P reference step")
    full, output, dynamic, _, _, _ = extract(replacement_B=0.1, symbolic_references=events.references)
    if not np.isclose(events.initial_values(full)[0], nominal_power):
        raise RuntimeError("Extracted P_ref differs from the grid operating point")
    n, m = len(full.get_state_vars()), len(full.get_algebraic_vars())
    x0 = full.get_x0()
    z0 = np.r_[x0[dynamic], x0[n + m - 27:n + m]]

    rows, y0, state_names, abc_map, omega = build_rms_dq_polynomial(full, output, dynamic, z0)
    initial_slope = np.max(np.abs(polynomial_rhs(
        y0, *compile_terms(specialize_inputs(rows, (nominal_power,))))))
    print(f"dq ODE: {len(rows)} states (EMT: {len(output)}), max |dx/dt| at t=0: {initial_slope:.3e}")

    if validate:
        error, label = validate_against_emt(full, output, dynamic, z0, rows, y0, abc_map, omega,
                                            nominal_power, stepped_power)
        print(f"EMT vs dq (0.2 s, Radau): worst relative abc mismatch {error:.3e} ({label})")
        if error > 1e-6:
            raise RuntimeError("dq model does not reproduce the EMT model")

    # SOLVE: native VeraGrid simulation of the dq ODE with the grid event.
    native = build_native_problem(rows, y0, step=step, input_names=events.input_names,
                                  input_values=(nominal_power,),
                                  solver_type=getattr(EmtSolverTypes, solver_type),
                                  explicit=solver_type == "ExplicitEuler",
                                  state_names=state_names, name="ieee9_rms_dq_explicit")
    native.options.integration_method = getattr(DynamicIntegrationMethod, integration_method)
    native.options.simulation_time = end_time
    events.install(full, native)
    print(f"starting native .simulate(): {solver_type}/{integration_method}, step={step:g} s, "
          f"samples≈{end_time / step:.0f}", flush=True)
    result = native.simulate(t0=0.0, t_end=end_time)
    if not result.initialized or not result.converged:
        raise RuntimeError(f"Native simulation failed: {result.initialized=}, {result.converged=}")
    time, state = result.time, result.values
    reference_trace = np.where(time < event_time - 0.5 * step, nominal_power, stepped_power)

    # SAVE: continuous-time S/Phi with P_ref as an input row, and dq traces.
    matrices = build_native_problem(rows, y0, input_names=events.input_names,
                                    input_values=(nominal_power,), explicit=True,
                                    state_names=state_names, name="ieee9_rms_dq_explicit")
    S, Phi = matrices.build_multilinear_matrices_fast()
    basis_names = np.asarray(state_names + list(events.input_names), dtype=object).reshape(1, -1)
    common = {"representation": "continuous_rhs", "frame": "grid dq: x_a = D cos(w t) + Q sin(w t)",
              "omega_base": omega}
    savemat(output_dir / "S.mat", {"S": S, "basis_names": basis_names, **common}, do_compression=True)
    savemat(output_dir / "Phi.mat", {"Phi": Phi, **common}, do_compression=True)
    metadata = {"event_time": event_time, "power_step": power_step, "sample_time": step,
                "solver": f"{solver_type}/{integration_method}", **common}
    savemat(output_dir / "inputs.mat", {
        "time": time.reshape(-1, 1), "inputs": np.column_stack((reference_trace / nominal_power,
                                                                reference_trace)),
        "input_names": np.asarray(["first_gfl_power_scale", "gen_1_P_ref_pu"], dtype=object).reshape(1, -1),
        **metadata}, do_compression=True)
    savemat(output_dir / "states.mat", {
        "time": time.reshape(-1, 1), "states": state,
        "state_names": np.asarray(state_names, dtype=object).reshape(1, -1),
        **metadata}, do_compression=True)

    # Observables comparable with ieee9_full_explicit's plot (same definitions).
    index = {name: k for k, name in enumerate(state_names)}

    def magnitude_rms(label):
        return np.hypot(state[:, index[f"{label}_D"]], state[:, index[f"{label}_Q"]]) / np.sqrt(2.0)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    for bus in (1, 2, 5):
        axes[0].plot(time, magnitude_rms(f"v_bus {bus}"), label=f"bus {bus}")
    for generator, bus in (("gen 1", 1), ("gen 2", 2)):
        i_d, i_q = state[:, index[f"i_line_D_{generator}"]], state[:, index[f"i_line_Q_{generator}"]]
        v_d, v_q = state[:, index[f"v_bus {bus}_D"]], state[:, index[f"v_bus {bus}_Q"]]
        axes[1].plot(time, np.hypot(i_d, i_q) / np.sqrt(2.0), label=generator)
        axes[2].plot(time, 0.5 * (v_d * i_d + v_q * i_q), label=f"{generator} measured")
    axes[2].step(time, reference_trace, where="post", ls="--", label="gen 1 reference")
    for axis, ylabel in zip(axes, ("Voltage RMS (pu)", "GFL current RMS (pu)",
                                    "Generated active power (pu)")):
        axis.axvline(event_time, color="black", ls="--", lw=1)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Modified IEEE-9 RMS dq ODE: native .simulate() with GFL power event")
    plot_path = output_dir / "comparison.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    power = 0.5 * (state[:, index["v_bus 1_D"]] * state[:, index["i_line_D_gen 1"]]
                   + state[:, index["v_bus 1_Q"]] * state[:, index["i_line_Q_gen 1"]])
    event_sample = int(np.searchsorted(time, event_time))
    print(f"native samples={len(time)}, final time={time[-1]:.6g} s, S={S.shape}, Phi={Phi.shape}")
    print(f"event P_ref={nominal_power:g}->{stepped_power:g} pu at {event_time:g} s")
    print(f"gen 1 power pre/final={power[event_sample - 1]:.6g}/{power[-1]:.6g} pu")
    print(f"plot={plot_path}\ndata={output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--event-time", type=float, default=0.5)
    parser.add_argument("--end-time", type=float, default=5.0)
    parser.add_argument("--power-step", type=float, default=0.10)
    parser.add_argument("--step", type=float, default=1e-3)
    parser.add_argument("--solver-type", choices=[member.name for member in EmtSolverTypes], default="Symbolic")
    parser.add_argument("--integration-method", choices=["DaeTrapezoidal", "DaeBDF2", "DaeBackEuler"],
                        default="DaeTrapezoidal")
    parser.add_argument("--validate", action="store_true",
                        help="Check the dq model against the EMT model over 0.2 s first")
    parser.add_argument("--output-dir", type=Path)
    main(**vars(parser.parse_args()))
