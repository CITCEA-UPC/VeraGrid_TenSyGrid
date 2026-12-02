"""Consistent MATLAB-readable output for the four explicit EMT demos."""

from pathlib import Path

import numpy as np
from scipy.io import savemat
from VeraGridEngine.Simulations.EMT.solvers.explicit_euler import discretize_mti


DEMO_DIR = Path(__file__).resolve().parents[1]

# Traces are written at this spacing; the solver and S/Phi keep the native step.
SAVE_STEP = 1e-5


def save_stride(time, save_step: float | None = SAVE_STEP) -> int:
    """Return how many native steps separate two saved samples.

    ``save_step`` must be a whole multiple of the native step; ``None`` keeps
    every sample.
    """
    time = np.asarray(time, dtype=float).ravel()
    h = float(time[1] - time[0])
    if save_step is None or save_step <= h:
        return 1
    stride = int(round(save_step / h))
    if not np.isclose(stride * h, save_step, rtol=1e-9, atol=0.0):
        raise ValueError(f"save_step={save_step:g} s is not a multiple of the native step {h:g} s")
    return stride


def case_dir(name: str) -> Path:
    """Return ``simulation_data/<demo>`` beside the runnable scripts."""
    folder = DEMO_DIR / "simulation_data" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_case_data(folder: Path, *, S, Phi, time, states, state_names,
                   inputs, input_names, metadata=None, basis_names=None,
                   save_step: float | None = SAVE_STEP) -> None:
    """Save aligned traces and forward-Euler discrete next-state S/Phi matrices.

    Each trace matrix has one row per saved sample; the matching names are
    MATLAB cell arrays. ``metadata`` is stored with the traces for provenance.
    S/Phi are discretized at the native step (``native_step``), while the
    traces are thinned to ``save_step`` (``sample_time``): one saved sample
    corresponds to ``save_stride`` applications of the next-state map.
    """
    folder.mkdir(parents=True, exist_ok=True)
    time = np.asarray(time, dtype=float).reshape(-1, 1)
    states = np.asarray(states, dtype=float)
    inputs = np.asarray(inputs, dtype=float)
    if states.shape != (len(time), len(state_names)):
        raise ValueError("State trace dimensions do not match time and names")
    if inputs.shape != (len(time), len(input_names)):
        raise ValueError("Input trace dimensions do not match time and names")
    if len(time) < 2:
        raise ValueError("Discrete MTI export needs at least two time samples")
    h = float(time[1, 0] - time[0, 0])
    if not np.allclose(np.diff(time[:, 0]), h, rtol=1e-9, atol=1e-14):
        raise ValueError("Discrete MTI export requires uniformly sampled traces")
    S, Phi = discretize_mti(S, Phi, h)
    stride = save_stride(time, save_step)
    time, states, inputs = time[::stride], states[::stride], inputs[::stride]
    common = dict(metadata or {})
    common.update(sample_time=stride * h, native_step=h, save_stride=stride,
                  discretization="forward_euler", representation="next_state")
    structure = {"S": S, "sample_time": h, "representation": "next_state"}
    if basis_names is not None:
        if len(basis_names) != S.shape[0]:
            raise ValueError("S basis names do not match its row count")
        structure["basis_names"] = np.asarray(basis_names, dtype=object).reshape(1, -1)
    savemat(folder / "S.mat", structure, do_compression=True)
    savemat(folder / "Phi.mat", {"Phi": Phi, "sample_time": h, "representation": "next_state"}, do_compression=True)
    savemat(folder / "inputs.mat", {
        "time": time, "inputs": inputs,
        "input_names": np.asarray(input_names, dtype=object).reshape(1, -1),
        **common,
    }, do_compression=True)
    savemat(folder / "states.mat", {
        "time": time, "states": states,
        "state_names": np.asarray(state_names, dtype=object).reshape(1, -1),
        **common,
    }, do_compression=True)
