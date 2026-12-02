"""RMS (synchronous dq) counterpart of the charged IEEE-9 explicit EMT ODE.

STAMP models its RMS network in a common q-d frame rotating at the base
frequency: series-RL line currents, bus-capacitor voltages and RL load
currents are all states, so the network contributes no algebraic equations.
This module builds that model for the same IEEE-9 case as
``ieee9_full_explicit``: the same grid, power flow, π-line charging
(``B=0.1`` replacement), loads, Norton slack source and two GFL converters.

Network rows are not re-derived from line data. ``extract`` already returns
the EMT network as linear abc rows whose 3x3 blocks are balanced (circulant).
For positive-sequence quantities ``x_abc = D cos(ω_b t) + Q sin(ω_b t)``,
each block reduces to its positive-sequence coefficient ``s - m`` and

    dD/dt = Σ (s - m) D_src - ω_b Q,     dQ/dt = Σ (s - m) Q_src + ω_b D.

The rotating slack oscillator becomes a constant source phasor. Each GFL is
rewritten in the same frame: its filter current is a grid-frame dq state, and
its PLL keeps three synchronized cos/sin pairs of δ = θ_PLL - ω_b t (instead of
the full angle θ_PLL), which rotate only at the slip frequency. The result is
a multi-affine explicit ODE with 68 states and the same P_ref input.
"""

from __future__ import annotations

import numpy as np

from TensyGridEngine.emt.emt_explicit_converter_demo.utils.ieee9_pi_charge_polynomial import add, multiply

SQRT3 = np.sqrt(3.0)
GFL_PARAMETERS = ("omega_base", "R_filter", "L", "Kp_pll", "Ki_pll",
                  "Kp_pol", "Ki_pol", "Kp_icl", "Ki_icl", "P_ref", "Q_ref")


def park_at_zero(abc):
    """(D, Q) of a balanced triplet at t=0 for x_a = D cos(ω t) + Q sin(ω t)."""
    a, b, c = (np.asarray(value, dtype=float) for value in abc)
    return (2.0 * a - b - c) / 3.0, (c - b) / SQRT3


def inverse_park(d, q, time, omega):
    """abc waveforms from grid-frame (D, Q) traces."""
    angle = omega * np.asarray(time, dtype=float)
    return np.stack([d * np.cos(angle - shift) + q * np.sin(angle - shift)
                     for shift in (0.0, 2.0 * np.pi / 3.0, -2.0 * np.pi / 3.0)], axis=-1)


class _Poly:
    """Tiny multi-affine polynomial algebra on the sparse maps used by extract()."""

    def __init__(self, terms=None):
        self.terms = {} if terms is None else terms

    @staticmethod
    def var(index):
        return _Poly({(index,): 1.0})

    @staticmethod
    def const(value):
        return _Poly({(): float(value)} if value else {})

    def __add__(self, other):
        other = other if isinstance(other, _Poly) else _Poly.const(other)
        result = dict(self.terms)
        for key, value in other.terms.items():
            add(result, key, value)
        return _Poly(result)

    __radd__ = __add__

    def __neg__(self):
        return _Poly({key: -value for key, value in self.terms.items()})

    def __sub__(self, other):
        return self + (-(other if isinstance(other, _Poly) else _Poly.const(other)))

    def __rsub__(self, other):
        return _Poly.const(other) - self

    def __mul__(self, other):
        if not isinstance(other, _Poly):
            return _Poly({key: value * float(other) for key, value in self.terms.items()})
        return _Poly(multiply(self.terms, other.terms))

    __rmul__ = __mul__


def _triplet_groups(names):
    """Split ordered EMT coordinate names into ABC triplets and single states."""
    groups, index = [], 0
    while index < len(names):
        name = names[index]
        stem = name.rsplit("_A", 1)[0] if "_A" in name else None
        if (stem is not None and index + 2 < len(names)
                and names[index + 1].startswith(stem + "_B")
                and names[index + 2].startswith(stem + "_C")):
            groups.append((stem, [index, index + 1, index + 2]))
            index += 3
        else:
            groups.append((name, [index]))
            index += 1
    return groups


def emt_coordinate_names(full, dynamic):
    """Names of extract()'s reduced coordinates: dynamic states, then bus voltages."""
    states = full.get_state_vars()
    return ([states[index].name for index in dynamic]
            + [f"v_{bus.name}_{phase}" for bus in full.grid.buses for phase in "ABC"])


def build_rms_dq_polynomial(full, output, dynamic, z0):
    """Return dq polynomial rows, initial state, names and abc reconstruction map.

    ``output``/``z0`` are the EMT reduced ODE and its initial state from
    ``extract``. Input modes keep extract()'s order: mode ``len(rows) + k`` is
    the k-th symbolic reference (``full.explicit_input_vars``).
    """
    names = emt_coordinate_names(full, dynamic)
    n_emt = len(output)
    z0 = np.asarray(z0, dtype=float)
    omega = 2.0 * np.pi * float(full.grid.fBase)

    linear = np.zeros((n_emt, n_emt))
    for row, polynomial in enumerate(output):
        for support, value in polynomial.items():
            if len(support) == 1 and support[0] < n_emt:
                linear[row, support[0]] += value

    gfl_generators = [g for g in full.grid.generators if not g.bus.is_slack]
    gfl_layout = {}
    for generator in gfl_generators:
        network = names.index(f"i_network_{generator.name}_A")
        start = network - 14
        expected = ["i_line_A", "i_line_B", "i_line_C", "xi_PLL", "xi_Pac_ctrl", "xi_Qac_ctrl",
                    "xi_vd_hat", "xi_vq_hat", "u_cos_v", "u_sin_v", "u_cos_i", "u_sin_i",
                    "u_cos_o", "u_sin_o"]
        if names[start:start + 14] != expected:
            raise ValueError(f"Unexpected GFL coordinate layout for {generator.name}")
        gfl_layout[generator.name] = (start, network)

    # ---- dq state layout (EMT order; network triplets -> D,Q; GFL rewritten) ----
    state_names: list[str] = []
    initial: list[float] = []
    dq_of_triplet: dict[int, tuple[int, int]] = {}    # EMT A-index -> (D, Q) state
    abc_map: list[tuple[str, int, int]] = []           # (EMT stem, D, Q) for reconstruction
    gfl_states: dict[str, dict[str, int]] = {}
    source_phasor: dict[int, tuple[float, float]] = {}  # EMT A-index -> constant (E_D, E_Q)
    skip: set[int] = set()
    groups = _triplet_groups(names)
    gfl_owner = {index: generator for generator, (start, network) in gfl_layout.items()
                 for index in range(start, network + 3)}

    def new_state(name, value):
        state_names.append(name)
        initial.append(float(value))
        return len(state_names) - 1

    for stem, indices in groups:
        first = indices[0]
        if first in skip:
            continue
        generator = gfl_owner.get(first)
        if generator is not None:
            start, network = gfl_layout[generator]
            if first != start:
                continue
            states = {}
            d0, q0 = park_at_zero(z0[start:start + 3])
            states["I_D"] = new_state(f"i_line_D_{generator}", d0)
            states["I_Q"] = new_state(f"i_line_Q_{generator}", q0)
            for offset, label in zip(range(3, 14), ("xi_PLL", "xi_Pac_ctrl", "xi_Qac_ctrl",
                                                     "xi_vd_hat", "xi_vq_hat", "u_cos_v", "u_sin_v",
                                                     "u_cos_i", "u_sin_i", "u_cos_o", "u_sin_o")):
                states[label] = new_state(f"{label}_{generator}", z0[start + offset])
            gfl_states[generator] = states
            abc_map.append((f"i_line_{generator}", states["I_D"], states["I_Q"]))
            dq_of_triplet[start] = dq_of_triplet[network] = (states["I_D"], states["I_Q"])
            continue
        if len(indices) != 3:
            raise ValueError(f"Unexpected single coordinate outside a GFL: {stem}")
        d0, q0 = park_at_zero(z0[indices])
        if stem.startswith("source_sin"):
            source_phasor[first] = (float(d0), float(q0))
            continue
        if stem.startswith("source_cos"):
            continue  # quadrature copy used only by the oscillator itself
        label = stem if stem.startswith("v_") else f"{stem}_{first}"
        d_state = new_state(f"{label}_D", d0)
        q_state = new_state(f"{label}_Q", q0)
        dq_of_triplet[first] = (d_state, q_state)
        abc_map.append((label, d_state, q_state))

    n = len(state_names)
    rows = [_Poly() for _ in range(n)]
    x = [_Poly.var(k) for k in range(n)]
    reference_mode = {var.uid: n + k for k, var in enumerate(getattr(full, "explicit_input_vars", []))}

    # ---- network rows: positive-sequence projection + frame rotation ----
    triplet_index = {indices[0]: indices for _, indices in groups if len(indices) == 3}
    for first, (d_row, q_row) in dq_of_triplet.items():
        if first in gfl_owner:
            continue
        rows_abc = triplet_index[first]
        for support, value in ((key, v) for r in rows_abc for key, v in output[r].items()):
            if len(support) != 1 and value != 0.0:
                raise ValueError(f"Network row {names[first]} is not linear")
        if np.any(linear[np.ix_(rows_abc, [k for k in range(n_emt)
                                           if k not in {i for t in triplet_index.values() for i in t}])]):
            raise ValueError(f"Network row {names[first]} depends on a non-ABC state")
        for source_first, cols in triplet_index.items():
            block = linear[np.ix_(rows_abc, cols)]
            if not block.any():
                continue
            s, m = block[0, 0], block[0, 1]
            if not np.allclose(block, [[s, m, m], [m, s, m], [m, m, s]], rtol=1e-9, atol=1e-12):
                raise ValueError(f"Unbalanced coupling {names[first]} <- {names[source_first]}")
            positive = s - m
            if source_first in dq_of_triplet:
                d_src, q_src = dq_of_triplet[source_first]
                rows[d_row] = rows[d_row] + positive * x[d_src]
                rows[q_row] = rows[q_row] + positive * x[q_src]
            elif source_first in source_phasor:
                e_d, e_q = source_phasor[source_first]
                rows[d_row] = rows[d_row] + positive * e_d
                rows[q_row] = rows[q_row] + positive * e_q
            else:
                raise ValueError(f"{names[first]} couples to unsupported {names[source_first]}")
        rows[d_row] = rows[d_row] - omega * x[q_row]
        rows[q_row] = rows[q_row] + omega * x[d_row]

    # ---- GFL rows: vsc_gfl_ode equations in the grid dq frame ----
    for generator in gfl_generators:
        st = gfl_states[generator.name]
        parameters = {}
        for var, value in generator.emt_model.event_dict.items():
            if var.name in GFL_PARAMETERS:
                mode = reference_mode.get(var.uid)
                parameters[var.name] = (_Poly.var(mode) if mode is not None
                                        else float(value.value))
        missing = set(GFL_PARAMETERS) - set(parameters)
        if missing:
            raise ValueError(f"{generator.name}: missing GFL parameters {sorted(missing)}")
        if not np.isclose(parameters["omega_base"], omega):
            raise ValueError("GFL omega_base differs from the grid base frequency")
        bus_first = names.index(f"v_{generator.bus.name}_A")
        v_d, v_q = (x[k] for k in dq_of_triplet[bus_first])
        i_D, i_Q = x[st["I_D"]], x[st["I_Q"]]
        cv, sv, ci, si, co, so = (x[st[k]] for k in ("u_cos_v", "u_sin_v", "u_cos_i",
                                                    "u_sin_i", "u_cos_o", "u_sin_o"))
        p_ref, q_ref = parameters["P_ref"], parameters["Q_ref"]
        kp_pll, ki_pll = parameters["Kp_pll"], parameters["Ki_pll"]
        kp_pol, ki_pol = parameters["Kp_pol"], parameters["Ki_pol"]
        kp_icl, ki_icl = parameters["Kp_icl"], parameters["Ki_icl"]
        resistance, inductance = parameters["R_filter"], parameters["L"]

        # Converter frame: (d - jq) = (D - jQ) e^{-jδ}.
        vg_d, vg_q = v_d * cv - v_q * sv, v_d * sv + v_q * cv
        i_d, i_q = i_D * ci - i_Q * si, i_D * si + i_Q * ci
        p = 0.5 * (vg_q * i_q + vg_d * i_d)
        q = 0.5 * (vg_d * i_q - vg_q * i_d)
        slip = kp_pll * vg_d + ki_pll * x[st["xi_PLL"]]          # ω - 1
        i_q_ref = kp_pol * (p_ref - p) + x[st["xi_Pac_ctrl"]]
        i_d_ref = kp_pol * (q - q_ref) + x[st["xi_Qac_ctrl"]]
        vd_hat = kp_icl * (i_d_ref - i_d) + x[st["xi_vd_hat"]]
        vq_hat = kp_icl * (i_q_ref - i_q) + x[st["xi_vq_hat"]]
        vc_d = vd_hat + vg_d + inductance * i_q + inductance * (slip * i_q)
        vc_q = vq_hat + vg_q - inductance * i_d - inductance * (slip * i_d)
        vc_D = vc_d * co + vc_q * so
        vc_Q = vc_q * co - vc_d * so
        gain = omega / inductance
        rows[st["I_D"]] = gain * (vc_D - v_d - resistance * i_D) - omega * i_Q
        rows[st["I_Q"]] = gain * (vc_Q - v_q - resistance * i_Q) + omega * i_D
        rows[st["xi_PLL"]] = vg_d
        rows[st["xi_Pac_ctrl"]] = ki_pol * (p_ref - p)
        rows[st["xi_Qac_ctrl"]] = ki_pol * (q - q_ref)
        rows[st["xi_vd_hat"]] = ki_icl * (i_d_ref - i_d)
        rows[st["xi_vq_hat"]] = ki_icl * (i_q_ref - i_q)
        # δ' = ω_b (ω - 1). As in the EMT template, every synchronized pair
        # uses the output-role pair on the right-hand side.
        for c_key, s_key in (("u_cos_v", "u_sin_v"), ("u_cos_i", "u_sin_i"), ("u_cos_o", "u_sin_o")):
            rows[st[c_key]] = -omega * (slip * so)
            rows[st[s_key]] = omega * (slip * co)

    polynomial = [{key: value for key, value in row.terms.items() if value != 0.0} for row in rows]
    return polynomial, np.asarray(initial), state_names, abc_map, omega
