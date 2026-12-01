"""Uninterrupted IEEE9 ml_hard limiter run with solver auxiliary-guess noise.

One problem and one integration call handle all command events. No branch
reinitialization, state transfer, segmented restart, or output clamping is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import VeraGridEngine.api as gce
from VeraGridEngine.Devices.Events.rms_event import RmsEvent
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from VeraGridEngine.Simulations.Rms.numerical.back_euler_fx import BackEulerImplicitIntegration
from demo_consortium.cases import build_case
from demo_consortium.run import make_problem, extract_signals


def run_uninterrupted(output: Path, hard_reference: bool, noise: float, seed: int):
    """Run all limiter command events in one native RMS BE simulation."""
    grid, pf, inverter = build_case('ieee9', False, limiter=True, hard_reference=hard_reference)
    parameter = next(v for v in inverter.rms_model.event_dict if v.name.endswith('.p_command'))
    baseline = float(inverter.rms_model.event_dict[parameter].value)
    ratio = inverter.Snom/grid.Sbase
    lower, upper = baseline-.15*ratio, baseline+.15*ratio
    event_times = np.array([.2, .6, .8, 1.2])
    commands = np.array([baseline, upper+.2*ratio, baseline, lower-.2*ratio, baseline])
    group = RmsEventsGroup(name='Dispatch command limiter exercise')
    grid.add_rms_events_group(group)
    for index, event_time in enumerate(event_times):
        grid.add_rms_event(RmsEvent(name=f'Dispatch change {index+1}', device=inverter,
            parameter=parameter, time=float(event_time), value=float(commands[index+1]),
            group=group, force_step_alignment=True))
    output.mkdir(parents=True, exist_ok=True)
    gce.save_file(grid, str(output/'grid.veragrid'))
    problem = make_problem(grid, pf, False, 1.6, .002)
    problem.set_events_group(group)
    solver = BackEulerImplicitIntegration(problem, 0., 1.6, .002, 80, 1e-8,
                                          ml_auxiliary_noise=noise, ml_auxiliary_seed=seed)
    time, values, initialized, converged = solver.simulate()
    signals = extract_signals(problem, grid, values, False)
    # Use the RMS event convention: the changed command drives the interval
    # following its accepted boundary. No limiter output is overwritten.
    command_index = np.searchsorted(event_times, time-1e-12, side='right')
    requested = commands[command_index]
    limited = signals[f'{inverter.name}:p_limited']
    expected = np.clip(requested, lower, upper)
    max_clip_error = float(np.max(abs(limited-expected)))
    finite = bool(np.isfinite(values).all())
    summary = dict(case='ieee9', formulation='RMS', limiter='hard reference' if hard_reference else 'ml_hard_sat',
        initialized=bool(initialized), converged=bool(converged), finite=finite,
        final_time=float(time[-1]), requested_duration=1.6,
        lower=lower, upper=upper, max_clip_error=max_clip_error,
        noise_standard_deviation=noise, noise_seed=seed,
        perturbed_auxiliary_count=int(solver.ml_auxiliary_noise.indices.size),
        perturbed_steps=solver.ml_auxiliary_noise.applications,
        integration_calls=1, branch_reinitializations=0,
        valid=bool(initialized and converged and finite and time[-1]>=1.6-1e-10 and max_clip_error<1e-7))
    np.savez_compressed(output/'traces.npz', time=time, requested=requested, limited=limited, **signals)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)
    return time, signals, summary, grid, requested, limited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'results'/'ml_hard')
    parser.add_argument('--noise', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    t_ml, ml, report, grid, requested, limited = run_uninterrupted(args.output/'multilinear', False, args.noise, args.seed)
    t_ref, reference, ref_report, _, _, ref_limited = run_uninterrupted(args.output/'hard_reference', True, 0., args.seed)
    if not report['valid'] or not ref_report['valid']:
        raise RuntimeError('An uninterrupted limiter run failed; see its summary.json (no restart fallback used)')
    np.testing.assert_allclose(t_ml, t_ref, rtol=0, atol=1e-12)
    frequency_keys = [key for key in ml if key.endswith(':omega')]
    max_frequency_error = max(float(np.max(abs(ml[key]-reference[key]))*grid.fBase) for key in frequency_keys)
    comparison = dict(max_frequency_difference_hz=max_frequency_error, ml_hard=report,
                      hard_reference=ref_report, valid=bool(max_frequency_error<1e-4))
    (args.output/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    if not comparison['valid']:
        raise RuntimeError('Noisy ML run differs materially from the hard-clip reference')
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout='constrained')
    axes[0].plot(t_ml, requested*grid.Sbase, label='Requested dispatch command')
    axes[0].plot(t_ml, limited*grid.Sbase, label='Solved ml_hard output')
    axes[0].plot(t_ref, ref_limited*grid.Sbase, '--', label='Hard-clip reference')
    for bound in (report['lower'], report['upper']):
        axes[0].axhline(bound*grid.Sbase, color='gray', linestyle=':', linewidth=1.)
    axes[0].set_ylabel('Power command [MW]')
    for key in frequency_keys:
        axes[1].plot(t_ml, (ml[key]-1)*grid.fBase, label=key.split(':')[0])
    axes[1].set_ylabel('Frequency deviation [Hz]')
    axes[2].plot(t_ml, (limited-ref_limited)*grid.Sbase, label='ML minus hard-clip output')
    axes[2].set_ylabel('Limiter difference [MW]')
    axes[2].set_xlabel('Time [s]')
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    axes[0].set_title(f'Uninterrupted IEEE9 ml_hard: auxiliary-guess noise σ={args.noise:g}, seed={args.seed}')
    fig.savefig(args.output/'limiter_demo.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
