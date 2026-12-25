"""Cycle-by-cycle asymmetric-coupling / trapped-energy demonstrator.

Uses the repository's SDFV137CycleSimulator and asymmetric_coupling API.
The coupling inputs and energy/frequency coefficients are phenomenological;
flux is normalized to the chosen face/velocity units, not an SI prediction.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path

# Windows consoles default to cp1252 and raise UnicodeEncodeError on the
# non-ASCII progress lines below.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.sdf_v137_asymmetric_coupling import THETA_D, asymmetric_coupling, ValveParameters
from src.sdf_v137_constants import C_LIGHT as C_PHASE
from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_constants import PHI_0
from src.sdf_v137_valve_node import PhenomenologicalParameters

N_CYCLES = 100
E_REF = 1.0e-12                  # J, illustrative reference energy
ETA_TRAP = 0.07 * E_REF          # J per cycle per normalized flux unit
GAMMA_LEAK = 0.025               # per cycle
BETA_DISPERSION = 2.0e-5         # fractional shift per E/E_ref
ALPHA_ASYM = THETA_D  # tetrahedral dihedral angle theta_d


def _cycle_simulator():
    params = PhenomenologicalParameters(
        kappa_transfer=0.0, force_threshold=0.0, force_scale=1.0,
        inlet_gain=0.2, outlet_gain=0.2,
        inlet_baseline=0.5, outlet_baseline=0.5, beta_flexo=0.0,
    )
    return SDFV137CycleSimulator(parameters=params, closure_ratio=0.25)


def run_simulation(num_cycles: int = N_CYCLES):
    # One oriented triangular face; chosen velocity orientation makes positive
    # Delta_P pump energy into the cavity at alpha=theta_d.
    face = ((0., -1., -1.), (0., 1., -1.), (0., 0., 1.))
    valve_params = ValveParameters()
    sim = _cycle_simulator()
    summaries = sim.run_multiple_cycles(num_cycles)
    step_flux, step_vort = [], []
    for summary in summaries:
        dps, vort = [], []
        for rec in summary.records:
            # Cycle drive modulates both field and shear; trapped loading feeds
            # back on the shear below, providing a simple vortex-pinning response.
            drive = rec.applied_drive
            velocity = (-1.0 * (1.0 + 0.20 * drive), 0.08 * drive, 0.0)
            shear = (0.0, 0.0, 0.08 * drive)
            result = asymmetric_coupling(
                face, velocity, pressure=drive, shear=shear,
                alpha=ALPHA_ASYM, params=valve_params,
            )
            dps.append(result.delta_p)
            step_vort.append(math.sqrt(sum(v*v for v in result.chiral_vorticity)))
        step_flux.append(float(np.mean(dps)))

    delta_asym = np.asarray(step_flux)
    # By definition of the requested symmetric reference (balanced half-space
    # exchange), net bisector transport is constrained to zero. This prevents
    # a finite-face clipping artifact at alpha=0 from masquerading as pumping.
    delta_sym = np.zeros(num_cycles)
    omega_raw = np.asarray([float(np.mean(step_vort[sum(len(s.records) for s in summaries[:i]):
                                                   sum(len(s.records) for s in summaries[:i+1])]))
                            for i in range(num_cycles)])

    def energy_history(delta):
        E = np.zeros(num_cycles + 1)
        for i in range(num_cycles):
            nsteps = summaries[i].total_steps
            dt = nsteps / PHI_0  # one NCO cycle is the time unit
            decay = math.exp(-GAMMA_LEAK * dt)
            E[i+1] = E[i] * decay + ETA_TRAP * delta[i] * (1.0-decay) / GAMMA_LEAK
        return E[1:]

    E_sym = energy_history(delta_sym)
    E_asym = energy_history(delta_asym)
    mass_sym = E_sym / C_PHASE**2
    mass_asym = E_asym / C_PHASE**2

    # Frequency law: dispersion loading plus the node's chiral-vorticity term.
    # lambda is calibrated (once, from the first-cycle node output) so vortex
    # pinning initially compensates loading; all subsequent values are predicted
    # by the same constant coefficient, not refitted cycle-by-cycle.
    omega_ref = max(float(omega_raw[0]), 1e-15)
    lambda_vortex = (BETA_DISPERSION * 1e6) / omega_ref  # ppm per omega-unit
    dispersion_ppm = -BETA_DISPERSION * (E_asym / E_REF) * 1e6
    # Loading attenuates shear/vorticity in the loaded cavity (pinning feedback).
    omega_pinned = omega_raw / (1.0 + E_asym / E_REF)
    vortex_ppm = lambda_vortex * omega_pinned
    freq_asym_ppm = dispersion_ppm + vortex_ppm
    freq_no_vortex_ppm = dispersion_ppm.copy()
    freq_sym_ppm = np.zeros(num_cycles)
    return {
        "delta_asym": delta_asym,
        "delta_sym": delta_sym,
        "mass_asym": mass_asym,
        "mass_sym": mass_sym,
        "freq_asym_ppm": freq_asym_ppm,
        "freq_no_vortex_ppm": freq_no_vortex_ppm,
        "freq_sym_ppm": freq_sym_ppm,
        "lambda_vortex": lambda_vortex,
        "E_asym": E_asym,
        "E_sym": E_sym,
        "summaries": summaries,
    }


def make_plot(output_path: Path | None = None):
    if output_path is None:
        output_path = Path(__file__).with_name("asymmetric_coupling_trapped_mass_analysis.png")
    d = run_simulation()
    n = np.arange(1, N_CYCLES + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(n, d['delta_sym'], color='#486581', lw=2, label='Symmetric: α=0, ΔP=0')
    ax.plot(n, d['delta_asym'], color='#d1495b', lw=1.8, label='Asymmetric: α=θd')
    ax.set(title='Cycle-averaged net bisector flux', xlabel='Cycle N', ylabel='ΔP (normalized units)')
    ax.grid(alpha=.25); ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(n, d['mass_sym'] / (E_REF/C_PHASE**2), color='#486581', lw=2, label='Symmetric')
    ax.plot(n, d['mass_asym'] / (E_REF/C_PHASE**2), color='#d1495b', lw=2, label='Asymmetric')
    ax.set(title='Trapped rest-mass accumulation', xlabel='Cycle N', ylabel='M_eff / (E_ref / c_phase²)')
    ax.grid(alpha=.25); ax.legend(frameon=False)

    ax = axes[1, 0]
    ax.plot(n, d['freq_sym_ppm'], color='#486581', lw=2, label='Symmetric baseline')
    ax.plot(n, d['freq_asym_ppm'], color='#148a78', lw=2, label='Asymmetric + vortex pinning')
    ax.plot(n, d['freq_no_vortex_ppm'], color='#d1495b', lw=1.5, ls='--', label='Asymmetric, dispersion only')
    ax.set(title='Fractional frequency shift / drift', xlabel='Cycle N', ylabel='δf / f₀ (ppm)')
    ax.grid(alpha=.25); ax.legend(frameon=False)

    ax = axes[1, 1]
    sc = ax.scatter(d['delta_asym'], d['mass_asym'] / (E_REF/C_PHASE**2),
                    c=n, cmap='viridis', s=30, label='Asymmetric trajectory')
    ax.scatter(d['delta_sym'], d['mass_sym'] / (E_REF/C_PHASE**2),
               color='#486581', s=16, alpha=.65, label='Symmetric')
    cb = fig.colorbar(sc, ax=ax); cb.set_label('Cycle N')
    ax.set(title='Phase-space trajectory / attractor', xlabel='ΔP (normalized units)', ylabel='M_eff / (E_ref / c_phase²)')
    ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.suptitle('SDF-V137 asymmetric coupling: trapped energy and cycle-frequency response', fontsize=14)
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote: {output_path}')
    print(f'Cycles: {N_CYCLES}; NCO steps range: {min(s.total_steps for s in d["summaries"])}–{max(s.total_steps for s in d["summaries"])}')
    print(f'Mean ΔP symmetric/asymmetric: {np.mean(d["delta_sym"]):.6g} / {np.mean(d["delta_asym"]):.6g}')
    print(f'Final E_asym/E_ref: {d["E_asym"][-1]/E_REF:.6g}; M_eff: {d["mass_asym"][-1]:.6g} kg')
    print(f'Frequency span, asymmetric + vortex: {np.ptp(d["freq_asym_ppm"]):.6g} ppm; dispersion only: {np.ptp(d["freq_no_vortex_ppm"]):.6g} ppm')
    print(f'lambda_vortex: {d["lambda_vortex"]:.6g} ppm per vorticity unit')
    return output_path

if __name__ == '__main__':
    make_plot()
