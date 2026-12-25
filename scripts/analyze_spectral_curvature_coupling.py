"""
SDF-V137: Spectral Resonant Lines to Feedback Curvature Tensor Coupling.
Bridges Welch PSD peaks of trapped mass cavity to Regge curvature and metric dilation.
"""

from __future__ import annotations
import os
import sys
import math
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt

from src.sdf_v137_constants import CAVITY_LENGTH, CHI_DEFAULT, C_LIGHT, G_NEWTON
from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_valve_node import PhenomenologicalParameters
from src.sdf_v137_asymmetric_coupling import asymmetric_coupling, ValveParameters, THETA_D, DELTA_0
from src.sdf_v137_spectral_analysis import SDFV137SpectralAnalyzer

def run_spectral_curvature_analysis():
    print("[*] Simulating asymmetric coupling & trapped mass cycles...")
    params = PhenomenologicalParameters(
        kappa_transfer=0.0, force_threshold=0.0, force_scale=1.0,
        inlet_gain=0.2, outlet_gain=0.2,
        inlet_baseline=0.5, outlet_baseline=0.5, beta_flexo=0.0,
    )
    sim = SDFV137CycleSimulator(parameters=params, closure_ratio=0.25)
    num_cycles = 100
    summaries = sim.run_multiple_cycles(num_cycles=num_cycles)
    
    face = ((0., -1., -1.), (0., 1., -1.), (0., 0., 1.))
    valve_params = ValveParameters()
    
    dps_series = []
    vort_series = []
    
    for summary in summaries:
        for rec in summary.records:
            drive = rec.applied_drive
            velocity = (-1.0 * (1.0 + 0.20 * drive), 0.08 * drive, 0.0)
            shear = (0.0, 0.0, 0.08 * drive)
            res = asymmetric_coupling(
                face=face, velocity=velocity, pressure=drive, shear=shear,
                alpha=THETA_D, params=valve_params
            )
            dps_series.append(res.delta_p)
            vort_mag = math.sqrt(sum(v*v for v in res.chiral_vorticity))
            vort_series.append(vort_mag)

    dps_arr = np.asarray(dps_series)
    vort_arr = np.asarray(vort_series)
    N = len(dps_arr)
    t = np.arange(N)

    # 1. Spectral PSD Analysis using class staticmethod
    freqs_p, psd_p = SDFV137SpectralAnalyzer.compute_psd(dps_arr, fs=1.0)
    freqs_v, psd_v = SDFV137SpectralAnalyzer.compute_psd(vort_arr, fs=1.0)

    # 2. Dynamic Curvature Feedback
    chi = CHI_DEFAULT
    delta_eff = np.maximum(1e-6, DELTA_0 - chi * np.maximum(0.0, dps_arr))
    k_local = (DELTA_0 + chi * np.maximum(0.0, dps_arr)) / DELTA_0
    
    # 3. Spacetime Metric Interval g_00 & Proper Time Dilation
    G_const = G_NEWTON
    c_const = C_LIGHT
    M_eff = 1.9909e-30
    r_hinge = CAVITY_LENGTH  # Femtometer scale cavity defect
    phi_grav = (2.0 * G_const * M_eff) / (c_const**2 * r_hinge)
    
    # Chiral vorticity contribution to local frame dragging / dilation
    g_00 = -(1.0 - phi_grav - 0.05 * (vort_arr / (np.max(vort_arr) + 1e-9))**2)
    time_dilation = np.sqrt(np.abs(g_00))

    # 4. Generate 4-Panel Visualization
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("SDF-V137: Trapped Mass Spectral Resonances & Feedback Curvature Tensor Coupling", fontsize=13, fontweight='bold')

    # Panel A: Spectral PSD
    axs[0, 0].semilogy(freqs_p, psd_p, label=r'Flux $\Delta P$ PSD', color='crimson', lw=1.5)
    axs[0, 0].semilogy(freqs_v, psd_v, label=r'Chiral Vorticity $\|\vec{\omega}\|$ PSD', color='navy', lw=1.2, ls='--')
    axs[0, 0].set_title("A. Cavity Spectral Density (Welch PSD)")
    axs[0, 0].set_xlabel("Normalized Frequency (cycles/step)")
    axs[0, 0].set_ylabel("Power Spectral Density")
    axs[0, 0].grid(True, alpha=0.3)
    axs[0, 0].legend()

    # Panel B: Dynamic Curvature Tensor Proxy & Aperture Deficit
    axs[0, 1].plot(t[:1000], k_local[:1000], label=r'Curvature Tensor Proxy $K_{\mathrm{local}}$', color='darkorange', lw=1.2)
    ax_twin = axs[0, 1].twinx()
    ax_twin.plot(t[:1000], delta_eff[:1000], label=r'$\delta_{\mathrm{eff}}$ Deficit (rad)', color='forestgreen', lw=1.0, ls=':')
    axs[0, 1].set_title(r"B. Local Curvature Response & Deficit Angle $\delta_{\mathrm{eff}}$")
    axs[0, 1].set_xlabel("Discrete Abacus Clock Steps")
    axs[0, 1].set_ylabel(r"$K_{\mathrm{local}}$ Proxy")
    ax_twin.set_ylabel(r"Aperture $\delta_{\mathrm{eff}}$ [rad]")
    axs[0, 1].grid(True, alpha=0.3)

    # Panel C: Metric Dilation & Redshift
    axs[1, 0].plot(t[:1000], (1.0 - time_dilation[:1000]) * 1e6, color='purple', lw=1.2)
    axs[1, 0].set_title(r"C. Metric Frame Dilation Shift: $(1 - \sqrt{-g_{00}}) \times 10^6$ (ppm)")
    axs[1, 0].set_xlabel("Discrete Abacus Clock Steps")
    axs[1, 0].set_ylabel("Dilation Shift (ppm)")
    axs[1, 0].grid(True, alpha=0.3)

    # Panel D: Phase Space of Curvature vs Trapped Flux
    scatter = axs[1, 1].scatter(dps_arr[::10], k_local[::10], c=vort_arr[::10], cmap='viridis', s=12, alpha=0.7)
    cbar = fig.colorbar(scatter, ax=axs[1, 1])
    cbar.set_label(r"Vorticity $\|\vec{\omega}\|$")
    axs[1, 1].set_title(r"D. Curvature Attractor vs Trapped Bisector Flux $\Delta P$")
    axs[1, 1].set_xlabel(r"Bisector Flux Proxy $\Delta P$")
    axs[1, 1].set_ylabel(r"$K_{\mathrm{local}}$")
    axs[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = "spectral_trapped_curvature_analysis.png"
    plt.savefig(out_path, dpi=300)
    print(f"[+] Successfully wrote: {out_path}")
    print(f"[+] Dominant spectral peak (Flux): {freqs_p[np.argmax(psd_p)]:.5f} cycles/step")
    print(f"[+] Mean Curvature Proxy K_local: {np.mean(k_local):.5f}")
    print(f"[+] Mean Metric Potential shift: {np.mean(1.0 - time_dilation)*1e6:.5f} ppm")

if __name__ == "__main__":
    run_spectral_curvature_analysis()
