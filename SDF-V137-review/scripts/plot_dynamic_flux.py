"""Plot dynamic pressure coupling and flux drift analysis for SDF-V137."""

from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_valve_node import PhenomenologicalParameters


def generate_analysis_plot(output_path: str = "dynamic_pressure_flux_analysis.png") -> None:
    # استفاده از پارامترهای استاندارد پدیده‌شناختی سازگار با SDF-V137
    params = PhenomenologicalParameters(
        kappa_transfer=0.5,
        force_threshold=0.0,
        force_scale=1.0,
        inlet_gain=0.4,
        outlet_gain=0.4,
        inlet_baseline=0.5,
        outlet_baseline=0.5,
        beta_flexo=0.05,
    )

    # ۱. شبیه‌سازی حالت پایه / متقارن
    sim_static = SDFV137CycleSimulator(
        parameters=params,
        closure_ratio=0.25,
        pressure_bias=0.0,
        chi_geometry=0.0,
    )
    summary_static = sim_static.run_cycle_until_trigger()

    # ۲. شبیه‌سازی حالت دینامیک همراه با اختلاف فشار و کوپلینگ هندسی
    sim_dynamic = SDFV137CycleSimulator(
        parameters=params,
        closure_ratio=0.0,
        pressure_bias=0.45,
        chi_geometry=0.03,
    )
    summary_dynamic = sim_dynamic.run_cycle_until_trigger()

    # رسم نمودارها
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=False)

    # پنل اول: تغییرات روزنه موثر و نشت
    steps_s = [r.step_index for r in summary_static.records]
    leak_s = [r.effective_leakage for r in summary_static.records]
    steps_d = [r.step_index for r in summary_dynamic.records]
    leak_d = [r.effective_leakage for r in summary_dynamic.records]

    axes[0].plot(steps_s, leak_s, label="Static (Bias=0)", color="blue", alpha=0.7)
    axes[0].plot(steps_d, leak_d, label="Dynamic (Bias=0.45, Chi=0.03)", color="red", linestyle="--")
    axes[0].set_title("SDF-V137 Effective Leakage Evolution per Cycle")
    axes[0].set_ylabel("Effective Leakage")
    axes[0].legend()
    axes[0].grid(True)

    # پنل دوم: پورتریت هدایت ورودی و خروجی در حالت دینامیک
    g_in = [r.conductance_in for r in summary_dynamic.records]
    g_out = [r.conductance_out for r in summary_dynamic.records]
    axes[1].plot(steps_d, g_in, label="Conductance In (g_in)", color="green")
    axes[1].plot(steps_d, g_out, label="Conductance Out (g_out)", color="orange")
    axes[1].set_title("Dynamic Valve Conductance Response (Inlet vs Outlet)")
    axes[1].set_ylabel("Conductance")
    axes[1].legend()
    axes[1].grid(True)

    # پنل سوم: شار تجمعی خالص (Net Conductance Drift)
    net_flux_s = []
    cum_s = 0.0
    for r in summary_static.records:
        cum_s += (r.conductance_in - r.conductance_out)
        net_flux_s.append(cum_s)

    net_flux_d = []
    cum_d = 0.0
    for r in summary_dynamic.records:
        cum_d += (r.conductance_in - r.conductance_out)
        net_flux_d.append(cum_d)

    axes[2].plot(steps_s, net_flux_s, label="Cumulative Net Flux (Static)", color="blue")
    axes[2].plot(steps_d, net_flux_d, label="Cumulative Net Flux (Dynamic)", color="red")
    axes[2].set_title("Cumulative Net Conductance Flux Drift per Step")
    axes[2].set_xlabel("Step Index")
    axes[2].set_ylabel("Integrated Net Flux")
    axes[2].legend()
    axes[2].grid(True)

    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[+] Dynamic flux analysis plot successfully saved to: {output_path}")


if __name__ == "__main__":
    generate_analysis_plot()
