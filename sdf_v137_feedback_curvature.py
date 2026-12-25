"""
SDF-V137 Dynamic Feedback Curvature & Flexoelectric Parametric Sweep
-------------------------------------------------------------------
Author: Adel Gachkar
Description: Implements Regge curvature monitoring and flexoelectric
             parametric coupling for SDF-V137.
"""

import argparse
import math
import sys
from pathlib import Path

# Windows consoles default to a cp1252 codepage and raise
# UnicodeEncodeError on the Persian progress lines below.  Reconfigure the
# streams instead of degrading the messages.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# تصحیح مسیر ریشه پروژه برای واردسازی پکیج‌های src
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from src.sdf_v137_constants import CHI_DEFAULT
from src.sdf_v137_valve_node import PhenomenologicalParameters, SDFV137ValveNode, Geometry
from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator


def get_default_parameters(beta_flexo: float = 1.0) -> PhenomenologicalParameters:
    """ساخت شیء پارامترها با هر ۸ فیلد الزامی بر اساس مقادیر کالیبره‌شده تست‌ها."""
    return PhenomenologicalParameters(
        kappa_transfer=0.1,
        force_threshold=0.05,
        force_scale=1.0,
        inlet_gain=1.2,
        outlet_gain=0.8,
        inlet_baseline=0.5,
        outlet_baseline=0.5,
        beta_flexo=beta_flexo
    )


def simulate(freq: float = 1.0, closure: float = 0.25, alpha: float = 0.45,
             gamma: float = 0.7, chi: float = CHI_DEFAULT, static_dp: float = 0.35,
             cycles: int = 8, samples_per_cycle: int = 600, beta_flexo: float = 1.0):
    """اجرای شبیه‌سازی دینامیکی و استخراج پروفایل فشار و شار."""
    geom = Geometry()
    params = get_default_parameters(beta_flexo=beta_flexo)
    valve = SDFV137ValveNode(geometry=geom)

    total_steps = cycles * samples_per_cycle
    dt = (2.0 * math.pi / freq) / samples_per_cycle
    t = np.linspace(0.0, cycles * 2.0 * math.pi / freq, total_steps)

    dp = np.zeros(total_steps)
    dp[0] = static_dp

    q_net = np.zeros(total_steps)
    curvature_regge = np.zeros(total_steps)

    for i in range(total_steps - 1):
        drive = dp[i] + math.sin(freq * t[i])
        g_in, g_out = valve.candidate_valve_response(drive, params)
        
        # محاسبه شار و نشت مؤثر بر پایه نقص زاویه‌ای رجه
        flux = g_in - g_out
        q_net[i] = flux
        curvature_regge[i] = geom.delta_0 * (1.0 + params.beta_flexo * abs(flux))

        # گام اویلر برای به‌روزرسانی فشار
        dp[i + 1] = dp[i] + dt * (-gamma * dp[i] + alpha * flux)

    q_net[-1] = q_net[-2]
    curvature_regge[-1] = curvature_regge[-2]

    return {
        "time": t,
        "delta_p": dp,
        "flux": q_net,
        "curvature": curvature_regge,
        "geom": geom,
        "params": params
    }


def main():
    parser = argparse.ArgumentParser(description="SDF-V137 Curvature Sweeper")
    parser.add_argument("--output", type=str, default="sdf_v137_dynamic_feedback_curvature.png")
    parser.add_argument("--beta", type=float, default=1.0)
    args = parser.parse_args()

    print(f"--- اجرای شبیه‌سازی فیدبک SDF-V137 (Beta={args.beta}) ---")
    data = simulate(beta_flexo=args.beta)

    mean_flux = float(np.mean(data["flux"][-600:]))
    mean_curv = float(np.mean(data["curvature"][-600:]))
    print(f"شار میانگین پایدار: {mean_flux:.6e}")
    print(f"انحنای رجه موضعی: {mean_curv:.6e} rad")

    if plt is not None:
        fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        axs[0].plot(data["time"], data["delta_p"], label=r"$\Delta P(t)$", color="tab:blue")
        axs[0].set_ylabel("Pressure Difference")
        axs[0].grid(True, linestyle="--", alpha=0.6)
        axs[0].legend(loc="upper right")

        axs[1].plot(data["time"], data["curvature"], label="Regge Curvature", color="tab:red")
        axs[1].set_ylabel(r"Curvature $\delta_{eff}$")
        axs[1].set_xlabel("Time (s)")
        axs[1].grid(True, linestyle="--", alpha=0.6)
        axs[1].legend(loc="upper right")

        plt.tight_layout()
        plt.savefig(args.output, dpi=200)
        print(f"پلات ذخیره شد: {args.output}")

    print("اجرا با موفقیت به پایان رسید.")


if __name__ == "__main__":
    main()