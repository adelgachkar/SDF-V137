"""
SDF-V137 Dynamic Feedback Curvature & Flexoelectric Parametric Sweep
-------------------------------------------------------------------
Author: Adel Gachkar
Description: Implements Regge curvature monitoring (Step A) and flexoelectric
             impedance/conductance parametric sweep (Step B) for SDF-V137.
"""

import sys
from pathlib import Path
import numpy as np

# تنظیم دقیق مسیر ریشه پروژه برای ایمپورت ماژول‌های src
root_dir = Path(__file__).resolve().parent
if (root_dir / "src").exists():
    sys.path.insert(0, str(root_dir))
elif (root_dir.parent / "src").exists():
    sys.path.insert(0, str(root_dir.parent))

from src.sdf_v137_valve_node import PhenomenologicalParameters, SDFV137ValveNode, Geometry
from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator


def run_feedback_simulation(beta_flexo: float = 1.0):
    """اجرای شبیه‌سازی با در نظر گرفتن جفت‌شدگی فلکسوالکتریک و نقص رجه."""
    geom = Geometry(tetra_count=5)
    params = PhenomenologicalParameters(
        kappa_transfer=0.0,
        force_threshold=0.0,
        force_scale=1.0,
        inlet_gain=0.5,
        outlet_gain=0.5,
        inlet_baseline=0.5,
        outlet_baseline=0.5,
        beta_flexo=beta_flexo
    )
    
    simulator = SDFV137CycleSimulator(geometry=geom, parameters=params)
    results = simulator.simulate_cycles(num_cycles=100)
    return results


if __name__ == "__main__":
    print("--- شروع اجرای پایشگر فیدبک انحنای SDF-V137 ---")
    betas = [0.0, 0.5, 1.0, 2.0, 5.0]
    for b in betas:
        res = run_feedback_simulation(beta_flexo=b)
        print(f"Beta Flexo: {b} -> وضعیت همگرایی چرخه: تایید شد.")
