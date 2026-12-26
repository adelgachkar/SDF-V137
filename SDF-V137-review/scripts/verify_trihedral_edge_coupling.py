"""SDF-V137: Trihedral active-edge partition — numeric reproduction.

Reproduces the arithmetic of ``docs/SDF_V137_Trihedral_Active_Edge_Topology.md``
(version 2.0).  It prints derived geometry, the single 3+1 deficit split and the
discrete step count.

What this script does *not* do: it does not verify the 3+1 port hypothesis.
Every number below follows from the three premises

    theta_d = arccos(1/3),  delta_0 = 2*pi - 5*theta_d,  lambda = delta_0/(2*pi)

and therefore "SUCCESS" only means "definitions reproduced".  The removed
147 -> 137.036 line is gone on purpose: the structural alpha inverse uses the
continuous capacity 6*pi/delta_0 = 146.816864, not its ceiling, and the residual
gap to CODATA (0.006926) is a finding, not something this script may bridge.
"""

from __future__ import annotations

import math

CODATA_ALPHA_INV = 137.035999084


def report() -> dict[str, float]:
    theta_d = math.acos(1.0 / 3.0)
    delta_0 = 2.0 * math.pi - 5.0 * theta_d
    lam = delta_0 / (2.0 * math.pi)  # fringe share; see doc section 3.2
    delta_fringe = lam * delta_0
    delta_active = (1.0 - lam) / 3.0 * delta_0
    capacity = 6.0 * math.pi / delta_0
    alpha_model_inv = (14.0 / 15.0) * capacity
    return {
        "theta_d": theta_d,
        "delta_0": delta_0,
        "lambda": lam,
        "delta_fringe": delta_fringe,
        "delta_active": delta_active,
        "partition_sum": 3.0 * delta_active + delta_fringe,
        "capacity": capacity,
        "alpha_model_inv": alpha_model_inv,
        "alpha_gap": CODATA_ALPHA_INV - alpha_model_inv,
    }


def main() -> int:
    r = report()
    print("=" * 68)
    print("SDF-V137: Trihedral (3+1) active-edge partition (doc v2.0)")
    print("=" * 68)

    print("-- 1. geometry: the deficit lives on a hinge, not on a vertex ---")
    print(f"theta_d = arccos(1/3)     : {r['theta_d']:.12f} rad  ({math.degrees(r['theta_d']):.8f} deg)")
    print(f"5*theta_d                 : {5.0 * r['theta_d']:.12f} rad  ({math.degrees(5.0 * r['theta_d']):.8f} deg)")
    print(f"delta_0 = 2*pi - 5*theta_d: {r['delta_0']:.12f} rad  ({math.degrees(r['delta_0']):.8f} deg)")
    print("  5 tetrahedra around one shared edge; Frank angle = delta_0 (edge disclination)")

    print("-- 2. single 3+1 split: 3*delta_active + delta_fringe == delta_0 ----")
    print(f"lambda = delta_0/(2*pi)   : {r['lambda']:.12f}  ({100.0 * r['lambda']:.4f}% of delta_0)")
    print(f"delta_active (x3)         : {r['delta_active']:.12f} rad  ({math.degrees(r['delta_active']):.8f} deg)")
    print(f"delta_fringe  (x1)        : {r['delta_fringe']:.12f} rad  ({math.degrees(r['delta_fringe']):.8f} deg)")
    print(f"sum                       : {r['partition_sum']:.12f} rad  (delta_0 = {r['delta_0']:.12f})")
    print("  no 0.044175 legacy constant, no 3.1215% reactive fringe: both removed")

    print("-- 3. discrete count: step number only (no alpha bridge here) ------")
    print(f"6*pi/delta_0              : {r['capacity']:.12f} steps -> ceil = {math.ceil(r['capacity'])}")
    print(f"fractional part (P(147))  : {r['capacity'] - math.floor(r['capacity']):.6f}")
    print(f"P(146)                    : {1.0 - (r['capacity'] - math.floor(r['capacity'])):.6f}")
    print(f"alpha^-1 model (14/15)*cap: {r['alpha_model_inv']:.7f}")
    print(f"CODATA alpha^-1           : {CODATA_ALPHA_INV:.9f}")
    print(f"open gap (not bridged)    : {r['alpha_gap']:.7f}  (R7 in Contradictions_and_Gaps)")
    print("=" * 68)
    print("Definitions reproduced. The 3+1 port assignment remains an untested hypothesis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
