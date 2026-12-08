"""
SDF-V137: Audit Script for Delta_0 Geometric Deficit vs Legacy Discrepancies
"""
import math

theta = math.acos(1.0 / 3.0)
delta0_derived = 2.0 * math.pi - 5.0 * theta
legacy_lit = 0.044175
# Deliberate: this audit script exists to quantify the old rounded value.
approx_val = 0.128319  # blacklist: allow BL-02

print(f"=== SDF-V137 Delta_0 Geometric Audit ===")
print(f"Theta_d = acos(1/3)        : {theta:.12f} rad ({math.degrees(theta):.6f} deg)")
print(f"Analytical delta_0         : {delta0_derived:.12f} rad ({math.degrees(delta0_derived):.6f} deg)")
print(f"Approx text value          : {approx_val:.12f} rad (diff: {abs(delta0_derived - approx_val):.2e})")
print(f"Unverified legacy value    : {legacy_lit:.12f} rad ({math.degrees(legacy_lit):.6f} deg)")
print(f"Ratio (delta_0 / legacy)   : {delta0_derived / legacy_lit:.6f}")
print(f"Nyquist Capacity (6pi/d0)  : {6.0 * math.pi / delta0_derived:.6f}")
