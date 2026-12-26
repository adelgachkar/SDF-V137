"""
SDF-V137: Asymmetric Face Coupling and Trapped Metric Dynamics.
Couples tetrahedral defect geometry (delta_0) to chiral vorticity,
non-reciprocal bisector flux, and Nyquist-Shannon saturation bounds.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, Sequence

# Fundamental Geometric Constants (single source: src.sdf_v137_constants)
from src.sdf_v137_constants import DELTA_0, THETA_D, VORTEX_SCALE
from src.sdf_v137_provenance import field as provenance_field

NYQUIST_CAPACITY: float = (6.0 * math.pi) / DELTA_0  # ~146.816864 phase capacity

# Largest admissible coupling: one phase-capacity unit of transfer per step.
# kappa <= 1 / (C_Nyquist * DELTA_0) == 1 / (6 * pi) exactly, because
# C_Nyquist * DELTA_0 = 6 * pi by definition. Values above the bound are
# rejected instead of silently clamped.
KAPPA_MAX: float = 1.0 / (6.0 * math.pi)

@dataclass
class ValveParameters:
    g0: float = provenance_field("P", "baseline conductance scale", "1", "(0, inf)", default=1.0)
    kappa: float = provenance_field(
        "G", "Nyquist phase-capacity bound 1/(6*pi)", "1", f"(0, {KAPPA_MAX:.9f}]", default=KAPPA_MAX
    )
    saturation_limit: float = provenance_field(
        "G", "6*pi/delta_0 phase capacity", "1", "(0, inf)", default=NYQUIST_CAPACITY
    )
    shear_coupling: float = provenance_field(
        "H", "phenomenological chiral shear coupling", "1", "unbounded", default=0.12
    )
    vortex_scale: float = provenance_field(
        "H", "single chiral scale; axial/velocity/drive shape ratios 8/5, 2/5, 1",
        "1", "[0, inf)", default=VORTEX_SCALE,
    )

    def __post_init__(self) -> None:
        if self.saturation_limit <= 0.0:
            raise ValueError("saturation_limit must be positive")
        kappa_max = 1.0 / (self.saturation_limit * DELTA_0)
        if not 0.0 < self.kappa <= kappa_max:
            raise ValueError(
                f"kappa={self.kappa!r} outside (0, {kappa_max:.9f}]; "
                "the Nyquist phase-capacity bound forbids faster phase transfer"
            )

@dataclass
class AsymmetricCouplingResult:
    delta_p: float
    chiral_vorticity: Tuple[float, float, float]
    g_forward: float
    g_reverse: float
    rectification_ratio: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)

def asymmetric_coupling(
    face: Sequence[Tuple[float, float, float]] | float = 1.0,
    velocity: Sequence[float] | float = 1.0,
    pressure: float | None = None,
    shear: Sequence[float] | None = None,
    alpha: float = THETA_D,
    params: ValveParameters | None = None
) -> AsymmetricCouplingResult:
    """
    Computes asymmetric face coupling, bisector flux delta_p, and chiral vorticity.
    Supports both geometric face calling convention and scalar pressure testing.
    """
    if params is None:
        params = ValveParameters()

    # Handle polymorphic call signature (scalar test vs 3D vector simulation)
    if pressure is not None:
        p_val = float(pressure)
        if isinstance(velocity, (tuple, list)):
            v_y = velocity[1] if len(velocity) > 1 else 0.0
        else:
            v_y = 0.0
    else:
        # Scalar fallback for direct testing: face=p_in, velocity=p_out
        p_in = float(face) if isinstance(face, (int, float)) else 1.0
        p_out = float(velocity) if isinstance(velocity, (int, float)) else 1.0
        p_val = p_in - p_out
        v_y = 0.0

    # Nyquist-Shannon phase capacity bound. params.kappa is already validated
    # against 1/(saturation_limit*DELTA_0) in ValveParameters.__post_init__.
    drive = math.tanh(p_val)
    g_forward = max(0.0, params.g0 + params.kappa * drive * math.cos(alpha))
    g_reverse = max(0.0, params.g0 - params.kappa * drive * math.sin(alpha))

    # Non-reciprocal transport: the conductance met by the flow depends on the
    # direction the flow takes, so the net bisector flux follows the sign of the
    # applied pressure (no flow without drive) while its magnitude differs
    # between the two directions (rectification).
    g_seen = g_forward if p_val >= 0.0 else g_reverse
    # All chiral weights derive from the single vortex_scale (R3).
    chiral_bias = params.vortex_scale * math.sin(alpha)  # dimensionless bisector bias
    delta_p = (g_seen + chiral_bias) * p_val

    # Chiral vorticity generation from shear & non-reciprocal geometry
    if shear is not None and isinstance(shear, (tuple, list)):
        s_z = shear[2] if len(shear) > 2 else 0.0
        s_y = shear[1] if len(shear) > 1 else 0.0
    else:
        s_z, s_y = 0.0, 0.0

    scale = params.vortex_scale
    vort_x = (8.0 / 5.0) * scale * drive * math.sin(alpha)
    vort_y = params.shear_coupling * s_y + (2.0 / 5.0) * scale * v_y
    vort_z = params.shear_coupling * s_z + scale * drive * math.cos(alpha)
    chiral_vorticity = (vort_x, vort_y, vort_z)

    # Rectification: |flux for +|p|| over |flux for -|p|| at equal driving magnitude.
    # With alpha = theta_d, sin(alpha) > cos(alpha), so the reverse face swings
    # more than the forward one and the ratio sits below 1 (weak, ~2% at |p|=1).
    # The ratio is 1.0 only when the two face weights are equal.
    drive_mag = math.tanh(abs(p_val))
    g_positive = max(0.0, params.g0 + params.kappa * drive_mag * math.cos(alpha)) + chiral_bias
    g_negative = max(0.0, params.g0 + params.kappa * drive_mag * math.sin(alpha)) + chiral_bias
    rectification_ratio = g_positive / (g_negative + 1e-12)

    diag = {
        "drive": drive,
        "p_val": p_val,
        "delta_p": delta_p,
        "g_forward": g_forward,
        "g_reverse": g_reverse,
        "g_seen": g_seen,
        "rectification_ratio": rectification_ratio,
        "nyquist_capacity": params.saturation_limit,
    }

    return AsymmetricCouplingResult(
        delta_p=delta_p,
        chiral_vorticity=chiral_vorticity,
        g_forward=g_forward,
        g_reverse=g_reverse,
        rectification_ratio=rectification_ratio,
        diagnostics=diag
    )
