"""Single source of truth for the duplicated SDF-V137 model constants.

Every module that used to retype a geometric invariant or a shared model
constant now imports it from here.  Values are derived from their defining
formula wherever one exists; the provenance tag of each constant is recorded in
:mod:`src.sdf_v137_provenance` so a prediction chain can be checked against the
data it is allowed to depend on.

Tags (see ``docs/SDF_V137_Parameter_Provenance.md``):
``G`` geometry-derived, ``P`` physical/mathematical premise,
``H`` structural hypothesis, ``T`` tuned to a target, ``FIT`` fitted to data.
"""

from __future__ import annotations

import math
from typing import Final

# Geometry of the 5-tetrahedral frustrated cavity (G)
THETA_D: Final[float] = math.acos(1.0 / 3.0)
DELTA_0: Final[float] = 2.0 * math.pi - 5.0 * THETA_D
XI: Final[float] = DELTA_0 / (2.0 * math.pi)

# Structural hypotheses / shared model controls
THRESHOLD_TURNS: Final[float] = 3.0  # full 2*pi turns accumulated before purge (H)
ETA_0: Final[float] = 2.0 / 30.0  # equi-partition hypothesis (H)
VORTEX_SCALE: Final[float] = 0.05  # single phenomenological chiral scale (H)

# Derived phase-capacity scale and structural inverse coupling (G + H)
PHI_0: Final[float] = 2.0 * math.pi * THRESHOLD_TURNS / DELTA_0
ALPHA_INV_MODEL: Final[float] = (14.0 / 15.0) * PHI_0
# R5: the documented mode order is *set from* the same scale, not an
# independent prediction; the loop is made explicit instead of hidden.
ALPHA_MODE: Final[int] = round(ALPHA_INV_MODEL)
ALPHA_INV_PREDICTION_STATUS: Final[str] = "structural_identity_not_independent_prediction"

# Phenomenological defaults
# R4: chi was tuned to the pre-correction flux scale; after the 2026-12-08 sign
# fix it is uncalibrated.  The neutral placeholder is 0 (no feedback) with the
# admissible interval retained explicitly until a calibration is justified.
CHI_DEFAULT: Final[float] = 0.0
CHI_INTERVAL: Final[tuple[float, float]] = (0.0, 0.2)

# Physical / geometric scales
CAVITY_LENGTH: Final[float] = 1.0e-15  # m, hinge-scale cavity (P)
G_NEWTON: Final[float] = 6.67430e-11  # m^3 kg^-1 s^-2 (P)
C_LIGHT: Final[float] = 299_792_458.0  # m/s (P)

#: Names whose value is derived from other canonical constants.  This is used by
#: the provenance test to verify a prediction chain never reaches T/FIT.
DERIVED_FROM: Final[dict[str, tuple[str, ...]]] = {
    "DELTA_0": ("THETA_D",),
    "XI": ("DELTA_0",),
    "PHI_0": ("THRESHOLD_TURNS", "DELTA_0"),
    "ALPHA_INV_MODEL": ("THETA_D", "DELTA_0", "THRESHOLD_TURNS"),
    "ALPHA_MODE": ("ALPHA_INV_MODEL",),
}
