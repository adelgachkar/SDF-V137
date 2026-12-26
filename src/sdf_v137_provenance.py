"""Machine-readable provenance tags for SDF-V137 parameters (M3 gate).

The 2026-12-11 truncation of the provenance table lost the origin of many free
coefficients.  This module restores that information in code: every model
dataclass field carries ``metadata["provenance"]`` with a tag, a short origin,
a unit and a valid range, and every canonical constant has an entry in
``CONSTANT_PROVENANCE``.  Tests can then inspect a prediction chain instead of
trusting prose.

Tags: ``G`` geometry-derived, ``P`` premise, ``H`` structural hypothesis,
``T`` tuned to a target, ``FIT`` fitted to data.
"""

from __future__ import annotations

from dataclasses import field as dataclass_field
from typing import Any, Final

VALID_TAGS: Final[tuple[str, ...]] = ("G", "P", "H", "T", "FIT")
PREDICTION_SAFE_TAGS: Final[frozenset[str]] = frozenset({"G", "P", "H"})


def _checked_tag(tag: str) -> str:
    if tag not in VALID_TAGS:
        raise ValueError(f"unknown provenance tag {tag!r}; expected one of {VALID_TAGS}")
    return tag


def field(
    tag: str,
    origin: str,
    unit: str = "1",
    valid_range: str = "unbounded",
    **kwargs: Any,
) -> Any:
    """``dataclasses.field`` carrying validated provenance metadata."""
    _checked_tag(tag)
    metadata = dict(kwargs.pop("metadata", {}))
    metadata["provenance"] = {
        "tag": tag,
        "origin": origin,
        "unit": unit,
        "range": valid_range,
    }
    return dataclass_field(metadata=metadata, **kwargs)


def field_provenance(field: Any) -> dict[str, str]:
    """Return the provenance dict attached to a dataclass field."""
    metadata = getattr(field, "metadata", None) or {}
    value = metadata.get("provenance")
    if not isinstance(value, dict):
        raise TypeError(f"field {getattr(field, 'name', field)!r} has no provenance metadata")
    _checked_tag(value.get("tag", ""))
    return value


#: Provenance of the canonical constants in :mod:`src.sdf_v137_constants`.
CONSTANT_PROVENANCE: Final[dict[str, dict[str, str]]] = {
    "THETA_D": {"tag": "G", "origin": "regular tetrahedron dihedral angle arccos(1/3)", "unit": "rad", "range": "(0, pi)"},
    "DELTA_0": {"tag": "G", "origin": "5-tetrahedron closure deficit 2*pi - 5*theta", "unit": "rad", "range": "(0, 2*pi)"},
    "XI": {"tag": "G", "origin": "delta_0 / (2*pi)", "unit": "1", "range": "(0, 1)"},
    "THRESHOLD_TURNS": {"tag": "H", "origin": "three full phase turns before purge", "unit": "turn", "range": "(0, inf)"},
    "ETA_0": {"tag": "H", "origin": "energy equipartition hypothesis 2/30", "unit": "1", "range": "[0, 1]"},
    "VORTEX_SCALE": {"tag": "H", "origin": "single phenomenological chiral scale; shape ratios 8/5, 2/5, 1, 1", "unit": "1", "range": "[0, inf)"},
    "ALPHA_MODE": {"tag": "G", "origin": "round(ALPHA_INV_MODEL); same scale, not an independent prediction", "unit": "1", "range": "positive integer"},
    "PHI_0": {"tag": "G", "origin": "2*pi*threshold_turns / delta_0 (derived; depends on H threshold_turns)", "unit": "rad", "range": "(0, inf)"},
    "ALPHA_INV_MODEL": {"tag": "G", "origin": "(14/15) * Phi_0 (derived; depends on H threshold_turns)", "unit": "1", "range": "(0, inf)"},
    "CHI_DEFAULT": {"tag": "H", "origin": "uncalibrated placeholder 0 after 2026-12-08 sign fix; admissible interval [0, 0.2]", "unit": "1", "range": "[0, 0.2]"},
    "CAVITY_LENGTH": {"tag": "P", "origin": "hinge-scale cavity length used by trapped-mass figures", "unit": "m", "range": "(0, inf)"},
    "G_NEWTON": {"tag": "P", "origin": "CODATA Newtonian constant", "unit": "m^3 kg^-1 s^-2", "range": "> 0"},
    "C_LIGHT": {"tag": "P", "origin": "SI speed of light", "unit": "m/s", "range": "> 0"},
}
