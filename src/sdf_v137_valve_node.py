"""SDF-V137 valve-coupling node.

This module separates the authoritative geometric leakage relation from
optional phenomenological valve/pressure relations.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi

from src.sdf_v137_constants import DELTA_0, ETA_0, THETA_D
from src.sdf_v137_provenance import field as provenance_field


@dataclass(frozen=True)
class Geometry:
    theta: float = provenance_field(
        "G", "regular tetrahedron dihedral angle arccos(1/3)", "rad", "(0, pi)", default=THETA_D
    )
    delta_0: float = provenance_field(
        "G", "5-tetrahedron closure deficit 2*pi - 5*theta", "rad", "(0, 2*pi)", default=DELTA_0
    )

    @property
    def xi(self) -> float:
        return self.delta_0 / (2.0 * pi)


@dataclass(frozen=True)
class ValveState:
    delta_eff: float
    p_internal: float
    p_external: float
    p_transferred: float
    g_in: float
    g_out: float
    flux_in: float | None = None
    flux_out: float | None = None


@dataclass(frozen=True)
class PhenomenologicalParameters:
    """Phenomenological valve controls (structural hypotheses, not measurements)."""

    kappa_transfer: float = provenance_field("H", "phenomenological transfer coupling", "1", "unbounded")
    force_threshold: float = provenance_field("H", "valve activation threshold", "drive", "unbounded")
    force_scale: float = provenance_field("P", "positive activation scale", "drive", "(0, inf)")
    inlet_gain: float = provenance_field("H", "phenomenological inlet gain", "1", "[0, 1]")
    outlet_gain: float = provenance_field("H", "phenomenological outlet gain", "1", "[0, 1]")
    inlet_baseline: float = provenance_field("H", "phenomenological inlet baseline", "1", "[0, 1]")
    outlet_baseline: float = provenance_field("H", "phenomenological outlet baseline", "1", "[0, 1]")
    beta_flexo: float = provenance_field("H", "phenomenological flexoelectric coupling", "1", "[0, inf)")


class SDFV137ValveNode:
    def __init__(self, geometry: Geometry | None = None) -> None:
        self.geometry = geometry or Geometry()

    def closure_parameter(self, delta_eff: float) -> float:
        self._require_finite("delta_eff", delta_eff)
        if self.geometry.delta_0 <= 0.0:
            raise ValueError("delta_0 must be positive")
        return (self.geometry.delta_0 - delta_eff) / self.geometry.delta_0

    def effective_leakage(self, c: float, eta_0: float = ETA_0) -> float:
        self._require_finite("c", c)
        self._require_finite("eta_0", eta_0)
        if eta_0 < 0.0:
            raise ValueError("eta_0 must be non-negative")
        return eta_0 * (1.0 - self.geometry.xi * c)

    def forward_drive(
        self,
        delta_p_external: float,
        delta_p_transferred: float,
        parameters: PhenomenologicalParameters,
    ) -> float:
        self._require_finite("delta_p_external", delta_p_external)
        self._require_finite("delta_p_transferred", delta_p_transferred)
        self._validate_parameters(parameters)
        return delta_p_external + parameters.kappa_transfer * delta_p_transferred

    def candidate_valve_response(
        self,
        drive: float,
        parameters: PhenomenologicalParameters,
    ) -> tuple[float, float]:
        self._require_finite("drive", drive)
        self._validate_parameters(parameters)
        activation = self._tanh((drive - parameters.force_threshold) / parameters.force_scale)
        g_in = parameters.inlet_baseline + parameters.inlet_gain * activation
        g_out = parameters.outlet_baseline - parameters.outlet_gain * activation
        return self._clip01(g_in), self._clip01(g_out)

    def candidate_flexoelectric_impedance(
        self,
        conductance: float,
        strain_gradient_magnitude: float,
        beta_flexo: float,
        *,
        facilitating: bool,
    ) -> float:
        self._require_finite("conductance", conductance)
        self._require_finite("strain_gradient_magnitude", strain_gradient_magnitude)
        self._require_finite("beta_flexo", beta_flexo)
        if conductance < 0.0 or strain_gradient_magnitude < 0.0 or beta_flexo < 0.0:
            raise ValueError("Parameters must be non-negative")
        factor = 1.0 + beta_flexo * strain_gradient_magnitude if facilitating else 1.0 - beta_flexo * strain_gradient_magnitude
        if not facilitating and factor <= 0.0:
            raise ValueError("Impedance factor non-positive")
        eff_g = conductance * factor
        return 1.0 / eff_g if eff_g != 0.0 else float("inf")

    @staticmethod
    def _validate_parameters(parameters: PhenomenologicalParameters) -> None:
        for name, value in vars(parameters).items():
            SDFV137ValveNode._require_finite(name, value)
        if parameters.force_scale <= 0.0:
            raise ValueError("force_scale must be positive")

    @staticmethod
    def _require_finite(name: str, value: float) -> None:
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")

    @staticmethod
    def _clip01(value: float) -> float:
        return min(1.0, max(0.0, value))

    @staticmethod
    def _tanh(value: float) -> float:
        from math import tanh
        return tanh(value)
