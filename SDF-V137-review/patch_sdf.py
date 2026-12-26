import os

# 1. ماژول کامل و سازگار valve_node (پشتیبانی از هندسه، اعتبارسنجی NaN و پارامترهای پدیده‌شناختی)
valve_node_code = '''"""SDF-V137 valve-coupling node.

This module separates the authoritative geometric leakage relation from
optional phenomenological valve/pressure relations.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, isfinite, pi


@dataclass(frozen=True)
class Geometry:
    theta: float = acos(1.0 / 3.0)
    delta_0: float = 2.0 * pi - 5.0 * acos(1.0 / 3.0)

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
    kappa_transfer: float
    force_threshold: float
    force_scale: float
    inlet_gain: float
    outlet_gain: float
    inlet_baseline: float
    outlet_baseline: float
    beta_flexo: float


class SDFV137ValveNode:
    def __init__(self, geometry: Geometry | None = None) -> None:
        self.geometry = geometry or Geometry()

    def closure_parameter(self, delta_eff: float) -> float:
        self._require_finite("delta_eff", delta_eff)
        if self.geometry.delta_0 <= 0.0:
            raise ValueError("delta_0 must be positive")
        return (self.geometry.delta_0 - delta_eff) / self.geometry.delta_0

    def effective_leakage(self, c: float, eta_0: float = 2.0 / 30.0) -> float:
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
'''

# 2. شبیه‌ساز کامل با متدهای Multi-Cycle Audit و net_conductance_drift
cycle_simulator_code = '''"""Multi-cycle simulator with optional dynamic pressure-to-angle coupling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from src.sdf_v137_nco_cycle import SDFV137PhaseNCO
from src.sdf_v137_valve_node import PhenomenologicalParameters, SDFV137ValveNode


@dataclass(frozen=True)
class CycleStepRecord:
    step_index: int
    unwrapped_phase: float
    modulo_phase: float
    triggered: bool
    residual_phase: float
    effective_leakage: float
    conductance_in: float
    conductance_out: float
    applied_drive: float
    local_aperture_delta: Optional[float] = None
    dynamic_closure: Optional[float] = None


@dataclass(frozen=True)
class CycleSimulationSummary:
    total_steps: int
    cycle_count: int
    final_residual_phase: float
    mean_effective_leakage: float
    min_effective_leakage: float
    max_effective_leakage: float
    records: List[CycleStepRecord]
    net_conductance_drift: float = 0.0


@dataclass(frozen=True)
class MultiCycleAuditReport:
    num_cycles: int
    cycle_steps: List[int]
    residuals: List[float]
    min_residual: float
    max_residual: float
    mean_residual: float
    std_residual: float
    steps_146_count: int
    steps_147_count: int
    fraction_147: float
    has_step_count_jitter: bool


class SDFV137CycleSimulator:
    def __init__(
        self,
        parameters: PhenomenologicalParameters,
        closure_ratio: float,
        nco: Optional[SDFV137PhaseNCO] = None,
        valve: Optional[SDFV137ValveNode] = None,
        drive_amplitude: float = 1.0,
        eta_0: float = 2.0 / 30.0,
        pressure_bias: float = 0.0,
        chi_geometry: float = 0.0,
    ) -> None:
        if not (0.0 <= closure_ratio <= 1.0):
            raise ValueError(f"closure_ratio must be in [0, 1], got {closure_ratio}")
        self.parameters = parameters
        self.closure_ratio = closure_ratio
        self.nco = nco if nco is not None else SDFV137PhaseNCO()
        self.valve = valve if valve is not None else SDFV137ValveNode()
        self.drive_amplitude = drive_amplitude
        self.eta_0 = eta_0
        self.pressure_bias = pressure_bias
        self.chi_geometry = chi_geometry

    def phase_to_drive(self, phase: float) -> float:
        return self.pressure_bias + (self.drive_amplitude * math.sin(phase))

    def _resolve_dynamic_state(self, drive: float) -> tuple[float, float, float]:
        if self.chi_geometry <= 0.0:
            c = self.closure_ratio
            delta_eff = self.valve.geometry.delta_0 * (1.0 - c)
            leakage = self.valve.effective_leakage(c, self.eta_0)
            return delta_eff, c, leakage
        delta_0 = self.valve.geometry.delta_0
        aperture_shift = self.chi_geometry * max(0.0, drive)
        delta_eff = max(1e-6, delta_0 - aperture_shift)
        c_raw = self.valve.closure_parameter(delta_eff)
        c = max(0.0, min(1.0, c_raw))
        leakage = self.valve.effective_leakage(c, self.eta_0)
        return delta_eff, c, leakage

    def run_cycle_until_trigger(self, max_steps: int = 100_000) -> CycleSimulationSummary:
        threshold = self.nco.params.trigger_phase
        records: List[CycleStepRecord] = []
        steps = 0

        while steps < max_steps:
            steps += 1
            triggered, residual = self.nco.step()
            event_phase = (threshold + residual) if triggered else self.nco.unwrapped_phase
            drive = self.phase_to_drive(event_phase)

            g_in, g_out = self.valve.candidate_valve_response(drive, self.parameters)
            delta_eff, dynamic_c, leakage = self._resolve_dynamic_state(drive)

            records.append(
                CycleStepRecord(
                    step_index=self.nco.step_count,
                    unwrapped_phase=event_phase,
                    modulo_phase=event_phase % (2.0 * math.pi),
                    triggered=triggered,
                    residual_phase=residual,
                    effective_leakage=leakage,
                    conductance_in=g_in,
                    conductance_out=g_out,
                    applied_drive=drive,
                    local_aperture_delta=delta_eff,
                    dynamic_closure=dynamic_c,
                )
            )

            if triggered:
                leakages = [r.effective_leakage for r in records]
                net_drift = sum(r.conductance_in - r.conductance_out for r in records)
                return CycleSimulationSummary(
                    total_steps=steps,
                    cycle_count=self.nco.cycle_count,
                    final_residual_phase=residual,
                    mean_effective_leakage=sum(leakages) / len(leakages),
                    min_effective_leakage=min(leakages),
                    max_effective_leakage=max(leakages),
                    records=records,
                    net_conductance_drift=net_drift,
                )
        raise RuntimeError(f"Simulation exceeded max_steps={max_steps} without trigger")

    def run_multiple_cycles(self, num_cycles: int) -> List[CycleSimulationSummary]:
        if isinstance(num_cycles, bool) or not isinstance(num_cycles, int) or num_cycles < 1:
            raise ValueError(f"num_cycles must be an integer >= 1, got {num_cycles}")
        return [self.run_cycle_until_trigger() for _ in range(num_cycles)]

    def audit_multi_cycle_drift(self, num_cycles: int) -> MultiCycleAuditReport:
        summaries = self.run_multiple_cycles(num_cycles)
        cycle_steps = [s.total_steps for s in summaries]
        residuals = [s.final_residual_phase for s in summaries]

        mean_res = sum(residuals) / len(residuals)
        var_res = sum((r - mean_res) ** 2 for r in residuals) / (len(residuals) - 1) if len(residuals) > 1 else 0.0
        std_res = math.sqrt(var_res)

        c146 = sum(1 for st in cycle_steps if st == 146)
        c147 = sum(1 for st in cycle_steps if st == 147)

        return MultiCycleAuditReport(
            num_cycles=num_cycles,
            cycle_steps=cycle_steps,
            residuals=residuals,
            min_residual=min(residuals),
            max_residual=max(residuals),
            mean_residual=mean_res,
            std_residual=std_res,
            steps_146_count=c146,
            steps_147_count=c147,
            fraction_147=c147 / len(cycle_steps),
            has_step_count_jitter=not (c146 == 0 or c147 == 0),
        )
'''

os.makedirs('src', exist_ok=True)
with open('src/sdf_v137_valve_node.py', 'w', encoding='utf-8') as f:
    f.write(valve_node_code)

with open('src/sdf_v137_cycle_simulator.py', 'w', encoding='utf-8') as f:
    f.write(cycle_simulator_code)

print("[-] Both valve node and cycle simulator successfully synchronized.")
