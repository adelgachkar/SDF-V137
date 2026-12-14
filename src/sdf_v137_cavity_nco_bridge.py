"""Bridge cavity phase-delay calculations to the SDF-V137 discrete NCO."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
from .sdf_v137_nco_cycle import NCOParameters, SDFV137PhaseNCO
from .sdf_v137_cavity_phase_delay import phase_delay

@dataclass(frozen=True)
class CavityNCOConfig:
    angular_frequency: float
    delay_seconds: float = 0.0
    def __post_init__(self):
        if not math.isfinite(self.angular_frequency) or self.angular_frequency <= 0: raise ValueError("angular_frequency must be finite and positive")
        if not math.isfinite(self.delay_seconds) or self.delay_seconds < 0: raise ValueError("delay_seconds must be finite and nonnegative")

class CavityNCOBridge:
    """Discrete NCO with fixed integer-step transport delay for emitted events."""
    def __init__(self, config: CavityNCOConfig, params: NCOParameters | None = None):
        self.config=config; self.nco=SDFV137PhaseNCO(params)
        self.phase_offset=phase_delay(config.angular_frequency, config.delay_seconds)
        self.delay_steps=int(round(config.delay_seconds * config.angular_frequency / (2*math.pi)))
        self._pending=deque(); self.tick_count=0
    def step(self) -> dict:
        self.tick_count += 1
        triggered, residual = self.nco.step()
        if triggered: self._pending.append((self.tick_count+self.delay_steps, residual))
        delivered=[]
        while self._pending and self._pending[0][0] <= self.tick_count:
            _, value=self._pending.popleft(); delivered.append(value)
        return {"tick":self.tick_count,"phase":self.nco.unwrapped_phase,"triggered":triggered,"residual":residual,"delivered":tuple(delivered),"phase_offset":self.phase_offset}
    def run(self, ticks: int) -> list[dict]:
        if isinstance(ticks,bool) or not isinstance(ticks,int) or ticks < 0: raise ValueError("ticks must be a nonnegative integer")
        return [self.step() for _ in range(ticks)]
