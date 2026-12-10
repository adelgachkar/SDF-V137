"""SDF-V137 Phase Accumulator (NCO) and Peristaltic Trigger Module.

This module implements discrete phase accumulation based on the tetrahedral
angular gap deficit delta_0, tracks unwrapped phase up to the 6*pi purge threshold,
records residual phase jitter, and calculates phenomenological peristaltic flux.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class NCOParameters:
    """Documented reference baseline parameters.

    ``trigger_phase`` is *derived* from ``threshold_turns`` in ``__post_init__``
    rather than typed in as ``6*pi``.  The number of full phase turns before the
    purge is the single most consequential modelling choice of the theory, so it
    must be visible, nameable and changeable instead of being frozen inside a
    literal.
    """
    delta_0: float = 2.0 * math.pi - 5.0 * math.acos(1.0 / 3.0)  # ~0.128388 rad
    threshold_turns: float = 3.0  # full 2*pi turns accumulated before purge
    trigger_phase: float = field(init=False)  # derived: 2*pi*threshold_turns
    phi_bare_documented: float = 146.816864
    # Mathematical origin of 0.816864:
    # nu = trigger_phase / delta_0 = 6*pi / (2*pi - 5*acos(1/3)) ~= 146.8168641.
    # The fractional part (0.816864) represents the asymptotic theoretical probability
    # of a purge cycle requiring 147 steps (P(147)), while 1 - 0.816864 ~= 0.183136
    # represents the probability of requiring 146 steps (P(146)).
    jitter_documented: float = 0.816864

    def __post_init__(self) -> None:
        if not self.threshold_turns > 0.0:
            raise ValueError(
                f"threshold_turns must be positive, got {self.threshold_turns}"
            )
        object.__setattr__(self, "trigger_phase", 2.0 * math.pi * self.threshold_turns)


class SDFV137PhaseNCO:
    """Discrete phase accumulator with purge-at-6pi trigger mechanics."""

    def __init__(self, params: NCOParameters | None = None) -> None:
        self.params = params or NCOParameters()
        self.unwrapped_phase: float = 0.0
        self.step_count: int = 0
        self.cycle_count: int = 0

    @property
    def modulo_phase(self) -> float:
        """Phase wrapped to [0, 2*pi)."""
        return self.unwrapped_phase % (2.0 * math.pi)

    def step(self) -> Tuple[bool, float]:
        """Advance one delta_0 step.
        
        Returns:
            (triggered, residual_phase): True if trigger threshold 6*pi is reached.
        """
        self.step_count += 1
        self.unwrapped_phase += self.params.delta_0

        if self.unwrapped_phase >= self.params.trigger_phase:
            residual = self.unwrapped_phase - self.params.trigger_phase
            self.cycle_count += 1
            # Reset accumulator with phase carryover (jitter)
            self.unwrapped_phase = residual
            return True, residual

        return False, 0.0

    def run_until_trigger(self) -> Tuple[int, float]:
        """Accumulate steps until the 6*pi threshold is crossed."""
        while True:
            triggered, residual = self.step()
            if triggered:
                return self.step_count, residual

    def theoretical_147_fraction(self) -> float:
        """Calculate exact theoretical asymptotic fraction of 147-step cycles."""
        nu = self.params.trigger_phase / self.params.delta_0
        return nu - math.floor(nu)

    @staticmethod
    def calculate_peristaltic_flux(r0: float, vp: float, epsilon_p: float) -> float:
        """Calculate peristaltic net flux <Q> per PDF p.3 formula:
        
        <Q> = 2 * pi * R0^2 * vp * [epsilon_p^2 / (1 - epsilon_p^2)]
        """
        if not (0.0 <= epsilon_p < 1.0):
            raise ValueError("Peristaltic contraction ratio epsilon_p must be in [0, 1)")
        numerator = epsilon_p ** 2
        denominator = 1.0 - numerator
        return 2.0 * math.pi * (r0 ** 2) * vp * (numerator / denominator)
