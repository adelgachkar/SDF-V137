"""Phase and time-delay conversions for a cavity oscillator."""
from __future__ import annotations
import math

def phase_delay(angular_frequency: float, delay_seconds: float) -> float:
    """Return phase delay in radians, wrapped to [-pi, pi)."""
    if not math.isfinite(angular_frequency) or not math.isfinite(delay_seconds):
        raise ValueError("frequency and delay must be finite")
    return (angular_frequency * delay_seconds + math.pi) % (2 * math.pi) - math.pi

def delay_from_phase(phase_radians: float, angular_frequency: float) -> float:
    """Return principal signed time delay for a phase shift and angular frequency."""
    if not math.isfinite(phase_radians) or not math.isfinite(angular_frequency) or angular_frequency == 0:
        raise ValueError("phase must be finite and angular frequency finite and nonzero")
    return phase_delay(phase_radians, 1.0) / angular_frequency
