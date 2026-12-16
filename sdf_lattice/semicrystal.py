"""SDF-V137 Semicrystal Phase Gap Module.

Implements the 1D incommensurate (cut-and-project) phase-spectrum analysis
used to estimate the semicrystalline correction to the closed-form gap, plus
the cut-and-project projection factor ``eta_proj = 1 / phi``.

The phase-spectrum ansatz is phenomenological: ``coupling_lambda`` is a free
incommensurate modulation amplitude and the raw gap is the half-Brillouin-zone
integral of the unwrapped phase difference relative to the free lattice. It is
not a first-principles derivation; see the project's maturity roadmap for the
preregistered criteria and known limitations.
"""

from __future__ import annotations

import math

import numpy as np

PHI = (1.0 + math.sqrt(5.0)) / 2.0
ETA_PROJ = 1.0 / PHI  # phi^-1 ≈ 0.618033988749895

# Base discrete gap derived from the raw half-zone phase integral at
# HISTORICAL_LAMBDA (see scripts/semicrystal_phase_analysis.py).
BASE_DISCRETE_GAP = 0.01134009

# Target gap from empirical/CODATA fine-structure constant baseline
TARGET_GAP = 0.006926084

# Modulation amplitude that reproduces BASE_DISCRETE_GAP from the phase integral.
HISTORICAL_LAMBDA = 0.043516
DEFAULT_K_POINTS = 4000

try:
    _TRAPEZOID = np.trapezoid
except AttributeError:  # numpy < 2
    _TRAPEZOID = np.trapz


def compute_semicrystal_phase_spectrum(
    k_array: np.ndarray,
    coupling_lambda: float = 0.05,
) -> np.ndarray:
    """Returns the unwrapped phase of the incommensurate semicrystal response.

    The golden-ratio incommensurate modulation ``k_eff = phi * k`` is the 1D
    cut-and-project analogue used in the phase-integral analysis.
    """
    k = np.asarray(k_array, dtype=float)
    k_eff = k * PHI
    h_diag = 2.0 * np.cos(k) + coupling_lambda * np.cos(k_eff)
    h_offdiag = np.sin(k) + coupling_lambda * np.sin(k_eff)
    z = h_diag + 1j * h_offdiag
    return np.unwrap(np.angle(z))


def compute_phase_gap(
    coupling_lambda: float = HISTORICAL_LAMBDA,
    num_points: int = DEFAULT_K_POINTS,
    k_min: float = 0.0,
    k_max: float = math.pi,
) -> float:
    """Computes the half-zone phase integral ``(1 / 2pi) * int dk [theta_lam - theta_0]``."""
    k = np.linspace(k_min, k_max, num_points)
    phase = compute_semicrystal_phase_spectrum(k, coupling_lambda)
    free_phase = compute_semicrystal_phase_spectrum(k, 0.0)
    integral = _TRAPEZOID(phase - free_phase, k)
    return float(integral / (2.0 * math.pi))


def compute_projective_correction(
    base_gap: float = BASE_DISCRETE_GAP,
    eta: float = ETA_PROJ,
) -> float:
    """Applies the cut-and-project normalisation factor ``eta = 1 / phi``."""
    return base_gap * eta


def compute_relative_gap_error(
    derived_gap: float,
    target_gap: float = TARGET_GAP,
) -> float:
    """Computes relative deviation percentage: ``|derived - target| / target * 100``."""
    return abs(derived_gap - target_gap) / target_gap * 100.0
