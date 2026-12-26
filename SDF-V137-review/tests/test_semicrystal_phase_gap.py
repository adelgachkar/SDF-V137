"""Semicrystal phase-spectrum and projective-gap regression tests.

The phase spectrum is the phenomenological 1D incommensurate ansatz described
in the uploaded analysis note. The 5% band below is a diagnostic screening
bound; the project's preregistered criterion for the alpha gap is 1e-6, which
this approximation does NOT meet (residual ~8.3e-5, see analysis script).
"""

import numpy as np

from sdf_lattice.semicrystal import (
    BASE_DISCRETE_GAP,
    ETA_PROJ,
    HISTORICAL_LAMBDA,
    TARGET_GAP,
    compute_phase_gap,
    compute_projective_correction,
    compute_relative_gap_error,
    compute_semicrystal_phase_spectrum,
)

CODATA_GAP_TARGET = 0.006926084


def test_phase_unwrapping_continuity():
    k_mesh = np.linspace(0.0, np.pi, 4000)
    unwrapped_phase = compute_semicrystal_phase_spectrum(k_mesh, coupling_lambda=0.08)
    max_jump = np.max(np.abs(np.diff(unwrapped_phase)))
    assert max_jump < 0.1, f"Phase continuity violated: max jump = {max_jump:.5f} rad"


def test_cumulative_brillouin_phase_integral():
    k_mesh = np.linspace(0.0, np.pi, 2000)
    unwrapped_phase = compute_semicrystal_phase_spectrum(k_mesh, coupling_lambda=0.05)
    net_phase_drift = unwrapped_phase[-1] - unwrapped_phase[0]
    assert abs(net_phase_drift) > 0.1, (
        f"Topological phase drift collapsed: drift = {net_phase_drift:.6e}"
    )


def test_raw_phase_gap_reproduces_base_discrete_gap():
    raw_gap = compute_phase_gap(HISTORICAL_LAMBDA, num_points=4000)
    assert np.isclose(raw_gap, BASE_DISCRETE_GAP, rtol=1e-5, atol=1e-9)


def test_semicrystal_gap_correction_codata_bound():
    raw_gap = compute_phase_gap(HISTORICAL_LAMBDA, num_points=4000)
    derived = compute_projective_correction(raw_gap, ETA_PROJ)
    relative_error = abs(derived - CODATA_GAP_TARGET) / CODATA_GAP_TARGET

    # Screening-level tolerance from the 1D phase-integral analysis.
    assert relative_error < 0.05, (
        f"Derived correction {derived:.8f} deviates from CODATA gap "
        f"{CODATA_GAP_TARGET:.8f} by {relative_error * 100:.2f}% (tolerance: 5%)"
    )
    # Honest guard: this approximation does not meet the preregistered 1e-6 bound.
    assert abs(derived - CODATA_GAP_TARGET) > 1e-6


def test_semicrystal_projective_gap_scalar_helper():
    derived = compute_projective_correction(BASE_DISCRETE_GAP, ETA_PROJ)
    assert np.isclose(derived, 0.00700854, atol=1e-6)
    assert compute_relative_gap_error(derived, TARGET_GAP) < 5.0
