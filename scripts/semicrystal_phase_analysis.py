"""Step-by-step semicrystal phase-gap analysis and approximation comparison.

Reproduces the 1D incommensurate phase-integral procedure described in the
uploaded "5 percent" analysis note, then compares the candidate projection
factors and modulation amplitudes against the CODATA gap target.

This script is diagnostic: it quantifies how much of the agreement comes from
the physically motivated cut-and-project factor ``1 / phi`` and how much comes
from choosing the free modulation amplitude ``coupling_lambda``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sdf_lattice.semicrystal import (
    BASE_DISCRETE_GAP,
    DEFAULT_K_POINTS,
    ETA_PROJ,
    HISTORICAL_LAMBDA,
    PHI,
    TARGET_GAP,
    compute_phase_gap,
    compute_semicrystal_phase_spectrum,
)

ALPHA0_INV = 137.029073188
CODATA_ALPHA_INV = 137.035999084
PREREGISTERED_TOL = 1.0e-6


def projection_candidates() -> dict[str, float]:
    """Candidate cut-and-project/geometric normalisation factors."""
    return {
        "none (raw 2D phase integral)": 1.0,
        "1/phi (cut-and-project)": ETA_PROJ,
        "1/phi^2": 1.0 / PHI**2,
        "cos^2(theta) = 1/(1+phi^-2)": 1.0 / (1.0 + PHI**-2),
        "phi^(-1/2)": PHI**-0.5,
        "1/2 (half-zone counting)": 0.5,
    }


def solve_lambda_for_raw_gap(target_raw: float = BASE_DISCRETE_GAP) -> float:
    """Finds coupling_lambda whose half-zone phase integral equals target_raw."""
    from scipy.optimize import brentq

    def residual(lam: float) -> float:
        return compute_phase_gap(lam, num_points=1500) - target_raw

    return float(brentq(residual, 1.0e-6, 0.25))


def solve_lambda_for_corrected_gap(target_gap: float = TARGET_GAP) -> float:
    """Finds coupling_lambda that hits the CODATA gap after the 1/phi factor."""
    from scipy.optimize import brentq

    def residual(lam: float) -> float:
        return compute_phase_gap(lam, num_points=1500) * ETA_PROJ - target_gap

    return float(brentq(residual, 1.0e-6, 0.25))


def main() -> None:
    k_continuity = np.linspace(0.0, math.pi, DEFAULT_K_POINTS)
    phase_continuity = compute_semicrystal_phase_spectrum(k_continuity, 0.08)
    max_jump = float(np.max(np.abs(np.diff(phase_continuity))))

    k_half = np.linspace(0.0, math.pi, 2000)
    phase_half = compute_semicrystal_phase_spectrum(k_half, 0.05)
    net_drift = float(phase_half[-1] - phase_half[0])

    raw_historical = compute_phase_gap(HISTORICAL_LAMBDA, DEFAULT_K_POINTS)
    lambda_from_raw = solve_lambda_for_raw_gap(BASE_DISCRETE_GAP)
    lambda_for_target = solve_lambda_for_corrected_gap(TARGET_GAP)

    print("=== 1. Continuity / phase accumulation checks ===")
    print(f"max |dtheta| (N={DEFAULT_K_POINTS}, lambda=0.08): {max_jump:.6f} rad")
    print(f"net drift k in [0, pi] (lambda=0.05): {net_drift:.6f} rad")
    print(
        "symmetric full-zone check: direct wrapped phase is odd, "
        "so a symmetric integral vanishes; the unwrapped integral picks up a "
        "2*pi branch offset at k=0."
    )

    print("\n=== 2. Raw gap vs modulation amplitude ===")
    lambda_rows = []
    for lam in (0.0, HISTORICAL_LAMBDA, 0.05, 0.08):
        raw = compute_phase_gap(lam, DEFAULT_K_POINTS)
        lambda_rows.append({"lambda": lam, "raw_gap": raw})
        print(f"lambda={lam:<9.6f} raw gap = {raw:.9f}")

    print(f"\nlambda reproducing BASE_DISCRETE_GAP={BASE_DISCRETE_GAP}: {lambda_from_raw:.9f}")
    print(f"lambda that hits TARGET_GAP with 1/phi factor: {lambda_for_target:.9f}")
    print(f"HISTORICAL_LAMBDA={HISTORICAL_LAMBDA} (used for BASE_DISCRETE_GAP)")

    print("\n=== 3. Candidate projection factors applied to historical raw gap ===")
    comparison = {}
    for name, factor in projection_candidates().items():
        gap = raw_historical * factor
        rel_err = abs(gap - TARGET_GAP) / TARGET_GAP
        within_5pct = rel_err < 0.05
        within_prereg = abs(gap - TARGET_GAP) <= PREREGISTERED_TOL
        comparison[name] = {
            "factor": factor,
            "gap": gap,
            "alpha_inv_implied": ALPHA0_INV + gap,
            "relative_error_percent": rel_err * 100.0,
            "residual_vs_target": gap - TARGET_GAP,
            "within_5_percent_tolerance": bool(within_5pct),
            "within_1e-6_preregistered_tolerance": bool(within_prereg),
        }
        print(
            f"{name:<32} factor={factor:.9f}  gap={gap:.9f}  "
            f"rel_err={rel_err * 100:7.4f}%  "
            f"5%={within_5pct!s:<5}  1e-6={within_prereg!s}"
        )

    best_name = min(
        comparison,
        key=lambda n: comparison[n]["relative_error_percent"],
    )
    print(f"\nBest fixed-factor approximation: {best_name} "
          f"({comparison[best_name]['relative_error_percent']:.4f}% error)")

    fitted_gap = compute_phase_gap(lambda_for_target, DEFAULT_K_POINTS) * ETA_PROJ
    print(
        "Two-parameter tuned point: "
        f"lambda={lambda_for_target:.9f}, 1/phi -> gap={fitted_gap:.9f}, "
        f"residual={fitted_gap - TARGET_GAP:+.3e} (matches by construction)"
    )

    out_path = PROJECT_ROOT / "results" / "semicrystal_phase_analysis.json"
    payload = {
        "constants": {
            "PHI": PHI,
            "ETA_PROJ": ETA_PROJ,
            "BASE_DISCRETE_GAP": BASE_DISCRETE_GAP,
            "HISTORICAL_LAMBDA": HISTORICAL_LAMBDA,
            "TARGET_GAP": TARGET_GAP,
            "PREREGISTERED_TOL": PREREGISTERED_TOL,
            "CODATA_ALPHA_INV": CODATA_ALPHA_INV,
            "ALPHA0_INV": ALPHA0_INV,
        },
        "checks": {
            "max_phase_jump_rad": max_jump,
            "net_phase_drift_rad": net_drift,
        },
        "lambda_scan": lambda_rows,
        "lambda_reproducing_base_gap": lambda_from_raw,
        "lambda_hitting_target_with_1_over_phi": lambda_for_target,
        "projection_comparison": comparison,
        "best_fixed_factor": best_name,
        "two_parameter_fitted_gap": fitted_gap,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
