"""Audit whether SDF-V137 has (or can support) a gravity placeholder.

The question is deliberately narrow: can the current model supply an
*approximate, declared placeholder* for gravity, or only an externally supplied
background field?  The script inspects the three gravity-like pieces that
already exist in the repository, computes their actual numbers from the
canonical constants, and compares the spectral proxy's hard-coded mass with the
mass produced by the repository's own trapped-mass demonstrator.

Usage::

    python scripts/gravity_placeholder_audit.py
    python scripts/gravity_placeholder_audit.py --write
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from sdf_v137_trapped_metric import (  # noqa: E402
    proper_time_factor,
    round_trip_time,
)
from src.sdf_v137_constants import (  # noqa: E402
    CAVITY_LENGTH,
    CHI_DEFAULT,
    C_LIGHT,
    G_NEWTON,
    XI,
)

RESULTS_JSON = ROOT / "results" / "gravity_placeholder_audit.json"
SPECTRAL_SCRIPT = ROOT / "scripts" / "analyze_spectral_curvature_coupling.py"
TRAPPED_METRIC = ROOT / "sdf_v137_trapped_metric.py"
WHOLE_CRYSTAL = ROOT / "whole_crystal_compatibility.py"


def _spectral_proxy_numbers() -> dict[str, Any]:
    source = SPECTRAL_SCRIPT.read_text(encoding="utf-8-sig")
    mass_match = re.search(r"M_eff\s*=\s*([0-9.]+e[+-]?[0-9]+)", source)
    if mass_match is None:
        raise ValueError("could not locate the hard-coded M_eff in the spectral proxy")
    vort_match = re.search(r"-\s*([0-9.]+)\s*\*\s*\(vort_arr", source)
    if vort_match is None:
        raise ValueError("could not locate the vorticity coefficient in the spectral proxy")
    hardcoded_mass = float(mass_match.group(1))
    vorticity_coefficient = float(vort_match.group(1))
    phi_grav = 2.0 * G_NEWTON * hardcoded_mass / (C_LIGHT ** 2 * CAVITY_LENGTH)
    return {
        "file": str(SPECTRAL_SCRIPT.relative_to(ROOT)).replace("\\", "/"),
        "hardcoded_mass_kg": hardcoded_mass,
        "hardcoded_mass_positive": hardcoded_mass > 0.0,
        "vorticity_coefficient": vorticity_coefficient,
        "phi_grav_from_hardcoded_mass": phi_grav,
        "uses_codata_g_newton": "G_NEWTON" in source,
        "mass_read_from_trapped_mass_simulation": False,
        "g_00_fed_back_into_dynamics": False,
    }


def _trapped_mass_reference() -> dict[str, Any]:
    """Run the repository's trapped-mass demonstrator (100 cycles)."""
    import simulate_asymmetric_trapped_mass as trapped

    data = trapped.run_simulation(trapped.N_CYCLES)
    masses = [float(value) for value in data["mass_asym"]]
    fluxes = [float(value) for value in data["delta_asym"]]
    return {
        "cycles": trapped.N_CYCLES,
        "final_mass_kg": masses[-1],
        "min_mass_kg": min(masses),
        "max_mass_kg": max(masses),
        "all_masses_negative": all(value < 0.0 for value in masses),
        "mean_flux": sum(fluxes) / len(fluxes),
    }


def _source_checks() -> dict[str, Any]:
    metric_source = TRAPPED_METRIC.read_text(encoding="utf-8-sig")
    crystal_source = WHOLE_CRYSTAL.read_text(encoding="utf-8-sig")
    combined = f"{metric_source}\n{crystal_source}"
    start = metric_source.find("def proper_time_factor")
    signature = metric_source[start:start + 260].lower()
    return {
        "trapped_metric_uses_g_newton": "G_NEWTON" in metric_source,
        "trapped_metric_signature_takes_mass": "mass" in signature,
        "has_poisson_or_einstein_field_equation": bool(
            re.search(r"\b(einstein|poisson|laplace|field equation)\b", combined, re.IGNORECASE)
        ),
        "affine_wrench_docstring_declares_not_emergent": (
            "not emergent gravity" in crystal_source.lower()
        ),
        "affine_wrench_takes_supplied_acceleration": (
            "def affine_gravity_wrench(offsets,masses,acceleration,gradient)" in crystal_source
        ),
    }


def evaluate() -> dict[str, Any]:
    spectral = _spectral_proxy_numbers()
    trapped = _trapped_mass_reference()
    checks = _source_checks()

    from whole_crystal_compatibility import affine_gravity_wrench

    wrench = affine_gravity_wrench(
        [[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]],
        [0.5, 0.5],
        [0.0, 0.0, -1.0],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    uniform_torque_zero = all(abs(float(v)) < 1.0e-15 for v in wrench.torque)

    simulated_mass = trapped["final_mass_kg"]
    mass_sign_matches = (
        (spectral["hardcoded_mass_kg"] > 0.0) == (simulated_mass > 0.0)
    )
    mass_ratio = abs(spectral["hardcoded_mass_kg"] / simulated_mass)

    lapse_nominal = proper_time_factor(0.0)
    lapse_closed = proper_time_factor(1.0)
    tau_omega1 = round_trip_time(1.0)

    candidate_checks = {
        "lapse_is_sourced_by_mass_or_energy": checks["trapped_metric_signature_takes_mass"],
        "lapse_uses_newton_constant": checks["trapped_metric_uses_g_newton"],
        "lapse_has_newtonian_1_over_r_field": False,
        "spectral_proxy_mass_comes_from_simulation": spectral[
            "mass_read_from_trapped_mass_simulation"
        ],
        "spectral_proxy_mass_sign_matches_simulation": mass_sign_matches,
        "spectral_proxy_feedback_into_dynamics": spectral["g_00_fed_back_into_dynamics"],
        "has_poisson_or_einstein_field_equation": checks[
            "has_poisson_or_einstein_field_equation"
        ],
        "affine_background_declared_not_emergent": checks[
            "affine_wrench_docstring_declares_not_emergent"
        ],
        "affine_background_uniform_torque_zero": uniform_torque_zero,
    }

    blocked_reasons = [
        "trapped mass is negative over the simulated range (NR-1), so a mass-sourced potential has the wrong sign",
        "the spectral g_00 proxy uses a hard-coded positive mass unrelated to the simulated mass and no backreaction",
        "the curvature-feedback parameter chi is left at the uncalibrated neutral placeholder 0.0 (NR-3)",
        "R6 continuum limit is NOT_ATTAINED (NR-4): no lattice spacing, system-size limit, or Newtonian recovery",
        "G_NEWTON is an imported physical premise (P), not a coupling derived from delta_0",
        "no Poisson/Einstein field equation or stress-energy source is implemented in the model core",
        "the only conservative affine gravity helper takes an externally supplied g(r) and explicitly disclaims emergent gravity",
    ]

    status = "PLACEHOLDER_ONLY"
    report: dict[str, Any] = {
        "step": "GRAVITY-PLACEHOLDER",
        "date": "2026-12-26",
        "question": "can SDF-V137 supply an approximate placeholder mechanism for gravity?",
        "status": status,
        "placeholder_possible": True,
        "internal_gravity_mechanism_supported": False,
        "verdict": (
            "Only as an explicitly non-dynamical, externally supplied background "
            "field (e.g. the existing affine_gravity_wrench); no self-consistent "
            "or emergent gravity mechanism is supported by the current model."
        ),
        "candidates": {
            "trapped_metric_lapse": {
                "file": "sdf_v137_trapped_metric.py",
                "formula": "sqrt(-g_00) = sqrt(1 - xi * (1 - closure))",
                "xi": XI,
                "lapse_nominal_closure_0": lapse_nominal,
                "lapse_closed_closure_1": lapse_closed,
                "tau_omega1_s": tau_omega1,
                "sourced_by_mass": candidate_checks[
                    "lapse_is_sourced_by_mass_or_energy"
                ],
                "has_newtonian_field": candidate_checks[
                    "lapse_has_newtonian_1_over_r_field"
                ],
            },
            "spectral_g00_proxy": {
                **spectral,
                "simulated_final_mass_kg": simulated_mass,
                "mass_ratio_hardcoded_over_simulated": mass_ratio,
                "sign_matches_simulated_mass": mass_sign_matches,
                "phi_grav_from_simulated_mass": (
                    2.0 * G_NEWTON * simulated_mass
                    / (C_LIGHT ** 2 * CAVITY_LENGTH)
                ),
            },
            "affine_gravity_wrench": {
                "file": "whole_crystal_compatibility.py",
                "supplied_background": True,
                "emergent": False,
                "uniform_torque_zero_about_com": uniform_torque_zero,
            },
        },
        "trapped_mass_simulation": trapped,
        "source_checks": checks,
        "candidate_checks": candidate_checks,
        "blocked_reasons": blocked_reasons,
        "placeholder_conditions": [
            "label the sector explicitly as an external background or H placeholder, never as a derived prediction",
            "supply g0 and its tidal tensor (or an explicit non-dynamical lapse) rather than inferring them from delta_0",
            "audit energy/work and momentum balance on the same admissible motion; no reactionless source",
            "require positive, cycle-averaged mass/energy before using the trapped-mass sector as a source",
            "do not count a placeholder as progress on M4/M6 or as an emergent-gravity claim",
        ],
        "checks": candidate_checks,
        "chi_default": CHI_DEFAULT,
    }
    return report


def write_artifact(report: dict[str, Any]) -> Path:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return RESULTS_JSON


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write results/gravity_placeholder_audit.json")
    parser.add_argument("--json", action="store_true", help="print the full JSON report")
    args = parser.parse_args(argv)

    report = evaluate()
    if args.write:
        write_artifact(report)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("Gravity placeholder audit")
        print(f"status: {report['status']}")
        print(f"placeholder possible: {report['placeholder_possible']}")
        print(f"internal gravity mechanism supported: {report['internal_gravity_mechanism_supported']}")
        print(f"trapped mass final: {report['trapped_mass_simulation']['final_mass_kg']:.6g} kg")
        print(
            "spectral phi_grav (hard-coded mass): "
            f"{report['candidates']['spectral_g00_proxy']['phi_grav_from_hardcoded_mass']:.6g}"
        )
        if args.write:
            print(f"wrote {RESULTS_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
