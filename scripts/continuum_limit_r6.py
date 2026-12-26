"""R6: continuum-limit audit for the SDF-V137 model.

Roadmap R6 asks whether the model reduces to known physics (Casimir/elasticity)
in a limit ``delta_0 -> 0`` or ``N -> infinity``.  This script does not invent a
limit that the model does not define.  It computes the three things the question
can actually be posed with, from the code's own formulas:

1. geometric tunability: ``delta_0(N) = 2*pi - N*theta_D`` for integer numbers
   of regular tetrahedra around one edge;
2. the formal ``delta_0 -> 0`` behavior of the model's own equations
   (alpha^-1, the Casimir pillar, the curvature pillar, the lapse);
3. whether any core formula depends on a system-size / lattice-spacing
   parameter ``N``, and whether the conditional elastic-homogenization module
   is coupled to ``delta_0``.

Usage::

    python scripts/continuum_limit_r6.py            # print the summary
    python scripts/continuum_limit_r6.py --write    # also write the JSON artifact

Exit code is 0 when the audit ran (the outcome may be NOT_ATTAINED).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sdf_v137_trapped_metric import (  # noqa: E402
    C_LIGHT,
    HBAR,
    casimir_pressure,
    structural_alpha_inverse,
)
from src.sdf_v137_constants import (  # noqa: E402
    ALPHA_INV_MODEL,
    DELTA_0,
    ETA_0,
    G_NEWTON,
    PHI_0,
    THETA_D,
    THRESHOLD_TURNS,
    XI,
)

RESULTS_JSON = ROOT / "results" / "continuum_limit_r6.json"

CORE_TARGETS = (
    "src/sdf_v137_constants.py",
    "src/sdf_v137_nco_cycle.py",
    "src/sdf_v137_valve_node.py",
    "src/sdf_v137_asymmetric_coupling.py",
    "src/sdf_v137_cycle_simulator.py",
    "sdf_v137_trapped_metric.py",
)
ELASTIC_REFERENCE = "hinge_cell_homogenization.py"
HOMOGENIZE_FUNCTION = "homogenize_scalar_cell"

#: Parameter names that would signal a spatial system size, cell count, or
#: lattice spacing in the core model.
SYSTEM_SIZE_NAMES = frozenset(
    {
        "N",
        "n",
        "num_nodes",
        "num_cells",
        "num_sites",
        "num_vertices",
        "system_size",
        "lattice_spacing",
        "spacing",
        "a_lattice",
        "epsilon_c",
    }
)


def cluster_deficit(n: int | float) -> float:
    """Angular deficit of ``n`` regular tetrahedra sharing one edge."""
    return 2.0 * math.pi - float(n) * THETA_D


def geometric_tunability(n_max: int = 8) -> dict[str, Any]:
    """Integer-tetrahedron scan and the location of the only real zero."""
    table = [
        {"n": n, "delta_rad": cluster_deficit(n)}
        for n in range(1, n_max + 1)
    ]
    zero_n = 2.0 * math.pi / THETA_D
    nearest_integer = round(zero_n)
    integer_zero = [
        row["n"] for row in table if abs(row["delta_rad"]) < 1.0e-12
    ]
    min_abs_row = min(table, key=lambda row: abs(row["delta_rad"]))
    return {
        "theta_d_rad": THETA_D,
        "zero_at_real_n": zero_n,
        "zero_is_integer": abs(zero_n - round(zero_n)) < 1.0e-12,
        "nearest_integer_n": nearest_integer,
        "integer_zero_exists": bool(integer_zero),
        "min_abs_integer_deficit_rad": abs(min_abs_row["delta_rad"]),
        "min_abs_integer_deficit_n": min_abs_row["n"],
        "n_4_delta_rad": cluster_deficit(4),
        "n_5_delta_rad": cluster_deficit(5),
        "n_6_delta_rad": cluster_deficit(6),
        "rows": table,
    }


def standard_casimir_pressure(gap: float) -> float:
    """Standard ideal parallel-plate Casimir pressure, -pi^2 hbar c/(240 d^4)."""
    if gap <= 0.0:
        raise ValueError("gap must be positive")
    return -(math.pi ** 2 * HBAR * C_LIGHT) / (240.0 * gap ** 4)


def planck_pressure() -> float:
    """Planck stress scale hbar*c/L_p^4 used by ``curvature_pressure``."""
    l_planck = math.sqrt(HBAR * G_NEWTON / C_LIGHT ** 3)
    return HBAR * C_LIGHT / l_planck ** 4


def curvature_stress(delta0: float, delta_eff: float, stiffness: float = 1.0) -> float:
    """The code's curvature formula with ``delta_0`` treated as variable.

    Mirrors ``sdf_v137_trapped_metric.curvature_pressure``:
    ``-stiffness * (hbar c / L_p^4) * (delta_eff - delta_0) / delta_0``.
    """
    if delta0 <= 0.0:
        raise ValueError("delta_0 must be positive")
    return -stiffness * planck_pressure() * (delta_eff - delta0) / delta0


def formal_delta0_limit(scales: tuple[float, ...] = (1.0, 0.5, 0.1, 0.01)) -> dict[str, Any]:
    """Evaluate the model formulas when delta_0 is formally scaled down."""
    gap = 1.0e-10  # the module's reference plate gap
    std_casimir = standard_casimir_pressure(gap)
    points: list[dict[str, float]] = []
    for scale in scales:
        delta = DELTA_0 * scale
        xi = delta / (2.0 * math.pi)
        alpha_inv = (14.0 / 15.0) * (6.0 * math.pi / delta)
        model_casimir = casimir_pressure(gap, xi=xi)
        points.append(
            {
                "scale": scale,
                "delta_0_rad": delta,
                "xi": xi,
                "alpha_inv_model": alpha_inv,
                "casimir_model_Pa": model_casimir,
                "casimir_standard_Pa": std_casimir,
                "casimir_model_over_standard": model_casimir / std_casimir,
                "curvature_ratio_to_reference": 1.0 / scale,
                "lapse_nominal": math.sqrt(1.0 - xi),
                "nco_steps_ceil": float(math.ceil(2.0 * math.pi * THRESHOLD_TURNS / delta)),
            }
        )
    base = points[0]
    smallest = points[-1]
    # Curvature pillar with a fixed absolute offset delta_eff - delta_0.
    offset = 0.01 * DELTA_0
    curv_base = curvature_stress(DELTA_0, DELTA_0 + offset)
    curv_small = curvature_stress(smallest["delta_0_rad"], smallest["delta_0_rad"] + offset)
    return {
        "reference_gap_m": gap,
        "points": points,
        "alpha_inv_diverges_as_delta0_to_0": (
            smallest["alpha_inv_model"] / base["alpha_inv_model"]
            == 1.0 / smallest["scale"]
        ),
        "alpha_inv_model_at_reference": ALPHA_INV_MODEL,
        "casimir_ratio_is_xi": all(
            abs(p["casimir_model_over_standard"] - p["xi"]) <= 1.0e-15 for p in points
        ),
        "casimir_ratio_at_reference": base["casimir_model_over_standard"],
        "casimir_ratio_at_smallest": smallest["casimir_model_over_standard"],
        "curvature_fixed_offset_Pa_reference": curv_base,
        "curvature_fixed_offset_Pa_smallest": curv_small,
        "curvature_fixed_offset_diverges_as_delta0_to_0": (
            abs(curv_small) / abs(curv_base) > 0.99 / smallest["scale"]
        ),
        "curvature_zero_when_delta_eff_equals_delta0": (
            curvature_stress(DELTA_0, DELTA_0) == 0.0
        ),
        "lapse_nominal_at_reference": base["lapse_nominal"],
        "lapse_nominal_limit_as_delta0_to_0": 1.0,
    }


def _function_parameters(path: Path) -> list[dict[str, Any]]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args
        names = [
            arg.arg
            for arg in (
                args.posonlyargs + args.args + args.kwonlyargs
            )
            if arg.arg != "self"
        ]
        matches = sorted(set(names) & SYSTEM_SIZE_NAMES)
        if matches:
            found.append(
                {
                    "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "function": node.name,
                    "matched_parameters": matches,
                }
            )
    return found


def scan_system_size_parameters() -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for rel in CORE_TARGETS:
        path = ROOT / rel
        if path.is_file():
            matches.extend(_function_parameters(path))
    return matches


def elastic_reference_link() -> dict[str, Any]:
    """Check whether the conditional homogenization reference touches delta_0."""
    path = ROOT / ELASTIC_REFERENCE
    source = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
    tree = ast.parse(source) if source else ast.Module(body=[], type_ignores=[])
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return {
        "file": ELASTIC_REFERENCE,
        "exists": path.is_file(),
        "imports": sorted(imported),
        "mentions_delta_0": ("delta_0" in source) or ("DELTA_0" in source),
        "links_to_sdf_constants": any("sdf_v137" in name for name in imported),
        "has_homogenizer": f"def {HOMOGENIZE_FUNCTION}" in source,
    }


def evaluate() -> dict[str, Any]:
    geometry = geometric_tunability()
    formal = formal_delta0_limit()
    size_matches = scan_system_size_parameters()
    elastic = elastic_reference_link()

    checks = {
        "integer_zero_exists": geometry["integer_zero_exists"],
        "zero_is_integer": geometry["zero_is_integer"],
        "nearest_integer_is_5": geometry["nearest_integer_n"] == 5,
        "alpha_inv_diverges_as_delta0_to_0": formal["alpha_inv_diverges_as_delta0_to_0"],
        "casimir_ratio_is_xi": formal["casimir_ratio_is_xi"],
        "curvature_diverges_with_fixed_offset": formal[
            "curvature_fixed_offset_diverges_as_delta0_to_0"
        ],
        "core_has_system_size_or_spacing_parameter": bool(size_matches),
        "elastic_reference_links_to_delta0": (
            elastic["mentions_delta_0"] or elastic["links_to_sdf_constants"]
        ),
    }
    not_attained = (
        not checks["integer_zero_exists"]
        and not checks["core_has_system_size_or_spacing_parameter"]
        and not checks["elastic_reference_links_to_delta0"]
        and checks["alpha_inv_diverges_as_delta0_to_0"]
        and checks["casimir_ratio_is_xi"]
    )
    return {
        "step": "R6",
        "date": "2026-12-26",
        "question": (
            "does delta_0 -> 0 or N -> infinity recover Casimir/elasticity?"
        ),
        "status": "NOT_ATTAINED" if not_attained else "INCONCLUSIVE",
        "geometric_tunability": geometry,
        "formal_delta0_limit": formal,
        "system_size_limit": {
            "core_files_scanned": list(CORE_TARGETS),
            "system_size_parameter_matches": size_matches,
            "core_constants_used": {
                "theta_d": THETA_D,
                "delta_0": DELTA_0,
                "xi": XI,
                "phi_0": PHI_0,
                "threshold_turns": THRESHOLD_TURNS,
                "eta_0": ETA_0,
                "alpha_inv_model": ALPHA_INV_MODEL,
                "structural_alpha_inverse": structural_alpha_inverse(),
            },
            "note": (
                "no core formula takes a lattice spacing or cell count; "
                "N -> infinity is not a parameterized limit of this model"
            ),
        },
        "external_inputs": {
            "casimir": {
                "source": "sdf_v137_trapped_metric.casimir_pressure",
                "formula": "-(pi^2 hbar c/(240 d^4)) * xi",
                "standard_has_no_xi_factor": True,
                "ratio_to_standard_at_reference_delta0": formal[
                    "casimir_ratio_at_reference"
                ],
            },
            "elasticity": elastic,
            "schwinger": {
                "depends_on_delta0": False,
                "source": "sdf_v137_trapped_metric.schwinger_pressure",
            },
        },
        "checks": checks,
        "findings": [
            "delta_0 is a fixed geometric invariant: 2*pi - 5*arccos(1/3).",
            "The only real zero of 2*pi - N*theta_D is at N = 2*pi/theta_D ~= 5.1041, not an integer; N=6 overcloses (delta_0 < 0).",
            "As delta_0 -> 0 formally, alpha^-1 = (14/15)*6*pi/delta_0 diverges rather than approaching a finite known value.",
            "The model Casimir pillar carries an extra factor xi = delta_0/(2*pi), so relative to the standard parallel-plate law it vanishes as delta_0 -> 0 instead of recovering it.",
            "The curvature pillar is identically zero at delta_eff = delta_0 and diverges as 1/delta_0 for a fixed offset.",
            "No core formula has a lattice spacing or system-size parameter; the scalar-cell homogenizer is a conditional reference disconnected from delta_0.",
        ],
    }


def write_artifact(report: dict[str, Any]) -> Path:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return RESULTS_JSON


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write results/continuum_limit_r6.json")
    parser.add_argument("--json", action="store_true", help="print the full JSON report")
    args = parser.parse_args(argv)

    report = evaluate()
    if args.write:
        write_artifact(report)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        geo = report["geometric_tunability"]
        formal = report["formal_delta0_limit"]
        print("R6 continuum-limit audit")
        print(f"status: {report['status']}")
        print(f"delta_0 zero at real N: {geo['zero_at_real_n']:.12f} (integer: {geo['zero_is_integer']})")
        print(f"closest integer N: {geo['nearest_integer_n']}, |delta_0| = {geo['min_abs_integer_deficit_rad']:.12f} rad")
        print(f"alpha^-1 at delta_0/100: {formal['points'][-1]['alpha_inv_model']:.6f}")
        print(f"Casimir model/standard ratio at delta_0: {formal['casimir_ratio_at_reference']:.12f} (= xi)")
        print(f"system-size/spacing parameters in core: {len(report['system_size_limit']['system_size_parameter_matches'])}")
        if args.write:
            print(f"wrote {RESULTS_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
