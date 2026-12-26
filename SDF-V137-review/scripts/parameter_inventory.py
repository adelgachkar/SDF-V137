"""Inventory every numeric coefficient of the SDF-V137 model.

The report exists to answer one audit question per number: *is this a geometric
invariant, a structural hypothesis, a phenomenological fit, or a dead default?*
It scans the sources with :mod:`ast` (no imports, no execution) and prints

* module-level numeric constants,
* dataclass field defaults,
* function default arguments,
* numeric literals written inline inside function bodies,
* a repo-wide usage count for every dataclass field, so dead defaults are visible.

Usage::

    python scripts/parameter_inventory.py [--json]
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGETS = [
    "src/sdf_v137_nco_cycle.py",
    "src/sdf_v137_valve_node.py",
    "src/sdf_v137_cycle_simulator.py",
    "src/sdf_v137_asymmetric_coupling.py",
    "src/sdf_v137_spectral_analysis.py",
    "sdf_v137_trapped_metric.py",
    "simulate_asymmetric_trapped_mass.py",
    "sdf_v137_feedback_curvature.py",
    "scripts/analyze_spectral_curvature_coupling.py",
    "scripts/plot_dynamic_flux.py",
    "scripts/plot_multi_cycle_drift.py",
]

MATH_NS = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}
MATH_NS["math"] = math

# Trivial literals that are structure, not physics: indices, 0/1/2, tolerances.
TRIVIAL = {0.0, 1.0, 2.0}
TRIVIAL_INTS = {0, 1, 2, 3}


def eval_numeric(node: ast.AST) -> float | None:
    """Evaluate a numeric expression with math in scope, or return None."""
    try:
        code = compile(ast.Expression(body=node), "<coef>", "eval")
        value = eval(code, {"__builtins__": {}}, dict(MATH_NS))  # noqa: S307
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def field_usage(name: str, corpus: str) -> int:
    """Count attribute reads of ``name`` across the repo (excluding its definition)."""
    return corpus.count(f".{name}")


def constant_usage(name: str, corpus: str) -> int:
    """Whole-word references to a module constant, minus its own definition."""
    return len(re.findall(rf"\b{re.escape(name)}\b", corpus)) - 1


def scan_function(node: ast.FunctionDef | ast.AsyncFunctionDef, out: dict[str, list[dict]]) -> None:
    """Record numeric defaults and inline literals of one function or method."""
    args = node.args
    positional = args.posonlyargs + args.args
    paired = list(zip(positional[len(positional) - len(args.defaults):], args.defaults))
    paired += [pair for pair in zip(args.kwonlyargs, args.kw_defaults) if pair[1] is not None]
    for arg, default in paired:
        value = eval_numeric(default)
        if value is None:
            continue
        name = node.name if isinstance(node, ast.FunctionDef) else node.name
        out["defaults"].append(
            {"function": name, "name": arg.arg, "value": value, "line": default.lineno}
        )

    default_nodes = {id(d) for _, d in paired}
    for sub in ast.walk(node):
        if id(sub) in default_nodes or not isinstance(sub, ast.Constant):
            continue
        value = sub.value
        if isinstance(value, bool):
            continue
        if isinstance(value, float) and abs(value) not in TRIVIAL:
            out["inline"].append({"function": node.name, "value": value, "line": sub.lineno})
        elif isinstance(value, int) and value not in TRIVIAL_INTS and abs(value) > 3:
            out["inline"].append({"function": node.name, "value": float(value), "line": sub.lineno})


def scan(path: Path) -> dict[str, list[dict]]:
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    out: dict[str, list[dict]] = {
        "constants": [],
        "fields": [],
        "defaults": [],
        "inline": [],
    }

    for node in tree.body:
        if isinstance(node, ast.Assign):
            value = eval_numeric(node.value)
            if value is None:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out["constants"].append(
                        {"name": target.id, "value": value, "line": node.lineno}
                    )
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            value = eval_numeric(node.value)
            if value is not None and isinstance(node.target, ast.Name):
                out["constants"].append(
                    {"name": node.target.id, "value": value, "line": node.lineno}
                )
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and item.value is not None:
                    # Fields defaulting to another name (e.g. kappa=KAPPA_MAX)
                    # are resolved by eval_numeric, which cannot see names, so
                    # they are reported separately as 'named_fields'.
                    value = eval_numeric(item.value)
                    if value is None:
                        if isinstance(item.value, ast.Name) and isinstance(item.target, ast.Name):
                            out.setdefault("named_fields", []).append(
                                {
                                    "class": node.name,
                                    "name": item.target.id,
                                    "expr": item.value.id,
                                    "line": item.lineno,
                                }
                            )
                        continue
                    out["fields"].append(
                        {
                            "class": node.name,
                            "name": item.target.id,
                            "value": value,
                            "line": item.lineno,
                        }
                    )
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scan_function(item, out)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scan_function(node, out)
    return out


def main() -> int:
    corpus = "\n".join(
        p.read_text(encoding="utf-8-sig", errors="ignore")
        for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts
    )
    report: dict[str, dict] = {}
    for rel in TARGETS:
        path = ROOT / rel
        if not path.is_file():
            continue
        data = scan(path)
        for field in data["fields"] + data.get("named_fields", []):
            # Approximate read count across src/, scripts/ and tests/.
            # 0 means nothing in the repo reads the field at all.
            field["uses"] = field_usage(field["name"], corpus)
        for constant in data["constants"]:
            constant["uses"] = max(0, constant_usage(constant["name"], corpus))
        report[rel] = data

    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
        return 0


    total = sum(len(v["constants"]) + len(v["fields"]) + len(v["defaults"]) + len(v["inline"]) for v in report.values())
    print(f"# SDF-V137 parameter inventory\n\n{total} numeric coefficients across {len(report)} modules.\n")
    for rel, data in report.items():
        print(f"## {rel}")
        if data["constants"]:
            print("\nModule constants:")
            for c in data["constants"]:
                print(f"- {c['name']} = {c['value']:.12g}  (L{c['line']}, uses={c['uses']})")
        if data["fields"]:
            print("\nDataclass fields (uses = repo-wide attribute reads):")
            for f in data["fields"]:
                print(f"- {f['class']}.{f['name']} = {f['value']:.12g}  (L{f['line']}, uses={f['uses']})")
        if data.get("named_fields"):
            print("\nDataclass fields defaulting to a named constant:")
            for f in data["named_fields"]:
                print(f"- {f['class']}.{f['name']} = {f['expr']}  (L{f['line']}, uses={f['uses']})")
        if data["defaults"]:
            print("\nFunction defaults:")
            for d in data["defaults"]:
                print(f"- {d['function']}({d['name']}={d['value']:.12g})  (L{d['line']})")
        if data["inline"]:
            print(f"\nInline literals ({len(data['inline'])}):")
            for i in data["inline"]:
                print(f"- {i['function']}: {i['value']:.12g}  (L{i['line']})")
        print()

    if "--strict" in sys.argv:
        dead_fields = [
            (f"{field['class']}.{field['name']}", field["line"])
            for data in report.values()
            for field in data["fields"] + data.get("named_fields", [])
            if field["uses"] == 0
        ]
        dead_constants = [
            (f"{data_name.split('/')[-1]}:{constant['name']}", constant["line"])
            for data_name, data in report.items()
            for constant in data["constants"]
            if constant["uses"] == 0
        ]
        dead = dead_fields + dead_constants
        if dead:
            print(f"DEAD COEFFICIENTS (never read anywhere): {len(dead)}", file=sys.stderr)
            for name, line in dead:
                print(f"  {name}  (L{line})", file=sys.stderr)
            return 1
        print("no dead defaults", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
