"""Mechanical blacklist gate for SDF-V137.

The provenance audit ("docs/SDF_V137_Parameter_Provenance.md") and the technical
review list findings that must never come back: transposed constants, silent
kappa clamping, the old broken call signatures, absolute Linux paths, and a
frozen trigger phase.  Prose alone cannot stop them from being reintroduced, so
this script turns each of them into a rule with an id and a failing exit code.

Usage::

    python scripts/blacklist_check.py            # scan this project
    python scripts/blacklist_check.py --root .   # scan an explicit tree
    python scripts/blacklist_check.py --list     # print the rules

Exit code is 0 when clean, 1 when any rule fires.  Documents are *not* scanned:
the errata sections deliberately quote the old values, and they are marked as
such in the text.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]

# Directories that never contain project model code.
SKIP_DIR_PREFIXES = (".venv", "venv", "env")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".benchmarks", ".vscode", "build", "dist"}


@dataclass(frozen=True)
class Rule:
    id: str
    pattern: str
    why: str


RULES: tuple[Rule, ...] = (
    Rule("BL-01", r"0\.12831853", "transposed deficit angle; correct value is 0.128388220476"),
    Rule("BL-02", r"0\.128319", "rounded deficit angle that seeded the same error"),
    Rule("BL-03", r"146\.880", "Nyquist capacity mismatch; correct value is 146.816864"),
    Rule("BL-04", r"359\.4486", "vernier sum sign error; 49*delta_0 is 360.449055 deg"),
    Rule("BL-05", r"/mnt/data", "absolute Linux output path; write next to the script"),
    Rule("BL-06", r"Geometry\(\s*tetra_count", "Geometry has no tetra_count field"),
    Rule("BL-07", r"simulate_cycles\(", "SDFV137CycleSimulator has no simulate_cycles method"),
    Rule("BL-08", r"SDFV137CycleSimulator\(\s*geometry\s*=", "constructor takes no geometry keyword"),
    Rule("BL-09", r"min\(\s*params\.kappa", "silent kappa clamp; validate in ValveParameters instead"),
    Rule("BL-10", r"trigger_phase\s*:\s*float\s*=\s*6\.0", "frozen 6*pi trigger; derive from threshold_turns"),
    Rule("BL-11", r"\balpha_asym\s*:\s*float", "dead field removed in the provenance audit"),
    Rule("BL-12", r"\bdamping\s*:\s*float", "dead field removed in the provenance audit"),
    Rule("BL-13", r"return\s+locals\(\)", "leaks every local into the public result"),
    Rule("BL-14", r"except\s+Exception\s*:\s*pass", "swallowed error"),
)

COMPILED = tuple((rule, re.compile(rule.pattern)) for rule in RULES)

#: Inline waiver marker. A line may carry ``# blacklist: allow BL-05`` to opt out
#: of a rule it is deliberately demonstrating or documenting.
WAIVER_TOKEN = "blacklist: allow"


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    text: str
    why: str


def iter_sources(root: Path):
    for path in sorted(root.rglob("*.py")):
        # Skip virtualenvs (like .venv, .venv_312) and system directories
        if any(part in SKIP_DIRS or any(part.startswith(p) for p in SKIP_DIR_PREFIXES) for part in path.parts):
            continue
        yield path


def scan(root: Path) -> list[Violation]:
    """Return every blacklist hit under ``root``."""
    hits: list[Violation] = []
    self_path = Path(__file__).resolve()
    for path in iter_sources(root):
        if path.resolve() == self_path:
            continue  # the rule table itself contains the patterns
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            waived: set[str] = set()
            if WAIVER_TOKEN in line:
                waived = set(re.findall(r"BL-\d{2}", line.split(WAIVER_TOKEN, 1)[1]))
            for rule, regex in COMPILED:
                if rule.id in waived:
                    continue
                if regex.search(line):
                    hits.append(
                        Violation(
                            rule=rule.id,
                            path=str(path.relative_to(root)),
                            line=number,
                            text=line.strip()[:120],
                            why=rule.why,
                        )
                    )
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--list", action="store_true", help="print the rule table")
    args = parser.parse_args(argv)

    if args.list:
        for rule in RULES:
            print(f"{rule.id}  {rule.pattern:<40} {rule.why}")
        return 0

    hits = scan(args.root)
    if not hits:
        print(f"blacklist clean ({len(RULES)} rules, {args.root})")
        return 0

    print(f"{len(hits)} blacklist violation(s):", file=sys.stderr)
    for hit in hits:
        print(f"  {hit.rule}  {hit.path}:{hit.line}  {hit.text}", file=sys.stderr)
        print(f"         -> {hit.why}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
