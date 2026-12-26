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
    python scripts/blacklist_check.py --code-only  # skip Markdown

Exit code is 0 when clean, 1 when any rule fires.

Documents *are* scanned.  Errata sections deliberately quote the old values, so
a Markdown line may opt out of a specific rule with an inline HTML comment::

    earlier this file printed 49*delta_0 ~ 359.4486 deg <!-- blacklist: allow BL-04 -->

Code lines keep using the comment form (``# blacklist: allow BL-05``).  The
waiver is per line and per rule: it never disables a rule for a whole file.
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
SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".benchmarks", ".vscode", "build", "dist",
    # Archived review snapshot kept verbatim for provenance; not live model code.
    "SDF-V137-review",
}

#: File types that carry model claims.  Markdown is scanned because four of the
#: fourteen rules (BL-01..BL-04) describe numbers that only ever lived in prose.
CODE_SUFFIXES = (".py",)
DOC_SUFFIXES = (".md",)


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
RULE_ID_PATTERN = re.compile(r"BL-\d{2}")


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    text: str
    why: str


def _skipped(path: Path) -> bool:
    return any(
        part in SKIP_DIRS or any(part.startswith(prefix) for prefix in SKIP_DIR_PREFIXES)
        for part in path.parts
    )


def _nested_repos(root: Path) -> set[Path]:
    """Nested checkouts under ``root``; they are not part of this project."""
    resolved_root = root.resolve()
    return {
        candidate.resolve()
        for candidate in root.iterdir()
        if candidate.is_dir()
        and candidate.resolve() != resolved_root
        and (candidate / ".git").exists()
    }


def iter_sources(root: Path, *, include_docs: bool = True):
    suffixes = CODE_SUFFIXES + (DOC_SUFFIXES if include_docs else ())
    nested = _nested_repos(root)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        # Skip virtualenvs (like .venv, .venv_312) and system directories
        if _skipped(path):
            continue
        if any(repo in path.resolve().parents for repo in nested):
            continue
        yield path


def waived_rule_ids(line: str) -> set[str]:
    """Rule ids this line explicitly opts out of via the inline waiver marker."""
    if WAIVER_TOKEN not in line:
        return set()
    return set(RULE_ID_PATTERN.findall(line.split(WAIVER_TOKEN, 1)[1]))


def scan(root: Path, *, include_docs: bool = True) -> list[Violation]:
    """Return every blacklist hit under ``root``."""
    hits: list[Violation] = []
    self_path = Path(__file__).resolve()
    for path in iter_sources(root, include_docs=include_docs):
        if path.resolve() == self_path:
            continue  # the rule table itself contains the patterns
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            waived = waived_rule_ids(line)
            for rule, regex in COMPILED:
                if rule.id in waived:
                    continue
                if regex.search(line):
                    hits.append(
                        Violation(
                            rule=rule.id,
                            path=path.relative_to(root).as_posix(),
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
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="scan Python only, skipping Markdown errata",
    )
    args = parser.parse_args(argv)

    if args.list:
        for rule in RULES:
            print(f"{rule.id}  {rule.pattern:<40} {rule.why}")
        return 0

    hits = scan(args.root, include_docs=not args.code_only)
    scope = "code only" if args.code_only else "code + docs"
    if not hits:
        print(f"blacklist clean ({len(RULES)} rules, {scope}, {args.root})")
        return 0

    print(f"{len(hits)} blacklist violation(s):", file=sys.stderr)
    for hit in hits:
        print(f"  {hit.rule}  {hit.path}:{hit.line}  {hit.text}", file=sys.stderr)
        print(f"         -> {hit.why}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
