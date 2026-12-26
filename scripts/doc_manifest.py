"""Shrink guard for the SDF-V137 documentation set.

On 2026-12-11 two documents in ``HEAD`` had silently lost their content: the
trihedral topology note went from 178 lines to 15 (replaced by a review of
itself) and the provenance table went from a full census to 9 lines with a raw
``ESC`` byte in it.  No test, no gate and no diff review caught it, because
nothing in this project ever compared a document to what it used to be.

This script records, for every document, its size (bytes), its line count and
its SHA-256, and then refuses to let any of them shrink without an explicit
acknowledgement.  Growing a document or editing it at constant size is fine:
the hash simply changes.  Losing content is not.

Usage::

    python scripts/doc_manifest.py            # check (same as --check)
    python scripts/doc_manifest.py --update   # rewrite the manifest
    python scripts/doc_manifest.py --update --accept-shrink
                                              # acknowledge removed content

Exit code is 0 when the documentation set is intact, 1 otherwise.  ``--update``
also exits 1 when a document shrank and ``--accept-shrink`` was not given, so a
truncation cannot be laundered by regenerating the baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
MANIFEST_RELATIVE = Path("docs") / "doc_manifest.json"
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".vscode", "build", "dist", ".benchmarks"}

#: Documents that must be registered.  Everything under ``docs/`` counts, plus
#: the top-level README; the manifest itself is excluded.
DOC_ROOTS = ("docs",)
EXTRA_DOCS = ("README.md",)


@dataclass(frozen=True)
class DocState:
    path: str
    bytes: int
    lines: int
    sha256: str

    def as_entry(self) -> dict[str, object]:
        return {
            "bytes": self.bytes,
            "lines": self.lines,
            "sha256": self.sha256,
            "min_bytes": self.bytes,
            "min_lines": self.lines,
        }


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _skipped(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)


def doc_paths(root: Path) -> list[Path]:
    """Every file that belongs to the documentation set, as absolute paths."""
    found: list[Path] = []
    for name in DOC_ROOTS:
        base = root / name
        if base.is_dir():
            found.extend(p for p in sorted(base.rglob("*")) if p.is_file() and not _skipped(p))
    for name in EXTRA_DOCS:
        candidate = root / name
        if candidate.is_file():
            found.append(candidate)
    manifest = (root / MANIFEST_RELATIVE).resolve()
    return [p for p in found if p.resolve() != manifest]


def relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def measure(path: Path) -> DocState:
    # Normalize line endings so a fresh clone on Windows (core.autocrlf=true)
    # and an LF checkout on Linux hash the same document identically (R8).
    data = path.read_bytes().replace(b"\r\n", b"\n")
    text = data.decode("utf-8-sig", errors="replace")
    return DocState(
        path=path.name,
        bytes=len(data),
        lines=len(text.splitlines()),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def snapshot(root: Path) -> dict[str, DocState]:
    states: dict[str, DocState] = {}
    for path in doc_paths(root):
        state = measure(path)
        states[relative(root, path)] = DocState(
            path=relative(root, path),
            bytes=state.bytes,
            lines=state.lines,
            sha256=state.sha256,
        )
    return states


def load(root: Path) -> dict[str, dict[str, object]]:
    path = root / MANIFEST_RELATIVE
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    documents = payload.get("documents", {})
    if not isinstance(documents, dict):
        raise TypeError(f"{MANIFEST_RELATIVE}: 'documents' must be an object")
    return documents


def _is_registered(states: dict[str, DocState], documents: dict[str, dict[str, object]]) -> bool:
    return set(documents) == set(states)


def check(root: Path) -> Report:
    """Fail on missing, unregistered, emptied or shrunk documents."""
    report = Report()
    documents = load(root)
    if not documents:
        report.errors.append(
            f"{MANIFEST_RELATIVE} is missing or empty; run `python scripts/doc_manifest.py --update`"
        )
        return report

    states = snapshot(root)

    for name in sorted(set(documents) - set(states)):
        report.errors.append(f"{name}: registered but missing from disk")

    for name in sorted(set(states) - set(documents)):
        report.errors.append(f"{name}: present on disk but not registered in the manifest")

    for name in sorted(set(documents) & set(states)):
        entry = documents[name]
        state = states[name]
        min_bytes = int(entry.get("min_bytes", entry.get("bytes", 0)))
        min_lines = int(entry.get("min_lines", entry.get("lines", 0)))
        if state.bytes < min_bytes:
            report.errors.append(
                f"{name}: shrank from {min_bytes} to {state.bytes} bytes "
                f"(lost {min_bytes - state.bytes} bytes)"
            )
        if state.lines < min_lines:
            report.errors.append(
                f"{name}: shrank from {min_lines} to {state.lines} lines "
                f"(lost {min_lines - state.lines} lines)"
            )
        if state.sha256 != entry.get("sha256"):
            report.changed.append(name)
    return report


def update(root: Path, *, accept_shrink: bool = False) -> Report:
    """Rewrite the manifest; refuse to lower the guard silently."""
    report = Report()
    documents = load(root)
    states = snapshot(root)
    payload: dict[str, object] = {
        "policy": (
            "Guard against silent documentation loss. min_bytes/min_lines are the "
            "smallest size ever accepted; content may grow or change freely, but it "
            "may not shrink unless the baseline is refreshed with --accept-shrink."
        ),
        "documents": {},
    }

    for name, state in sorted(states.items()):
        entry = state.as_entry()
        previous = documents.get(name)
        if previous:
            previous_min_bytes = int(previous.get("min_bytes", previous.get("bytes", 0)))
            previous_min_lines = int(previous.get("min_lines", previous.get("lines", 0)))
            shrunk = state.bytes < previous_min_bytes or state.lines < previous_min_lines
            if shrunk and not accept_shrink:
                report.errors.append(
                    f"{name}: shrinks below the recorded baseline "
                    f"({previous_min_bytes} bytes / {previous_min_lines} lines -> "
                    f"{state.bytes} bytes / {state.lines} lines); "
                    "re-run with --accept-shrink to acknowledge the loss"
                )
                entry["min_bytes"] = previous_min_bytes
                entry["min_lines"] = previous_min_lines
        payload["documents"][name] = entry  # type: ignore[index]

    if report.errors:
        return report

    target = root / MANIFEST_RELATIVE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--update", action="store_true", help="rewrite the manifest")
    parser.add_argument(
        "--accept-shrink",
        action="store_true",
        help="with --update, acknowledge documents that lost content",
    )
    args = parser.parse_args(argv)

    if args.update:
        report = update(args.root, accept_shrink=args.accept_shrink)
        if report.errors:
            print(f"{len(report.errors)} document(s) shrank:", file=sys.stderr)
            for error in report.errors:
                print(f"  {error}", file=sys.stderr)
            return 1
        print(f"manifest rewritten: {args.root / MANIFEST_RELATIVE}")
        return 0

    report = check(args.root)
    if report.changed:
        print(f"{len(report.changed)} document(s) edited (same size or larger) - content changed:")
        for name in report.changed:
            print(f"  {name}")
    if not report.ok:
        print(f"{len(report.errors)} documentation problem(s):", file=sys.stderr)
        for error in report.errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    print(f"documentation intact ({len(load(args.root))} files, {args.root})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
