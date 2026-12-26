"""R8: full independent reproduction in a fresh clone and locked environment.

The script performs, in order:

1. a fresh ``git clone`` of ``--repo`` at ``--ref`` (default: this repository at
   HEAD) into a temporary directory;
2. creation of a fresh virtual environment and installation of
   ``requirements.lock.txt`` with ``pip --require-hashes``;
3. verification that every locked package is installed at its pinned version
   and that ``pip check`` is clean;
4. re-running the deterministic scripts and comparing the regenerated JSON
   artifacts with the committed ones (parsed-JSON equality, line-ending safe);
5. running the documentation, blacklist, parameter-inventory and verification
   gates;
6. running the test suite (all tests by default; ``--quick`` runs a focused
   subset for a fast smoke check).

The result is printed and written as ``results/reproduction_r8.json``.  Exit
code is 0 only when every step passes.

Usage::

    python scripts/reproduce_r8.py
    python scripts/reproduce_r8.py --quick
    python scripts/reproduce_r8.py --repo https://github.com/adelgachkar/SDF-V137.git --ref main
    bash scripts/reproduce.sh --quick
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCK_NAME = "requirements.lock.txt"
DEFAULT_REPORT = ROOT / "results" / "reproduction_r8.json"

#: Deterministic scripts and the files they regenerate.
REPRO_SCRIPTS = (
    (
        "alpha_second_order",
        ("scripts/verify_alpha_second_order.py", "--write"),
        (
            "results/alpha_second_order.json",
            "docs/predictions/PRED-001-results.md",
        ),
    ),
    (
        "continuum_r6",
        ("scripts/continuum_limit_r6.py", "--write"),
        ("results/continuum_limit_r6.json",),
    ),
    (
        "semicrystal_phase",
        ("scripts/semicrystal_phase_analysis.py",),
        ("results/semicrystal_phase_analysis.json",),
    ),
)

GATES = (
    ("doc_manifest", ("scripts/doc_manifest.py",)),
    ("blacklist_check", ("scripts/blacklist_check.py",)),
    ("parameter_inventory", ("scripts/parameter_inventory.py", "--strict")),
    ("verify_audit_math", ("verify_audit_math.py",)),
    (
        "verify_trihedral_edge_coupling",
        ("scripts/verify_trihedral_edge_coupling.py",),
    ),
)

QUICK_TESTS = (
    "tests/test_sdf_v137_constants_provenance.py",
    "tests/test_sdf_v137_continuum_limit.py",
    "tests/test_sdf_v137_blacklist.py",
    "tests/test_sdf_v137_doc_manifest.py",
    "tests/test_sdf_v137_alpha_second_order.py",
    "tests/test_sdf_v137_trapped_metric.py",
    "tests/test_sdf_v137_reproduce_r8.py",
)


class SetupError(RuntimeError):
    """A precondition of the reproduction failed before any result was measured."""


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def load_lock_pins(path: Path) -> dict[str, dict[str, str]]:
    """Return ``{normalized name: {"name": ..., "version": ...}}`` from a lock file."""
    pins: dict[str, dict[str, str]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("--"):
            continue
        line = line.removesuffix("\\").strip()
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line)
        if match:
            name, version = match.groups()
            pins[normalize_name(name)] = {"name": name, "version": version}
    if not pins:
        raise ValueError(f"{path}: no pinned packages found")
    return pins


def lock_has_every_package_hashed(path: Path) -> bool:
    """True when each ``name==version`` stanza has at least one sha256 hash."""
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^[A-Za-z0-9_.-]+==", line):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)
    if not blocks:
        return False
    return all(
        any(part.startswith("--hash=sha256:") for part in block[1:])
        for block in blocks
    )


def _fingerprint(path: Path) -> str | None:
    """Canonical fingerprint: parsed JSON when possible, else normalized text."""
    if not path.is_file():
        return None
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if path.suffix == ".json":
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()
    return hashlib.sha256(data).hexdigest()


def _run(
    command: list[str],
    *,
    cwd: Path,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _tail(text: str, limit: int = 2000) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[-limit:]


def _venv_python(venv_dir: Path) -> Path:
    candidates = (
        venv_dir / "Scripts" / "python.exe",
        venv_dir / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SetupError(f"virtual environment interpreter not found under {venv_dir}")


def _local_repo_state(repo: str) -> tuple[str | None, bool | None]:
    """Return (local path or None, source_dirty flag if local)."""
    if "://" in repo or repo.startswith("git@"):
        return None, None
    path = Path(repo).expanduser().resolve()
    if not path.exists():
        return None, None
    if not (path / ".git").exists():
        return str(path), None
    status = _run(["git", "-C", str(path), "status", "--porcelain"], cwd=ROOT)
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return str(path), dirty


def _clone(repo: str, ref: str, destination: Path) -> tuple[str, bool | None]:
    local_path, source_dirty = _local_repo_state(repo)
    clone_source = local_path or repo
    clone = _run(["git", "clone", "--quiet", clone_source, str(destination)], cwd=ROOT, timeout=300)
    if clone.returncode != 0:
        raise SetupError(f"git clone failed: {_tail(clone.stdout + clone.stderr)}")
    checkout = _run(
        ["git", "-C", str(destination), "checkout", "--quiet", ref],
        cwd=ROOT,
        timeout=120,
    )
    if checkout.returncode != 0:
        raise SetupError(f"git checkout {ref} failed: {_tail(checkout.stdout + checkout.stderr)}")
    commit = _run(["git", "-C", str(destination), "rev-parse", "HEAD"], cwd=ROOT)
    if commit.returncode != 0:
        raise SetupError("could not read cloned commit")
    return commit.stdout.strip(), source_dirty


def _installed_versions(python: Path, cwd: Path, pins: dict[str, dict[str, str]]) -> dict[str, str | None]:
    names = [entry["name"] for entry in pins.values()]
    code = (
        "import importlib.metadata as m, json, sys\n"
        "names = json.loads(sys.argv[1])\n"
        "out = {}\n"
        "for n in names:\n"
        "    try: out[n] = m.version(n)\n"
        "    except Exception: out[n] = None\n"
        "print(json.dumps(out))\n"
    )
    result = _run([str(python), "-c", code, json.dumps(names)], cwd=cwd, timeout=120)
    if result.returncode != 0:
        raise SetupError(f"installed version check failed: {_tail(result.stdout + result.stderr)}")
    raw = json.loads(result.stdout.strip())
    return {normalize_name(name): version for name, version in raw.items()}


def reproduce(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    started = time.monotonic()
    report: dict[str, Any] = {
        "step": "R8",
        "date": date.today().isoformat(),
        "mode": "quick" if args.quick else "full",
        "status": "FAIL",
        "commit": None,
        "source_dirty": None,
        "lock_sha256": None,
        "lock_packages": 0,
        "python_version": None,
        "install": {},
        "reproduce_scripts": {},
        "artifacts": {},
        "gates": {},
        "tests": {},
    }
    tmp_root = Path(tempfile.mkdtemp(prefix="sdf_v137_r8_"))
    clone_dir = tmp_root / "repo"
    venv_dir = tmp_root / "venv"
    try:
        print("[1/6] fresh git clone ...")
        commit, source_dirty = _clone(args.repo, args.ref, clone_dir)
        report["commit"] = commit
        report["source_dirty"] = source_dirty
        if source_dirty:
            print(
                "  note: source checkout has uncommitted changes; they are NOT part of the clone "
                "(commit them for a fully faithful reproduction)"
            )

        lock_path = clone_dir / LOCK_NAME
        if not lock_path.is_file():
            raise SetupError(
                f"{LOCK_NAME} is missing from the cloned commit; commit the R8 lock file first"
            )
        pins = load_lock_pins(lock_path)
        hashed = lock_has_every_package_hashed(lock_path)
        report["lock_packages"] = len(pins)
        report["lock_sha256"] = hashlib.sha256(lock_path.read_bytes()).hexdigest()

        print("[2/6] creating fresh venv and installing locked environment ...")
        create = _run([args.python, "-m", "venv", str(venv_dir)], cwd=tmp_root, timeout=180)
        if create.returncode != 0:
            raise SetupError(f"venv creation failed: {_tail(create.stdout + create.stderr)}")
        venv_py = _venv_python(venv_dir)

        install_cmd = [
            str(venv_py),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--require-hashes",
            "-r",
            str(lock_path),
        ]
        install = _run(install_cmd, cwd=clone_dir, timeout=900)
        report["install"] = {
            "command": "python -m pip install --disable-pip-version-check --require-hashes -r "
            + LOCK_NAME,
            "exit": install.returncode,
            "all_packages_hashed": hashed,
            "ok": install.returncode == 0,
        }
        if install.returncode != 0:
            report["install"]["tail"] = _tail(install.stdout + install.stderr)
            raise SetupError("pip install from lock failed")

        print("[3/6] verifying installed versions and pip check ...")
        installed = _installed_versions(venv_py, clone_dir, pins)
        mismatches = {
            key: {
                "expected": pins[key]["version"],
                "actual": installed.get(key),
            }
            for key in pins
            if installed.get(key) != pins[key]["version"]
        }
        pip_check = _run([str(venv_py), "-m", "pip", "check"], cwd=clone_dir, timeout=120)
        py_version = _run(
            [str(venv_py), "-c", "import sys; print(sys.version.split()[0])"],
            cwd=clone_dir,
            timeout=60,
        )
        report["python_version"] = py_version.stdout.strip()
        report["install"].update(
            {
                "versions_match_lock": not mismatches,
                "mismatches": mismatches,
                "pip_check_exit": pip_check.returncode,
                "pip_check_ok": pip_check.returncode == 0,
                "installed": {pins[k]["name"]: installed.get(k) for k in sorted(pins)},
            }
        )
        if mismatches or pip_check.returncode != 0:
            raise SetupError("locked environment verification failed")

        before = {
            rel: _fingerprint(clone_dir / rel)
            for _, _, assets in REPRO_SCRIPTS
            for rel in assets
        }

        print("[4/6] reproducing deterministic scripts and artifacts ...")
        for name, script_args, _assets in REPRO_SCRIPTS:
            effective_args = list(script_args)
            if name == "alpha_second_order":
                # The evaluation date is metadata; reproduce the recorded one so
                # the historical PRED-001 artifact is byte-stable across reruns.
                artifact = clone_dir / "results" / "alpha_second_order.json"
                if artifact.is_file():
                    try:
                        recorded_date = json.loads(
                            artifact.read_text(encoding="utf-8")
                        ).get("date")
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        recorded_date = None
                    if isinstance(recorded_date, str) and recorded_date:
                        effective_args += ["--date", recorded_date]
            command = [str(venv_py), *effective_args]
            result = _run(command, cwd=clone_dir, timeout=300)
            entry: dict[str, Any] = {
                "command": "python " + " ".join(effective_args),
                "exit": result.returncode,
                "ok": result.returncode == 0,
            }
            if result.returncode != 0:
                entry["tail"] = _tail(result.stdout + result.stderr)
            report["reproduce_scripts"][name] = entry

        for rel, fingerprint in before.items():
            after = _fingerprint(clone_dir / rel)
            report["artifacts"][rel] = {
                "committed": fingerprint,
                "regenerated": after,
                "match": fingerprint is not None and fingerprint == after,
            }

        print("[5/6] running gates ...")
        for name, script_args in GATES:
            result = _run([str(venv_py), *script_args], cwd=clone_dir, timeout=300)
            entry = {
                "command": "python " + " ".join(script_args),
                "exit": result.returncode,
                "ok": result.returncode == 0,
            }
            if result.returncode != 0:
                entry["tail"] = _tail(result.stdout + result.stderr)
            report["gates"][name] = entry

        print("[6/6] running tests ...")
        if args.quick:
            test_args = ["-m", "pytest", "-p", "no:zarr", *QUICK_TESTS]
            test_command = "python " + " ".join(test_args)
        else:
            test_args = ["-m", "pytest", "-p", "no:zarr"]
            test_command = "python " + " ".join(test_args)
        # Full mode runs the entire suite in one process; the heaviest
        # research modules take several minutes each, so allow up to 90 min.
        test_result = _run([str(venv_py), *test_args], cwd=clone_dir, timeout=5400)
        combined = test_result.stdout + test_result.stderr
        counts = {
            kind: int(match.group(1))
            for kind in ("passed", "failed", "skipped", "deselected")
            for match in [re.search(rf"(\d+) {kind}\b", combined)]
            if match
        }
        errors_match = re.search(r"(\d+) errors?\b", combined)
        if errors_match:
            counts["errors"] = int(errors_match.group(1))
        report["tests"] = {
            "command": test_command,
            "exit": test_result.returncode,
            "counts": counts,
        }
        if test_result.returncode != 0:
            report["tests"]["tail"] = _tail(combined)

        ok = (
            report["install"].get("ok", False)
            and report["install"].get("all_packages_hashed", False)
            and report["install"].get("versions_match_lock", False)
            and report["install"].get("pip_check_ok", False)
            and all(item["ok"] for item in report["reproduce_scripts"].values())
            and all(item["match"] for item in report["artifacts"].values())
            and all(item["ok"] for item in report["gates"].values())
            and test_result.returncode == 0
            and counts.get("failed", 0) == 0
            and counts.get("errors", 0) == 0
            and counts.get("passed", 0) > 0
        )
        report["status"] = "PASS" if ok else "FAIL"
        elapsed = time.monotonic() - started
        print(
            f"R8 {report['status']} (mode={report['mode']}, commit={commit[:12]}, "
            f"tests={counts.get('passed', 0)} passed, {elapsed:.1f}s)"
        )
        return (0 if ok else 1), report
    except SetupError as exc:
        report["error"] = str(exc)
        print(f"R8 SETUP FAILED: {exc}", file=sys.stderr)
        return 2, report
    finally:
        if args.keep_clone:
            print(f"kept temporary clone at {tmp_root}")
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)


def write_report(report: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo",
        default=str(ROOT),
        help="git repository URL or local path to clone fresh (default: this repository)",
    )
    parser.add_argument("--ref", default="HEAD", help="commit/branch/tag to check out (default: HEAD)")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python 3.12 executable used to create the fresh venv",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT),
        help=f"JSON report path (default: {DEFAULT_REPORT.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run the focused R8 test subset instead of the full suite (smoke mode)",
    )
    parser.add_argument("--keep-clone", action="store_true", help="keep the temporary clone/venv")
    args = parser.parse_args(argv)

    code, report = reproduce(args)
    report_path = write_report(report, Path(args.report).expanduser().resolve())
    print(f"report: {report_path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
