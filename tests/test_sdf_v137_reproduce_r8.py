"""Tests for R8: locked environment and full reproduction entry points."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import doc_manifest  # noqa: E402
import reproduce_r8 as r8  # noqa: E402

LOCK = ROOT / "requirements.lock.txt"
RESULTS_JSON = ROOT / "results" / "reproduction_r8.json"


class TestLockedEnvironment(unittest.TestCase):
    def test_lock_file_is_pinned_and_hashed(self) -> None:
        self.assertTrue(LOCK.is_file())
        pins = r8.load_lock_pins(LOCK)
        self.assertGreaterEqual(len(pins), 17)
        self.assertTrue(r8.lock_has_every_package_hashed(LOCK))
        text = LOCK.read_text(encoding="utf-8")
        for forbidden in ("zarr", "pandas", "numcodecs"):
            self.assertNotIn(forbidden, text.lower())

    def test_direct_dependencies_are_present(self) -> None:
        pins = r8.load_lock_pins(LOCK)
        for name in ("numpy", "scipy", "pytest", "matplotlib"):
            self.assertIn(name, pins)
        self.assertEqual(pins["numpy"]["version"], "1.26.4")
        self.assertEqual(pins["pytest"]["version"], "9.2.0")

    def test_no_duplicate_package_pins(self) -> None:
        names = [
            line.split("==", 1)[0].lower()
            for line in LOCK.read_text(encoding="utf-8").splitlines()
            if "==" in line and not line.lstrip().startswith("#")
        ]
        self.assertEqual(len(names), len(set(names)))

    def test_hashes_are_sha256_hex(self) -> None:
        import re

        hashes = re.findall(r"--hash=sha256:([0-9a-f]+)", LOCK.read_text(encoding="utf-8"))
        self.assertGreater(len(hashes), 100)
        for value in hashes:
            self.assertEqual(len(value), 64)

    def test_lock_mentions_require_hashes_install(self) -> None:
        text = LOCK.read_text(encoding="utf-8")
        self.assertIn("--require-hashes", text)
        self.assertIn("Python 3.12", text)


class TestReproductionScript(unittest.TestCase):
    def test_quick_test_targets_exist(self) -> None:
        for rel in r8.QUICK_TESTS:
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_reproduce_scripts_and_gates_exist(self) -> None:
        for _, script_args, assets in r8.REPRO_SCRIPTS:
            self.assertTrue((ROOT / script_args[0]).is_file(), script_args[0])
            for asset in assets:
                self.assertTrue((ROOT / asset).is_file(), asset)
        for _, script_args in r8.GATES:
            self.assertTrue((ROOT / script_args[0]).is_file(), script_args[0])

    def test_shell_entrypoint_exists(self) -> None:
        wrapper = ROOT / "scripts" / "reproduce.sh"
        self.assertTrue(wrapper.is_file())
        self.assertIn("reproduce_r8.py", wrapper.read_text(encoding="utf-8"))

    def test_help_exits_zero(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "reproduce_r8.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--require-hashes", (ROOT / "scripts" / "reproduce_r8.py").read_text(encoding="utf-8"))


class TestLineEndingNormalizedFingerprints(unittest.TestCase):
    def test_doc_manifest_measure_is_crlf_independent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "b").mkdir()
            lf = root / "a" / "note.md"
            crlf = root / "b" / "note.md"
            text = "# title\n\n" + "body line\n" * 20
            lf.write_bytes(text.encode("utf-8"))
            crlf.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
            self.assertEqual(doc_manifest.measure(lf), doc_manifest.measure(crlf))

    def test_json_fingerprint_ignores_key_order_and_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.json"
            second = root / "b.json"
            first.write_text('{"b": 1, "a": [2, 3]}\n', encoding="utf-8")
            second.write_bytes(b'{\r\n  "a": [2, 3],\r\n  "b": 1\r\n}\r\n')
            self.assertEqual(r8._fingerprint(first), r8._fingerprint(second))
            self.assertNotEqual(r8._fingerprint(first), r8._fingerprint(root / "missing.json"))

    def test_installed_versions_cover_the_lock(self) -> None:
        pins = r8.load_lock_pins(LOCK)
        # The current development environment is the source the lock was
        # resolved from; every locked pin must be importable at that version.
        for key, entry in pins.items():
            try:
                installed = metadata.version(entry["name"])
            except metadata.PackageNotFoundError:
                self.fail(f"{entry['name']} is not installed in the test environment")
            self.assertEqual(installed, entry["version"], key)



class TestRecordedR8Artifact(unittest.TestCase):
    """The recorded R8 report must be a self-consistent, reproducible artifact."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.report = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    def test_artifact_exists_and_is_identified(self) -> None:
        self.assertTrue(RESULTS_JSON.is_file())
        self.assertEqual(self.report["step"], "R8")
        self.assertIn(self.report["mode"], ("quick", "full"))
        self.assertIn(self.report["status"], ("PASS", "FAIL"))
        self.assertRegex(self.report["commit"], r"^[0-9a-f]{40}$")
        self.assertIs(self.report["source_dirty"], False)

    def test_lock_identity_matches_committed_lock(self) -> None:
        pins = r8.load_lock_pins(LOCK)
        self.assertEqual(self.report["lock_packages"], len(pins))
        self.assertEqual(
            self.report["lock_sha256"], hashlib.sha256(LOCK.read_bytes()).hexdigest()
        )

    def test_install_versions_match_lock(self) -> None:
        install = self.report["install"]
        self.assertTrue(install["all_packages_hashed"])
        self.assertTrue(install["versions_match_lock"])
        self.assertEqual(install["mismatches"], {})
        self.assertTrue(install["pip_check_ok"])
        pins = r8.load_lock_pins(LOCK)
        for key, entry in pins.items():
            self.assertEqual(install["installed"][entry["name"]], entry["version"], key)

    def test_scripts_artifacts_and_gates_all_passed(self) -> None:
        self.assertTrue(self.report["reproduce_scripts"])
        self.assertTrue(all(e["ok"] for e in self.report["reproduce_scripts"].values()))
        self.assertTrue(self.report["artifacts"])
        for rel, entry in self.report["artifacts"].items():
            self.assertTrue(entry["match"], rel)
            self.assertIsNotNone(entry["committed"], rel)
        self.assertEqual(
            set(self.report["gates"]),
            {name for name, _ in r8.GATES},
        )
        self.assertTrue(all(e["ok"] for e in self.report["gates"].values()))

    def test_status_agrees_with_recorded_checks(self) -> None:
        tests = self.report["tests"]
        counts = tests["counts"]
        ok = (
            self.report["install"]["ok"]
            and self.report["install"]["all_packages_hashed"]
            and self.report["install"]["versions_match_lock"]
            and self.report["install"]["pip_check_ok"]
            and all(e["ok"] for e in self.report["reproduce_scripts"].values())
            and all(e["match"] for e in self.report["artifacts"].values())
            and all(e["ok"] for e in self.report["gates"].values())
            and tests["exit"] == 0
            and counts.get("failed", 0) == 0
            and counts.get("errors", 0) == 0
            and counts.get("passed", 0) > 0
        )
        self.assertEqual(self.report["status"], "PASS" if ok else "FAIL")
        self.assertEqual(self.report["status"], "PASS")
        if self.report["mode"] == "quick":
            self.assertGreaterEqual(counts["passed"], len(r8.QUICK_TESTS))
        else:
            self.assertEqual(tests["command"], "python -m pytest -p no:zarr")


if __name__ == "__main__":
    unittest.main()
