"""Tests for the mechanical blacklist gate.

Two things must hold: the project tree is clean, and the gate really fails when
a banned pattern appears (a green gate that cannot go red is worthless).
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import blacklist_check  # noqa: E402


class TestBlacklistGate(unittest.TestCase):
    def test_project_tree_is_clean(self) -> None:
        hits = blacklist_check.scan(ROOT)
        self.assertEqual(
            hits,
            [],
            "\n".join(f"{h.rule} {h.path}:{h.line} {h.text}" for h in hits),
        )

    def test_gate_detects_a_planted_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bad_module.py"
            # The banned text is the payload under test, not a real path.
            target.write_text("PATH = '/mnt/data/out.png'\n", encoding="utf-8")  # blacklist: allow BL-05
            hits = blacklist_check.scan(Path(tmp))
        self.assertEqual([h.rule for h in hits], ["BL-05"])

    def test_gate_detects_a_silent_clamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bad_module.py"
            target.write_text("k = min(params.kappa, 0.05)\n", encoding="utf-8")  # blacklist: allow BL-09
            hits = blacklist_check.scan(Path(tmp))
        self.assertEqual([h.rule for h in hits], ["BL-09"])

    def test_cli_exit_codes(self) -> None:
        clean = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "blacklist_check.py")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(clean.returncode, 0, clean.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "bad.py").write_text("x = 0.12831853\n", encoding="utf-8")  # blacklist: allow BL-01
            dirty = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "blacklist_check.py"),
                    "--root",
                    tmp,
                ],
                capture_output=True,
                text=True,
            )
        self.assertEqual(dirty.returncode, 1)
        self.assertIn("BL-01", dirty.stderr)


if __name__ == "__main__":
    unittest.main()
