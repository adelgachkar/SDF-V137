"""Tests for the mechanical blacklist gate."""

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
            "\n".join(
                f"{hit.rule} {hit.path}:{hit.line} {hit.text}"
                for hit in hits
            ),
        )

    def test_gate_detects_a_planted_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bad_module.py"
            banned_path = "/" + "mnt" + "/" + "data"
            target.write_text(
                "PATH = '" + banned_path + "/out.png'\n",
                encoding="utf-8",
            )
            hits = blacklist_check.scan(Path(tmp))

        self.assertEqual([hit.rule for hit in hits], ["BL-05"])

    def test_gate_detects_a_silent_clamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bad_module.py"
            banned_clamp = "min(" + "params.kappa" + ", 0.05)"
            target.write_text(
                "k = " + banned_clamp + "\n",
                encoding="utf-8",
            )
            hits = blacklist_check.scan(Path(tmp))

        self.assertEqual([hit.rule for hit in hits], ["BL-09"])

    def test_cli_exit_codes(self) -> None:
        script = ROOT / "scripts" / "blacklist_check.py"

        clean = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(clean.returncode, 0, clean.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bad.py"
            banned_number = "0." + "12831853"
            target.write_text(
                "x = " + banned_number + "\n",
                encoding="utf-8",
            )

            dirty = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--root",
                    tmp,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )

        self.assertEqual(dirty.returncode, 1, dirty.stdout)
        self.assertIn("BL-01", dirty.stderr)


if __name__ == "__main__":
    unittest.main()
