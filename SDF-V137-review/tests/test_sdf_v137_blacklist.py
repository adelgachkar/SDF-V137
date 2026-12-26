"""Tests for the mechanical blacklist gate."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import blacklist_check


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

    def test_gate_scans_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            banned_number = "0." + "12831853"
            (docs / "note.md").write_text(
                f"the deficit is {banned_number} rad\n",
                encoding="utf-8",
            )
            hits = blacklist_check.scan(Path(tmp))

        self.assertEqual([hit.rule for hit in hits], ["BL-01"])
        self.assertEqual(hits[0].path, "docs/note.md")

    def test_markdown_waiver_is_per_line_and_per_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            banned_number = "0." + "12831853"
            waived = f"erratum: {banned_number} was wrong <!-- blacklist: allow BL-01 -->\n"
            unrelated = f"a different rule on the same line: {banned_number}\n"
            (docs / "waived.md").write_text(waived, encoding="utf-8")
            (docs / "unwaived.md").write_text(unrelated, encoding="utf-8")

            hits = blacklist_check.scan(Path(tmp))

        self.assertEqual([hit.path for hit in hits], ["docs/unwaived.md"])

    def test_waiver_does_not_disable_other_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            banned_path = "/" + "mnt" + "/" + "data"
            text = f"old output lived in {banned_path} <!-- blacklist: allow BL-01 -->\n"
            (docs / "mixed.md").write_text(text, encoding="utf-8")

            hits = blacklist_check.scan(Path(tmp))

        self.assertEqual([hit.rule for hit in hits], ["BL-05"])

    def test_code_only_scan_skips_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            banned_number = "0." + "12831853"
            (docs / "note.md").write_text(banned_number + "\n", encoding="utf-8")

            self.assertEqual(
                [hit.rule for hit in blacklist_check.scan(Path(tmp))], ["BL-01"]
            )
            self.assertEqual(blacklist_check.scan(Path(tmp), include_docs=False), [])

    def test_cli_exit_codes(self) -> None:
        script = ROOT / "scripts" / "blacklist_check.py"

        clean = subprocess.run(
            [sys.executable, str(script)],
            check=False,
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
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )

        self.assertEqual(dirty.returncode, 1, dirty.stdout)
        self.assertIn("BL-01", dirty.stderr)


if __name__ == "__main__":
    unittest.main()
