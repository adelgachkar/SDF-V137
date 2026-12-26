"""Tests for the documentation shrink guard.

The guard exists because two documents in ``HEAD`` lost their content silently on
2026-12-11 (178 lines -> 15, and a full provenance table -> 9 lines with a raw
``ESC`` byte).  Nothing compared a document to what it had been, so these tests
pin the three behaviours that would have caught it:

* a truncated document is an error, not a change;
* regenerating the baseline cannot launder a truncation;
* an unregistered or deleted document is an error.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import doc_manifest


class TestDocManifest(unittest.TestCase):
    def test_project_documents_are_intact(self) -> None:
        report = doc_manifest.check(ROOT)
        self.assertTrue(report.ok, "\n".join(report.errors))

    def test_every_document_is_registered(self) -> None:
        documents = doc_manifest.load(ROOT)
        on_disk = doc_manifest.snapshot(ROOT)
        self.assertEqual(set(documents), set(on_disk))

    def test_truncated_document_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            doc = root / "docs" / "note.md"
            doc.write_text("# note\n\n" + "\n".join(f"line {i}" for i in range(60)), encoding="utf-8")

            self.assertTrue(doc_manifest.update(root).ok)
            self.assertTrue(doc_manifest.check(root).ok)

            kept = doc.read_text(encoding="utf-8").splitlines()[:3]
            doc.write_text("\n".join(kept) + "\n", encoding="utf-8")
            report = doc_manifest.check(root)

        self.assertFalse(report.ok)
        joined = "\n".join(report.errors)
        self.assertIn("shrank", joined)
        self.assertIn("lines", joined)

    def test_update_refuses_to_launder_a_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            doc = root / "docs" / "note.md"
            doc.write_text("# note\n" + "\n".join(f"line {i}" for i in range(40)), encoding="utf-8")
            self.assertTrue(doc_manifest.update(root).ok)

            doc.write_text("# note\n", encoding="utf-8")
            refused = doc_manifest.update(root)

            self.assertFalse(refused.ok)
            self.assertIn("--accept-shrink", "\n".join(refused.errors))
            baseline = doc_manifest.load(root)["docs/note.md"]
            self.assertEqual(baseline["min_lines"], 41)

            acknowledged = doc_manifest.update(root, accept_shrink=True)
            self.assertTrue(acknowledged.ok)
            refreshed = doc_manifest.load(root)["docs/note.md"]
            self.assertEqual(refreshed["min_lines"], 1)

    def test_deleting_a_document_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            doc = root / "docs" / "note.md"
            doc.write_text("# note\nbody\n", encoding="utf-8")
            self.assertTrue(doc_manifest.update(root).ok)

            doc.unlink()
            report = doc_manifest.check(root)

        self.assertFalse(report.ok)
        self.assertIn("missing", "\n".join(report.errors))

    def test_unregistered_document_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs" / "known.md").write_text("# known\n", encoding="utf-8")
            self.assertTrue(doc_manifest.update(root).ok)

            (root / "docs" / "dropped_in.md").write_text("# new\n", encoding="utf-8")
            report = doc_manifest.check(root)

        self.assertFalse(report.ok)
        self.assertIn("not registered", "\n".join(report.errors))

    def test_growing_a_document_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            doc = root / "docs" / "note.md"
            doc.write_text("# note\nbody\n", encoding="utf-8")
            self.assertTrue(doc_manifest.update(root).ok)

            doc.write_text("# note\nbody\n\nmore text\n", encoding="utf-8")
            report = doc_manifest.check(root)

        self.assertTrue(report.ok, "\n".join(report.errors))
        self.assertEqual(report.changed, ["docs/note.md"])

    def test_cli_exit_codes(self) -> None:
        script = ROOT / "scripts" / "doc_manifest.py"
        clean = subprocess.run(
            [sys.executable, str(script)],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(clean.returncode, 0, clean.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            doc = root / "docs" / "note.md"
            doc.write_text("# note\n" + "body\n" * 20, encoding="utf-8")
            updated = subprocess.run(
                [sys.executable, str(script), "--root", tmp, "--update"],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(updated.returncode, 0, updated.stderr)

            doc.write_text("# note\n", encoding="utf-8")
            dirty = subprocess.run(
                [sys.executable, str(script), "--root", tmp],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )

        self.assertEqual(dirty.returncode, 1, dirty.stdout)
        self.assertIn("shrank", dirty.stderr)

    def test_manifest_file_is_valid_json(self) -> None:
        payload = json.loads((ROOT / "docs" / "doc_manifest.json").read_text(encoding="utf-8"))
        self.assertIn("documents", payload)
        for entry in payload["documents"].values():
            self.assertLessEqual(entry["min_bytes"], entry["bytes"])
            self.assertLessEqual(entry["min_lines"], entry["lines"])
            self.assertEqual(len(entry["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
