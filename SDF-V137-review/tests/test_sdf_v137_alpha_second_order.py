"""Lock test for PRED-001: the pre-registered second-order alpha^-1 evaluation.

These tests exist so neither the candidate formulae nor the arithmetic can drift
silently after the pre-registration hash was recorded.  They assert three things:

* the pre-registration document still hashes to what the results artifact says
  it did (so editing a formula after the fact is caught);
* the six evaluated numbers are the ones on record;
* the verdict is FAIL, and a test may not close the gap by relabelling a
  first-order term as second order.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_alpha_second_order as pred

RESULTS_JSON = ROOT / "results" / "alpha_second_order.json"

#: The evaluated values of PRED-001 §3 on the locked inputs (2026-12-11).
LOCKED_DELTAS = {
    "C1": 0.652519396,
    "C2": 0.028607068,
    "C3": 0.157953900,
    "C4": 0.094113481,
    "C5": 0.006357126,
    "C6": 0.311193025,
}

LOCKED_TAGS = {
    "C1": ("G", "H"),
    "C2": ("G",),
    "C3": ("G", "T"),
    "C4": ("G",),
    "C5": ("G", "H"),
    "C6": ("G", "T"),
}


class TestPreregistration(unittest.TestCase):
    def test_every_candidate_is_the_locked_value(self) -> None:
        found = pred.candidates(pred._inputs())
        self.assertEqual([c.id for c in found], list(LOCKED_DELTAS))
        for c in found:
            self.assertAlmostEqual(c.delta, LOCKED_DELTAS[c.id], places=9, msg=c.id)
            self.assertEqual(c.tags, LOCKED_TAGS[c.id], c.id)

    def test_preregistration_hash_matches_the_recorded_one(self) -> None:
        recorded = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))[
            "preregistration_sha256"
        ]
        actual = hashlib.sha256(pred.PREREG.read_bytes()).hexdigest()
        # A mismatch means PRED-001.md changed after the evaluation: rerun
        # ``python scripts/verify_alpha_second_order.py --write`` and justify it.
        self.assertEqual(actual, recorded)

    def test_no_candidate_passes(self) -> None:
        found = pred.candidates(pred._inputs())
        self.assertFalse([c.id for c in found if c.passes])

    def test_verdict_is_fail(self) -> None:
        report = pred.evaluate()
        self.assertEqual(report["verdict"], "FAIL")

    def test_error_budget_is_respected(self) -> None:
        # every candidate is off by far more than the pre-registered tolerance
        for c in pred.candidates(pred._inputs()):
            self.assertGreater(abs(c.residual), 100.0 * pred.PASS_TOLERANCE, c.id)


class TestNearMiss(unittest.TestCase):
    def test_c5_is_the_excluded_first_order_term(self) -> None:
        """C5 and the excluded (14/15)/phi_bare are the same algebraic number."""
        s = pred._inputs()
        ref = pred.near_miss_reference(s)
        c5 = next(c for c in pred.candidates(s) if c.id == "C5")
        self.assertAlmostEqual(c5.delta, ref["delta"], places=15)

    def test_near_miss_still_misses(self) -> None:
        ref = pred.near_miss_reference(pred._inputs())
        self.assertGreater(abs(ref["residual"]), pred.PASS_TOLERANCE)


class TestVerdictRule(unittest.TestCase):
    """The verdict function itself, independent of today's numbers."""

    def _candidate(self, delta: float, tags: tuple[str, ...]) -> pred.Candidate:
        return pred.Candidate("X", "synthetic", "n/a", delta, tags)

    def test_derived_hit_is_pass(self) -> None:
        tag, _ = pred.verdict([self._candidate(0.0069259, ("G",))])
        self.assertEqual(tag, "PASS (M4)")

    def test_tuned_hit_is_partial(self) -> None:
        tag, _ = pred.verdict([self._candidate(0.0069259, ("G", "T"))])
        self.assertEqual(tag, "PARTIAL")

    def test_miss_is_fail(self) -> None:
        tag, _ = pred.verdict([self._candidate(0.0063571, ("G",))])
        self.assertEqual(tag, "FAIL")

    def test_tolerance_boundary_is_inclusive(self) -> None:
        inside = pred.PREDICTED_GAP + 0.99 * pred.PASS_TOLERANCE
        outside = pred.PREDICTED_GAP + 1.01 * pred.PASS_TOLERANCE
        self.assertTrue(self._candidate(inside, ("G",)).passes)
        self.assertFalse(self._candidate(outside, ("G",)).passes)


class TestScript(unittest.TestCase):
    def test_exit_code_is_zero_for_a_completed_evaluation(self) -> None:
        self.assertEqual(pred.main([]), 0)


if __name__ == "__main__":
    unittest.main()
