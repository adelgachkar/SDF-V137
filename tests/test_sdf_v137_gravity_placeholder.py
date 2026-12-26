"""Lock tests for the gravity-placeholder audit (GRAVITY-PLACEHOLDER)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gravity_placeholder_audit as audit  # noqa: E402

RESULTS_JSON = ROOT / "results" / "gravity_placeholder_audit.json"


class TestGravityPlaceholderAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = audit.evaluate()

    def test_verdict_is_placeholder_only(self) -> None:
        self.assertEqual(self.report["status"], "PLACEHOLDER_ONLY")
        self.assertTrue(self.report["placeholder_possible"])
        self.assertFalse(self.report["internal_gravity_mechanism_supported"])

    def test_lapse_is_kinematic_not_mass_sourced(self) -> None:
        lapse = self.report["candidates"]["trapped_metric_lapse"]
        self.assertFalse(lapse["sourced_by_mass"])
        self.assertFalse(lapse["has_newtonian_field"])
        self.assertAlmostEqual(lapse["lapse_nominal_closure_0"], 0.9897304582948422, places=12)
        self.assertAlmostEqual(lapse["lapse_closed_closure_1"], 1.0, places=15)

    def test_spectral_proxy_is_not_sourced_by_the_simulation(self) -> None:
        proxy = self.report["candidates"]["spectral_g00_proxy"]
        self.assertTrue(proxy["hardcoded_mass_positive"])
        self.assertFalse(proxy["mass_read_from_trapped_mass_simulation"])
        self.assertFalse(proxy["g_00_fed_back_into_dynamics"])
        self.assertFalse(proxy["sign_matches_simulated_mass"])
        self.assertAlmostEqual(proxy["mass_ratio_hardcoded_over_simulated"], 10.6039, places=3)
        self.assertGreater(proxy["phi_grav_from_hardcoded_mass"], 0.0)
        self.assertLess(proxy["phi_grav_from_simulated_mass"], 0.0)
        self.assertTrue(self.report["trapped_mass_simulation"]["all_masses_negative"])

    def test_affine_background_is_supplied_not_emergent(self) -> None:
        affine = self.report["candidates"]["affine_gravity_wrench"]
        self.assertTrue(affine["supplied_background"])
        self.assertFalse(affine["emergent"])
        self.assertTrue(affine["uniform_torque_zero_about_com"])
        checks = self.report["candidate_checks"]
        self.assertFalse(checks["has_poisson_or_einstein_field_equation"])
        self.assertFalse(checks["lapse_uses_newton_constant"])

    def test_recorded_artifact_matches_evaluated_report(self) -> None:
        recorded = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self.assertEqual(recorded, self.report)

    def test_script_exit_code_is_zero(self) -> None:
        self.assertEqual(audit.main([]), 0)


if __name__ == "__main__":
    unittest.main()
