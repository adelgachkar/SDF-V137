"""Lock tests for the R6 continuum-limit audit.

R6 asks whether the model reduces to known physics (Casimir/elasticity) in a
``delta_0 -> 0`` or ``N -> infinity`` limit.  These tests pin the recorded
outcome: the model has no such parameterized limit, and its formal delta_0 -> 0
behavior is not a known-physics limit.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import continuum_limit_r6 as r6  # noqa: E402
from src.sdf_v137_constants import DELTA_0, THETA_D, XI  # noqa: E402

RESULTS_JSON = ROOT / "results" / "continuum_limit_r6.json"


class TestGeometricTunability(unittest.TestCase):
    def test_delta0_has_no_integer_zero(self) -> None:
        geo = r6.geometric_tunability()
        self.assertFalse(geo["integer_zero_exists"])
        self.assertFalse(geo["zero_is_integer"])
        self.assertAlmostEqual(geo["zero_at_real_n"], 2.0 * math.pi / THETA_D, places=15)
        self.assertAlmostEqual(geo["zero_at_real_n"], 5.10429931212, places=9)
        self.assertEqual(geo["nearest_integer_n"], 5)
        self.assertEqual(geo["min_abs_integer_deficit_n"], 5)
        self.assertAlmostEqual(geo["min_abs_integer_deficit_rad"], DELTA_0, places=15)

    def test_only_n5_is_small_and_n6_overcloses(self) -> None:
        geo = r6.geometric_tunability()
        self.assertAlmostEqual(geo["n_5_delta_rad"], DELTA_0, places=15)
        self.assertGreater(geo["n_4_delta_rad"], geo["n_5_delta_rad"])
        self.assertLess(geo["n_6_delta_rad"], 0.0)

    def test_cluster_deficit_is_the_geometric_invariant(self) -> None:
        self.assertEqual(r6.cluster_deficit(5), DELTA_0)


class TestFormalDelta0Limit(unittest.TestCase):
    def setUp(self) -> None:
        self.formal = r6.formal_delta0_limit()
        self.points = self.formal["points"]

    def test_alpha_inverse_diverges_instead_of_approaching_a_constant(self) -> None:
        self.assertTrue(self.formal["alpha_inv_diverges_as_delta0_to_0"])
        base = self.points[0]["alpha_inv_model"]
        smallest = self.points[-1]["alpha_inv_model"]
        self.assertAlmostEqual(base, r6.structural_alpha_inverse(), places=12)
        self.assertAlmostEqual(smallest / base, 100.0, places=9)
        self.assertGreater(smallest / base, 99.9)

    def test_casimir_pillar_is_xi_times_standard_and_vanishes_relatively(self) -> None:
        self.assertTrue(self.formal["casimir_ratio_is_xi"])
        for point in self.points:
            self.assertAlmostEqual(
                point["casimir_model_over_standard"], point["xi"], places=15
            )
        self.assertAlmostEqual(
            self.formal["casimir_ratio_at_reference"], XI, places=15
        )
        self.assertAlmostEqual(
            self.formal["casimir_ratio_at_smallest"], XI / 100.0, places=15
        )

    def test_curvature_pillar_is_zero_or_diverges(self) -> None:
        self.assertTrue(self.formal["curvature_zero_when_delta_eff_equals_delta0"])
        self.assertTrue(self.formal["curvature_fixed_offset_diverges_as_delta0_to_0"])
        ratio = (
            self.formal["curvature_fixed_offset_Pa_smallest"]
            / self.formal["curvature_fixed_offset_Pa_reference"]
        )
        self.assertAlmostEqual(ratio, 100.0, places=8)

    def test_lapse_limit_is_trivial(self) -> None:
        self.assertAlmostEqual(self.formal["lapse_nominal_limit_as_delta0_to_0"], 1.0)
        self.assertAlmostEqual(
            self.formal["lapse_nominal_at_reference"], math.sqrt(1.0 - XI), places=15
        )


class TestSystemSizeAndElasticLink(unittest.TestCase):
    def test_core_has_no_system_size_or_spacing_parameter(self) -> None:
        matches = r6.scan_system_size_parameters()
        self.assertEqual(matches, [])

    def test_elastic_homogenizer_is_disconnected_from_delta0(self) -> None:
        elastic = r6.elastic_reference_link()
        self.assertTrue(elastic["exists"])
        self.assertTrue(elastic["has_homogenizer"])
        self.assertFalse(elastic["mentions_delta_0"])
        self.assertFalse(elastic["links_to_sdf_constants"])


class TestOutcomeLock(unittest.TestCase):
    def test_status_is_not_attained(self) -> None:
        report = r6.evaluate()
        self.assertEqual(report["status"], "NOT_ATTAINED")
        self.assertFalse(report["checks"]["core_has_system_size_or_spacing_parameter"])
        self.assertFalse(report["checks"]["elastic_reference_links_to_delta0"])

    def test_recorded_artifact_matches_evaluated_report(self) -> None:
        recorded = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self.assertEqual(recorded, r6.evaluate())

    def test_script_exit_code_is_zero(self) -> None:
        self.assertEqual(r6.main([]), 0)


if __name__ == "__main__":
    unittest.main()
