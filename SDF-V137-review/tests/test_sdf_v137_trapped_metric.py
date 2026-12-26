"""Regression tests for the four-pillar trapped-metric module.

These guard the two properties that broke the module before: the harmonic flux
pillar must be a pressure (correct units, so it scales like 1/L**4), and the
equilibrium solver must actually return a root instead of "no bracket".
"""

import math
import unittest

from sdf_v137_trapped_metric import (
    CAVITY_LENGTH,
    THRESHOLD_TURNS,
    casimir_pressure,
    equilibrium_gap,
    harmonic_flux_pressure,
    report,
    schwinger_pressure,
    thermal_drift_bound,
)
from src.sdf_v137_nco_cycle import NCOParameters, SDFV137PhaseNCO


class TestTrappedMetric(unittest.TestCase):
    def test_flux_pressure_is_a_pressure(self) -> None:
        pressure = harmonic_flux_pressure()
        self.assertTrue(math.isfinite(pressure))
        self.assertGreater(pressure, 0.0)
        # Sanity band: a fermionic-scale cavity cannot sit outside this range.
        self.assertTrue(1e20 < pressure < 1e50, pressure)

    def test_flux_pressure_scales_like_inverse_length_fourth(self) -> None:
        base = harmonic_flux_pressure(cavity_length=CAVITY_LENGTH)
        doubled = harmonic_flux_pressure(cavity_length=2.0 * CAVITY_LENGTH)
        self.assertAlmostEqual(doubled / base, 1.0 / 16.0, places=12)

    def test_flux_pressure_rejects_degenerate_cavity(self) -> None:
        with self.assertRaises(ValueError):
            harmonic_flux_pressure(cavity_length=0.0)

    def test_equilibrium_gap_is_a_root_not_a_bracket_edge(self) -> None:
        gap = equilibrium_gap()
        self.assertTrue(math.isfinite(gap))
        self.assertTrue(1e-20 < gap < 1e-3, gap)
        # P_net must actually vanish at the returned gap, not merely sit inside
        # the initial bracket (the pre-repair solver terminated at 1e-3).
        target = schwinger_pressure() + harmonic_flux_pressure()
        residual = abs(casimir_pressure(gap) + target) / target
        self.assertLess(residual, 1e-9, residual)
        self.assertLess(gap, 1e-6)

    def test_thermal_drift_bound_is_defined(self) -> None:
        # Regression (2026-12-11): K_BOLTZMANN was written on the MU_0 comment
        # line, so the whole constant was commented out and this call raised
        # NameError while the rest of the suite stayed green.  Any public
        # function that is never called is untested by construction.
        sigma = thermal_drift_bound()
        self.assertTrue(math.isfinite(sigma))
        self.assertGreater(sigma, 0.0)

    def test_report_runs(self) -> None:
        data = report()
        self.assertGreater(data["equilibrium_gap_m"], 0.0)
        self.assertGreater(data["pillars_at_100pm"].expansion, 0.0)

    def test_three_turn_premise_is_shared_not_duplicated(self) -> None:
        params = NCOParameters()
        self.assertAlmostEqual(
            params.trigger_phase, 2.0 * math.pi * params.threshold_turns, places=12
        )
        self.assertAlmostEqual(
            params.trigger_phase, 2.0 * math.pi * THRESHOLD_TURNS, places=12
        )

    def test_threshold_turns_actually_drives_the_trigger(self) -> None:
        for turns in (1.0, 2.0, 3.0, 5.0):
            nco = SDFV137PhaseNCO(params=NCOParameters(threshold_turns=turns))
            steps, _ = nco.run_until_trigger()
            expected = math.ceil(2.0 * math.pi * turns / nco.params.delta_0)
            self.assertEqual(steps, expected, (turns, steps, expected))

    def test_zero_turns_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            NCOParameters(threshold_turns=0.0)


if __name__ == "__main__":
    unittest.main()
