"""Tests for SDF-V137 NCO Phase Accumulator and Peristaltic Trigger."""

import math
import unittest

from src.sdf_v137_nco_cycle import NCOParameters, SDFV137PhaseNCO


class TestSDFV137NCOCycle(unittest.TestCase):
    def setUp(self) -> None:
        self.nco = SDFV137PhaseNCO()

    def test_documented_phi_bare_bounds(self) -> None:
        # Exact arithmetic 6*pi / delta_0 matches the documented phi_bare (~146.816864)
        exact_ratio = (6.0 * math.pi) / self.nco.params.delta_0
        self.assertAlmostEqual(exact_ratio, 146.816864, places=5)
        self.assertAlmostEqual(self.nco.params.phi_bare_documented, 146.816864, places=6)
        self.assertEqual(math.floor(self.nco.params.phi_bare_documented), 146)

    def test_nco_trigger_cycle_count(self) -> None:
        steps, residual = self.nco.run_until_trigger()
        # Crossing 6*pi requires exactly 147 discrete integer steps
        self.assertEqual(steps, 147)
        self.assertEqual(self.nco.cycle_count, 1)
        # Accumulated phase resets with residual
        self.assertTrue(0.0 < residual < self.nco.params.delta_0)

    def test_peristaltic_flux_bounds(self) -> None:
        # Zero contraction gives zero flux
        flux_zero = SDFV137PhaseNCO.calculate_peristaltic_flux(r0=1.0, vp=1.0, epsilon_p=0.0)
        self.assertEqual(flux_zero, 0.0)

        # Standard non-zero valid flux calculation
        flux = SDFV137PhaseNCO.calculate_peristaltic_flux(r0=1.0, vp=1.0, epsilon_p=0.1)
        self.assertTrue(flux > 0.0)

        # Singular input edge-case validation
        with self.assertRaises(ValueError):
            SDFV137PhaseNCO.calculate_peristaltic_flux(r0=1.0, vp=1.0, epsilon_p=1.0)


if __name__ == "__main__":
    unittest.main()
