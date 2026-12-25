import math
import unittest

from capacitive_mechanical_bridge import (
    PhysicsInputError, calculate_capacitance, calculate_electrostatic_energy,
    calculate_mechanical_response, calculate_mechanical_energy_fixture,
    calculate_mechanical_state_energy, calculate_energy_components,
    verify_current_distribution_invariance, EPSILON_0,
)


class TestCapacitiveMechanicalBridge(unittest.TestCase):
    def test_zero_voltage_gives_zero_energy(self):
        self.assertEqual(calculate_electrostatic_energy(2.3e-15, 0.0), 0.0)

    def test_distance_increase_reduces_capacitance(self):
        c1 = calculate_capacitance(1e-6, 1e-6, 1.0)
        c2 = calculate_capacitance(1e-6, 1e-5, 1.0)
        self.assertLess(c2, c1)
        self.assertAlmostEqual(c1, EPSILON_0)

    def test_dummy_capacitance_sanity_fixture_only(self):
        # C=2.3e-15 F is an explicitly synthetic software fixture, not repository physics.
        self.assertEqual(calculate_electrostatic_energy(2.3e-15, 0), 0.0)

    def test_zero_and_small_delay(self):
        self.assertEqual(calculate_mechanical_response(0.0, 5.0, 0.0), 5.0)  # x(0+)
        self.assertAlmostEqual(calculate_mechanical_response(1e-9, 5.0, 1e-12), 5.0)
        self.assertEqual(calculate_mechanical_response(0.0, 5.0, 1.0), 0.0)

    def test_large_tau_is_slow(self):
        value = calculate_mechanical_response(1.0, 10.0, 100.0)
        self.assertAlmostEqual(value, 10.0 * (1.0 - math.exp(-0.01)))
        self.assertLess(value, 0.11)

    def test_conservative_mechanical_energy_under_state_change_without_work(self):
        # Undamped oscillator fixture: two distinct states have equal total energy;
        # potential energy alone is stored energy and need not stay constant.
        k, mass, amplitude = 100.0, 2.0, 0.3
        at_turning_point = calculate_mechanical_state_energy(k, amplitude, mass, 0.0)
        at_equilibrium = calculate_mechanical_state_energy(
            k, 0.0, mass, math.sqrt(k / mass) * amplitude
        )
        self.assertAlmostEqual(at_turning_point, at_equilibrium)
        self.assertNotEqual(calculate_mechanical_energy_fixture(k, amplitude),
                            calculate_mechanical_energy_fixture(k, 0.0))

    def test_energy_components_remain_separate(self):
        parts = calculate_energy_components(2.3e-15, 2.0, 100.0, 0.1)
        self.assertEqual(set(parts), {"electrostatic_j", "mechanical_spring_j"})
        self.assertAlmostEqual(parts["electrostatic_j"], 0.5 * 2.3e-15 * 4)
        self.assertAlmostEqual(parts["mechanical_spring_j"], 0.5)
        self.assertNotIn("total", parts)

    def test_formal_current_sum_zero_for_n_8_16_32(self):
        for n in (8, 16, 32):
            with self.subTest(n=n):
                currents = [1.0, -1.0] * (n // 2)
                self.assertTrue(verify_current_distribution_invariance(n, currents))
                self.assertTrue(verify_current_distribution_invariance(n, list(reversed(currents))))

    def test_invalid_negative_incomplete_and_nonfinite_inputs(self):
        bad_calls = [
            lambda: calculate_capacitance(-1, 1, 1),
            lambda: calculate_capacitance(1, 0, 1),
            lambda: calculate_capacitance(1, 1, -1),
            lambda: calculate_capacitance(None, 1, 1),
            lambda: calculate_electrostatic_energy(-1, 2),
            lambda: calculate_mechanical_response(-1, 1, 1),
            lambda: calculate_mechanical_response(1, 1, -1),
            lambda: calculate_mechanical_response(1, None, 1),
            lambda: calculate_mechanical_energy_fixture(-1, 1),
            lambda: calculate_mechanical_state_energy(1, 0, -1, 0),
            lambda: verify_current_distribution_invariance(8, [0.0] * 7),
            lambda: verify_current_distribution_invariance(7, []),
        ]
        for call in bad_calls:
            with self.subTest(call=call):
                with self.assertRaises(PhysicsInputError):
                    call()


if __name__ == "__main__":
    unittest.main()
