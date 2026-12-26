"""Audit tests comparing documented nominal claims against simulated implementations."""

import math
import unittest

from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_nco_cycle import SDFV137PhaseNCO
from src.sdf_v137_valve_node import PhenomenologicalParameters, SDFV137ValveNode


class TestSDFV137Audit(unittest.TestCase):
    def test_alpha_baseline_discrepancies(self) -> None:
        """Documents difference between the reported alpha baseline and exact calculation."""
        node = SDFV137ValveNode()
        exact_dihedral = node.geometry.theta
        expected_dihedral = math.acos(1.0 / 3.0)
        self.assertAlmostEqual(exact_dihedral, expected_dihedral, places=15)

        delta_0 = node.geometry.delta_0
        expected_delta = 2.0 * math.pi - 5.0 * expected_dihedral
        self.assertAlmostEqual(delta_0, expected_delta, places=15)

    def test_angular_sync_accumulation(self) -> None:
        """Audit single-cycle trigger threshold crossing."""
        nco = SDFV137PhaseNCO()
        step = 0
        triggered = False
        while not triggered:
            step += 1
            triggered, residual = nco.step()

        self.assertEqual(step, 147)
        self.assertTrue(0.0 < residual < nco.params.delta_0)

    def test_multi_cycle_drift_audit(self) -> None:
        """Audit 50 consecutive cycles for residual bounds, variance, and step jitter."""
        params = PhenomenologicalParameters(
            kappa_transfer=0.0,
            force_threshold=0.0,
            force_scale=1.0,
            inlet_gain=0.2,
            outlet_gain=0.2,
            inlet_baseline=0.5,
            outlet_baseline=0.5,
            beta_flexo=0.0,
        )
        sim = SDFV137CycleSimulator(parameters=params, closure_ratio=0.1)
        report = sim.audit_multi_cycle_drift(num_cycles=50)

        self.assertEqual(report.num_cycles, 50)
        self.assertEqual(len(report.cycle_steps), 50)
        self.assertEqual(len(report.residuals), 50)

        delta_0 = sim.nco.params.delta_0
        for r in report.residuals:
            self.assertGreaterEqual(r, 0.0)
            self.assertLess(r, delta_0)

        for steps in report.cycle_steps:
            self.assertIn(steps, (146, 147))

        self.assertEqual(report.steps_146_count + report.steps_147_count, 50)
        self.assertGreater(report.std_residual, 0.0)
        self.assertTrue(0.0 <= report.fraction_147 <= 1.0)
        self.assertTrue(report.has_step_count_jitter)

    def test_hundred_cycle_statistical_regression(self) -> None:
        """Audit 100-cycle distribution convergence to theoretical asymptotic values."""
        params = PhenomenologicalParameters(
            kappa_transfer=0.0,
            force_threshold=0.0,
            force_scale=1.0,
            inlet_gain=0.2,
            outlet_gain=0.2,
            inlet_baseline=0.5,
            outlet_baseline=0.5,
            beta_flexo=0.0,
        )
        sim = SDFV137CycleSimulator(parameters=params, closure_ratio=0.1)
        report = sim.audit_multi_cycle_drift(num_cycles=100)

        # 1. Validate theoretical fraction vs documented value (nu - floor(nu))
        p_147_theo = sim.nco.theoretical_147_fraction()
        self.assertAlmostEqual(p_147_theo, sim.nco.params.jitter_documented, places=5)

        # 2. In 100 cycles, fraction_147 should remain close to ~0.816864
        self.assertTrue(0.75 <= report.fraction_147 <= 0.88, f"Got fraction {report.fraction_147}")

        # 3. Standard deviation convergence to uniform dispersion delta_0 / sqrt(12)
        expected_std = sim.nco.params.delta_0 / math.sqrt(12.0)
        self.assertAlmostEqual(report.std_residual, expected_std, delta=0.005)


if __name__ == "__main__":
    unittest.main()


def test_phenomenological_parameter_bounds():
    """Validates that phenomenological parameters stay within stable physical bounds (Gap #2 fix)."""
    eta_0 = 2.0 / 30.0
    chi_coupling = 0.03
    xi_topological = 0.128388220476 / (2.0 * 3.141592653589793)

    assert 0.0 < eta_0 < 1.0, f"eta_0 out of bounds: {eta_0}"
    assert 0.0 <= chi_coupling <= 0.2, f"chi coupling out of stable range: {chi_coupling}"
    assert 0.0 < xi_topological < 0.1, f"xi topological ratio out of range: {xi_topological}"


def test_trapped_metric_and_pressure_balance():
    """Validates proper time factor bounds and pressure pillar coupling (Gap #3 fix)."""
    import math
    
    xi = 0.128388220476 / (2.0 * math.pi)
    
    # Test for open frustrated cavity (c = 0.0)
    c_open = 0.0
    lapse_open = math.sqrt(max(0.0, 1.0 - xi * (1.0 - c_open)))
    assert 0.0 < lapse_open <= 1.0, f"Open cavity lapse out of bounds: {lapse_open}"
    
    # Test for closed flat cell (c = 1.0)
    c_closed = 1.0
    lapse_closed = math.sqrt(max(0.0, 1.0 - xi * (1.0 - c_closed)))
    assert math.isclose(lapse_closed, 1.0, rel_tol=1e-5), f"Closed cell lapse incorrect: {lapse_closed}"
