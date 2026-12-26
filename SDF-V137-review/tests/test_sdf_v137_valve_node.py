"""Standard unit tests for SDF-V137 valve node using Python standard library (unittest).

Tests geometry, sign conventions, input validations, and model hypotheses.
"""

import math
import unittest
from src.sdf_v137_valve_node import (
    Geometry,
    PhenomenologicalParameters,
    SDFV137ValveNode,
)


class TestGeometry(unittest.TestCase):
    def test_tetrahedral_dihedral_angle(self):
        geom = Geometry()
        expected_theta = math.acos(1.0 / 3.0)
        self.assertAlmostEqual(geom.theta, expected_theta, places=12)
        self.assertAlmostEqual(geom.theta, 1.2309594173407747, places=10)

    def test_initial_angular_gap(self):
        geom = Geometry()
        expected_delta_0 = 2.0 * math.pi - 5.0 * math.acos(1.0 / 3.0)
        self.assertAlmostEqual(geom.delta_0, expected_delta_0, places=12)
        self.assertAlmostEqual(geom.delta_0, 0.128388220476, places=10)

    def test_geometric_sensitivity(self):
        geom = Geometry()
        expected_xi = geom.delta_0 / (2.0 * math.pi)
        self.assertAlmostEqual(geom.xi, expected_xi, places=12)
        self.assertAlmostEqual(geom.xi, 0.020433619923, places=10)


class TestSDFV137ValveNode(unittest.TestCase):
    def setUp(self):
        self.node = SDFV137ValveNode()

    def test_closure_parameter(self):
        delta_0 = self.node.geometry.delta_0
        # When delta_eff < delta_0 (gap closing), c > 0
        c_closed = self.node.closure_parameter(delta_0 * 0.8)
        self.assertGreater(c_closed, 0.0)
        self.assertAlmostEqual(c_closed, 0.2, places=12)

        # When delta_eff = delta_0, c = 0
        c_nominal = self.node.closure_parameter(delta_0)
        self.assertAlmostEqual(c_nominal, 0.0, places=12)

        # When delta_eff > delta_0 (gap opening), c < 0
        c_open = self.node.closure_parameter(delta_0 * 1.1)
        self.assertLess(c_open, 0.0)

    def test_effective_leakage_sign_convention(self):
        # Closure (c > 0) must reduce effective leakage below baseline eta_0
        eta_0 = 2.0 / 30.0
        c_closed = 0.5
        eta_eff = self.node.effective_leakage(c_closed, eta_0)
        self.assertLess(eta_eff, eta_0)

        # Check explicit math: eta_eff = eta_0 * (1 - xi * c)
        expected_eta_eff = eta_0 * (1.0 - self.node.geometry.xi * c_closed)
        self.assertAlmostEqual(eta_eff, expected_eta_eff, places=12)

    def test_forward_drive_hypothesis(self):
        params = PhenomenologicalParameters(
            kappa_transfer=0.5,
            force_threshold=1.0,
            force_scale=2.0,
            inlet_gain=0.3,
            outlet_gain=0.3,
            inlet_baseline=0.5,
            outlet_baseline=0.5,
            beta_flexo=0.1,
        )
        drive = self.node.forward_drive(2.0, 1.0, params)
        self.assertAlmostEqual(drive, 2.0 + 0.5 * 1.0, places=12)

    def test_candidate_valve_response_anti_correlation(self):
        params = PhenomenologicalParameters(
            kappa_transfer=0.5,
            force_threshold=0.0,
            force_scale=1.0,
            inlet_gain=0.4,
            outlet_gain=0.4,
            inlet_baseline=0.5,
            outlet_baseline=0.5,
            beta_flexo=0.1,
        )
        g_in, g_out = self.node.candidate_valve_response(1.0, params)
        # Higher drive opens inlet and closes outlet
        self.assertGreater(g_in, 0.5)
        self.assertLess(g_out, 0.5)

    def test_flexoelectric_impedance_facilitating(self):
        g = 0.5
        strain_grad = 2.0
        beta = 0.1
        # Facilitating: lower impedance, higher effective conductance
        z_eff = self.node.candidate_flexoelectric_impedance(
            g, strain_grad, beta, facilitating=True
        )
        expected_g_eff = g * (1.0 + beta * strain_grad)
        self.assertAlmostEqual(z_eff, 1.0 / expected_g_eff, places=12)

    def test_invalid_input_validations(self):
        with self.assertRaises(ValueError):
            self.node.closure_parameter(float("nan"))
        with self.assertRaises(ValueError):
            self.node.effective_leakage(0.1, eta_0=-0.05)


if __name__ == "__main__":
    unittest.main()
