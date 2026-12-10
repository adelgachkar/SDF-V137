"""Tests for SDF-V137 Closed-Loop Cycle Simulator."""

import math
import unittest

from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_valve_node import PhenomenologicalParameters


class TestSDFV137CycleSimulator(unittest.TestCase):
    def setUp(self) -> None:
        self.params = PhenomenologicalParameters(
            kappa_transfer=0.0,
            force_threshold=0.0,
            force_scale=1.0,
            inlet_gain=0.2,
            outlet_gain=0.2,
            inlet_baseline=0.5,
            outlet_baseline=0.5,
            beta_flexo=0.0,
        )
        self.simulator = SDFV137CycleSimulator(
            parameters=self.params,
            closure_ratio=0.25,
        )

    def test_cycle_terminates_at_147_steps(self) -> None:
        summary = self.simulator.run_cycle_until_trigger()

        self.assertEqual(summary.total_steps, 147)
        self.assertEqual(summary.cycle_count, 1)
        self.assertEqual(len(summary.records), 147)
        self.assertTrue(summary.records[-1].triggered)

        expected_residual = 147 * self.simulator.nco.params.delta_0 - self.simulator.nco.params.trigger_phase
        self.assertAlmostEqual(summary.final_residual_phase, expected_residual, places=12)
        self.assertAlmostEqual(
            summary.records[-1].unwrapped_phase,
            self.simulator.nco.params.trigger_phase + expected_residual,
            places=12,
        )
        self.assertAlmostEqual(
            self.simulator.nco.unwrapped_phase,
            expected_residual,
            places=12,
        )

    def test_leakage_uses_independent_closure_input(self) -> None:
        summary = self.simulator.run_cycle_until_trigger()
        expected_leakage = self.simulator.valve.effective_leakage(0.25, 2.0 / 30.0)

        self.assertAlmostEqual(summary.mean_effective_leakage, expected_leakage, places=12)
        self.assertAlmostEqual(summary.min_effective_leakage, expected_leakage, places=12)
        self.assertAlmostEqual(summary.max_effective_leakage, expected_leakage, places=12)
        self.assertLess(summary.mean_effective_leakage, 2.0 / 30.0)

    def test_drive_and_conductances_match_node_api(self) -> None:
        summary = self.simulator.run_cycle_until_trigger()
        first_record = summary.records[0]

        expected_phase = self.simulator.nco.params.delta_0
        expected_drive = math.sin(expected_phase)
        expected_g_in, expected_g_out = self.simulator.valve.candidate_valve_response(expected_drive, self.params)

        self.assertAlmostEqual(first_record.applied_drive, expected_drive, places=12)
        self.assertAlmostEqual(first_record.conductance_in, expected_g_in, places=12)
        self.assertAlmostEqual(first_record.conductance_out, expected_g_out, places=12)
        self.assertAlmostEqual(first_record.modulo_phase, expected_phase % (2.0 * math.pi), places=12)

    def test_invalid_closure_and_step_limit(self) -> None:
        with self.assertRaises(ValueError):
            SDFV137CycleSimulator(parameters=self.params, closure_ratio=1.1)

        with self.assertRaises(RuntimeError):
            self.simulator.run_cycle_until_trigger(max_steps=146)

    def test_multi_cycle_reproducibility(self) -> None:
        summaries = self.simulator.run_multiple_cycles(3)
        self.assertEqual(len(summaries), 3)

        for i, summary in enumerate(summaries, start=1):
            self.assertEqual(summary.cycle_count, i)
            self.assertEqual(summary.total_steps, 147)

        residuals = [s.final_residual_phase for s in summaries]
        for r in residuals:
            self.assertTrue(0.0 < r < self.simulator.nco.params.delta_0)


if __name__ == "__main__":
    unittest.main()
