"""Long-run stability checks for the SDF-V137 cycle simulator."""

import math
import unittest

from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_valve_node import PhenomenologicalParameters


class TestSDFV137LongTermStability(unittest.TestCase):
    def setUp(self) -> None:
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
        self.simulator = SDFV137CycleSimulator(
            parameters=params,
            closure_ratio=0.25,
        )

    def test_500_cycles_remain_bounded_and_finite(self) -> None:
        delta_0 = self.simulator.nco.params.delta_0
        previous_cycle_count = self.simulator.nco.cycle_count
        leakage_reference = None

        for cycle_number in range(1, 501):
            summary = self.simulator.run_cycle_until_trigger(max_steps=1000)

            self.assertIn(summary.total_steps, (146, 147))
            self.assertEqual(summary.cycle_count, previous_cycle_count + 1)
            self.assertGreaterEqual(summary.final_residual_phase, 0.0)
            self.assertLess(summary.final_residual_phase, delta_0)
            self.assertTrue(summary.records)
            self.assertTrue(summary.records[-1].triggered)

            for value in (
                summary.mean_effective_leakage,
                summary.min_effective_leakage,
                summary.max_effective_leakage,
                summary.final_residual_phase,
            ):
                self.assertTrue(math.isfinite(value))

            if leakage_reference is None:
                leakage_reference = summary.mean_effective_leakage
            self.assertAlmostEqual(
                summary.mean_effective_leakage,
                leakage_reference,
                places=12,
            )

            for record in summary.records:
                self.assertTrue(math.isfinite(record.unwrapped_phase))
                self.assertTrue(math.isfinite(record.effective_leakage))
                self.assertTrue(math.isfinite(record.conductance_in))
                self.assertTrue(math.isfinite(record.conductance_out))
                self.assertGreaterEqual(record.conductance_in, 0.0)
                self.assertLessEqual(record.conductance_in, 1.0)
                self.assertGreaterEqual(record.conductance_out, 0.0)
                self.assertLessEqual(record.conductance_out, 1.0)

            previous_cycle_count = summary.cycle_count


if __name__ == "__main__":
    unittest.main()
