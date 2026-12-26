"""Tests for dynamic pressure-to-angle coupling and directed flux rectification."""

import math
import unittest

from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_valve_node import PhenomenologicalParameters


class TestDynamicPressureCoupling(unittest.TestCase):
    def setUp(self) -> None:
        self.params = PhenomenologicalParameters(
            kappa_transfer=0.5,
            force_threshold=0.0,
            force_scale=1.0,
            inlet_gain=0.4,
            outlet_gain=0.4,
            inlet_baseline=0.5,
            outlet_baseline=0.5,
            beta_flexo=0.0,
        )

    def test_backwards_compatibility_static_closure(self) -> None:
        """در صورت عدم تعیین chi_geometry، نشت باید کاملاً ثابت و برابر رفتار پیشین باشد."""
        sim = SDFV137CycleSimulator(parameters=self.params, closure_ratio=0.25)
        summary = sim.run_cycle_until_trigger()

        self.assertEqual(summary.total_steps, 147)
        self.assertEqual(summary.min_effective_leakage, summary.max_effective_leakage)
        self.assertAlmostEqual(summary.mean_effective_leakage, sim.valve.effective_leakage(0.25, 2.0 / 30.0), places=12)

    def test_pressure_bias_produces_net_directed_flux(self) -> None:
        """اعمال اختلاف پتانسیل/فشار مثبت باعث شار خالص جهت‌دار در ورودی نسبت به خروجی می‌شود."""
        # بایاس متقارن صفر
        sim_zero = SDFV137CycleSimulator(parameters=self.params, closure_ratio=0.0, pressure_bias=0.0)
        sum_zero = sim_zero.run_cycle_until_trigger()

        # بایاس مثبت ناشی از گرادیان فشار کفه ورودی
        sim_biased = SDFV137CycleSimulator(parameters=self.params, closure_ratio=0.0, pressure_bias=0.5)
        sum_biased = sim_biased.run_cycle_until_trigger()

        # تحت گرادیان مثبت، بردار شار هدایتی مثبت و به‌وضوح بزرگتر از حالت متوازن است
        self.assertGreater(sum_biased.net_conductance_drift, sum_zero.net_conductance_drift)
        self.assertGreater(sum_biased.net_conductance_drift, 0.0)

    def test_dynamic_aperture_flattening_modulates_leakage(self) -> None:
        """بررسی تغییر زاویه موضعی و مدولاسیون نشت لحظه‌ای تحت ضریب حساسیت الاستیک chi_geometry."""
        sim = SDFV137CycleSimulator(
            parameters=self.params,
            closure_ratio=0.0,
            pressure_bias=0.2,
            chi_geometry=0.05,
        )
        summary = sim.run_cycle_until_trigger()

        # با فعال بودن کوپلینگ انحنا، نشت در طول چرخه مدوله می‌شود (ثابت نیست)
        self.assertNotEqual(summary.min_effective_leakage, summary.max_effective_leakage)
        for record in summary.records:
            self.assertIsNotNone(record.local_aperture_delta)
            self.assertIsNotNone(record.dynamic_closure)
            self.assertTrue(0.0 <= record.dynamic_closure <= 1.0)


if __name__ == "__main__":
    unittest.main()
