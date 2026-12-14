import math
import unittest
from src.sdf_v137_cavity_phase_delay import phase_delay, delay_from_phase
from src.sdf_v137_cavity_nco_bridge import CavityNCOBridge, CavityNCOConfig

class TestCavityNCOBridge(unittest.TestCase):
 def test_phase_wrap_and_inverse(self):
  self.assertAlmostEqual(phase_delay(2*math.pi, .25), math.pi/2)
  self.assertAlmostEqual(delay_from_phase(math.pi/2, 2*math.pi), .25)
 def test_invalid_phase_inputs(self):
  with self.assertRaises(ValueError): phase_delay(float("nan"), 1)
  with self.assertRaises(ValueError): delay_from_phase(1, 0)
 def test_zero_delay_trigger_immediate(self):
  b=CavityNCOBridge(CavityNCOConfig(10))
  rows=b.run(147)
  self.assertTrue(rows[-1]["triggered"]); self.assertEqual(len(rows[-1]["delivered"]),1)
 def test_delayed_trigger_delivery(self):
  b=CavityNCOBridge(CavityNCOConfig(2*math.pi, 2))
  rows=b.run(149)
  self.assertTrue(rows[146]["triggered"]); self.assertFalse(rows[146]["delivered"])
  self.assertEqual(len(rows[148]["delivered"]),1)
 def test_validation(self):
  with self.assertRaises(ValueError): CavityNCOConfig(0)
  with self.assertRaises(ValueError): CavityNCOConfig(1,-1)
  with self.assertRaises(ValueError): CavityNCOBridge(CavityNCOConfig(1)).run(-1)

if __name__ == "__main__": unittest.main()
