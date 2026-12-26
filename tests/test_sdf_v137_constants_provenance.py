"""Tests for the single-source constants (R2) and machine-readable provenance (R1)."""

from __future__ import annotations

import dataclasses
import math
import unittest

from src import sdf_v137_constants as C
from src.sdf_v137_asymmetric_coupling import DELTA_0 as AC_DELTA_0
from src.sdf_v137_asymmetric_coupling import THETA_D as AC_THETA_D
from src.sdf_v137_asymmetric_coupling import ValveParameters
from src.sdf_v137_cycle_simulator import SDFV137CycleSimulator
from src.sdf_v137_nco_cycle import NCOParameters
from src.sdf_v137_provenance import (
    CONSTANT_PROVENANCE,
    PREDICTION_SAFE_TAGS,
    VALID_TAGS,
    field_provenance,
)
from src.sdf_v137_valve_node import Geometry, PhenomenologicalParameters
from sdf_v137_trapped_metric import (
    bare_phase_capacity,
    deficit_angle,
    strain_fraction,
    structural_alpha_inverse,
    tetrahedral_dihedral_angle,
)


class TestSingleSourceConstants(unittest.TestCase):
    def test_geometry_identities(self) -> None:
        self.assertEqual(C.THETA_D, math.acos(1.0 / 3.0))
        self.assertEqual(C.DELTA_0, 2.0 * math.pi - 5.0 * C.THETA_D)
        self.assertAlmostEqual(C.DELTA_0, 0.128388220476, places=12)
        self.assertAlmostEqual(C.XI, C.DELTA_0 / (2.0 * math.pi), places=15)

    def test_alpha_inverse_value(self) -> None:
        self.assertAlmostEqual(C.PHI_0, 146.8168641, places=6)
        self.assertAlmostEqual(C.ALPHA_INV_MODEL, 137.0290732, places=7)
        self.assertAlmostEqual(structural_alpha_inverse(), C.ALPHA_INV_MODEL, places=15)

    def test_modules_share_the_canonical_objects(self) -> None:
        self.assertEqual(AC_THETA_D, C.THETA_D)
        self.assertEqual(AC_DELTA_0, C.DELTA_0)
        self.assertEqual(Geometry().theta, C.THETA_D)
        self.assertEqual(Geometry().delta_0, C.DELTA_0)
        self.assertEqual(NCOParameters().delta_0, C.DELTA_0)
        self.assertEqual(NCOParameters().threshold_turns, C.THRESHOLD_TURNS)
        self.assertEqual(tetrahedral_dihedral_angle(), C.THETA_D)
        self.assertEqual(deficit_angle(), C.DELTA_0)
        self.assertEqual(strain_fraction(), C.XI)
        self.assertEqual(bare_phase_capacity(), C.PHI_0)
        self.assertEqual(ValveParameters().kappa, 1.0 / (6.0 * math.pi))

    def test_cycle_simulator_uses_canonical_eta(self) -> None:
        params = PhenomenologicalParameters(
            kappa_transfer=0.0, force_threshold=0.0, force_scale=1.0,
            inlet_gain=0.2, outlet_gain=0.2, inlet_baseline=0.5,
            outlet_baseline=0.5, beta_flexo=0.0,
        )
        sim = SDFV137CycleSimulator(parameters=params, closure_ratio=0.25)
        self.assertEqual(sim.eta_0, C.ETA_0)


class TestMachineReadableProvenance(unittest.TestCase):
    def test_every_model_parameter_field_has_valid_provenance(self) -> None:
        for cls in (Geometry, PhenomenologicalParameters, NCOParameters, ValveParameters):
            for item in dataclasses.fields(cls):
                info = field_provenance(item)
                self.assertIn(info["tag"], VALID_TAGS, f"{cls.__name__}.{item.name}")
                self.assertTrue(info["origin"], f"{cls.__name__}.{item.name}")

    def test_constants_provenance_is_complete(self) -> None:
        for name in (
            "THETA_D", "DELTA_0", "XI", "THRESHOLD_TURNS", "ETA_0", "VORTEX_SCALE",
            "ALPHA_MODE", "PHI_0", "ALPHA_INV_MODEL", "CHI_DEFAULT",
            "CAVITY_LENGTH", "G_NEWTON", "C_LIGHT",
        ):
            self.assertIn(name, CONSTANT_PROVENANCE)
            self.assertIn(CONSTANT_PROVENANCE[name]["tag"], VALID_TAGS)

    def test_alpha_inverse_chain_has_no_tuned_or_fitted_parameters(self) -> None:
        closure: set[str] = set()
        stack = ["ALPHA_INV_MODEL"]
        while stack:
            name = stack.pop()
            if name in closure:
                continue
            closure.add(name)
            stack.extend(C.DERIVED_FROM.get(name, ()))
        tags = {CONSTANT_PROVENANCE[name]["tag"] for name in closure}
        self.assertTrue(tags <= PREDICTION_SAFE_TAGS, tags)
        self.assertFalse(tags & {"T", "FIT"}, tags)
        # threshold_turns is explicitly a structural hypothesis, not geometry.
        self.assertIn("THRESHOLD_TURNS", closure)
        self.assertEqual(CONSTANT_PROVENANCE["THRESHOLD_TURNS"]["tag"], "H")

    def test_alpha_loop_and_chi_status_are_explicit(self) -> None:
        # R5: mode order comes from the same alpha model, not independently.
        self.assertEqual(C.ALPHA_MODE, round(C.ALPHA_INV_MODEL))
        self.assertEqual(C.ALPHA_MODE, 137)
        self.assertIn("ALPHA_INV_MODEL", C.DERIVED_FROM["ALPHA_MODE"])
        self.assertEqual(C.ALPHA_INV_PREDICTION_STATUS, "structural_identity_not_independent_prediction")
        # R4: chi is left at the neutral uncalibrated placeholder with an interval.
        self.assertEqual(C.CHI_DEFAULT, 0.0)
        self.assertEqual(C.CHI_INTERVAL, (0.0, 0.2))


if __name__ == "__main__":
    unittest.main()
