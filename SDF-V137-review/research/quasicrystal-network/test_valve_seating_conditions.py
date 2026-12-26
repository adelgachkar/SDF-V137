"""Seat-event and pressure-sign witnesses, not successful physical switching."""
import math
import unittest
import numpy as np
from tetrahedral_pair_geometry import OpenFan
from valve_seating_conditions import (FiveCavityPressureTraces,opening_drives,
 stationary_seat_reaction,free_constant_drive_state,first_seat_arrival,contact_budget)


class SeatingConditionTests(unittest.TestCase):
    def setUp(self):self.f=OpenFan()
    def test_01_all_five_pressures_are_retained(self):
        p=FiveCavityPressureTraces((1.,2.,3.,4.,5.),.2,.3)
        self.assertEqual(len(p.cavities),5)
        self.assertEqual(p.differences,(.8,4.7))
    def test_02_different_gap_traces_are_not_silently_averaged(self):
        p=FiveCavityPressureTraces((1.,0.,0.,0.,1.),.2,.8)
        np.testing.assert_allclose(p.differences,[.8,.2])
    def test_03_pressure_outlet_and_inlet_opening_signs(self):
        p=FiveCavityPressureTraces((1.,0.,0.,0.,1.),0.,0.)
        F=opening_drives(self.f,p)
        self.assertGreater(F[0],0);self.assertLess(F[1],0)
    def test_04_uniform_deficit_closes_outlet_but_drives_inlet_open(self):
        p=FiveCavityPressureTraces((-1.,0.,0.,0.,-1.),0.,0.)
        F=opening_drives(self.f,p)
        self.assertLess(F[0],0);self.assertGreater(F[1],0)
    def test_05_distinct_cavities_allow_outlet_closure_with_inlet_held(self):
        p=FiveCavityPressureTraces((-1.,.2,.3,.4,1.),0.,0.)
        F=opening_drives(self.f,p)
        self.assertLess(F[0],0);self.assertLess(F[1],0)
        self.assertGreater(stationary_seat_reaction(F[1]),0)
    def test_06_ordinary_seat_cannot_resist_positive_opening_drive(self):
        self.assertIsNone(stationary_seat_reaction(.1))
        self.assertEqual(stationary_seat_reaction(-.1),.1)
    def test_07_pressure_force_and_original_torque_have_same_power(self):
        p=FiveCavityPressureTraces((.7,0.,0.,0.,-.3),0.,0.)
        d1,d5=p.differences;F=opening_drives(self.f,p)
        for i,d in enumerate((d1,d5)):
            opening_speed=.2
            self.assertAlmostEqual(F[i]*opening_speed,self.f.torque(i+1,d)*(-opening_speed))
    def test_08_constant_closing_drive_first_event(self):
        e=first_seat_arrival(.02,.03,-.125,1.)
        a,v=free_constant_drive_state(.02,.03,-.125,1.,e.time)
        self.assertAlmostEqual(a,0);self.assertLess(v,0)
        self.assertAlmostEqual(v,e.incoming_speed)
    def test_09_closing_force_does_not_instantaneously_reverse_motion(self):
        a,v=free_constant_drive_state(.02,.03,-.125,1.,.01)
        self.assertGreater(a,.02);self.assertGreater(v,0)
    def test_10_arrival_energy_is_returned_not_erased(self):
        e=first_seat_arrival(.02,.03,-.125,1.)
        self.assertGreater(e.incoming_kinetic_energy,0)
        self.assertAlmostEqual(e.incoming_kinetic_energy,.5*.03**2+.125*.02)
    def test_11_no_contact_event_for_accelerating_opening(self):
        self.assertIsNone(first_seat_arrival(.02,.03,.125,1.))
    def test_12_initial_closing_momentum_can_hit_under_opening_force(self):
        e=first_seat_arrival(.02,-.2,.1,1.)
        self.assertIsNotNone(e)
        a,v=free_constant_drive_state(.02,-.2,.1,1.,e.time)
        self.assertAlmostEqual(a,0);self.assertLess(v,0)
    def test_13_strong_opening_force_can_prevent_arrival(self):
        self.assertIsNone(first_seat_arrival(.02,-.01,1.,1.))
    def test_14_early_inlet_release_can_overlap_closing_outlet(self):
        # Counterexample only; this is not the proposed operating schedule.
        e=first_seat_arrival(.02,.03,-.125,1.)
        release=e.time/2;eps=.001
        a1,_=free_constant_drive_state(.02,.03,-.125,1.,release+eps)
        a2,_=free_constant_drive_state(0.,0.,.125,1.,eps)
        self.assertGreater(a1,0);self.assertGreater(a2,0)
    def test_15_both_departed_faces_can_have_positive_geometric_gap(self):
        a1,a2=.02,.01
        gap=self.f.angular_gap(-a1,-a2)
        self.assertGreater(gap,0)
        self.assertGreater(self.f.matched_face_distance(self.f.rho,-a1,-a2),0)
    def test_16_stopping_impact_needs_an_identified_energy_channel(self):
        impulse,transfer=contact_budget(2.,-.3,0.)
        self.assertAlmostEqual(impulse,.6);self.assertAlmostEqual(transfer,.09)
    def test_17_elastic_impact_keeps_energy_but_reopens(self):
        impulse,transfer=contact_budget(2.,-.3,.3)
        self.assertEqual(transfer,0);self.assertGreater(impulse,0)
    def test_18_validation(self):
        with self.assertRaises(ValueError):FiveCavityPressureTraces((1.,2.),0.,0.)
        with self.assertRaises(ValueError):first_seat_arrival(0.,0.,-1.,1.)
        with self.assertRaises(ValueError):contact_budget(1.,-.1,-.1)


if __name__=='__main__':unittest.main(verbosity=2)
