"""Local both-open impact witnesses, not a validated valve trajectory."""
import math
import unittest
import numpy as np
from valve_pair_impact import (first_contact,contact_jacobian,normal_impact,
 passive_impact_envelope,minimum_inlet_opening_bound,resting_contact_reaction)


class PairImpactTests(unittest.TestCase):
    def test_01_accelerated_approach_reaches_contact(self):
        r=first_contact(.01,0.,-.2)
        self.assertAlmostEqual(r.time,math.sqrt(.1))
        self.assertAlmostEqual(.01-.1*r.time*r.time,0.)
        self.assertLess(r.gap_rate,0.)
    def test_02_contact_time_scales_as_square_root_gap_from_rest(self):
        a=first_contact(.001,0.,-.2);b=first_contact(.004,0.,-.2)
        self.assertAlmostEqual(b.time/a.time,2.)
    def test_03_impulse_envelope_scales_as_square_root_gap_from_rest(self):
        bounds=[]
        for gap in (.001,.004):
            r=first_contact(gap,0.,-.2)
            env=passive_impact_envelope(np.eye(2),[-1.,1.],[0.,r.gap_rate],gap=0.)
            bounds.append(env.impulse_bounds)
        np.testing.assert_allclose(np.array(bounds[1]),2*np.array(bounds[0]))
    def test_04_small_gap_does_not_erase_preexisting_approach_speed(self):
        r=first_contact(1e-8,-.2,-.1)
        self.assertAlmostEqual(r.gap_rate,-.2,places=7)
    def test_05_no_contact_if_gap_accelerates_open_from_rest(self):
        self.assertIsNone(first_contact(.01,0.,.2))
    def test_06_contact_jacobian_has_opposite_levers(self):
        n=contact_jacobian([0.,-1.,0.],[0.,-.7,0.],[0.,-.7,0.])
        np.testing.assert_allclose(n,[-.7,.7])
    def test_07_generalized_impulse_balance(self):
        M=np.diag([2.,1.]);n=np.array([-.7,.7]);v=np.array([0.,-.3])
        r=normal_impact(M,n,v,.4,gap=0.)
        np.testing.assert_allclose(M@(r.velocity-v),n*r.impulse,atol=1e-14)
    def test_08_normal_restitution_equation(self):
        for e in (0.,.2,.7,1.):
            r=normal_impact(np.diag([2.,1.]),[-.7,.7],[0.,-.3],e,gap=0.)
            self.assertAlmostEqual(r.normal_speed_after,-e*r.normal_speed_before)
    def test_09_elastic_limit_keeps_resolved_mechanical_energy(self):
        M=np.diag([2.,1.]);v=np.array([0.,-.3])
        r=normal_impact(M,[-1.,1.],v,1.,gap=0.)
        self.assertAlmostEqual(.5*v@M@v,.5*r.velocity@M@r.velocity)
        self.assertEqual(r.energy_to_unresolved_modes,0.)
    def test_10_missing_resolved_energy_is_returned_as_transfer(self):
        M=np.diag([2.,1.]);v=np.array([0.,-.3])
        for e in (0.,.2,.7,1.):
            r=normal_impact(M,[-1.,1.],v,e,gap=0.)
            missing=.5*v@M@v-.5*r.velocity@M@r.velocity
            self.assertAlmostEqual(missing,r.energy_to_unresolved_modes)
            self.assertGreaterEqual(r.energy_to_unresolved_modes,0.)
    def test_11_envelope_contains_every_sampled_passive_law(self):
        M=np.diag([2.,1.]);n=[-.7,.7];v=[0.,-.3]
        env=passive_impact_envelope(M,n,v,gap=0.)
        for e in np.linspace(0,1,21):
            r=normal_impact(M,n,v,float(e),gap=0.)
            self.assertTrue(np.all(r.velocity>=env.velocity_lower-1e-14))
            self.assertTrue(np.all(r.velocity<=env.velocity_upper+1e-14))
    def test_12_outlet_closing_kick_does_not_need_fitted_restitution(self):
        for Iout,Iin in ((.5,1.),(1.,1.),(2.,1.)):
            env=passive_impact_envelope(np.diag([Iout,Iin]),[-1.,1.],[0.,-.3],gap=0.)
            self.assertLess(env.velocity_upper[0],0.)
    def test_13_equal_inertia_elastic_limit_stops_inlet_but_moves_outlet(self):
        r=normal_impact(np.eye(2),[-1.,1.],[0.,-.3],1.,gap=0.)
        self.assertAlmostEqual(r.velocity[0],-.3)
        self.assertAlmostEqual(r.velocity[1],0.)
    def test_14_inlet_can_still_move_toward_closing_after_collision(self):
        r=normal_impact(np.diag([.5,1.]),[-1.,1.],[0.,-.3],1.,gap=0.)
        self.assertLess(r.velocity[1],0.)
    def test_15_positive_opening_force_can_turn_it_before_seat(self):
        bound=minimum_inlet_opening_bound(.02,-.1,1.,1.)
        self.assertAlmostEqual(bound,.015);self.assertGreater(bound,0.)
    def test_16_failure_of_lower_bound_is_not_claimed_as_actual_closure(self):
        bound=minimum_inlet_opening_bound(.001,-.1,1.,.1)
        self.assertLess(bound,0.)
    def test_17_stopping_distance_matches_constant_force_trajectory(self):
        a0,v,I,F=.02,-.1,2.,1.
        t=-I*v/F
        minimum=a0+v*t+.5*(F/I)*t*t
        self.assertAlmostEqual(minimum,minimum_inlet_opening_bound(a0,v,I,F))
    def test_18_zero_lever_cannot_supply_angular_impulse(self):
        n=contact_jacobian([0.,-1.,0.],[0.,0.,0.],[0.,0.,0.])
        with self.assertRaises(ValueError):normal_impact(np.eye(2),n,[0.,-.3],1.,gap=0.)
    def test_19_separating_state_cannot_receive_an_arbitrary_contact_kick(self):
        with self.assertRaises(ValueError):normal_impact(np.eye(2),[-1.,1.],[0.,.3],1.,gap=0.)
    def test_20_nonzero_gap_cannot_receive_direct_impact(self):
        with self.assertRaises(ValueError):normal_impact(np.eye(2),[-1.,1.],[0.,-.3],1.,gap=.001)
    def test_21_offdiagonal_inertia_still_obeys_energy_budget(self):
        M=np.array([[2.,.2],[.2,1.]])
        v=np.array([.1,-.3]);r=normal_impact(M,[-1.,1.],v,.5,gap=0.)
        self.assertAlmostEqual(.5*v@M@v-.5*r.velocity@M@r.velocity,r.energy_to_unresolved_modes)
    def test_22_pressure_reaction_budget_can_be_checked_over_entire_envelope(self):
        env=passive_impact_envelope(np.diag([.5,1.]),[-1.,1.],[0.,-.1],gap=0.)
        worst_speed=min(env.velocity_lower[1],0.)
        self.assertGreater(minimum_inlet_opening_bound(.02,worst_speed,1.,1.),0.)
    def test_23_local_precontact_impact_postcontact_pipeline(self):
        # A derivative/event witness only; not a complete face/cavity geometry.
        g0=.001;inlet_opening=.02
        event=first_contact(g0,0.,-.2)
        opening_at_contact=inlet_opening-g0
        self.assertGreater(opening_at_contact,0.)
        self.assertAlmostEqual(.5*event.gap_rate**2,.2*g0)
        force,acc=resting_contact_reaction(np.eye(2),[-1.,1.],[-1.,1.])
        self.assertEqual(force,0.)  # The e=0 endpoint also separates here.
        self.assertGreater(float(np.array([-1.,1.])@acc),0.)
        env=passive_impact_envelope(np.eye(2),[-1.,1.],[0.,event.gap_rate],gap=0.)
        self.assertLess(env.velocity_upper[0],0.)
        self.assertGreater(minimum_inlet_opening_bound(opening_at_contact,env.velocity_lower[1],1.,1.),0.)
    def test_25_zero_relative_speed_can_need_a_sustained_contact_force(self):
        n=np.array([-1.,1.])
        force,acc=resting_contact_reaction(np.eye(2),n,[0.,-1.])
        self.assertGreater(force,0.)
        self.assertAlmostEqual(float(n@acc),0.)
    def test_26_zero_relative_speed_can_instead_separate_under_suction_and_filling(self):
        n=np.array([-1.,1.])
        force,acc=resting_contact_reaction(np.eye(2),n,[-1.,1.])
        self.assertEqual(force,0.)
        self.assertGreater(float(n@acc),0.)
    def test_24_validation(self):
        with self.assertRaises(ValueError):normal_impact(np.eye(2),[-1.,1.],[0.,-.3],1.1,gap=0.)
        with self.assertRaises(ValueError):normal_impact([[1.,0.],[0.,-1.]],[-1.,1.],[0.,-.3],1.,gap=0.)
        with self.assertRaises(ValueError):minimum_inlet_opening_bound(.01,-.1,1.,0.)
        with self.assertRaises(ValueError):contact_jacobian([0.,-2.,0.],[0.,-1.,0.],[0.,-1.,0.])


if __name__=='__main__':unittest.main(verbosity=2)
