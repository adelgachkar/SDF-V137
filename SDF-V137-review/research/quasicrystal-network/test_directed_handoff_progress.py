"""Progress/anti-lock diagnostics with declared local geometry and forces."""
import math
import unittest
import numpy as np
from tetrahedral_pair_geometry import OpenFan
from valve_contact_geometry import rigid_contact_jacobian,both_open_contact_outlet_angle
from valve_pair_impact import normal_impact,passive_impact_envelope,minimum_inlet_opening_bound
from valve_seating_conditions import (FiveCavityPressureTraces,opening_drives,
 first_seat_arrival,free_constant_drive_state)
from directed_handoff_progress import (resting_contact_drive,forward_work_certificate,
 closure_arrival_bound)


class DirectedProgressTests(unittest.TestCase):
    def test_01_cooperative_drives_accelerate_closure_and_inlet_opening(self):
        s=resting_contact_drive(np.diag([2.,3.]),[-.4,.6],[-1.,1.])
        np.testing.assert_allclose(s.free_acceleration,[-.2,.2])
    def test_02_at_zero_relative_speed_cooperative_diagonal_drives_release_contact(self):
        s=resting_contact_drive(np.eye(2),[-1.,1.],[-1.,1.])
        self.assertEqual(s.contact_force,0.);self.assertGreater(s.free_normal_acceleration,0.)
    def test_03_zero_instantaneous_power_at_rest_is_not_stall(self):
        F=np.array([-1.,1.]);M=np.eye(2);v0=np.zeros(2)
        self.assertEqual(float(F@v0),0.)
        acceleration=np.linalg.solve(M,F);v=acceleration*.01
        self.assertGreater(.5*v@M@v,0.)
    def test_04_forward_work_for_every_sampled_positive_progress_ratio(self):
        for u in (.1,1.,3.):
            for v in (.1,1.,3.):
                c=forward_work_certificate([-2.,1.],[[-.4,.4]],[-u,v])
                self.assertTrue(c.excludes_static_balance)
                self.assertAlmostEqual(c.drive_work_per_parameter,2*u+v)
    def test_05_compressive_reaction_cannot_cancel_the_cooperative_drive(self):
        F=np.array([-2.,1.]);n=np.array([-.4,.4]);d=np.array([-1.,1.])
        for N in (0.,.1,1.,100.):self.assertGreater(float(d@(F+n*N)),0.)
    def test_06_an_opposing_wall_invalidates_this_closure_witness(self):
        c=forward_work_certificate([-2.,1.],[[-.4,.4],[1.,0.]],[-1.,1.])
        self.assertFalse(c.excludes_static_balance)
        self.assertLess(c.contact_gap_rates[1],0.)
    def test_07_nonnegative_inertial_cross_term_preserves_both_acceleration_signs(self):
        s=resting_contact_drive([[2.,.3],[.3,1.]],[-1.,1.],[-1.,1.])
        self.assertLess(s.free_acceleration[0],0.);self.assertGreater(s.free_acceleration[1],0.)
    def test_08_negative_cross_term_has_an_explicit_success_interval_not_a_fit(self):
        I1,I2,J,C,P=4.,1.,-1.5,2.,1.
        self.assertTrue(-J/I2<C/P<I1/(-J))
        s=resting_contact_drive([[I1,J],[J,I2]],[-C,P],[-1.,1.])
        self.assertLess(s.free_acceleration[0],0.);self.assertGreater(s.free_acceleration[1],0.)
    def test_09_aligned_force_components_do_not_hide_an_unfavorable_coupled_acceleration(self):
        s=resting_contact_drive([[4.,-1.5],[-1.5,1.]],[-.1,1.],[-1.,1.])
        self.assertGreater(s.free_acceleration[0],0.)
    def test_10_maintained_contact_is_not_necessarily_static_lock(self):
        s=resting_contact_drive([[4.,-1.5],[-1.5,1.]],[-6.,1.],[-1.,1.])
        self.assertGreater(s.contact_force,0.)
        self.assertAlmostEqual(float(np.array([-1.,1.])@s.constrained_acceleration),0.)
        self.assertGreater(float(np.linalg.norm(s.constrained_acceleration)),0.)
    def test_11_local_pressure_drives_retain_five_distinct_cavity_states(self):
        f=OpenFan();tr=FiveCavityPressureTraces((.9,1.3,.8,1.7,.7),1.1,1.2)
        F=opening_drives(f,tr)
        self.assertEqual(len(set(tr.cavities)),5)
        self.assertLess(F[0],0.);self.assertGreater(F[1],0.)
        self.assertTrue(forward_work_certificate(F,[[-1.,1.]],[-1.,1.]).excludes_static_balance)
    def test_12_from_rest_closure_bound_is_finite(self):
        b=closure_arrival_bound(.1,0.,2.,.4)
        self.assertAlmostEqual(b.time_upper_bound,math.sqrt(2*.1*2/.4))
    def test_13_already_closing_state_matches_the_comparison_root(self):
        b=closure_arrival_bound(.1,-.2,2.,.4)
        self.assertAlmostEqual(.1-.2*b.time_upper_bound-.1*b.time_upper_bound**2,0.)
    def test_14_initial_opening_speed_can_be_reversed_without_a_stop_command(self):
        b=closure_arrival_bound(.1,.2,2.,.4)
        self.assertTrue(math.isfinite(b.time_upper_bound))
        self.assertAlmostEqual(.1+.2*b.time_upper_bound-.1*b.time_upper_bound**2,0.)
    def test_15_closing_momentum_alone_can_reach_seat_if_unopposed(self):
        b=closure_arrival_bound(.1,-.2,2.,0.)
        self.assertAlmostEqual(b.time_upper_bound,.5)
    def test_16_no_lower_bound_is_not_a_proof_of_lock(self):
        b=closure_arrival_bound(.1,0.,2.,0.)
        self.assertTrue(math.isinf(b.time_upper_bound))
    def test_17_every_passive_impact_in_this_geometry_improves_the_time_bound(self):
        before=np.array([.2,0.]);M=np.eye(2);n=np.array([-1.,1.])
        noimpact=closure_arrival_bound(.1,before[0],1.,1.).time_upper_bound
        for e in np.linspace(0,1,11):
            r=normal_impact(M,n,before,float(e),gap=0.)
            bound=closure_arrival_bound(.1,r.velocity[0],1.,1.)
            self.assertLess(bound.time_upper_bound,noimpact)
    def test_18_geometry_impact_envelope_and_forward_progress_connect_locally(self):
        # Does not assert a global deformation/approach or wall-clearance path.
        f=OpenFan();a2=.02;a1=both_open_contact_outlet_angle(f,a2)
        n=rigid_contact_jacobian(f,.4,0.,a2)
        env=passive_impact_envelope(np.eye(2),n,[.2,0.],gap=0.)
        self.assertTrue(math.isfinite(closure_arrival_bound(a1,env.velocity_upper[0],1.,1.).time_upper_bound))
        self.assertGreater(minimum_inlet_opening_bound(a2,env.velocity_lower[1],1.,1.),0.)
        state=resting_contact_drive(np.eye(2),[-1.,1.],n)
        self.assertEqual(state.contact_force,0.)
    def test_19_actual_constant_drive_arrival_energy_is_not_erased(self):
        for v in (-.2,0.,.2):
            event=first_seat_arrival(.1,v,-.4,2.)
            self.assertAlmostEqual(event.incoming_kinetic_energy,.5*2*v*v+.4*.1)
            self.assertLessEqual(closure_arrival_bound(.1,v,2.,.4).arrival_energy_lower_bound,event.incoming_kinetic_energy+1e-14)
    def test_20_outbound_kinetic_energy_is_not_a_guaranteed_lower_bound_with_variable_force(self):
        # Strong drive brakes the outbound leg; weaker drive handles return.
        opening_at_turn=.1+1.*.01-.5*100*.01**2
        actual_arrival_energy=opening_at_turn*1.
        b=closure_arrival_bound(.1,1.,1.,1.)
        self.assertLessEqual(b.arrival_energy_lower_bound,actual_arrival_energy)
        self.assertGreater(.5*1.**2+.1,actual_arrival_energy)
    def test_21_arrival_is_not_an_automatic_absorbing_seal(self):
        b=closure_arrival_bound(.1,-.2,2.,.4)
        self.assertGreater(b.arrival_energy_lower_bound,0.)
        self.assertLess(first_seat_arrival(.1,-.2,-.4,2.).incoming_speed,0.)
    def test_22_uniform_inertia_force_rescaling_keeps_time_not_energy(self):
        a=closure_arrival_bound(.1,-.2,2.,.4);b=closure_arrival_bound(.1,-.2,6.,1.2)
        self.assertAlmostEqual(a.time_upper_bound,b.time_upper_bound)
        self.assertAlmostEqual(3*a.arrival_energy_lower_bound,b.arrival_energy_lower_bound)
    def test_23_variable_stronger_closing_force_obeys_time_comparison(self):
        first_duration=.05
        x,v=free_constant_drive_state(.1,-.05,-2.,1.,first_duration)
        rest=first_seat_arrival(x,v,-1.,1.)
        b=closure_arrival_bound(.1,-.05,1.,1.)
        self.assertLessEqual(first_duration+rest.time,b.time_upper_bound)
        self.assertGreaterEqual(rest.incoming_kinetic_energy,b.arrival_energy_lower_bound)
    def test_24_validation(self):
        with self.assertRaises(ValueError):resting_contact_drive([[1.,0.],[0.,-1.]],[-1.,1.],[-1.,1.])
        with self.assertRaises(ValueError):closure_arrival_bound(.1,0.,1.,-1.)
        with self.assertRaises(ValueError):forward_work_certificate([1.,1.],[[1.]],[-1.,1.])


if __name__=='__main__':unittest.main(verbosity=2)
