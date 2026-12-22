"""Transport energy, arbitrary physical delays and guarded fractional prefixes."""
import copy
import math
import unittest
import numpy as np
from fractional_wave_transport import DurationDelay,TimedCavityConnection,FractionalCavityNetwork
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection,reference_opening_coupling
from cavity_network_contact import ContactEventRequired


class FractionalWaveTests(unittest.TestCase):
    def make(self,edges=(),h=.01,G=None):
        return FractionalCavityNetwork(np.ones(5),np.diag([1.,2.]),
            reference_opening_coupling(.5) if G is None else G,edges,h,
            [-.02,-.02,-.02,-.02,-.04],[0.,0.],[0.,.2])
    def edge(self,delay=.037):
        return TimedCavityConnection(0,4,2.,delay,((delay,-.01),),((delay,-.02),))
    def test_01_splitting_duration_keeps_the_original_amplitude_and_energy(self):
        d=DurationDelay(.37,((.37,2.),),((.37,-1.),));e=d.energy
        d.advance(.03,2.,-1.)
        self.assertAlmostEqual(d.energy,e)
        self.assertEqual(d.arrivals,(-1.,2.))
    def test_02_fractional_tail_is_not_replaced_by_an_interpolated_value(self):
        d=DurationDelay(.37,((.37,2.),),((.37,-1.),))
        d.advance(.03,3.,4.)
        self.assertEqual(d.right[0][1],2.);self.assertEqual(d.right[-1][1],3.)
        self.assertAlmostEqual(d.right[0][0],.34)
    def test_03_outgoing_packet_cannot_arrive_before_its_delay(self):
        d=DurationDelay(.37)
        for _ in range(3):d.advance(.1,1.,0.);self.assertEqual(d.arrivals[1],0.)
        h=d.front_limit;self.assertAlmostEqual(h,.07)
        d.advance(h,1.,0.);self.assertEqual(d.arrivals[1],1.)
    def test_04_two_way_energy_change_is_exact_boundary_work(self):
        d=DurationDelay(.37,((.37,2.),),((.37,-1.),));e=d.energy
        left,right=d.advance(.03,3.,4.)
        self.assertAlmostEqual(d.energy-e,.03*(3**2+4**2-left**2-right**2))
    def test_05_occupied_profile_changes_only_when_its_front_arrives(self):
        d=DurationDelay(.37,((.1,2.),(.27,-3.)),((.37,0.),))
        d.advance(.04,0.,0.);self.assertEqual(d.arrivals[1],2.)
        d.advance(d.front_limit,0.,0.);self.assertEqual(d.arrivals[1],-3.)
    def test_06_sign_changing_packets_do_not_get_averaged_away(self):
        d=DurationDelay(1.,((.5,1.),(.5,-1.)),((1.,0.),))
        self.assertAlmostEqual(d.energy,1.)
        d.advance(.25,0.,0.)
        self.assertEqual(d.right[0][1],1.);self.assertEqual(d.right[1][1],-1.)
    def test_07_stepping_across_an_unprocessed_front_is_rejected_atomically(self):
        d=DurationDelay(.37,((.1,2.),(.27,-3.)),((.37,0.),));before=copy.deepcopy(d)
        with self.assertRaises(ValueError):d.advance(.2,0.,0.)
        self.assertEqual(list(d.right),list(before.right));self.assertEqual(list(d.left),list(before.left))
    def test_08_invalid_profiles_are_not_resampled_or_rounded(self):
        with self.assertRaises(ValueError):DurationDelay(.37,((.3,1.),),())
        with self.assertRaises(ValueError):DurationDelay(.37,((.37,1+1j),),())
        with self.assertRaises(ValueError):DurationDelay(0.)
    def test_09_merging_identical_neighbors_keeps_duration_and_energy(self):
        d=DurationDelay(.37,((.37,1.),),((.37,1.),))
        for h in (.03,.07,.11):d.advance(h,1.,1.)
        self.assertEqual(len(d.right),1)
        self.assertAlmostEqual(sum(t for t,_ in d.right),.37)
        self.assertAlmostEqual(d.energy,.74)
    def test_10_profile_validation_has_no_absolute_time_scale_cutoff(self):
        scale=1e-30;d=DurationDelay(scale,((scale,1/math.sqrt(scale)),),((scale,0.),))
        self.assertAlmostEqual(d.energy,1.)
        with self.assertRaises(ValueError):DurationDelay(scale,((scale/2,1.),),())
    def test_11_integer_grid_limit_matches_the_previous_network(self):
        h=.01;right=(.01,-.02,.03);left=(-.03,.01,.02)
        old=FiveCavityWaveNetwork(np.ones(5),np.diag([1.,2.]),reference_opening_coupling(.5),
             [CavityConnection(0,4,2.,3,right,left)],h,[-.02]*5,[0.,0.],[1.,1.])
        new=self.make([TimedCavityConnection(0,4,2.,3*h,tuple((h,w) for w in right),tuple((h,w) for w in left))])
        new.p=old.p.copy();new.q=old.q.copy()
        for _ in range(15):old.step();new.step(h)
        np.testing.assert_allclose(new.p,old.p,atol=1e-13)
        np.testing.assert_allclose(new.v,old.v,atol=1e-13)
        self.assertAlmostEqual(new.stored_energy,old.stored_energy,places=12)
    def test_12_fractional_network_step_preserves_total_energy(self):
        m=self.make([self.edge()]);e=m.stored_energy
        r=m.step(.007)
        self.assertAlmostEqual(r.duration,.007)
        self.assertAlmostEqual(m.stored_energy,e,places=13)
    def test_13_noncommensurate_path_delays_need_no_integer_rounding(self):
        edges=[self.edge(.037),TimedCavityConnection(1,3,3.,.01*np.sqrt(2))]
        m=self.make(edges);e=m.stored_energy
        for _ in range(120):m.step(.009)
        self.assertEqual(m.lines[0].delay,.037);self.assertEqual(m.lines[1].delay,.01*np.sqrt(2))
        self.assertAlmostEqual(m.stored_energy,e,places=11)
    def test_14_initial_wave_energy_survives_fractional_advances(self):
        m=self.make([self.edge()]);initial=m.wave_energy
        self.assertGreater(initial,0.);m.step(.003)
        self.assertGreater(m.wave_energy,0.)
    def test_15_boundary_work_balance_holds_for_varying_durations(self):
        m=self.make([self.edge()]);e=m.stored_energy;work=0.
        for h in (.003,.007,.002,.009,.001):
            r=m.step(h,volume_sources=[.01,0.,0.,0.,0.],other_forces=[.02,-.01])
            work+=r.contact.network_step.external_work
        self.assertAlmostEqual(m.stored_energy-e,work,places=12)
    def test_16_outlet_contact_and_moving_inlet_survive_fractional_transport(self):
        m=self.make([self.edge()]);r=m.step(.007,[[1.,0.]],[0.])
        self.assertGreater(r.contact.reactions[0],0.)
        self.assertAlmostEqual(m.v[0],0.);self.assertGreater(m.v[1],0.)
        self.assertAlmostEqual(r.contact.contact_work,0.,places=14)
    def test_17_opening_pressure_releases_without_deleting_the_field(self):
        m=self.make([self.edge()]);m.p[0]=.02;e=m.stored_energy
        r=m.step(.003,[[1.,0.]],[0.])
        self.assertEqual(r.contact.reactions[0],0.);self.assertGreater(m.q[0],0.)
        self.assertAlmostEqual(m.stored_energy,e,places=12)
    def test_18_collision_rejection_keeps_clock_dt_and_every_packet(self):
        m=self.make([self.edge()]);m.v[0]=-.2;m.q[0]=.001;old=copy.deepcopy(m)
        with self.assertRaises(ContactEventRequired):m.step(.01,[[1.,0.]],[0.])
        self.assertEqual(m.time,old.time);self.assertEqual(m.dt,old.dt)
        np.testing.assert_array_equal(m.p,old.p);np.testing.assert_array_equal(m.v,old.v)
        for a,b in zip(m.lines,old.lines):
            self.assertEqual(list(a.left),list(b.left));self.assertEqual(list(a.right),list(b.right))
    def test_19_event_time_uses_the_causal_substep_not_the_requested_horizon(self):
        m=self.make(h=.01,G=np.zeros((5,2)));m.q[0]=.001;m.v[0]=-.2
        with self.assertRaises(ContactEventRequired) as ctx:m.step(1.,[[1.,0.]],[0.])
        self.assertAlmostEqual(ctx.exception.time,.005)
        self.assertEqual(m.time,0.)
    def test_20_numerical_cap_is_separate_from_physical_delay(self):
        m=self.make([self.edge()],h=.01);r=m.step(.5)
        self.assertAlmostEqual(r.duration,.01);self.assertAlmostEqual(m.lines[0].delay,.037)
    def test_21_no_path_case_still_allows_a_short_prefix(self):
        m=self.make();r=m.step(.001)
        self.assertAlmostEqual(r.end,.001);self.assertAlmostEqual(r.duration,.001)
    def test_22_unresolvable_clock_increment_is_not_silently_consumed(self):
        m=self.make([self.edge()]);m.time=1.;e=m.stored_energy
        with self.assertRaises(FloatingPointError):m.step(1e-20)
        self.assertEqual(m.time,1.);self.assertEqual(m.stored_energy,e)
    def test_23_amplitude_averaging_can_falsely_absorb_energy(self):
        alpha=.3;a=1.;b=-2.
        loss=alpha*a*a+(1-alpha)*b*b-(alpha*a+(1-alpha)*b)**2
        self.assertAlmostEqual(loss,alpha*(1-alpha)*(a-b)**2)
        self.assertGreater(loss,0.)
    def test_24_rejected_collision_can_be_retried_with_a_valid_shorter_prefix(self):
        m=self.make(h=.01,G=np.zeros((5,2)));m.q[0]=.001;m.v[0]=-.2;e=m.stored_energy
        with self.assertRaises(ContactEventRequired):m.step(.01,[[1.,0.]],[0.])
        r=m.step(.002,[[1.,0.]],[0.])
        self.assertAlmostEqual(r.end,.002);self.assertAlmostEqual(m.q[0],.0006)
        self.assertAlmostEqual(m.stored_energy,e)
        with self.assertRaises(ContactEventRequired):m.step(.004,[[1.,0.]],[0.])
        self.assertAlmostEqual(m.time,.002)
    def test_25_constraint_rescaling_does_not_tune_the_fractional_result(self):
        m=self.make([self.edge()]);n=copy.deepcopy(m)
        a=m.step(.007,[[1.,0.]],[0.]);b=n.step(.007,[[3.,0.]],[0.])
        self.assertAlmostEqual(a.contact.reactions[0],3*b.contact.reactions[0])
        np.testing.assert_allclose(m.p,n.p,atol=1e-13)
    def test_26_exact_packet_transport_is_not_claimed_as_exact_oscillator_phase(self):
        errors=[]
        for h in (.2,.1):
            G=np.zeros((5,2));G[0,0]=1.
            m=FractionalCavityNetwork(np.ones(5),np.eye(2),G,[],h,[-.1,0.,0.,0.,0.],[0.,0.],[1.,1.])
            e=m.stored_energy
            for _ in range(round(1/h)):m.step(h)
            errors.append(abs(m.v[0]+.1*np.sin(1.)))
            self.assertAlmostEqual(m.stored_energy,e,places=12)
        self.assertGreater(errors[0]/errors[1],3.9);self.assertLess(errors[0]/errors[1],4.1)


if __name__=='__main__':unittest.main(verbosity=2)
