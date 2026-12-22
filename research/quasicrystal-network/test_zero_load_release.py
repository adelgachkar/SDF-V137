"""Cubic zero-load onset, finite-window bounds and unprojected release steps."""
import copy
import math
import unittest
import numpy as np
from zero_load_release import certify_zero_load_release,step_zero_load_release
from fractional_wave_transport import FractionalCavityNetwork,TimedCavityConnection
from certified_contact_arrival import ArrivalResolutionRequired


class ReleaseTests(unittest.TestCase):
    J=np.eye(2)
    u=[1.,0.,0.,0.,0.]
    def make(self,h=.01,edges=(),M=None):
        G=np.zeros((5,2));G[0,0]=1.
        return FractionalCavityNetwork(np.ones(5),np.eye(2) if M is None else M,G,edges,h,
                                      np.zeros(5),[0.,0.],[0.,.5])
    def cert(self,m,**kw):return certify_zero_load_release(m,m.max_step,self.J,[0.,0.],[0],0,**kw)
    def step(self,m,**kw):return step_zero_load_release(m,m.max_step,self.J,[0.,0.],[0],0,**kw)
    def test_01_negative_held_load_slope_gives_positive_normal_jerk(self):
        m=self.make();r=self.cert(m,volume_sources=self.u)
        self.assertAlmostEqual(r.held_load_rate,-1.);self.assertAlmostEqual(r.normal_jerk,1.)
        self.assertAlmostEqual(r.identity_residual,0.);self.assertEqual(m.time,0.)
    def test_02_zero_load_alone_does_not_prove_release(self):
        with self.assertRaises(ArrivalResolutionRequired):self.cert(self.make())
    def test_03_reloading_sign_is_not_a_release_command(self):
        m=self.make()
        with self.assertRaises(ArrivalResolutionRequired):self.cert(m,volume_sources=[-1.,0.,0.,0.,0.])
        self.assertEqual(m.time,0.)
    def test_04_a_positive_near_side_load_is_not_rounded_to_zero(self):
        for p in (-.02,-1e-14):
            m=self.make();m.p[0]=p
            with self.assertRaises(ArrivalResolutionRequired):self.cert(m,volume_sources=self.u)
            self.assertEqual(m.p[0],p)
    def test_05_a_small_open_gap_is_not_projected_onto_the_surface(self):
        m=self.make();m.q[0]=1e-14
        with self.assertRaises(ArrivalResolutionRequired):self.cert(m,volume_sources=self.u)
        self.assertEqual(m.q[0],1e-14)
    def test_06_normal_velocity_is_not_removed_even_if_small(self):
        m=self.make();m.v[0]=1e-14
        with self.assertRaises(ArrivalResolutionRequired):self.cert(m,volume_sources=self.u)
        self.assertEqual(m.v[0],1e-14)
    def test_07_continuous_cubic_bounds_cover_the_analytic_solution(self):
        m=self.make(h=.1);r=self.cert(m,volume_sources=self.u)
        self.assertGreaterEqual(.1-math.sin(.1),r.continuous_gap_lower)
        self.assertGreaterEqual(1-math.cos(.1),r.continuous_speed_lower)
        self.assertGreater(r.continuous_gap_lower,0.)
    def test_08_midpoint_prefix_has_its_own_bound(self):
        m=self.make(h=.1);r=self.step(m,volume_sources=self.u)
        self.assertGreaterEqual(m.q[0],r.certificate.midpoint_gap_lower)
        self.assertAlmostEqual(m.q[0],.1**3/(4*(1+.1**2/4)),places=14)
    def test_09_midpoint_cubic_coefficient_is_not_the_continuous_one(self):
        h=.01;m=self.make(h=h);self.step(m,volume_sources=self.u)
        continuous=h-math.sin(h)
        self.assertAlmostEqual(m.q[0]/h**3,.25,delta=1e-5)
        self.assertAlmostEqual(continuous/h**3,1/6,delta=1e-5)
        self.assertAlmostEqual(m.q[0]/continuous,1.5,delta=1e-4)
    def test_10_remaining_loaded_contact_is_preserved(self):
        m=self.make(h=.005);m.G[4,1]=1.;m.A[:5,5:]=-m.G;m.A[5:,:5]=m.G.T
        m.p[4]=-.02;m.q[1]=0.
        r=step_zero_load_release(m,.005,self.J,[0.,0.],[0,1],0,volume_sources=self.u)
        self.assertEqual(r.certificate.remaining,(1,))
        self.assertAlmostEqual(m.q[1],0.,places=14);self.assertGreater(m.q[0],0.)
        self.assertGreater(r.accepted_step.contact.reactions[1],0.)
    def test_11_simultaneous_zero_loads_do_not_receive_a_chosen_order(self):
        m=self.make();m.q[1]=0.
        with self.assertRaises(ArrivalResolutionRequired):
            certify_zero_load_release(m,.01,self.J,[0.,0.],[0,1],0,volume_sources=self.u)
    def test_12_full_inertia_sets_effective_mobility_and_jerk(self):
        M=np.array([[2.,.3],[.3,1.]])
        r=self.cert(self.make(M=M),volume_sources=self.u)
        self.assertAlmostEqual(r.effective_mobility,np.linalg.inv(M)[0,0])
        self.assertAlmostEqual(r.normal_jerk,r.effective_mobility,places=13)
    def test_13_finite_occupied_wave_can_drive_release_without_external_source(self):
        edge=TimedCavityConnection(0,4,1.,.037,((.037,0.),),((.037,.05),))
        m=self.make(edges=[edge]);e=m.stored_energy;r=self.step(m)
        self.assertGreater(m.q[0],0.);self.assertGreater(m.v[0],0.)
        self.assertAlmostEqual(r.certificate.held_load_rate,-.1)
        self.assertAlmostEqual(m.stored_energy,e,places=13)
    def test_14_wave_front_caps_release_window(self):
        edge=TimedCavityConnection(0,4,1.,.003,((.003,0.),),((.003,.05),))
        m=self.make(edges=[edge]);r=self.step(m)
        self.assertAlmostEqual(r.certificate.horizon,.003);self.assertAlmostEqual(m.time,.003)
    def test_15_source_and_independent_force_work_remain_explicit(self):
        m=self.make();m.p[0]=.125;e=m.stored_energy
        r=self.step(m,volume_sources=self.u,other_forces=[-.125,0.])
        s=r.accepted_step.contact.network_step
        self.assertAlmostEqual(m.stored_energy-e,s.external_work,places=13)
        self.assertAlmostEqual(r.accepted_step.contact.contact_work,0.,places=14)
    def test_16_other_flap_motion_is_not_reset_by_release(self):
        m=self.make();m.v[1]=.2;r=self.step(m,volume_sources=self.u)
        self.assertEqual(m.v[1],.2);self.assertGreater(m.q[1],.5)
        self.assertEqual(r.accepted_step.contact.reactions[0],0.)
    def test_17_other_possible_arrival_blocks_unqualified_release_step(self):
        m=self.make();m.q[1]=.001;m.v[1]=-1.
        with self.assertRaises(ArrivalResolutionRequired):self.step(m,volume_sources=self.u)
        self.assertEqual(m.time,0.)
    def test_18_excessive_window_is_not_certified_by_sampling(self):
        m=self.make(h=5.);m.q[1]=100.
        with self.assertRaises(ArrivalResolutionRequired):self.cert(m,volume_sources=self.u)
    def test_19_rejection_preserves_occupied_queues_and_state(self):
        edge=TimedCavityConnection(0,4,1.,.037,((.037,.01),),((.037,.05),))
        m=self.make(edges=[edge]);m.p[0]=-1e-14;old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):self.step(m)
        for k in ('q','p','v'):np.testing.assert_array_equal(getattr(m,k),getattr(old,k))
        self.assertEqual(m.time,old.time)
        self.assertEqual(list(m.lines[0].left),list(old.lines[0].left))
        self.assertEqual(list(m.lines[0].right),list(old.lines[0].right))
    def test_20_certification_does_not_mutate_the_boundary(self):
        m=self.make();old=copy.deepcopy(m);self.cert(m,volume_sources=self.u)
        np.testing.assert_array_equal(m.v,old.v);np.testing.assert_array_equal(m.q,old.q)
        self.assertEqual(m.stored_energy,old.stored_energy);self.assertEqual(m.time,0.)
    def test_21_row_rescaling_does_not_change_release_motion(self):
        m=self.make();n=copy.deepcopy(m);a=self.step(m,volume_sources=self.u)
        b=step_zero_load_release(n,.01,np.diag([3.,2.]),[0.,0.],[0],0,volume_sources=self.u)
        np.testing.assert_allclose(m.q,n.q,atol=1e-14)
        self.assertAlmostEqual(a.certificate.normal_jerk,b.certificate.normal_jerk)
    def test_22_nonorthogonal_coordinate_change_preserves_release_dynamics(self):
        m=self.make();S=np.array([[1.,1.],[0.,1.]]);inv=np.linalg.inv(S)
        n=FractionalCavityNetwork(m.C,inv.T@m.M@inv,m.G@inv,[],.01,m.p,S@m.v,S@m.q)
        self.step(m,volume_sources=self.u)
        step_zero_load_release(n,.01,self.J@inv,[0.,0.],[0],0,volume_sources=self.u)
        np.testing.assert_allclose(n.q,S@m.q,atol=1e-14)
        np.testing.assert_allclose(n.v,S@m.v,atol=1e-14)
        self.assertAlmostEqual(n.stored_energy,m.stored_energy,places=13)
    def test_23_dependent_normals_do_not_invent_a_release_load_split(self):
        m=self.make()
        with self.assertRaises(ArrivalResolutionRequired):
            certify_zero_load_release(m,.01,[[1.,0.],[2.,0.]],[0.,0.],[0,1],0,volume_sources=self.u)
    def test_24_positive_bound_underflow_is_reported_without_advancing(self):
        m=self.make(h=1e-120)
        with self.assertRaises(FloatingPointError):self.step(m,volume_sources=self.u)
        self.assertEqual(m.time,0.)
    def test_25_invalid_indices_or_complex_sources_are_not_repaired(self):
        m=self.make()
        with self.assertRaises(ValueError):certify_zero_load_release(m,.01,self.J,[0.,0.],[0],1)
        with self.assertRaises(ValueError):self.cert(m,volume_sources=[1j,0.,0.,0.,0.])
    def test_26_actual_released_mode_has_no_contact_impulse_or_contact_work(self):
        m=self.make();r=self.step(m,volume_sources=self.u)
        self.assertEqual(r.accepted_step.contact.active_basis,())
        np.testing.assert_array_equal(r.accepted_step.contact.reactions,[0.,0.])
        self.assertAlmostEqual(r.accepted_step.contact.contact_work,0.,places=14)
        self.assertGreater(m.q[0],0.);self.assertGreater(m.v[0],0.)


if __name__=='__main__':unittest.main(verbosity=2)
