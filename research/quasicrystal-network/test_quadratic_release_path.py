"""Continuous opening certificates never override an inadmissible Gauss path."""
import copy
from fractions import Fraction
import math
import unittest
import numpy as np
from scipy.linalg import expm
from certified_contact_arrival import ArrivalResolutionRequired
from quadratic_wave_transport import QuadraticGaussNetwork,QuadraticCavityConnection
from quadratic_release_path import certify_quadratic_release_path,incoming_coefficients,bernstein_lower


class ContinuousPathTests(unittest.TestCase):
    def make(self,h=.1,G=None,p=None,q=(0.,.5),v=(0.,0.),edges=()):
        if G is None:
            G=np.zeros((5,2));G[0,0]=1.
        return QuadraticGaussNetwork(np.ones(5),np.eye(2),G,edges,h,
            np.zeros(5) if p is None else p,v,q)
    def certify(self,m,duration=.1,**kwargs):
        return certify_quadratic_release_path(m,duration,[[1.,0.]],[0.],[0],0,
            volume_sources=[1.,0.,0.,0.,0.],**kwargs)
    def occupied(self):
        tau=.3;A=.1;B=.2;D=-.1
        coeff=(A+B*tau/2+D*tau*tau/3,B*tau/2+D*tau*tau/2,D*tau*tau/6)
        edge=QuadraticCavityConnection(0,4,1.,tau,(),((tau,*coeff),))
        return self.make(edges=[edge]),(A,B,D)
    def test_01_unit_boundary_has_correct_jerk_load_rate_and_mobility(self):
        c=self.certify(self.make())
        self.assertAlmostEqual(c.jerk,1.);self.assertAlmostEqual(c.fourth_derivative,0.)
        self.assertAlmostEqual(c.fifth_derivative_bound,1.,places=12)
        self.assertAlmostEqual(c.held_load_rate,-1.);self.assertAlmostEqual(c.effective_mobility,1.)
        self.assertAlmostEqual(c.identity_residual,0.,places=14)
    def test_02_gap_enclosure_covers_exact_t_minus_sin_t(self):
        c=self.certify(self.make())
        self.assertEqual(c.gap_bounds(0.),(0.,0.))
        for t in (.01,.03,.07,.1):
            low,high=c.gap_bounds(t);exact=t-math.sin(t)
            self.assertGreater(low,0.);self.assertLessEqual(low,exact);self.assertGreaterEqual(high,exact)
    def test_03_speed_enclosure_covers_exact_one_minus_cos_t(self):
        c=self.certify(self.make())
        for t in (.01,.03,.07,.1):
            low,high=c.speed_bounds(t);exact=1-math.cos(t)
            self.assertGreater(low,0.);self.assertLessEqual(low,exact);self.assertGreaterEqual(high,exact)
    def test_04_success_keeps_all_state_and_occupied_fields_unchanged(self):
        m,_=self.occupied();before=copy.deepcopy(m)
        certify_quadratic_release_path(m,.05,[[1.,0.]],[0.],[0],0)
        for name in ('p','q','v'):np.testing.assert_array_equal(getattr(m,name),getattr(before,name))
        self.assertEqual(m.time,before.time)
        self.assertEqual(m.lines[0].right,before.lines[0].right);self.assertEqual(m.lines[0].left,before.lines[0].left)
        self.assertEqual(m.stored_energy,before.stored_energy)
    def test_05_continuous_certificate_does_not_override_the_gauss_rejection(self):
        m=self.make(h=.01);self.certify(m,.01)
        with self.assertRaises(ArrivalResolutionRequired):m.step(.01,[[1.,0.]],[0.],volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(m.time,0.);self.assertEqual(m.q[0],0.)
    def test_06_quadratic_incoming_field_is_checked_against_an_independent_exponential(self):
        m,(A,B,D)=self.occupied();c=certify_quadratic_release_path(m,.05,[[1.,0.]],[0.],[0],0)
        W=(m.P/m.Z[None,:])@m.P.T;matrix=np.zeros((12,12))
        matrix[:5,:5]=-W;matrix[:5,5:7]=-m.G;matrix[5:7,:5]=m.G.T;matrix[7:9,5:7]=np.eye(2)
        for k,a in enumerate((A,B,D)):matrix[0,9+k]=2*a
        matrix[10,9]=1.;matrix[11,10]=2.
        initial=np.concatenate((m.p,m.v,m.q,[1.,0.,0.]))
        for t in np.linspace(.005,.05,10):
            state=expm(t*matrix)@initial;low,high=c.gap_bounds(t);vlow,vhigh=c.speed_bounds(t)
            self.assertLessEqual(low,state[7]+1e-15);self.assertGreaterEqual(high,state[7]-1e-15)
            self.assertLessEqual(vlow,state[5]+1e-15);self.assertGreaterEqual(vhigh,state[5]-1e-15)
        self.assertAlmostEqual(c.jerk,2*A,places=13)
    def test_07_incoming_polynomial_preserves_real_quadratic_profiles(self):
        m,_=self.occupied();coeff=incoming_coefficients(m)
        for t in (0.,.02,.1):
            np.testing.assert_allclose(coeff[0]+coeff[1]*t+coeff[2]*t*t,m.arrivals_at(t),atol=1e-14)
    def test_08_window_stops_at_the_first_front(self):
        edge=QuadraticCavityConnection(0,4,1.,.1,(),((.02,.1,0.,0.),(.08,.2,0.,0.)))
        m=self.make(edges=[edge]);c=certify_quadratic_release_path(m,.08,[[1.,0.]],[0.],[0],0)
        self.assertEqual(c.horizon,Fraction(.02));self.assertEqual(m.time,0.)
    def test_09_positive_near_side_preload_is_not_rounded_to_zero(self):
        m=self.make(p=[-1e-14,0.,0.,0.,0.])
        with self.assertRaises(ArrivalResolutionRequired):self.certify(m)
        self.assertEqual(m.p[0],-1e-14)
    def test_10_positive_small_gap_is_not_projected_to_contact(self):
        m=self.make(q=(1e-14,.5))
        with self.assertRaises(ArrivalResolutionRequired):self.certify(m)
        self.assertEqual(m.q[0],1e-14)
    def test_11_no_normal_velocity_is_removed_in_either_direction(self):
        for speed in (-.01,.01):
            m=self.make(v=(speed,0.))
            with self.assertRaises(ArrivalResolutionRequired):self.certify(m)
            self.assertEqual(m.v[0],speed)
    def test_12_higher_order_onset_does_not_receive_an_invented_cubic_rule(self):
        edge=QuadraticCavityConnection(0,4,1.,.3,(),((.3,.03,.03,0.),))
        m=self.make(edges=[edge])
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(m,.05,[[1.,0.]],[0.],[0],0)
    def test_13_reloading_is_not_a_release_command(self):
        m=self.make()
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(m,.1,[[1.,0.]],[0.],[0],0,volume_sources=[-1.,0.,0.,0.,0.])
    def test_14_remaining_loaded_contact_is_certified_compressive(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.
        m=self.make(G=G,p=[0.,0.,0.,0.,-.02],q=(0.,0.))
        c=certify_quadratic_release_path(m,.1,np.eye(2),[0.,0.],[0,1],0,volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(c.remaining,(1,));self.assertGreater(c.remaining_load_lower[0],0.)
        self.assertAlmostEqual(c.jerk,1.)
    def test_15_simultaneous_zero_loads_do_not_get_a_chosen_order(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.;m=self.make(G=G,q=(0.,0.))
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(m,.1,np.eye(2),[0.,0.],[0,1],0,volume_sources=[1.,0.,0.,0.,0.])
    def test_16_remaining_contact_that_becomes_tensile_is_not_certified(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.
        m=self.make(G=G,p=[0.,0.,0.,0.,-.001],q=(0.,0.));old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(m,.1,np.eye(2),[0.,0.],[0,1],0,volume_sources=[1.,0.,0.,0.,1.])
        np.testing.assert_array_equal(m.p,old.p);self.assertEqual(m.time,0.)
    def test_17_other_incoming_contact_is_not_hidden_by_release(self):
        m=self.make(q=(0.,.001),v=(0.,-1.))
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(m,.1,np.eye(2),[0.,0.],[0],0,volume_sources=[1.,0.,0.,0.,0.])
    def test_18_other_unresolved_zero_gap_is_not_treated_as_open(self):
        m=self.make(q=(0.,0.))
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(m,.1,np.eye(2),[0.,0.],[0],0,volume_sources=[1.,0.,0.,0.,0.])
    def test_19_other_flap_keeps_its_velocity_and_positive_clearance(self):
        m=self.make(v=(0.,.2))
        c=certify_quadratic_release_path(m,.1,np.eye(2),[0.,0.],[0],0,volume_sources=[1.,0.,0.,0.,0.])
        self.assertGreater(c.other_gap_lower[0],0.);self.assertEqual(m.v[1],.2)
    def test_20_coordinate_change_and_row_scaling_preserve_physical_bounds(self):
        m=self.make();c=self.certify(m);S=np.array([[1.,1.],[0.,1.]]);inv=np.linalg.inv(S)
        n=QuadraticGaussNetwork(m.C,inv.T@m.M@inv,m.G@inv,[],.1,m.p,S@m.v,S@m.q)
        normal=np.array([[1.,0.]])@inv;scale=np.linalg.norm(normal)
        d=certify_quadratic_release_path(n,.1,normal,[0.],[0],0,volume_sources=[1.,0.,0.,0.,0.])
        np.testing.assert_allclose(np.asarray(d.gap_bounds(.1))*scale,c.gap_bounds(.1),atol=1e-14)
        scaled=certify_quadratic_release_path(m,.1,[[3.,0.]],[0.],[0],0,volume_sources=[1.,0.,0.,0.,0.])
        np.testing.assert_allclose(scaled.gap_bounds(.1),c.gap_bounds(.1),atol=1e-14)
    def test_21_complex_inputs_and_dependent_contacts_are_rejected(self):
        with self.assertRaises(ValueError):self.certify(self.make(),other_forces=[1j,0.])
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(self.make(),.1,[[1.,0.],[2.,0.]],[0.,0.],[0,1],0)
        with self.assertRaises(ValueError):certify_quadratic_release_path(self.make(),.1,[[1.,0.]],[0.],[0],True)
    def test_22_large_window_is_rejected_as_insufficient_not_physical_failure(self):
        m=self.make(h=8.)
        with self.assertRaises(ArrivalResolutionRequired):self.certify(m,8.)
        self.assertGreater(8-math.sin(8),0.)
    def test_23_positive_bound_underflow_is_reported_without_mutation(self):
        m=self.make(h=1e-200)
        with self.assertRaises(FloatingPointError):self.certify(m,1e-200)
        self.assertEqual(m.time,0.)
        c=self.certify(self.make())
        with self.assertRaises(FloatingPointError):c.gap_bounds(1e-200)
        with self.assertRaises(ValueError):c.gap_bounds(.2)
    def test_24_future_front_does_not_supply_the_current_cubic_trigger(self):
        edge=QuadraticCavityConnection(0,4,1.,.1,(),((.02,0.,0.,0.),(.08,.1,0.,0.)))
        m=self.make(edges=[edge])
        with self.assertRaises(ArrivalResolutionRequired):certify_quadratic_release_path(m,.08,[[1.,0.]],[0.],[0],0)
        self.assertEqual(m.time,0.)
    def test_25_bernstein_convex_hull_is_a_lower_bound_not_an_exact_minimum(self):
        lower=bernstein_lower([1.,-1.,1.])
        self.assertAlmostEqual(lower,.5)
        self.assertTrue(all(lower<=1-t+t*t for t in np.linspace(0.,1.,101)))


if __name__=='__main__':unittest.main(verbosity=2)
