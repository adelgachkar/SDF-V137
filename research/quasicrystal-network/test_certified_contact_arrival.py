"""Sufficient bounds, re-solved event brackets and energy-preserving near sides."""
import copy
import math
import unittest
import numpy as np
from fractional_wave_transport import FractionalCavityNetwork,TimedCavityConnection
from certified_contact_arrival import approach_first_arrival,ArrivalResolutionRequired,_PrefixFamily


class ArrivalTests(unittest.TestCase):
    def make(self,h=.05,edges=(),coupled=False):
        G=np.zeros((5,2))
        if coupled:G[0,0]=1.
        m=FractionalCavityNetwork(np.ones(5),np.eye(2),G,edges,h,np.zeros(5),[-1.,0.],[.02,.5])
        return m
    def root_contains(self,r,value):
        self.assertLessEqual(r.local_lower,value+2e-15)
        self.assertGreaterEqual(r.local_upper,value-2e-15)
    def test_01_constant_speed_arrival_has_a_bracket_not_a_velocity_reset(self):
        m=self.make();r=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        self.assertEqual(r.status,'bracketed');self.root_contains(r,.02)
        self.assertEqual(m.v[0],-1.);self.assertGreater(m.q[0],0.)
    def test_02_refinement_evaluates_new_midpoint_prefixes(self):
        m=self.make(coupled=True);m.p[0]=-.1
        r=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        roots=np.roots([.02/4-.1/2,-1.,.02]);root=min(x for x in roots if x>0)
        self.root_contains(r,root);self.assertGreater(r.root_evaluations,10)
    def test_03_old_long_step_dense_root_is_not_reused_as_the_new_root(self):
        m=self.make(coupled=True);m.p[0]=-.1;family=_PrefixFamily(m,np.zeros(5),np.zeros(2),np.array([[1.,0.]]),np.array([0.]))
        full,_=family.state(.05);dense=np.roots([(full[5]+1)/(.1),-1.,.02])
        old_root=min(x for x in dense if x>0)
        r=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        self.assertGreater(abs(old_root-(r.local_lower+r.local_upper)/2),1e-8)
    def test_04_constant_closing_force_has_the_expected_prefix_root(self):
        m=self.make(h=.1);r=approach_first_arrival(m,.1,[[1.,0.]],[0.],other_forces=[-1.,0.])
        self.root_contains(r,math.sqrt(1.04)-1)
    def test_05_clear_means_only_the_requested_causal_window(self):
        m=self.make();r=approach_first_arrival(m,.005,[[1.,0.]],[0.])
        self.assertEqual(r.status,'clear');self.assertAlmostEqual(m.time,.005)
        self.assertAlmostEqual(m.q[0],.015)
    def test_06_an_increasing_other_gap_can_be_excluded(self):
        m=self.make();m.v[1]=.1
        r=approach_first_arrival(m,.05,np.eye(2),[0.,0.])
        self.assertEqual(r.possible_first,(0,));self.assertGreater(r.clearance_lower[1],0.)
    def test_07_two_distinct_arrivals_do_not_force_the_later_one_first(self):
        m=self.make();m.q[1]=.03;m.v[1]=-1.
        r=approach_first_arrival(m,.05,np.eye(2),[0.,0.])
        self.assertEqual(r.possible_first,(0,));self.root_contains(r,.02)
    def test_08_overlapping_brackets_do_not_impose_a_valve_order(self):
        m=self.make();m.q[1]=.02;m.v[1]=-1.
        r=approach_first_arrival(m,.05,np.eye(2),[0.,0.])
        self.assertEqual(r.possible_first,(0,1))
    def test_09_turning_or_grazing_uncertainty_is_rejected(self):
        m=self.make(h=1.);m.q[0]=.25
        with self.assertRaises(ArrivalResolutionRequired):
            approach_first_arrival(m,1.,[[1.,0.]],[0.],other_forces=[2.,0.])
        self.assertEqual(m.time,0.);self.assertAlmostEqual(m.q[0],.25)
    def test_10_from_rest_is_not_declared_monotone_without_a_bound(self):
        m=self.make(h=1.);m.v[:]=0.;m.q[0]=.1
        with self.assertRaises(ArrivalResolutionRequired):
            approach_first_arrival(m,1.,[[1.,0.]],[0.],other_forces=[-1.,0.])
    def test_11_existing_contact_is_not_treated_as_free_flight(self):
        m=self.make();m.q[0]=0.
        with self.assertRaises(ArrivalResolutionRequired):approach_first_arrival(m,.05,[[1.,0.]],[0.])
    def test_12_insufficient_certificates_preserve_clock_and_wave_profiles(self):
        edge=TimedCavityConnection(0,4,1.,2.,((2.,.01),),((2.,-.01),))
        m=self.make(h=1.,edges=[edge]);m.q[0]=.25;old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):
            approach_first_arrival(m,1.,[[1.,0.]],[0.],other_forces=[2.,0.])
        self.assertEqual(m.time,old.time);np.testing.assert_array_equal(m.p,old.p)
        np.testing.assert_array_equal(m.v,old.v);np.testing.assert_array_equal(m.q,old.q)
        self.assertEqual(list(m.lines[0].right),list(old.lines[0].right))
    def test_13_wave_front_limits_the_event_search(self):
        m=self.make(edges=[TimedCavityConnection(0,4,1.,.003)])
        r=approach_first_arrival(m,1.,[[1.,0.]],[0.])
        self.assertEqual(r.status,'clear');self.assertAlmostEqual(r.horizon,.003)
        self.assertAlmostEqual(m.time,.003)
    def test_14_occupied_internal_front_is_not_skipped(self):
        edge=TimedCavityConnection(0,4,1.,.003,((.001,.01),(.002,-.01)),((.003,.01),))
        m=self.make(edges=[edge]);r=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        self.assertEqual(r.status,'clear');self.assertAlmostEqual(r.horizon,.001)
        self.assertEqual(m.lines[0].arrivals[1],-.01)
    def test_15_near_side_energy_is_conserved_with_occupied_waves(self):
        edge=TimedCavityConnection(0,4,1.,.037,((.037,.01),),((.037,-.02),))
        m=self.make(edges=[edge]);e=m.stored_energy
        r=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        self.assertEqual(r.status,'bracketed');self.assertGreater(m.wave_energy,0.)
        self.assertAlmostEqual(m.stored_energy,e,places=12)
    def test_16_near_side_external_work_is_explicit(self):
        m=self.make(h=.1);e=m.stored_energy
        r=approach_first_arrival(m,.1,[[1.,0.]],[0.],other_forces=[-1.,0.])
        work=r.step_result.contact.network_step.external_work
        self.assertAlmostEqual(m.stored_energy-e,work,places=12)
    def test_17_endpoint_is_not_projected_onto_the_contact_surface(self):
        m=self.make();r=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        self.assertGreater(r.near_gaps[0],0.)
        self.assertLess(r.committed_duration,r.local_lower)
        self.assertLess(m.time,.02);self.assertLess(r.near_normal_speeds[0],0.)
    def test_18_normal_rescaling_cannot_change_arrival_time(self):
        m=self.make(coupled=True);n=copy.deepcopy(m)
        a=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        b=approach_first_arrival(n,.05,[[3.,0.]],[0.])
        self.assertAlmostEqual(a.local_lower,b.local_lower)
        np.testing.assert_allclose(m.p,n.p,atol=1e-13)
    def test_19_coordinate_change_preserves_the_energy_norm_certificate(self):
        m=self.make(coupled=True);S=np.diag([2.,.3]);inv=np.linalg.inv(S)
        n=FractionalCavityNetwork(m.C,inv.T@m.M@inv,m.G@inv,[],m.max_step,m.p,S@m.v,S@m.q)
        a=approach_first_arrival(m,.05,[[1.,0.]],[0.])
        b=approach_first_arrival(n,.05,np.array([[1.,0.]])@inv,[0.])
        self.assertAlmostEqual(a.local_lower,b.local_lower)
        np.testing.assert_allclose(n.v,S@m.v,atol=1e-13)
    def test_20_finer_root_tolerance_shrinks_only_the_numerical_bracket(self):
        m=self.make();n=copy.deepcopy(m)
        a=approach_first_arrival(m,.05,[[1.,0.]],[0.],time_rtol=1e-6)
        b=approach_first_arrival(n,.05,[[1.,0.]],[0.],time_rtol=1e-10)
        self.assertLess(b.local_upper-b.local_lower,a.local_upper-a.local_lower)
        self.assertEqual(m.v[0],n.v[0])
    def test_21_iteration_exhaustion_has_no_partial_commit(self):
        m=self.make();old=copy.deepcopy(m)
        with self.assertRaises(ArithmeticError):
            approach_first_arrival(m,.05,[[1.,0.]],[0.],max_iterations=1)
        self.assertEqual(m.time,old.time);np.testing.assert_array_equal(m.q,old.q)
    def test_22_no_constraint_case_advances_a_consistent_prefix(self):
        m=self.make();r=approach_first_arrival(m,.005,[],[])
        self.assertEqual(r.status,'clear');self.assertAlmostEqual(m.time,.005)
    def test_23_certificate_uses_the_same_dissipative_generator(self):
        m=self.make();m.A[0,0]=1.
        with self.assertRaises(ArrivalResolutionRequired):approach_first_arrival(m,.05,[[1.,0.]],[0.])
        self.assertEqual(m.time,0.)
    def test_24_invalid_tolerance_or_geometry_is_not_repaired(self):
        with self.assertRaises(ValueError):approach_first_arrival(self.make(),.05,[[1.,0.]],[0.],time_rtol=0.)
        with self.assertRaises(ValueError):approach_first_arrival(self.make(),.05,[[0.,0.]],[0.])
    def test_25_analytic_bound_controls_prefix_and_dense_gap_derivatives(self):
        m=self.make(coupled=True);m.p[0]=-.1
        frozen=copy.deepcopy(m);J=np.array([[1.,0.]])
        family=_PrefixFamily(frozen,np.zeros(5),np.zeros(2),J,np.array([0.]))
        r=approach_first_arrival(m,.05,J,[0.])
        self.assertLess(r.derivative_upper[0],0.)
        eps=1e-6
        for s in (.005,.02,.04):
            derivative=(family.gaps(s+eps)[0]-family.gaps(s-eps)[0])/(2*eps)
            self.assertLessEqual(derivative,r.derivative_upper[0]+1e-8)
        full,_=family.state(.05)
        for theta in (0.,.5,1.):
            dense_rate=float((J@(frozen.v+theta*(full[5:]-frozen.v)))[0])
            self.assertLessEqual(dense_rate,r.derivative_upper[0]+1e-8)
        # r is a numerical root for a midpoint family, not exact continuous time.
        self.assertGreater(r.local_upper-r.local_lower,0.)
    def test_26_mesh_refinement_not_root_refinement_controls_physical_ode_error(self):
        errors=[]
        for h in (.05,.025):
            m=self.make(h=h,coupled=True);m.q[0]=.2
            for _ in range(20):
                r=approach_first_arrival(m,h,[[1.,0.]],[0.])
                if r.status=='bracketed':break
            else:self.fail('expected arrival bracket')
            event=r.initial_time+(r.local_lower+r.local_upper)/2
            errors.append(abs(event-math.asin(.2)))
        self.assertGreater(errors[0]/errors[1],3.5)
        self.assertLess(errors[0]/errors[1],4.5)


if __name__=='__main__':unittest.main(verbosity=2)
