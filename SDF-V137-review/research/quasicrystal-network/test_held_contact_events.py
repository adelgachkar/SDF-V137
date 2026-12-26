"""Independent held-branch checks: first arrival versus loss of compressive load."""
import copy
import math
import unittest
import numpy as np
from fractional_wave_transport import FractionalCavityNetwork,TimedCavityConnection
from held_contact_events import HeldContactFamily,approach_held_event
from certified_contact_arrival import ArrivalResolutionRequired


class HeldEventTests(unittest.TestCase):
    J=np.eye(2)
    def make(self,h=.05,edges=()):
        G=np.zeros((5,2));G[0,0]=1.
        return FractionalCavityNetwork(np.ones(5),np.eye(2),G,edges,h,
                                      [-.02,0.,0.,0.,0.],[0.,-1.],[0.,.5])
    def bracket(self,r,t):
        self.assertLessEqual(r.local_lower,t+2e-15);self.assertGreaterEqual(r.local_upper,t-2e-15)
    def run_event(self,m,**kw):return approach_held_event(m,m.max_step,self.J,[0.,0.],[0],**kw)
    def test_01_tangent_reduction_keeps_five_distinct_pressures(self):
        m=self.make();m.p[:]=[-.02,.03,.04,.05,.06]
        f=HeldContactFamily(m,self.J,np.zeros(2),(0,),np.zeros(5),np.zeros(2),1e-11)
        self.assertEqual(f.E.shape,(6,6));self.assertEqual(f.k,1)
        np.testing.assert_array_equal(f.x0[:5],m.p)
    def test_02_seated_outlet_can_coexist_with_opening_inlet(self):
        G=np.zeros((5,2));G[0,0]=.5;G[4,1]=-.5
        m=FractionalCavityNetwork(np.ones(5),np.diag([1.,2.]),G,[],.01,
                                 [-.02,0.,0.,0.,-.04],[0.,0.],[0.,.2])
        r=self.run_event(m)
        self.assertEqual(r.status,'clear');self.assertAlmostEqual(m.v[0],0.)
        self.assertGreater(m.v[1],0.);self.assertGreater(r.near_reactions[0],0.)
    def test_03_new_arrival_is_bracketed_while_old_contact_remains_loaded(self):
        m=self.make();m.q[1]=.02;r=self.run_event(m)
        self.bracket(r,.02);self.assertEqual(r.possible_first,(('arrival',1),))
        self.assertGreater(r.near_reactions[0],0.);self.assertGreater(m.q[1],0.)
    def test_04_load_zero_is_a_separate_event_with_known_prefix_root(self):
        m=self.make();r=self.run_event(m,volume_sources=[1.,0.,0.,0.,0.])
        self.bracket(r,.02);self.assertEqual(r.possible_first,(('load_zero',0),))
        self.assertGreater(r.near_reactions[0],0.)
    def test_05_arrival_can_precede_loss_of_held_load(self):
        m=self.make();m.q[1]=.01
        r=self.run_event(m,volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(r.possible_first,(('arrival',1),));self.bracket(r,.01)
    def test_06_load_loss_can_precede_new_arrival(self):
        m=self.make();m.q[1]=.03
        r=self.run_event(m,volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(r.possible_first,(('load_zero',0),));self.bracket(r,.02)
    def test_07_overlapping_event_types_receive_no_artificial_priority(self):
        m=self.make();m.q[1]=.02
        r=self.run_event(m,volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(set(r.possible_first),{('arrival',1),('load_zero',0)})
    def test_08_two_held_contacts_leave_five_pressure_modes_and_no_velocity_mode(self):
        G=np.zeros((5,2));G[0,0]=G[4,1]=1.
        m=FractionalCavityNetwork(np.ones(5),np.eye(2),G,[],.05,
                                 [-.02,0.,0.,0.,-.03],[0.,0.],[0.,0.])
        r=approach_held_event(m,.05,self.J,[0.,0.],[0,1],volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(r.tangent_dimension,0);self.bracket(r,.02)
        np.testing.assert_allclose(m.v,0.,atol=1e-14)
    def test_09_reaction_uses_full_inertia_not_just_pressure_sign(self):
        m=self.make();M=np.array([[2.,.3],[.3,1.]])
        n=FractionalCavityNetwork(m.C,M,m.G,[],.01,m.p,[0.,-.2],m.q)
        r=self.run_event(n,other_forces=[0.,.2])
        self.assertAlmostEqual(r.near_reactions[0],.02+.3*.2,places=12)
        self.assertAlmostEqual(n.v[0],0.,places=13)
    def test_10_occupied_fields_and_held_contact_conserve_total_energy(self):
        edge=TimedCavityConnection(0,4,1.,.037,((.037,.01),),((.037,-.02),))
        m=self.make(edges=[edge]);e=m.stored_energy;r=self.run_event(m)
        self.assertGreater(m.wave_energy,0.);self.assertAlmostEqual(m.stored_energy,e,places=12)
        self.assertAlmostEqual(r.step_result.contact.contact_work,0.,places=13)
    def test_11_source_and_force_work_are_not_hidden_in_contact(self):
        m=self.make();e=m.stored_energy
        r=self.run_event(m,volume_sources=[.01,0.,0.,0.,0.],other_forces=[-.01,.02])
        s=r.step_result.contact
        self.assertAlmostEqual(m.stored_energy-e,s.network_step.external_work,places=12)
        self.assertAlmostEqual(s.contact_work,0.,places=13)
    def test_12_finite_occupied_wave_can_bring_held_load_to_zero(self):
        edge=TimedCavityConnection(0,4,1.,1.,((1.,0.),),((1.,.05),))
        m=self.make(h=.3,edges=[edge]);m.v[1]=0.;e=m.stored_energy
        r=self.run_event(m)
        self.assertEqual(r.possible_first,(('load_zero',0),));self.bracket(r,2/11)
        self.assertAlmostEqual(m.stored_energy,e,places=12)
    def test_13_stored_front_limits_both_kinds_of_event_search(self):
        m=self.make(edges=[TimedCavityConnection(0,4,1.,.003)])
        r=self.run_event(m)
        self.assertEqual(r.status,'clear');self.assertAlmostEqual(r.horizon,.003)
    def test_14_small_real_normal_velocity_is_not_silently_projected(self):
        m=self.make();m.v[0]=1e-12
        with self.assertRaises(ArrivalResolutionRequired):self.run_event(m)
        self.assertEqual(m.v[0],1e-12);self.assertEqual(m.time,0.)
    def test_15_negative_initial_load_does_not_become_a_tensile_contact(self):
        m=self.make();m.p[0]=.02
        with self.assertRaises(ArrivalResolutionRequired):self.run_event(m)
        self.assertEqual(m.time,0.)
    def test_16_zero_or_unresolved_tiny_load_does_not_choose_a_mode_by_itself(self):
        for p0 in (0.,-1e-14):
            m=self.make();m.p[0]=p0;old=copy.deepcopy(m)
            with self.assertRaises(ArrivalResolutionRequired):self.run_event(m)
            self.assertEqual(m.time,0.);np.testing.assert_array_equal(m.v,old.v)
            np.testing.assert_array_equal(m.q,old.q)
    def test_17_dependent_contacts_do_not_receive_an_arbitrary_load_split(self):
        m=self.make()
        with self.assertRaises(ArrivalResolutionRequired):
            approach_held_event(m,.05,[[1.,0.],[2.,0.]],[0.,0.],[0,1])
    def test_18_omitted_touching_constraint_or_bad_index_is_rejected(self):
        m=self.make();m.q[1]=0.;m.v[1]=0.
        with self.assertRaises(ArrivalResolutionRequired):self.run_event(m)
        with self.assertRaises(ValueError):approach_held_event(self.make(),.05,self.J,[0.,0.],[True])
    def test_19_uncertified_turning_preserves_all_states_and_queues(self):
        edge=TimedCavityConnection(0,4,1.,1.,((1.,0.),),((1.,0.),))
        m=self.make(h=.2,edges=[edge]);m.q[1]=.01;m.v[1]=0.;old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):self.run_event(m,other_forces=[0.,-1.])
        for name in ('p','q','v'):np.testing.assert_array_equal(getattr(m,name),getattr(old,name))
        self.assertEqual(m.time,old.time)
        self.assertEqual(list(m.lines[0].left),list(old.lines[0].left))
        self.assertEqual(list(m.lines[0].right),list(old.lines[0].right))
    def test_20_failed_root_refinement_does_not_commit_partial_contact_motion(self):
        m=self.make();m.q[1]=.02;old=copy.deepcopy(m)
        with self.assertRaises(ArithmeticError):self.run_event(m,max_iterations=1)
        self.assertEqual(m.time,0.);np.testing.assert_array_equal(m.q,old.q)
    def test_21_normal_rescaling_changes_reaction_units_not_event_or_force(self):
        m=self.make();m.q[1]=.02;n=copy.deepcopy(m)
        a=self.run_event(m)
        b=approach_held_event(n,.05,np.diag([3.,2.]),[0.,0.],[0])
        self.assertAlmostEqual(a.local_lower,b.local_lower)
        self.assertAlmostEqual(a.near_reactions[0],3*b.near_reactions[0])
        np.testing.assert_allclose(m.v,n.v,atol=1e-13)
    def test_22_oblique_tangent_contact_needs_no_axis_aligned_hinge(self):
        m=FractionalCavityNetwork(np.ones(5),np.eye(2),np.zeros((5,2)),[],.01,
                                 np.zeros(5),[.1,.1],[.3,.2])
        r=approach_held_event(m,.01,[[-1.,1.]],[.1],[0],other_forces=[1.,-1.])
        np.testing.assert_allclose(m.v,[.1,.1],atol=1e-13)
        self.assertAlmostEqual(r.near_reactions[0],1.,places=12)
        self.assertAlmostEqual(r.near_gaps[0],0.,places=13)
    def test_23_reaction_derivative_bound_dominates_new_prefix_derivatives(self):
        edge=TimedCavityConnection(0,4,1.,1.,((1.,0.),),((1.,.05),))
        m=self.make(h=.3,edges=[edge]);m.v[1]=0.
        f=HeldContactFamily(m,self.J,np.zeros(2),(0,),np.zeros(5),np.zeros(2),1e-11)
        upper,lower=f.bounds(.3)
        self.assertLess(upper[1],0.)
        for h in (.01,.1,.25):
            d=(f.values(h+1e-6)[1]-f.values(h-1e-6)[1])/2e-6
            self.assertLessEqual(d,upper[1]+1e-8)
    def test_24_load_zero_bracket_does_not_execute_release_or_stop_other_flap(self):
        m=self.make();r=self.run_event(m,volume_sources=[1.,0.,0.,0.,0.])
        self.assertGreater(r.near_reactions[0],0.);self.assertGreater(m.q[1],0.)
        self.assertEqual(m.v[1],-1.);self.assertAlmostEqual(m.q[0],0.,places=13)
        self.assertAlmostEqual(m.v[0],0.,places=13)
        self.assertLess(m.time,r.local_lower)
    def test_25_coordinate_change_preserves_held_branch_event_and_work(self):
        m=self.make();m.q[1]=.02;S=np.array([[2.,.2],[.1,.3]]);inv=np.linalg.inv(S)
        n=FractionalCavityNetwork(m.C,inv.T@m.M@inv,m.G@inv,[],.05,m.p,S@m.v,S@m.q)
        a=self.run_event(m)
        b=approach_held_event(n,.05,self.J@inv,[0.,0.],[0])
        self.assertAlmostEqual(a.local_lower,b.local_lower)
        np.testing.assert_allclose(n.v,S@m.v,atol=1e-13)
        self.assertAlmostEqual(n.stored_energy,m.stored_energy,places=12)
    def test_26_positive_midpoint_reaction_and_energy_do_not_prove_whole_step_contact(self):
        edge=TimedCavityConnection(0,4,1.,1.,((1.,0.),),((1.,.05),))
        m=self.make(h=.3,edges=[edge]);m.v[1]=0.;old=copy.deepcopy(m)
        trial=old.step(.3,self.J,[0.,0.])
        self.assertGreater(trial.contact.reactions[0],0.)
        self.assertLess(-old.p[0],0.)
        self.assertAlmostEqual(old.stored_energy,m.stored_energy,places=12)
        r=self.run_event(m)
        self.bracket(r,2/11);self.assertGreater(r.near_reactions[0],0.)
        self.assertLess(m.time,.3)


if __name__=='__main__':unittest.main(verbosity=2)
