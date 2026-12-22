"""Conservative Gauss slabs with affine packet transport; no empirical scaling."""
import copy
from fractions import Fraction
import math
import unittest
import numpy as np
from gauss_wave_transport import AffineDelay,AffineCavityConnection,GaussCavityNetwork
from fractional_wave_transport import FractionalCavityNetwork,TimedCavityConnection
from certified_contact_arrival import ArrivalResolutionRequired,approach_first_arrival


class GaussWaveTests(unittest.TestCase):
    def make(self,h=.01,edges=(),coupled=True):
        G=np.zeros((5,2))
        if coupled:G[0,0]=1.
        return GaussCavityNetwork(np.ones(5),np.eye(2),G,edges,h,np.zeros(5),[0.,0.],[0.,.5])
    def test_01_affine_packet_energy_includes_the_slope(self):
        self.assertAlmostEqual(AffineDelay.packet_energy(2.,-1.,1.),2/3)
        self.assertGreater(AffineDelay.packet_energy(2.,-1.,1.),2*((-1+1)/2)**2)
    def test_02_prefix_split_obeys_exact_packet_energy_ledger(self):
        d=AffineDelay(1.,((1.,-1.,1.),),((1.,.2,-.1),));h=.3;e=d.energy
        nodes=GaussCavityNetwork.nodes
        incoming=np.array([d.arrivals_at(h*t) for t in nodes])
        left=(.1,.2);right=(-.3,.1)
        emitted=AffineDelay.packet_energy(h,*left)+AffineDelay.packet_energy(h,*right)
        arrived=h*float(np.mean(np.sum(incoming**2,axis=1)))
        d.advance(h,left,right)
        self.assertAlmostEqual(d.energy-e,emitted-arrived,places=13)
    def test_03_partial_consumption_preserves_the_original_affine_field(self):
        d=AffineDelay(1.,((1.,-1.,1.),),((1.,0.,0.),));d.advance(.3,(0.,0.),(0.,0.))
        self.assertAlmostEqual(d.right[0][0],.7);self.assertAlmostEqual(d.right[0][1],-.4)
        self.assertEqual(d.right[0][2],1.)
    def test_04_signed_real_profiles_are_not_replaced_by_phasor_real_parts(self):
        d=AffineDelay(1.,((1.,-1.,1.),),((1.,1.,-1.),))
        self.assertAlmostEqual(d.energy,2/3)
        with self.assertRaises(ValueError):AffineDelay(1.,((1.,1j,0.),))
    def test_05_invalid_profile_duration_is_not_rounded(self):
        with self.assertRaises(ValueError):AffineDelay(.037,((.04,0.,0.),))
        with self.assertRaises(ValueError):AffineDelay(0.)
    def test_06_delay_is_not_an_integer_number_of_steps(self):
        d=AffineDelay(.037)
        for _ in range(3):d.advance(.01,(.1,.2),(-.2,.1))
        self.assertAlmostEqual(d.front_limit,.007)
        m=self.make();m.time=Fraction(1);tiny=2.**-60
        m.step(tiny)
        self.assertEqual(m.time,Fraction(1)+Fraction(tiny))
        self.assertEqual(float(m.time),1.)  # Exact clock progressed despite float display resolution.
    def test_07_closed_node_energy_is_conserved(self):
        m=self.make();m.p[0]=.2;m.v[0]=-.1;e=m.stored_energy
        for _ in range(20):m.step(.01)
        self.assertAlmostEqual(m.stored_energy,e,places=13)
    def test_08_constant_acceleration_has_exact_coordinate_update(self):
        m=self.make(h=.1,coupled=False);m.v[0]=.2
        m.step(.1,other_forces=[2.,0.])
        self.assertAlmostEqual(m.q[0],.1*.2+.1**2,places=14)
    def test_09_cubic_opening_coefficient_is_one_sixth_not_one_fourth(self):
        m=self.make();m.step(.01,np.eye(2),[0.,0.],volume_sources=[1.,0.,0.,0.,0.])
        self.assertAlmostEqual(m.q[0]/.01**3,1/6,delta=1e-6)
        self.assertGreater(abs(m.q[0]/.01**3-.25),.08)
    def test_10_isolated_node_global_error_has_fourth_order(self):
        errors=[]
        for h in (.1,.05):
            m=self.make(h=h)
            for _ in range(round(1/h)):m.step(h,volume_sources=[1.,0.,0.,0.,0.])
            errors.append(abs(m.q[0]-(1-math.sin(1))))
        self.assertGreater(errors[0]/errors[1],15.)
        self.assertLess(errors[0]/errors[1],17.)
    def test_11_gauss_weighted_source_and_force_work_balance(self):
        m=self.make();m.v[1]=.2;e=m.stored_energy
        volume=m.C*m.p+m.G@m.q
        r=m.step(.01,volume_sources=[.1,0.,0.,0.,0.],other_forces=[.02,.03])
        self.assertAlmostEqual(m.stored_energy-e,r.external_work,places=13)
        np.testing.assert_allclose(m.C*m.p+m.G@m.q-volume,[.001,0.,0.,0.,0.],atol=1e-14)
    def test_12_affine_incoming_and_outgoing_packets_conserve_total_energy(self):
        edge=AffineCavityConnection(0,4,1.,.037,((.037,.01,.02),),((.037,.05,-.01),))
        m=self.make(edges=[edge]);e=m.stored_energy;r=m.step(.01)
        self.assertAlmostEqual(m.stored_energy,e,places=13)
        self.assertGreater(abs(m.lines[0].right[-1][2]-m.lines[0].right[-1][1]),0.)
    def test_13_returned_affine_fields_and_unequal_delays_keep_the_energy_ledger(self):
        edges=[AffineCavityConnection(0,4,1.,.037,((.037,.01,.02),),((.037,-.01,.01),)),
               AffineCavityConnection(1,3,1.7,.031,((.031,-.02,.01),),((.031,.01,-.01),))]
        m=self.make(h=.005,edges=edges);m.p[2]=.01;e=m.stored_energy
        for _ in range(60):m.step(.005)
        self.assertAlmostEqual(m.stored_energy,e,places=12)
        self.assertGreater(m.time,.037)
    def test_14_seated_outlet_can_coexist_with_opening_inlet(self):
        m=self.make();m.G[4,1]=-.5;m.A[:5,5:]=-m.G;m.A[5:,:5]=m.G.T
        m.p[0]=-.02;m.p[4]=-.04
        r=m.step(.01,np.eye(2),[0.,0.],held_indices=[0])
        self.assertAlmostEqual(m.q[0],0.,places=14);self.assertGreater(m.v[1],0.)
        self.assertTrue(np.all(r.stage_reactions[:,0]>0))
    def test_15_other_flap_velocity_is_not_reset_during_opening(self):
        m=self.make();m.v[1]=.2
        m.step(.01,np.eye(2),[0.,0.],volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(m.v[1],.2);self.assertGreater(m.q[1],.5)
    def test_16_remaining_loaded_contact_and_cubic_opening_are_compatible(self):
        m=self.make();m.G[4,1]=1.;m.A[:5,5:]=-m.G;m.A[5:,:5]=m.G.T
        m.p[4]=-.02;m.q[1]=0.;e=m.stored_energy
        r=m.step(.01,np.eye(2),[0.,0.],held_indices=[1],volume_sources=[1.,0.,0.,0.,0.])
        self.assertGreater(m.q[0],0.);self.assertAlmostEqual(m.q[1],0.,places=14)
        self.assertGreater(r.dense_load_minima[0],0.)
        self.assertAlmostEqual(m.stored_energy-e,r.external_work,places=13)
    def test_17_positive_stage_mean_cannot_hide_late_tensile_contact(self):
        edge=AffineCavityConnection(0,4,1.,1.,((1.,0.,0.),),((1.,.05,.05),))
        m=self.make(h=.3,edges=[edge]);m.p[0]=-.02;old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):m.step(.3,np.eye(2),[0.,0.],held_indices=[0])
        np.testing.assert_array_equal(m.p,old.p);self.assertEqual(m.time,0.)
        self.assertEqual(list(m.lines[0].left),list(old.lines[0].left))
    def test_18_positive_gap_endpoints_do_not_hide_an_interior_crossing(self):
        m=self.make(h=1.,coupled=False);m.q[0]=.1;m.v[0]=-1.
        with self.assertRaises(ArrivalResolutionRequired):m.step(1.,[[1.,0.]],[0.],other_forces=[2.,0.])
        self.assertEqual(m.time,0.);self.assertEqual(m.v[0],-1.)
    def test_19_initial_impact_cannot_be_replaced_by_an_opening_endpoint(self):
        m=self.make();m.v[0]=-.01
        with self.assertRaises(ArrivalResolutionRequired):m.step(.01,[[1.,0.]],[0.],other_forces=[10.,0.])
        self.assertEqual(m.v[0],-.01)
    def test_20_constant_packet_snapshot_conversion_preserves_state_and_energy(self):
        edge=TimedCavityConnection(0,4,1.,.037,((.037,.01),),((.037,.05),))
        G=np.zeros((5,2));G[0,0]=1.
        old=FractionalCavityNetwork(np.ones(5),np.eye(2),G,[edge],.01,np.zeros(5),[0.,0.],[.1,.5])
        old.step(.004);m=GaussCavityNetwork.from_constant_network(old)
        for name in ('p','q','v'):np.testing.assert_array_equal(getattr(m,name),getattr(old,name))
        self.assertEqual(m.time,old.time);self.assertAlmostEqual(m.stored_energy,old.stored_energy,places=14)
        m.step(.005);self.assertAlmostEqual(old.time,.004)
    def test_21_outgoing_trace_matches_ports_at_the_two_collocation_nodes(self):
        edge=AffineCavityConnection(0,4,1.,.037)
        m=self.make(edges=[edge]);r=m.step(.01,volume_sources=[1.,0.,0.,0.,0.])
        d,a,b=m.lines[0].right[-1]
        for i,t in enumerate(m.nodes):self.assertAlmostEqual((1-t)*a+t*b,r.stage_outgoing[i,0],places=13)
        # No claim of pointwise equality against quadratic pressure away from nodes.
        self.assertGreater(abs(a),1e-9)
    def test_22_outgoing_gradient_energy_is_not_discarded_as_a_constant_mean(self):
        edge=AffineCavityConnection(0,4,1.,.037)
        m=self.make(edges=[edge]);r=m.step(.01,volume_sources=[1.,0.,0.,0.,0.])
        d,a,b=m.lines[0].right[-1]
        self.assertGreater(AffineDelay.packet_energy(d,a,b),d*((a+b)/2)**2)
        self.assertAlmostEqual(r.energy_after-r.energy_before,r.external_work,places=13)
    def test_23_row_rescaling_does_not_change_opening_or_energy(self):
        m=self.make();n=copy.deepcopy(m)
        m.step(.01,np.eye(2),[0.,0.],volume_sources=[1.,0.,0.,0.,0.])
        n.step(.01,np.diag([3.,2.]),[0.,0.],volume_sources=[1.,0.,0.,0.,0.])
        np.testing.assert_allclose(n.q,m.q,atol=1e-14)
    def test_24_nonorthogonal_coordinates_preserve_the_physical_update(self):
        m=self.make();S=np.array([[1.,1.],[0.,1.]]);inv=np.linalg.inv(S)
        n=GaussCavityNetwork(m.C,inv.T@m.M@inv,m.G@inv,[],.01,m.p,S@m.v,S@m.q)
        m.step(.01,volume_sources=[1.,0.,0.,0.,0.]);n.step(.01,volume_sources=[1.,0.,0.,0.,0.])
        np.testing.assert_allclose(n.q,S@m.q,atol=1e-14)
        self.assertAlmostEqual(n.stored_energy,m.stored_energy,places=13)
    def test_25_complex_sources_and_dependent_contacts_are_not_repaired(self):
        with self.assertRaises(ValueError):self.make().step(.01,volume_sources=[1j,0.,0.,0.,0.])
        with self.assertRaises(ArrivalResolutionRequired):self.make().step(.01,[[1.,0.],[2.,0.]],[0.,0.],held_indices=[0,1])
        m=self.make();m.q[0]=.1
        with self.assertRaisesRegex(ValueError,'arrivals_at'):
            approach_first_arrival(m,.01,[[1.,0.]],[0.])
        self.assertEqual(m.time,0.)
    def test_26_tiny_positive_preload_is_not_silently_rounded_to_a_release_boundary(self):
        m=self.make();m.p[0]=-1e-14
        with self.assertRaises(ArrivalResolutionRequired):m.step(.01,[[1.,0.]],[0.],volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(m.p[0],-1e-14);self.assertEqual(m.time,0.)


if __name__=='__main__':unittest.main(verbosity=2)
