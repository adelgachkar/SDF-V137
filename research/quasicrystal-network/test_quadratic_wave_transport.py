"""Curvature energy, causal packets, dense-contact guards and independent errors."""
import copy
from fractions import Fraction
import math
import unittest
import numpy as np
from numpy.polynomial import Polynomial
from gauss_wave_transport import AffineDelay,AffineCavityConnection,GaussCavityNetwork
from fractional_wave_transport import FractionalCavityNetwork,TimedCavityConnection
from certified_contact_arrival import ArrivalResolutionRequired,approach_first_arrival
from returned_wave_convergence import run_return_benchmark,observed_orders
from quadratic_wave_transport import (QuadraticDelay,QuadraticCavityConnection,
    QuadraticGaussNetwork,polynomial_minimum,scalar_quadratic_gauss_prefix,
    scalar_quadratic_pressure_zeros,run_quadratic_return_benchmark)


class QuadraticWaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=[run_quadratic_return_benchmark(n) for n in (4,8,16,32,64,128)]
        cls.old=[run_return_benchmark(n) for n in (8,16,32,64,128)]
    def make(self,h=.01,edges=(),G=None,q=(0.,.5),v=(0.,0.),p=None):
        if G is None:
            G=np.zeros((5,2));G[0,0]=1.
        return QuadraticGaussNetwork(np.ones(5),np.eye(2),G,edges,h,
            np.zeros(5) if p is None else p,v,q)
    def test_01_packet_energy_retains_curvature(self):
        self.assertAlmostEqual(QuadraticDelay.packet_energy(2.,0.,0.,1.),2/5)
        self.assertGreater(QuadraticDelay.packet_energy(1.,1.,2.,3.),1.+4/3)
    def test_02_three_node_quadrature_integrates_squared_quadratic_exactly(self):
        coefficients=(.2,-.3,.4)
        values=[QuadraticDelay.value(coefficients,t) for t in QuadraticGaussNetwork.nodes]
        self.assertAlmostEqual(QuadraticGaussNetwork.weights@np.square(values),QuadraticDelay.packet_energy(1.,*coefficients),places=14)
    def test_03_two_old_nodes_are_blind_to_pure_curvature(self):
        values=[QuadraticDelay.value((0.,0.,1.),t) for t in GaussCavityNetwork.nodes]
        self.assertTrue(all(abs(v)<1e-15 for v in values))
        self.assertAlmostEqual(QuadraticDelay.packet_energy(1.,0.,0.,1.),.2)
    def test_04_partial_packet_preserves_the_same_quadratic_function(self):
        coefficients=(.1,-.2,.3)
        line=QuadraticDelay(1.,((1.,*coefficients),),((1.,0.,0.,0.),))
        line.advance(.3,(0.,0.,0.),(0.,0.,0.))
        for t in (0.,.2,.6):
            self.assertAlmostEqual(line.arrivals_at(t)[1],QuadraticDelay.value(coefficients,.3+t),places=14)
    def test_05_packet_split_has_the_exact_incoming_outgoing_energy_ledger(self):
        line=QuadraticDelay(1.,((1.,.2,-.3,.4),),((1.,-.1,.2,-.3),));before=line.energy
        h=.3;left=(.1,.2,.3);right=(-.2,.1,-.1)
        incoming=np.array([line.arrivals_at(h*t) for t in QuadraticGaussNetwork.nodes])
        consumed=h*float(QuadraticGaussNetwork.weights@np.sum(incoming**2,axis=1))
        emitted=QuadraticDelay.packet_energy(h,*left)+QuadraticDelay.packet_energy(h,*right)
        line.advance(h,left,right)
        self.assertAlmostEqual(line.energy-before,emitted-consumed,places=14)
    def test_06_affine_embedding_does_not_drop_slope_energy(self):
        a,b=-.2,.4
        self.assertAlmostEqual(QuadraticDelay.packet_energy(.7,(a+b)/2,(b-a)/2,0.),AffineDelay.packet_energy(.7,a,b),places=14)
    def test_07_invalid_or_complex_fields_are_not_silently_repaired(self):
        with self.assertRaises(ValueError):QuadraticDelay(1.,((Fraction(1),0.,0.,1j),))
        with self.assertRaises(ValueError):QuadraticDelay(1.,((1.,0.,0.),))
        with self.assertRaises(ValueError):QuadraticDelay(.037,((.04,0.,0.,0.),))
        line=QuadraticDelay(1.);old=copy.deepcopy(line)
        with self.assertRaises(ValueError):line.advance(.1,(0.,0.,1j),(0.,0.,0.))
        self.assertEqual(line.right,old.right)
    def test_08_tiny_remainder_and_exact_clock_are_not_discarded(self):
        tiny=Fraction(1,2**60);line=QuadraticDelay(1.,((1.,1.,2.,3.),))
        line.advance(1-tiny,(0.,0.,0.),(0.,0.,0.))
        self.assertEqual(line.right[0][0],tiny)
        self.assertGreater(line.right[0][2],0.);self.assertGreater(line.right[0][3],0.)
        m=self.make();m.time=Fraction(1);m.step(tiny)
        self.assertEqual(m.time,1+tiny);self.assertEqual(float(m.time),1.)
    def test_09_tableau_satisfies_gauss_moments_and_quadratic_energy_identity(self):
        b=QuadraticGaussNetwork.weights;A=QuadraticGaussNetwork.tableau;c=QuadraticGaussNetwork.nodes
        for k in range(6):self.assertAlmostEqual(b@(c**k),1/(k+1),places=14)
        np.testing.assert_allclose(b[:,None]*A+b[None,:]*A.T,np.outer(b,b),atol=1e-16)
    def test_10_outgoing_trace_matches_all_three_ports_at_nodes(self):
        m=self.make(edges=[QuadraticCavityConnection(0,4,1.,.037)])
        r=m.step(.01,volume_sources=[1.,0.,0.,0.,0.]);packet=m.lines[0].right[-1]
        for i,t in enumerate(m.nodes):
            self.assertAlmostEqual(QuadraticDelay.value(packet[1:],t),r.stage_outgoing[i,0],places=14)
        self.assertNotEqual(packet[-1],0.)
        self.assertAlmostEqual(r.energy_after-r.energy_before,r.external_work,places=14)
    def test_11_multiple_unequal_delays_keep_total_energy_and_sources_work(self):
        edges=[QuadraticCavityConnection(0,4,1.,.037,((.037,.01,.02,-.01),),((.037,-.02,.01,.03),)),
               QuadraticCavityConnection(1,3,1.7,.031,((.031,.02,-.01,.01),),((.031,.01,.02,-.01),))]
        G=np.array([[1.,.2],[-.1,.3],[.4,0.],[0.,-.2],[-.5,1.]])
        m=self.make(h=.005,edges=edges,G=G,p=[.01,-.02,.03,-.01,.02],q=(.1,.5),v=(.1,-.1))
        start=m.stored_energy;work=0.;end=Fraction(.12);steps=0
        while m.time<end:
            r=m.step(min(Fraction(.005),end-m.time),volume_sources=[.01,0.,0.,0.,0.],other_forces=[.02,-.01])
            work+=r.external_work;steps+=1
            self.assertAlmostEqual(r.energy_after-r.energy_before,r.external_work,places=13)
            self.assertLess(steps,10000)
        self.assertAlmostEqual(m.stored_energy-start,work,places=12)
        self.assertTrue(all(all(v==0 for v in line.coverage_residuals) for line in m.lines))
    def test_12_reciprocal_volume_invariant_and_external_work(self):
        m=self.make();m.v[1]=.2;old=m.C*m.p+m.G@m.q;energy=m.stored_energy
        r=m.step(.01,volume_sources=[.1,0.,0.,0.,0.],other_forces=[.02,.03])
        np.testing.assert_allclose(m.C*m.p+m.G@m.q-old,[.001,0.,0.,0.,0.],atol=1e-14)
        self.assertAlmostEqual(m.stored_energy-energy,r.external_work,places=14)
    def test_13_isolated_node_has_sixth_order_before_roundoff(self):
        errors=[]
        for h in (.2,.1):
            m=self.make(h=h,p=[.2,0.,0.,0.,0.],v=(.1,0.))
            for _ in range(round(1/h)):m.step(h)
            errors.append(abs(m.p[0]-(.2*math.cos(1)-.1*math.sin(1))))
        self.assertGreater(errors[0]/errors[1],60.);self.assertLess(errors[0]/errors[1],68.)
    def test_14_unconstrained_endpoint_retains_the_cubic_one_sixth_coefficient(self):
        m=self.make();m.step(.01,volume_sources=[1.,0.,0.,0.,0.])
        self.assertAlmostEqual(m.q[0]/.01**3,1/6,delta=1e-6)
    def test_15_cubic_release_dense_extension_can_reject_without_repairing_it(self):
        m=self.make();old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):m.step(.01,[[1.,0.]],[0.],volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(m.time,0.);np.testing.assert_array_equal(m.q,old.q)
        # Exact q(t)=t-sin(t)>0. This rejection is numerical, not a physical exclusion.
        self.assertGreater(.01-math.sin(.01),0.)
        free=self.make();r=free.step(.01,volume_sources=[1.,0.,0.,0.,0.])
        derivative_coeff=np.linalg.solve(np.vander(free.nodes,increasing=True),r.stage_pressures[:,0])
        theta2=.01**2*derivative_coeff[0]/2
        self.assertAlmostEqual(theta2/.01**5,-1/240,delta=1e-6)
    def test_16_loaded_outlet_and_open_inlet_coexist(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=-.5
        m=self.make(G=G,p=[-.02,0.,0.,0.,-.04]);scaled=copy.deepcopy(m)
        r=m.step(.01,np.eye(2),[0.,0.],held_indices=[0])
        scaled.step(.01,np.diag([3.,2.]),[0.,0.],held_indices=[0])
        self.assertAlmostEqual(m.q[0],0.,places=14);self.assertGreater(m.v[1],0.)
        self.assertTrue(np.all(r.stage_reactions[:,0]>0))
        np.testing.assert_allclose(scaled.q,m.q,atol=1e-14)
        np.testing.assert_allclose(scaled.p,m.p,atol=1e-14)
    def test_17_other_held_contact_and_already_open_flap_keep_the_energy_ledger(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.
        m=self.make(G=G,p=[0.,0.,0.,0.,-.02],q=(.01,0.));before=m.stored_energy
        r=m.step(.01,np.eye(2),[0.,0.],held_indices=[1],volume_sources=[1.,0.,0.,0.,0.])
        self.assertGreater(m.q[0],.01);self.assertAlmostEqual(m.q[1],0.,places=14)
        self.assertGreater(r.dense_load_minima[0],0.)
        self.assertAlmostEqual(m.stored_energy-before,r.external_work,places=14)
    def test_18_tensile_held_load_rejects_atomically(self):
        edge=QuadraticCavityConnection(0,4,1.,1.,(),((1.,.05,0.,0.),))
        m=self.make(h=.3,edges=[edge],p=[-.02,0.,0.,0.,0.]);old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):m.step(.3,np.eye(2),[0.,0.],held_indices=[0])
        self.assertEqual(m.time,0.);np.testing.assert_array_equal(m.p,old.p)
        self.assertEqual(m.lines[0].left,old.lines[0].left)
    def test_19_initial_impact_or_positive_preload_is_not_erased(self):
        m=self.make(v=(-.01,0.))
        with self.assertRaises(ArrivalResolutionRequired):m.step(.01,[[1.,0.]],[0.],other_forces=[10.,0.])
        self.assertEqual(m.v[0],-.01)
        m=self.make(p=[-1e-14,0.,0.,0.,0.])
        with self.assertRaises(ArrivalResolutionRequired):m.step(.01,[[1.,0.]],[0.],volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(m.p[0],-1e-14)
    def test_20_quartic_minimum_does_not_trust_positive_stage_samples(self):
        q=Polynomial([-.25,1.])**2*Polynomial([1.,0.,1.])-.001
        self.assertTrue(all(q(t)>0 for t in (0.,*QuadraticGaussNetwork.nodes,1.)))
        self.assertAlmostEqual(polynomial_minimum(q.coef),-.001,places=14)
    def test_21_actual_collocation_step_rejects_hidden_quartic_penetration(self):
        q=Polynomial([-.25,1.])**2*Polynomial([1.,0.,1.])-.001
        theta=QuadraticGaussNetwork.nodes
        a=(q.deriv(3)(theta)+q.deriv(2)(theta)+q.deriv()(theta))/2
        basis=np.column_stack((np.ones(3),2*theta-1,6*theta*theta-6*theta+1))
        coefficients=np.linalg.solve(basis,a)
        edge=QuadraticCavityConnection(0,4,1.,1.,(),((1.,*coefficients),))
        m=self.make(h=1.,edges=[edge],p=[q.deriv(2)(0.),0.,0.,0.,0.],q=(q(0.),.5),v=(q.deriv()(0.),0.))
        with self.assertRaises(ArrivalResolutionRequired):m.step(1.,[[1.,0.]],[0.])
        self.assertEqual(m.time,0.)
    def test_22_affine_snapshot_conversion_preserves_state_fields_and_energy(self):
        edge=AffineCavityConnection(0,4,1.,.037,((.037,.01,.02),),((.037,-.02,.03),))
        old=GaussCavityNetwork(np.ones(5),np.eye(2),np.zeros((5,2)),[edge],.01,np.zeros(5),[0.,0.],[.1,.5])
        old.step(.004);m=QuadraticGaussNetwork.from_affine_network(old)
        for name in ('p','q','v'):np.testing.assert_array_equal(getattr(m,name),getattr(old,name))
        self.assertEqual(m.time,old.time);self.assertAlmostEqual(m.stored_energy,old.stored_energy,places=14)
        for t in (0.,.002):np.testing.assert_allclose(m.arrivals_at(t),old.arrivals_at(t),atol=1e-14)
        m.step(.003);self.assertEqual(old.time,Fraction(.004))
    def test_23_constant_snapshot_and_legacy_event_helpers_are_explicit(self):
        edge=TimedCavityConnection(0,4,1.,.037)
        old=FractionalCavityNetwork(np.ones(5),np.eye(2),np.zeros((5,2)),[edge],.01,np.zeros(5),[0.,0.],[.1,.5])
        old.step(.004);m=QuadraticGaussNetwork.from_constant_network(old)
        self.assertEqual(m.time,old.time)
        with self.assertRaisesRegex(ValueError,'arrivals_at'):approach_first_arrival(m,.01,[[1.,0.]],[0.])
        with self.assertRaises(ValueError):QuadraticGaussNetwork.from_affine_network(m)
    def test_24_nonorthogonal_coordinates_preserve_the_physical_update(self):
        m=self.make(q=(.1,.5));S=np.array([[1.,1.],[0.,1.]]);inv=np.linalg.inv(S)
        n=QuadraticGaussNetwork(m.C,inv.T@m.M@inv,m.G@inv,[],.01,m.p,S@m.v,S@m.q)
        m.step(.01,volume_sources=[1.,0.,0.,0.,0.]);n.step(.01,volume_sources=[1.,0.,0.,0.,0.])
        np.testing.assert_allclose(n.q,S@m.q,atol=1e-14)
        self.assertAlmostEqual(n.stored_energy,m.stored_energy,places=14)
    def test_25_scalar_quadratic_prefix_matches_a_full_network_step(self):
        tau=.73;A=.02;B=.03;D=-.01
        coeff=(A+B*tau/2+D*tau*tau/3,B*tau/2+D*tau*tau/2,D*tau*tau/6)
        for C,Z,h in ((1.,1.,.01),(2.,.5,.04),(.7,1.3,.1)):
            edge=QuadraticCavityConnection(0,4,Z,tau,(),((tau,*(x/math.sqrt(Z) for x in coeff)),))
            m=QuadraticGaussNetwork(np.full(5,C),np.eye(2),np.zeros((5,2)),[edge],h,
                [.1,0.,0.,0.,0.],[0.,0.],[.1,.5]);m.step(h)
            self.assertAlmostEqual(m.p[0],scalar_quadratic_gauss_prefix(.1,A,B,D,1/(C*Z),h),places=14)
    def test_26_scalar_marker_roots_are_diagnostics_not_installed_states(self):
        roots=scalar_quadratic_pressure_zeros(.1,-.1,.02,.01,1.,.7)
        self.assertEqual(len(roots),1)
        self.assertAlmostEqual(scalar_quadratic_gauss_prefix(.1,-.1,.02,.01,1.,roots[0]),0.,places=14)
    def test_27_same_initial_history_and_energy_hold_on_all_meshes(self):
        self.assertTrue(all(r.initial_history_error==0 and r.steps==3*r.cells for r in self.rows))
        self.assertTrue(all(r.relative_energy_error<1e-12 and r.antisymmetry_error<1e-12 for r in self.rows))
    def test_28_returned_field_has_observed_third_order(self):
        self.assertTrue(all(2.8<p<3.1 for p in observed_orders(self.rows,'incoming_error')))
        self.assertTrue(all(new.incoming_error<old.incoming_error for new,old in zip(self.rows[1:],self.old)))
    def test_29_endpoint_sixth_order_is_not_extrapolated_through_roundoff(self):
        self.assertTrue(all(5.9<p<6.1 for p in observed_orders(self.rows[:4],'pressure_error')))
        self.assertTrue(all(r.pressure_error<5e-14 for r in self.rows[-2:]))
    def test_30_marker_improves_but_need_not_decrease_monotonically(self):
        self.assertTrue(all(new.marker_error<old.marker_error for new,old in zip(self.rows[1:],self.old)))
        self.assertGreater(self.rows[3].marker_error,self.rows[2].marker_error)
        self.assertTrue(all(r.marker_error/r.max_step**4<.001 for r in self.rows))
        # Empirical envelope, NOT a theorem or a chosen physical correction.
    def test_31_invalid_benchmark_or_scalar_data_is_rejected(self):
        with self.assertRaises(ValueError):run_quadratic_return_benchmark(12)
        with self.assertRaises(ValueError):run_quadratic_return_benchmark(8,returns=1)
        with self.assertRaises(ValueError):scalar_quadratic_gauss_prefix(0.,0.,0.,0.,-1.,.1)
        with self.assertRaises(ValueError):self.make().step(.01,volume_sources=[1j,0.,0.,0.,0.])


if __name__=='__main__':unittest.main(verbosity=2)
