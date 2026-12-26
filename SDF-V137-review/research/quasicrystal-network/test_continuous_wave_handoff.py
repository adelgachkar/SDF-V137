"""Continuous state and boundary fields must be handed off as one trajectory."""
import copy
from fractions import Fraction
import math
import unittest
import numpy as np
from certified_contact_arrival import ArrivalResolutionRequired
from quadratic_wave_transport import QuadraticGaussNetwork,QuadraticCavityConnection,QuadraticDelay
from continuous_wave_handoff import StateSpacePacket,StateSpaceDelay,handoff_certified_release


class ContinuousHandoffTests(unittest.TestCase):
    def make(self,h=.1,G=None,p=None,q=(0.,.5),v=(0.,0.),edges=()):
        if G is None:
            G=np.zeros((5,2));G[0,0]=1.
        return QuadraticGaussNetwork(np.ones(5),np.eye(2),G,edges,h,np.zeros(5) if p is None else p,v,q)
    def unit(self,m=None,duration=.1,normals=((1.,0.),),offsets=(0.,)):
        if m is None:m=self.make()
        return handoff_certified_release(m,duration,normals,offsets,[0],0,volume_sources=[1.,0.,0.,0.,0.])
    def occupied(self):
        tau=.3;A=.1;B=.2;D=-.1
        coeff=(A+B*tau/2+D*tau*tau/3,B*tau/2+D*tau*tau/2,D*tau*tau/6)
        edge=QuadraticCavityConnection(0,4,1.,tau,(),((tau,*coeff),))
        return self.make(edges=[edge])
    def transfer(self,m):return handoff_certified_release(m,.05,[[1.,0.]],[0.],[0],0)
    def test_01_quadratic_lift_preserves_values_and_energy(self):
        raw=(.7,.2,-.3,.4);p=StateSpacePacket.from_quadratic(raw)
        for theta in (0.,.13,.6,1.):self.assertAlmostEqual(p.value(Fraction(.7)*Fraction(theta)),QuadraticDelay.value(raw[1:],theta),places=13)
        self.assertAlmostEqual(p.energy,QuadraticDelay.packet_energy(*raw),places=13)
    def test_02_exponential_packet_has_its_analytic_integrated_energy(self):
        p=StateSpacePacket(.8,[[-.7]],[1.],[1.])
        self.assertAlmostEqual(p.energy,.8*(1-math.exp(-1.4))/1.4,places=14)
    def test_03_oscillatory_packet_retains_sign_and_full_energy(self):
        p=StateSpacePacket(1.,[[0.,1.],[-1.,0.]],[0.,1.],[1.,0.])
        self.assertAlmostEqual(p.value(.4),math.sin(.4),places=14)
        self.assertAlmostEqual(p.energy,.5-math.sin(2)/4,places=14)
        neg=StateSpacePacket(1.,p.K,p.initial,-p.row)
        self.assertAlmostEqual(neg.value(.4),-p.value(.4));self.assertAlmostEqual(neg.energy,p.energy)
    def test_04_prefix_and_remainder_split_the_same_field_and_energy(self):
        p=StateSpacePacket.from_quadratic((.7,.2,-.3,.4));h=Fraction(.2)
        first=p.prefix(h);rest=p.remainder(h)
        self.assertAlmostEqual(first.energy+rest.energy,p.energy,places=13)
        for t in (Fraction(0),Fraction(.1),Fraction(.3)):
            self.assertAlmostEqual(rest.value(t),p.value(h+t),places=13)
    def test_05_tiny_packet_remainder_is_not_discarded(self):
        p=StateSpacePacket.from_quadratic((1.,1.,.2,.3));tiny=Fraction(1,2**60)
        rest=p.remainder(1-tiny)
        self.assertEqual(rest.duration,tiny);self.assertGreater(rest.energy,0.)
        self.assertGreater(np.linalg.norm(rest.K),0.)
    def test_06_invalid_generators_and_complex_fields_are_rejected(self):
        with self.assertRaises(ValueError):StateSpacePacket(0.,[[0.]],[1.],[1.])
        with self.assertRaises(ValueError):StateSpacePacket(1.,[[0.]],[1j],[1.])
        with self.assertRaises(ValueError):StateSpacePacket(1.,[[0.,1.]],[1.],[1.])
        p=StateSpacePacket(1.,[[0.]],[1.],[1.])
        with self.assertRaises(ValueError):p.value(2.)
    def test_07_packets_own_immutable_copies_of_real_coefficients(self):
        K=np.zeros((1,1));p=StateSpacePacket(1.,K,[1.],[1.]);K[0,0]=1.
        self.assertEqual(p.K[0,0],0.)
        with self.assertRaises(ValueError):p.K[0,0]=2.
    def test_08_delay_direction_and_wave_age_are_preserved(self):
        constant=lambda d,w:StateSpacePacket(d,[[0.]],[1.],[w])
        line=StateSpaceDelay(Fraction(1),(constant(1.,2.),),(constant(1.,3.),))
        new=line.shifted(.25,constant(.25,5.),constant(.25,-4.))
        self.assertEqual(new.arrivals_at(0.),(3.,2.))
        after=new.shifted(.75,constant(.75,0.),constant(.75,0.))
        self.assertEqual(after.arrivals_at(0.),(-4.,5.))
        self.assertEqual(after.coverage_residuals,(0,0))
    def test_09_delay_never_silently_normalizes_bad_coverage(self):
        p=StateSpacePacket(.5,[[0.]],[1.],[1.])
        with self.assertRaises(ValueError):StateSpaceDelay(Fraction(1),(p,),(p,))
        with self.assertRaises(ValueError):StateSpaceDelay(Fraction(1),(),())
    def test_10_unit_endpoint_matches_the_continuous_solution(self):
        r=self.unit();state=r.state
        self.assertAlmostEqual(state.p[0],math.sin(.1),places=14)
        self.assertAlmostEqual(state.v[0],1-math.cos(.1),places=14)
        self.assertAlmostEqual(state.q[0],.1-math.sin(.1),places=14)
        self.assertGreater(state.q[0],0.)
    def test_11_unit_work_and_node_energy_have_one_ledger(self):
        r=self.unit()
        self.assertAlmostEqual(r.external_work,1-math.cos(.1),places=14)
        self.assertAlmostEqual(r.state.stored_energy,r.external_work,places=14)
        self.assertAlmostEqual(r.total_energy_residual,0.,places=14)
    def test_12_source_state_clock_energy_and_occupied_history_stay_unchanged(self):
        m=self.occupied();old=copy.deepcopy(m);r=self.transfer(m)
        for name in ('p','q','v'):np.testing.assert_array_equal(getattr(m,name),getattr(old,name))
        self.assertEqual(m.time,0.);self.assertEqual(m.stored_energy,old.stored_energy)
        self.assertEqual(m.lines[0].left,old.lines[0].left)
        self.assertEqual(m.lines[0].right,old.lines[0].right)
        self.assertEqual(r.state.time,Fraction(.05))
    def test_13_occupied_field_pays_for_node_energy_without_external_work(self):
        m=self.occupied();r=self.transfer(m)
        self.assertEqual(r.external_work,0.);self.assertGreater(r.incoming_energy,r.outgoing_energy)
        self.assertAlmostEqual(r.state.cavity_energy+r.state.mechanical_energy,r.incoming_energy-r.outgoing_energy,places=14)
        for value in (r.total_energy_residual,r.node_energy_residual,r.field_energy_residual,r.conversion_energy_residual):
            self.assertLess(abs(value),1e-14)
        self.assertEqual(r.state.lines[0].coverage_residuals,(0,0))
        G=np.array([[1.,.2],[.1,.3],[.2,-.1],[-.2,.1],[-.5,.7]])
        edges=[QuadraticCavityConnection(0,4,1.,.037,(),((.037,.1,.01,-.01),)),
               QuadraticCavityConnection(1,3,1.7,.031,(),((.031,.03,-.01,.01),))]
        coupled=QuadraticGaussNetwork([.8,1.1,.9,1.3,1.],[[2.,.2],[.2,1.]],G,edges,.01,np.zeros(5),[0.,0.],[0.,.5])
        full=handoff_certified_release(coupled,.01,[[1.,0.]],[0.],[0],0)
        self.assertTrue(np.all(np.abs(full.state.p)>0))
        self.assertLess(abs(full.total_energy_residual),1e-14)
        self.assertTrue(all(line.coverage_residuals==(0,0) for line in full.state.lines))
    def test_14_ports_match_the_same_path_between_nodes_too(self):
        m=self.occupied();r=self.transfer(m)
        for theta in (0.,.17,.41,.73,.89,1.):
            t=r.certificate.horizon*Fraction(theta);p,_,_,_=r.path.evaluate(t)
            b=m.P.T@p-m.arrivals_at(t)
            packets=(r.state.lines[0].right[-1],r.state.lines[0].left[-1])
            for j,packet in enumerate(packets):self.assertAlmostEqual(packet.value(t)*m.sqrtZ[j],b[j],places=13)
    def test_15_emitted_nonpolynomial_trace_is_not_projected_to_quadratic(self):
        r=self.transfer(self.occupied());packet=r.state.lines[0].right[-1];h=r.certificate.horizon
        values=[packet.value(h*Fraction(k,2)) for k in (0,1,2)]
        polynomial=np.polynomial.polynomial.polyfit([0.,.5,1.],values,2)
        error=abs(packet.value(h/4)-np.polynomial.polynomial.polyval(.25,polynomial))
        self.assertGreater(error,1e-10)
    def test_16_new_handoff_does_not_bypass_the_old_gauss_guard(self):
        m=self.make(h=.01);r=self.unit(m,.01)
        self.assertGreater(r.state.q[0],0.)
        with self.assertRaises(ArrivalResolutionRequired):m.step(.01,[[1.,0.]],[0.],volume_sources=[1.,0.,0.,0.,0.])
        self.assertEqual(m.time,0.)
    def test_17_remaining_loaded_contact_stays_seated_without_projection(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.
        m=self.make(G=G,p=[0.,0.,0.,0.,-.02],q=(0.,0.))
        r=handoff_certified_release(m,.1,np.eye(2),[0.,0.],[0,1],0,volume_sources=[1.,0.,0.,0.,0.])
        self.assertGreater(r.state.q[0],0.);self.assertAlmostEqual(r.state.q[1],0.,places=14)
        self.assertAlmostEqual(r.state.v[1],0.,places=14)
        self.assertLess(np.linalg.norm(r.held_gap_residual),1e-14)
        self.assertLess(abs(r.total_energy_residual),1e-14)
    def test_18_other_flap_keeps_its_motion_and_energy(self):
        r=self.unit(self.make(v=(0.,.2)))
        self.assertEqual(r.state.v[1],.2);self.assertAlmostEqual(r.state.q[1],.52,places=14)
        self.assertAlmostEqual(r.state.mechanical_energy,.5*r.state.v[0]**2+.02,places=14)
    def test_19_nonorthogonal_coordinates_preserve_the_same_handoff(self):
        m=self.make();r=self.unit(m);S=np.array([[1.,1.],[0.,1.]]);inv=np.linalg.inv(S)
        n=QuadraticGaussNetwork(m.C,inv.T@m.M@inv,m.G@inv,[],.1,m.p,S@m.v,S@m.q)
        transformed=self.unit(n,normals=np.array([[1.,0.]])@inv)
        np.testing.assert_allclose(transformed.state.q,S@r.state.q,atol=1e-13)
        np.testing.assert_allclose(transformed.state.v,S@r.state.v,atol=1e-13)
        self.assertAlmostEqual(transformed.state.stored_energy,r.state.stored_energy,places=13)
    def test_20_first_front_caps_the_handoff_and_retains_the_next_arrival(self):
        edge=QuadraticCavityConnection(0,4,1.,.1,(),((.02,.1,0.,0.),(.08,.2,0.,0.)))
        m=self.make(edges=[edge]);r=handoff_certified_release(m,.08,[[1.,0.]],[0.],[0],0)
        self.assertEqual(r.state.time,Fraction(.02));self.assertAlmostEqual(r.state.arrivals_at(0.)[0],.2)
        self.assertEqual(r.state.lines[0].coverage_residuals,m.lines[0].coverage_residuals)
    def test_21_nonzero_preload_rejects_without_partial_mutation(self):
        m=self.occupied();m.p[0]=-1e-14;old=copy.deepcopy(m)
        with self.assertRaises(ArrivalResolutionRequired):self.transfer(m)
        self.assertEqual(m.time,old.time);np.testing.assert_array_equal(m.p,old.p)
        self.assertEqual(m.lines[0].left,old.lines[0].left)
    def test_22_unresolvable_positive_gap_is_not_repaired_by_one_ulp(self):
        m=self.make(h=1e-6,q=(1.,.5))
        with self.assertRaises(FloatingPointError):self.unit(m,1e-6,offsets=(-1.,))
        self.assertEqual(m.q[0],1.);self.assertEqual(m.time,0.)
    def test_23_exact_clock_advances_below_global_float_resolution(self):
        tiny=Fraction(1,2**60);m=self.make(h=float(tiny));m.time=Fraction(1)
        r=self.unit(m,tiny)
        self.assertEqual(r.state.time,1+tiny);self.assertEqual(float(r.state.time),1.)
        self.assertEqual(m.time,1);self.assertGreater(r.state.q[0],0.)
    def test_24_implicit_stepping_and_quadratic_downgrade_are_rejected(self):
        state=self.transfer(self.occupied()).state
        with self.assertRaises(NotImplementedError):state.step(.01)
        with self.assertRaises(ValueError):handoff_certified_release(state,.01,[[1.,0.]],[0.],[0],0)
        with self.assertRaises(ValueError):state.q[0]=0.
        with self.assertRaises(ValueError):state.arrivals_at(state.front_limit+1)


if __name__=='__main__':unittest.main(verbosity=2)
