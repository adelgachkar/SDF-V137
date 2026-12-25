"""Declared shared BV commands: full-field interference before norm bounds."""
import unittest
import numpy as np
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_periodic_content_certificate import U,F,quadrature_residual
from test_polytopic_multitone_envelope import force_segment,volume_vertex
from test_integrable_multitone_tail import exponential_nodes
from test_phasor_variation_multitone_tail import budget,sealed_commands,command_variation
from constrained_delay_energy import content_energy
from periodic_content_certificate import periodic_reference
from multitone_content_bound import multitone_content_bound
from phase_robust_content import phase_energy_model
from shared_phasor_multitone_tail import shared_phasor_multitone_tail


def shared(b,groups,caps,d=(1.,),sets=None,W=None,J=0.,R=None):
    if sets is None:sets=[np.zeros((1,7)) for _ in d]
    if W is None:W=np.zeros((1,7))
    if R is None:R=np.eye(9)
    return shared_phasor_multitone_tail(b,groups,d,sets,W,J,caps,R,'nodes')


def force_pair(g,second=-1.,w=.7):
    return [periodic_reference(g,w,np.zeros(5),[s*.0001,0.]) for s in (1.,second)]


class SharedPhasorTests(unittest.TestCase):
    def test_01_singletons_recover_stage43_exactly(self):
        g=geometry();a=state(g);refs=force_pair(g,.3);b=multitone_content_bound(a,refs)
        out=shared(b,[(0,),(1,)],[.3,.5]);old=budget(b,[.3,.5])
        np.testing.assert_array_equal(out.envelope.all_time_absolute_cap,old.all_time_absolute_cap)
        self.assertIs(out.grouped_bound.references[0],refs[0]);self.assertIs(out.original_bound,b)
        self.assertEqual(out.member_to_group,(0,1))

    def test_02_opposite_shared_future_sources_cancel_full_reference(self):
        g=geometry();b=multitone_content_bound(state(g,zero=True),force_pair(g));out=shared(b,[(0,1)],[2.]);r=out.grouped_bound.references[0]
        for values in (r.source_phasor,r.physical_phasor,r.outgoing_phasor,r.content_phasor):
            np.testing.assert_array_equal(values,np.zeros_like(values))
        np.testing.assert_array_equal(out.envelope.all_time_absolute_cap,np.zeros(9))
        self.assertEqual(out.envelope.phasor_transport_norm_budget,0.)

    def test_03_cancellation_does_not_require_zero_shared_command_variation(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs)
        seg=[(1.,[1.,1.],[0.,0.],np.zeros(7)),(40.,[-1.,-1.],[0.,0.],np.zeros(7))]
        x=sealed_commands(g,refs,seg,np.linspace(0.,41.,61));out=shared(b,[(0,1)],[2.]);old=budget(b,[2.,2.])
        np.testing.assert_allclose(x,0.,atol=1e-18)
        self.assertGreater(old.phasor_transport_norm_budget,0.)
        self.assertEqual(out.envelope.phasor_transport_norm_budget,0.)
        self.assertGreater(old.all_time_absolute_cap[7],out.envelope.all_time_absolute_cap[7])

    def test_04_zero_future_sum_does_not_erase_opposite_initial_waves(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));old=[h.right.copy() for h in a.histories]
        out=shared(multitone_content_bound(a,force_pair(g)),[(0,1)],[4.])
        self.assertAlmostEqual(out.envelope.residual_excess_energy_cap,8e-6,delta=4e-20)
        self.assertGreater(out.envelope.all_time_absolute_cap[7],0.)
        self.assertIs(out.grouped_bound.initial_analysis,a)
        for h,v in zip(a.histories,old):np.testing.assert_array_equal(h.right,v)

    def test_05_near_cancellation_is_not_thresholded_to_zero(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g,-1.+1e-6);out=shared(multitone_content_bound(a,refs),[(0,1)],[2.]);r=out.grouped_bound.references[0]
        expected=refs[0].source_phasor+refs[1].source_phasor
        np.testing.assert_array_equal(r.source_phasor,expected)
        self.assertGreater(out.envelope.phasor_transport_norm_budget,0.)
        single=shared(multitone_content_bound(a,[refs[0]]),[(0,)],[2.])
        ratio=abs(expected[5]/refs[0].source_phasor[5])
        np.testing.assert_allclose(out.envelope.all_time_absolute_cap,ratio*single.envelope.all_time_absolute_cap,rtol=3e-14,atol=1e-22)

    def test_06_constructive_coherence_is_not_mistaken_for_cancellation(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g,1.);out=shared(multitone_content_bound(a,refs),[(0,1)],[2.]);one=budget(multitone_content_bound(a,[refs[0]]),[2.])
        np.testing.assert_allclose(out.envelope.all_time_absolute_cap,2*one.all_time_absolute_cap,atol=3e-18)
        self.assertAlmostEqual(out.envelope.phasor_transport_norm_budget,2*one.phasor_transport_norm_budget)

    def test_07_known_quadrature_offset_combines_complex_fields(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g,1j);b=multitone_content_bound(a,refs);out=shared(b,[(0,1)],[2.]);one=budget(multitone_content_bound(a,[refs[0]]),[2.])
        self.assertAlmostEqual(out.envelope.phasor_transport_norm_budget,np.sqrt(2)*one.phasor_transport_norm_budget,delta=3e-19)
        self.assertLess(out.envelope.phasor_transport_norm_budget,budget(b,[2.,2.]).phasor_transport_norm_budget)

    def test_08_aggregate_resolve_retains_full_history_and_content_superposition(self):
        g=geometry();a=state(g);refs=[periodic_reference(g,.7,s*U,s*F) for s in (1.,-.3+.2j)];out=shared(multitone_content_bound(a,refs),[(0,1)],[.8]);r=out.grouped_bound.references[0]
        for key in ('source_phasor','physical_phasor','outgoing_phasor','content_phasor'):
            np.testing.assert_allclose(getattr(r,key),sum(getattr(x,key) for x in refs),rtol=2e-13,atol=1e-17)
        zero=state(g,zero=True);m=phase_energy_model(zero,r);_,E=quadrature_residual(zero,r,m.reference_energy_peak_phase/.7)
        self.assertAlmostEqual(E,out.envelope.reference_energy_ceilings[0],delta=3e-19)

    def test_09_same_shared_jump_actual_trajectory_equals_aggregated_control(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g,-.8);out=shared(multitone_content_bound(a,refs),[(0,1)],[2.]);t=np.linspace(0.,61.,111)
        raw=[(1.,[1.,1.],[0.,0.],np.zeros(7)),(60.,[-1.,-1.],[0.,0.],np.zeros(7))]
        grouped=[(1.,[1.],[0.],np.zeros(7)),(60.,[-1.],[0.],np.zeros(7))]
        x=sealed_commands(g,refs,raw,t);y=sealed_commands(g,out.grouped_bound.references,grouped,t)
        np.testing.assert_allclose(x,y,atol=2e-18)
        self.assertTrue(np.all(np.abs(x)<=out.envelope.all_time_absolute_cap+3e-18))

    def test_10_shared_continuous_ramp_and_jump(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g,-.9);seg=[(1.,[1.,1.],[.2,.2],np.zeros(7)),(60.,[-1.,-1.],[0.,0.],np.zeros(7))]
        caps=command_variation(seg);out=shared(multitone_content_bound(a,refs),[(0,1)],[caps[0]])
        x=sealed_commands(g,refs,seg,np.linspace(0.,61.,101))
        self.assertTrue(np.all(np.abs(x)<=out.envelope.all_time_absolute_cap+3e-18))

    def test_11_same_carrier_does_not_imply_shared_modulation_between_groups(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,.7,np.zeros(5),[s*.0001,0.]) for s in (1.,2.,-1.,-2.)];b=multitone_content_bound(a,refs)
        out=shared(b,[(0,1),(2,3)],[0.,0.]);wrong=shared(b,[(0,1,2,3)],[0.])
        # Valid separate groups: c_A=1,c_B=-1. Summing ALL sources first is invalid.
        x=sealed_commands(g,refs,[(40.,[1.,1.,-1.,-1.],[0.]*4,np.zeros(7))],np.linspace(0.,40.,81))
        self.assertGreater(np.max(np.abs(x[:,7])),1e-4)
        self.assertTrue(np.all(np.abs(x)<=out.envelope.all_time_absolute_cap+3e-17))
        self.assertEqual(wrong.envelope.all_time_absolute_cap[7],0.)

    def test_12_multiple_exact_carriers_across_separate_groups(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g,-.8,.7)+force_pair(g,-.5,.8);b=multitone_content_bound(a,refs)
        seg=[(1.,[1.]*4,[0.]*4,np.zeros(7)),(60.,[-1.,-1.,1j,1j],[0.]*4,np.zeros(7))]
        out=shared(b,[(0,1),(2,3)],[2.,np.sqrt(2)]);x=sealed_commands(g,refs,seg,np.linspace(0.,61.,111))
        self.assertEqual(len(out.grouped_bound.frequency_groups),2)
        self.assertTrue(np.all(np.abs(x)<=out.envelope.all_time_absolute_cap+3e-18))

    def test_13_cancelled_tones_do_not_remove_physical_profile_and_infinite_tail(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g);b=multitone_content_bound(a,refs);f=np.r_[np.zeros(5),.0002,0.]
        out=shared(b,[(0,1)],[2.],sets=[f[None,:]],W=force_segment(),J=2.)
        seg=[(1.,[1.,1.],[0.,0.],f),(60.,[-1.,-1.],[0.,0.],np.zeros(7))];t=np.linspace(0.,61.,101)
        x=sealed_commands(g,refs,seg,t)+exponential_nodes(g,.001,.5,t)
        self.assertGreater(out.envelope.residual_excess_energy_cap,0.)
        self.assertTrue(np.all(np.abs(x)<=out.envelope.all_time_absolute_cap+3e-17))

    def test_14_pure_content_center_cancellation_is_applied_before_absolute_value(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,.7,s*volume_vertex(.01)[:5],np.zeros(2)) for s in (1.,-.8)];b=multitone_content_bound(a,refs)
        out=shared(b,[(0,1)],[2.]);old=budget(b,[2.,2.]);tau=np.pi/(2*.7)
        x=sealed_commands(g,refs,[(tau,[1.,1.],[0.,0.],np.zeros(7)),(2*np.pi/.7,[-1.,-1.],[0.,0.],np.zeros(7))],[3*np.pi/(2*.7)])
        self.assertEqual(out.envelope.phasor_transport_norm_budget,0.)
        self.assertAlmostEqual(out.envelope.phasor_center_radius[2],2*.002/.7)
        self.assertLess(out.envelope.phasor_center_radius[2],old.phasor_center_radius[2])
        self.assertAlmostEqual(x[0,2],3*.002/.7,delta=2e-17)
        self.assertTrue(np.all(np.abs(x)<=out.envelope.all_time_absolute_cap+3e-17))

    def test_15_examples_improve_expanded_independent_phase_envelope(self):
        g=geometry();a=state(g)
        for second in (-1.,-.8,1j):
            b=multitone_content_bound(a,force_pair(g,second));out=shared(b,[(0,1)],[2.]);old=budget(b,[2.,2.])
            self.assertTrue(np.all(out.envelope.all_time_absolute_cap<=old.all_time_absolute_cap+3e-17))

    def test_16_member_and_group_order_invariance(self):
        g=geometry();a=state(g);refs=force_pair(g,-.8)+force_pair(g,.4,.8);b=multitone_content_bound(a,refs)
        x=shared(b,[(0,1),(2,3)],[2.,.7]);y=shared(b,[(3,2),(1,0)],[.7,2.])
        np.testing.assert_allclose(x.envelope.all_time_absolute_cap,y.envelope.all_time_absolute_cap,atol=3e-17)
        self.assertEqual(y.member_to_group,(1,1,0,0))

    def test_17_general_signed_readout_uses_same_full_state_bound(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_pair(g,-.8);R=np.array([[1.,-1.,0.,0.,0.,.3,0.,-2.,1.],[0.,0.,1.,0.,0.,0.,1.,0.,.4]])
        out=shared(multitone_content_bound(a,refs),[(0,1)],[2.],R=R)
        seg=[(1.,[1.,1.],[0.,0.],np.zeros(7)),(60.,[-1.,-1.],[0.,0.],np.zeros(7))];x=sealed_commands(g,refs,seg,np.linspace(0.,61.,101))
        self.assertTrue(np.all(np.abs(x@R.T)<=out.envelope.all_time_absolute_cap+3e-17))

    def test_18_source_scaling_preserves_quadratic_energy(self):
        g=geometry();a=state(g,zero=True);out=[]
        for scale in (1.,3.):
            refs=[periodic_reference(g,.7,scale*s*U,scale*s*F) for s in (1.,-.8)];out.append(shared(multitone_content_bound(a,refs),[(0,1)],[2.]).envelope)
        np.testing.assert_allclose(out[1].all_time_absolute_cap,3*out[0].all_time_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(out[1].residual_excess_energy_cap,9*out[0].residual_excess_energy_cap,delta=4e-19)

    def test_19_original_references_and_outputs_are_retained_readonly(self):
        g=geometry();a=state(g);refs=force_pair(g,-.8);saved=[r.outgoing_phasor.copy() for r in refs];b=multitone_content_bound(a,refs);out=shared(b,[(0,1)],[2.])
        self.assertIs(out.original_bound,b);self.assertEqual(out.modulation_groups,((0,1),))
        for r,s in zip(refs,saved):np.testing.assert_array_equal(r.outgoing_phasor,s)
        with self.assertRaises(ValueError):out.envelope.all_time_absolute_cap[0]=9.
        with self.assertRaises(TypeError):out.member_to_group[0]=9

    def test_20_invalid_partition_rejected(self):
        g=sealed_tents();b=multitone_content_bound(state(g),force_pair(g))
        for groups in (None,[],[[]],[(0,)],[(0,0),(1,)],[(0,1),(1,)],[(0,2)],[(0,-1)],[(0.,1)],[(True,1)],['01'],[0,1]):
            with self.assertRaises(ValueError):shared(b,groups,[2.])

    def test_21_different_or_nearby_carriers_are_not_silently_grouped(self):
        g=sealed_tents();a=state(g)
        for w in (.8,np.nextafter(.7,1.)):
            refs=force_pair(g)[:1]+[periodic_reference(g,w,np.zeros(5),[.0001,0.])];b=multitone_content_bound(a,refs)
            with self.assertRaises(ValueError):shared(b,[(0,1)],[2.])

    def test_22_existing_budget_profile_and_readout_validation_retained(self):
        g=sealed_tents();b=multitone_content_bound(state(g),force_pair(g))
        for caps in ([],[1.,2.],[-1.],[np.inf],[True],['2'],[1j]):
            with self.assertRaises(ValueError):shared(b,[(0,1)],caps)
        with self.assertRaises(ValueError):shared(None,[(0,1)],[2.])
        with self.assertRaises(ValueError):shared(b,[(0,1)],[2.],J=np.inf)
        with self.assertRaises(ValueError):shared(b,[(0,1)],[2.],R=np.eye(8))

    def test_23_actual_free_initial_motion_is_not_cancelled_with_forcing(self):
        g=sealed_tents();a=state(g);refs=force_pair(g);out=shared(multitone_content_bound(a,refs),[(0,1)],[2.]);t=np.linspace(0.,41.,81)
        seg=[(1.,[1.,1.],[0.,0.],np.zeros(7)),(40.,[-1.,-1.],[0.,0.],np.zeros(7))]
        x=sealed_commands(g,refs,seg,t,initial=a.physical_state)
        zero=periodic_reference(g,.7,np.zeros(5),np.zeros(2));free=sealed_commands(g,[zero],[(41.,[1.],[0.],np.zeros(7))],t,initial=a.physical_state)
        np.testing.assert_allclose(x,free,atol=3e-17)
        self.assertGreater(np.max(np.abs(x)),0.)
        self.assertAlmostEqual(out.envelope.residual_excess_energy_cap,a.excess_energy,delta=3e-19)
        self.assertTrue(np.all(np.abs(x)<=out.envelope.all_time_absolute_cap+3e-17))

    def test_24_zero_selected_particular_readout_does_not_zero_full_energy(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,.7,np.zeros(5),f) for f in ([.0001,0.],[-.0001,.0001])];R=np.eye(9)[7:8]
        out=shared(multitone_content_bound(a,refs),[(0,1)],[2.],R=R)
        self.assertEqual((R@out.grouped_bound.references[0].physical_phasor)[0],0.)
        self.assertGreater(out.envelope.phasor_transport_norm_budget,0.)
        self.assertGreater(abs(out.grouped_bound.references[0].physical_phasor[8]),0.)


if __name__=='__main__':unittest.main(verbosity=2)
