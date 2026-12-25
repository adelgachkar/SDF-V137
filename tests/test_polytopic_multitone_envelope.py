"""Unknown joint residual sets: exact controls and convex support checks."""
import unittest
import numpy as np
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_multitone_content_bound import tones
from test_disturbed_multitone_envelope import force_tones,zero_bound,exact_sealed_nodes
from constrained_delay_energy import content_energy
from forced_content_budget import resonant_sealed_control
from periodic_content_certificate import periodic_reference
from multitone_content_bound import multitone_content_bound,multitone_readout_bound
from disturbed_multitone_envelope import disturbed_multitone_envelope
from polytopic_multitone_envelope import polytopic_multitone_envelope


def force_segment(F=.001):
    v=np.r_[np.zeros(5),F,0.]
    return np.stack((v,-v))


def volume_vertex(value):
    return np.array([0.,0.,value,0.,0.,0.,0.])


class PolytopicMultitoneTests(unittest.TestCase):
    def test_01_singleton_sets_recover_known_profile_stage39(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));d=[.2,.3]
        u=np.array([[.001,-.002,0.,0.,0.],[-.001,.001,0.,0.,0.]]);f=np.array([[.001,0.],[0.,-.001]])
        V=[np.r_[p,q][None,:] for p,q in zip(u,f)]
        x=polytopic_multitone_envelope(b,d,V,np.eye(9),'nodes',zero_residual_after=True)
        y=disturbed_multitone_envelope(b,d,u,f,np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(x.all_time_absolute_cap,y.all_time_absolute_cap,atol=4e-17)
        np.testing.assert_allclose(x.residual_excess_energy_caps,y.residual_excess_energy_caps,atol=3e-19)
        np.testing.assert_allclose(x.drifted_readout_center_lower,y.drifted_readout_centers,atol=4e-17)
        np.testing.assert_array_equal(x.drifted_readout_center_lower,x.drifted_readout_center_upper)

    def test_02_zero_polytope_recovers_stage38(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry))
        e=polytopic_multitone_envelope(b,[1.],[np.zeros((1,7))],np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(e.all_time_absolute_cap,multitone_readout_bound(b,np.eye(9),'nodes').uniform_absolute_cap,atol=4e-17)

    def test_03_convex_mixtures_are_covered_without_sampling_vertices_as_actual_inputs(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));d=[.2,.3]
        V=np.array([[.001,-.002,0.,0.,0.,.001,0.],[-.002,.001,.001,0.,0.,0.,-.001],[0.,0.,0.,0.,0.,0.,0.]])
        e=polytopic_multitone_envelope(b,d,[V,V],np.eye(9),'nodes')
        for weights in (([.2,.3,.5],[.7,.1,.2]),([.9,.1,0.],[.1,.9,0.])):
            inputs=np.array(weights)@V
            known=disturbed_multitone_envelope(b,d,inputs[:,:5],inputs[:,5:],np.eye(9),'nodes')
            self.assertTrue(np.all(known.disturbance_dose<=e.dose_caps+3e-19))
            self.assertTrue(np.all(known.drifted_readout_centers>=e.drifted_readout_center_lower-3e-17))
            self.assertTrue(np.all(known.drifted_readout_centers<=e.drifted_readout_center_upper+3e-17))
            self.assertTrue(np.all(known.endpoint_absolute_caps<=e.endpoint_absolute_caps+4e-17))

    def test_04_unknown_fast_switching_inside_one_window_exact_trajectory(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g));F=.001
        V=np.column_stack((np.zeros((4,5)),[[F,0.],[-F,0.],[0.,F],[0.,-F]]))
        d=np.full(24,.02);forces=np.array([V[j%4,5:] for j in range(24)])
        e=polytopic_multitone_envelope(b,[sum(d)],[V],np.eye(9),'nodes',zero_residual_after=True)
        t=np.linspace(0.,100.,1001);x=exact_sealed_nodes(g,b.references,[.2,.9],d,forces,t)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+4e-17))
        self.assertTrue(np.all(np.abs(x[t>=sum(d)])<=e.after_profile_absolute_cap+4e-17))

    def test_05_smooth_unknown_waveform_not_approximated_by_constant_residual(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g));F=.0003;w=.33;w0=1/np.sqrt(24);T=10.
        e=polytopic_multitone_envelope(b,[T],[force_segment(F)],np.eye(9),'nodes')
        t=np.linspace(0.,T,501);x=exact_sealed_nodes(g,b.references,[.3,1.2],[T],[[0.,0.]],t,close=False)
        q=x[:,7:].copy();v=x[:,5:7].copy();c=.7*F/(w0*w0-w*w)
        q[:,0]+=.3*F/(w0*w0)*(1-np.cos(w0*t))+c*(np.sin(w*t)-(w/w0)*np.sin(w0*t))
        v[:,0]+=.3*F/w0*np.sin(w0*t)+c*w*(np.cos(w*t)-np.cos(w0*t))
        p=-q@g.tangent.G.T/g.tangent.C[None,:]
        self.assertTrue(np.all(np.abs(np.column_stack((p,v,q)))<=e.prefix_absolute_caps[-1]+4e-17))
        self.assertAlmostEqual(e.dose_caps[-1],F*T)
        self.assertIsNone(e.all_time_absolute_cap)

    def test_06_zero_midpoint_is_not_a_safe_replacement_for_uncertainty(self):
        g=sealed_tents();a=state(g,zero=True);b=zero_bound(a);V=force_segment()
        robust=polytopic_multitone_envelope(b,[1.],[V],np.eye(9),'nodes')
        midpoint=polytopic_multitone_envelope(b,[1.],[V.mean(axis=0)[None,:]],np.eye(9),'nodes')
        x=exact_sealed_nodes(g,b.references,[0.],[1.],[[.001,0.]],[1.])[0]
        self.assertEqual(midpoint.endpoint_absolute_caps[-1,7],0.)
        self.assertGreater(abs(x[7]),midpoint.endpoint_absolute_caps[-1,7])
        self.assertLessEqual(abs(x[7]),robust.endpoint_absolute_caps[-1,7])

    def test_07_joint_volume_conservation_not_replaced_by_independent_boxes(self):
        g=geometry();a=state(g,zero=True);b=zero_bound(a);v=np.array([.001,-.001,0.,0.,0.,0.,0.])
        joint=polytopic_multitone_envelope(b,[1.],[np.stack((v,-v))],np.eye(9),'nodes')
        box=np.array([[s*.001,t*.001,0.,0.,0.,0.,0.] for s in (-1.,1.) for t in (-1.,1.)])
        separate=polytopic_multitone_envelope(b,[1.],[box],np.eye(9),'nodes')
        np.testing.assert_array_equal(joint.vertex_content_rates[0],np.zeros((2,1)))
        np.testing.assert_array_equal(joint.drifted_readout_center_lower,joint.drifted_readout_center_upper)
        self.assertGreater(np.max(separate.drifted_readout_center_upper[-1]-separate.drifted_readout_center_lower[-1]),0.)
        self.assertTrue(np.all(joint.endpoint_absolute_caps[-1]<=separate.endpoint_absolute_caps[-1]+4e-17))

    def test_08_duplicate_vertices_change_no_bound(self):
        a=state();b=zero_bound(a);V=force_segment();caps=[]
        for vertices in (V,np.vstack((V,V))):
            caps.append(polytopic_multitone_envelope(b,[1.],[vertices],np.eye(9),'nodes').endpoint_absolute_caps)
        np.testing.assert_array_equal(*caps)

    def test_09_adding_interior_vertex_changes_no_extremal_bound(self):
        a=state();b=zero_bound(a);V=force_segment();outputs=[]
        for vertices in (V,np.vstack((V,.3*V[0]+.7*V[1]))):
            outputs.append(polytopic_multitone_envelope(b,[1.],[vertices],np.eye(9),'nodes'))
        np.testing.assert_allclose(outputs[0].endpoint_absolute_caps,outputs[1].endpoint_absolute_caps,atol=3e-17)

    def test_10_vertex_order_does_not_change_supports(self):
        a=state();b=zero_bound(a);V=force_segment()
        x=polytopic_multitone_envelope(b,[1.],[V],np.eye(9),'nodes');y=polytopic_multitone_envelope(b,[1.],[V[::-1]],np.eye(9),'nodes')
        np.testing.assert_array_equal(x.endpoint_absolute_caps,y.endpoint_absolute_caps)

    def test_11_refining_a_window_with_identical_set_preserves_final_bound(self):
        a=state();b=zero_bound(a);V=np.stack((volume_vertex(.001),volume_vertex(-.002)));caps=[]
        for d,sets in (([1.],[V]),([.2,.3,.5],[V,V,V])):
            caps.append(polytopic_multitone_envelope(b,d,sets,np.eye(9),'nodes',zero_residual_after=True).all_time_absolute_cap)
        np.testing.assert_allclose(*caps,atol=3e-17)

    def test_12_amplitude_scaling_is_linear_for_readouts_quadratic_for_energy(self):
        g=sealed_tents();a=state(g,zero=True);out=[]
        for s in (1.,3.):
            b=multitone_content_bound(a,force_tones(g,s*.0001))
            out.append(polytopic_multitone_envelope(b,[1.],[s*force_segment()],np.eye(9),'nodes',zero_residual_after=True))
        np.testing.assert_allclose(out[1].all_time_absolute_cap,3*out[0].all_time_absolute_cap,atol=4e-17)
        np.testing.assert_allclose(out[1].residual_excess_energy_caps,9*out[0].residual_excess_energy_caps,atol=3e-20)

    def test_13_enlarging_input_set_does_not_shrink_row_caps(self):
        a=state();b=zero_bound(a);V=force_segment();x=polytopic_multitone_envelope(b,[1.],[V],np.eye(9),'nodes')
        y=polytopic_multitone_envelope(b,[1.],[2*V],np.eye(9),'nodes')
        self.assertTrue(np.all(x.endpoint_absolute_caps<=y.endpoint_absolute_caps+3e-17))

    def test_14_one_sided_signed_center_is_not_forced_to_be_symmetric(self):
        g=sealed_tents();a=state(g,zero=True);b=zero_bound(a)
        e=polytopic_multitone_envelope(b,[1.],[np.stack((volume_vertex(-.02),volume_vertex(-.01)))],np.eye(9),'nodes')
        self.assertAlmostEqual(e.drifted_readout_center_lower[-1,2],-.02)
        self.assertAlmostEqual(e.drifted_readout_center_upper[-1,2],-.01)
        self.assertEqual(e.dose_caps[-1],0.)
        self.assertAlmostEqual(e.endpoint_absolute_caps[-1,2],.02)

    def test_15_opposed_uncertainty_ranges_do_not_guarantee_exact_balance(self):
        g=sealed_tents();a=state(g,zero=True);b=zero_bound(a)
        V=[np.stack((volume_vertex(.01),volume_vertex(.02))),np.stack((volume_vertex(-.02),volume_vertex(-.01)))]
        e=polytopic_multitone_envelope(b,[1.,1.],V,np.eye(9),'nodes',zero_residual_after=True)
        self.assertAlmostEqual(e.drifted_readout_center_lower[-1,2],-.01)
        self.assertAlmostEqual(e.drifted_readout_center_upper[-1,2],.01)
        self.assertAlmostEqual(e.all_time_absolute_cap[2],.02)
        self.assertAlmostEqual(e.after_profile_absolute_cap[2],.01)

    def test_16_existing_counterwaves_retain_initial_energy(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001))
        e=polytopic_multitone_envelope(zero_bound(a),[1.],[np.zeros((1,7))],np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(e.residual_excess_energy_caps,8e-6,atol=3e-20)

    def test_17_actual_fields_unchanged_and_all_output_arrays_readonly(self):
        a=state();x=a.physical_state.copy();old=[h.right.copy() for h in a.histories]
        e=polytopic_multitone_envelope(zero_bound(a),[1.],[force_segment()],np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_array_equal(a.physical_state,x)
        for h,right in zip(a.histories,old):np.testing.assert_array_equal(h.right,right)
        for v in (e.residual_vertices[0],e.vertex_dual_norms[0],e.dose_caps,e.drifted_readout_center_lower,e.all_time_absolute_cap):
            with self.assertRaises(ValueError):v.flat[0]=9.

    def test_18_invalid_vertices_not_inferred_or_repaired(self):
        a=state();b=zero_bound(a)
        for V in ([],np.zeros((0,7)),np.zeros((1,6)),np.zeros(7),np.full((1,7),np.nan),np.zeros((1,7),complex)):
            with self.assertRaises(ValueError):polytopic_multitone_envelope(b,[1.],[V],np.eye(9),'nodes')

    def test_19_window_counts_and_durations_required(self):
        a=state();b=zero_bound(a)
        for d,sets in (([],[]),([0.],[force_segment()]),([-1.],[force_segment()]),([np.nan],[force_segment()]),([1.],[]),([1.],None)):
            with self.assertRaises(ValueError):polytopic_multitone_envelope(b,d,sets,np.eye(9),'nodes')
        with self.assertRaises(ValueError):polytopic_multitone_envelope(None,[1.],[force_segment()],np.eye(9),'nodes')
        with self.assertRaises(ValueError):polytopic_multitone_envelope(b,[1.],[force_segment()],np.eye(8),'nodes')
        with self.assertRaises(ValueError):polytopic_multitone_envelope(b,[1.],[force_segment()],np.eye(9),'')

    def test_20_future_closure_explicit_even_for_last_zero_set(self):
        a=state();b=zero_bound(a)
        e=polytopic_multitone_envelope(b,[1.],[np.zeros((1,7))],np.eye(9),'nodes')
        self.assertIsNone(e.all_time_absolute_cap);self.assertIsNone(e.after_profile_absolute_cap)
        with self.assertRaises(ValueError):polytopic_multitone_envelope(b,[1.],[force_segment()],np.eye(9),'nodes',zero_residual_after='yes')

    def test_21_disconnected_component_rates_respect_full_vertex(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);a=state(g);b=zero_bound(a)
        V=np.array([[.001,-.002,.003,.004,-.005,.001,0.],[-.002,.001,0.,0.,.001,0.,.001]])
        e=polytopic_multitone_envelope(b,[1.],[V],np.eye(9),'nodes')
        expected=[[np.sum(v[list(c.nodes)]) for c in g.components] for v in V]
        np.testing.assert_array_equal(e.vertex_content_rates[0],expected)

    def test_22_tonal_phase_origin_preserves_unknown_input_bound(self):
        a=state();refs=tones(a.geometry);rot=tuple(periodic_reference(a.geometry,r.frequency,
            r.source_phasor[:5]*np.exp(1j*p),r.source_phasor[5:]*np.exp(1j*p)) for r,p in zip(refs,(.3,1.1)));caps=[]
        for items in (refs,rot):
            b=multitone_content_bound(a,items)
            caps.append(polytopic_multitone_envelope(b,[1.],[force_segment()],np.eye(9),'nodes').prefix_absolute_caps)
        np.testing.assert_allclose(*caps,atol=4e-17)

    def test_23_initial_budget_and_center_not_reset(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g))
        e=polytopic_multitone_envelope(b,[1.],[force_segment()],np.eye(9),'nodes')
        self.assertEqual(a.excess_energy,0.);self.assertGreater(e.residual_excess_energy_caps[0],0.)
        self.assertAlmostEqual(e.residual_excess_energy_caps[0],b.uniform_excess_ceiling,delta=3e-22)
        np.testing.assert_array_equal(e.drifted_readout_center_lower[0],e.baseline.constant_center)

    def test_24_bounded_persistent_residual_can_still_drive_resonance(self):
        g=sealed_tents();a=state(g,zero=True);b=zero_bound(a);F=.0001;w0=1/np.sqrt(24)
        t=np.r_[0.,(np.pi/2+2*np.pi*np.arange(4))/w0]
        actual=resonant_sealed_control(g,w0,[1.,0.],F,t)
        e=polytopic_multitone_envelope(b,[t[-1]],[force_segment(F)],np.eye(9),'nodes')
        x=np.column_stack((actual.pressures,actual.velocities,actual.coordinates))
        self.assertTrue(np.all(np.abs(x)<=e.prefix_absolute_caps[-1]+4e-17))
        self.assertGreater(actual.coordinates[-1,0],10*actual.coordinates[1,0])
        self.assertIsNone(e.all_time_absolute_cap)


if __name__=='__main__':unittest.main(verbosity=2)
