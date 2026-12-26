"""Joint finite-mass tails: independent controls and mass-endpoint checks."""
import unittest
import numpy as np
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_multitone_content_bound import tones
from test_disturbed_multitone_envelope import zero_bound,force_tones,exact_sealed_nodes
from test_polytopic_multitone_envelope import force_segment,volume_vertex
from constrained_delay_energy import content_energy
from forced_content_budget import forcing_dual_norm,content_center
from periodic_content_certificate import periodic_reference
from multitone_content_bound import multitone_content_bound
from polytopic_multitone_envelope import polytopic_multitone_envelope
from integrable_multitone_tail import integrable_multitone_tail


def tail(b,W,J,d=(1.,),V=None,R=None):
    if V is None:V=[np.zeros((1,7)) for _ in d]
    if R is None:R=np.eye(9)
    return integrable_multitone_tail(b,d,V,W,J,R,'nodes')


def exponential_nodes(g,F,decay,times,start=1.):
    """Independent closed-form causal response to F exp(-decay*s), s>=0."""
    s=np.maximum(np.asarray(times)-start,0.);w=1/np.sqrt(24);c=F/(decay*decay+w*w)
    q=np.zeros((len(s),2));v=q.copy()
    q[:,0]=c*(np.exp(-decay*s)-np.cos(w*s)+(decay/w)*np.sin(w*s))
    v[:,0]=c*(-decay*np.exp(-decay*s)+w*np.sin(w*s)+decay*np.cos(w*s))
    p=-q@g.tangent.G.T/g.tangent.C[None,:]
    return np.column_stack((p,v,q))


class IntegrableMultitoneTailTests(unittest.TestCase):
    def test_01_zero_mass_recovers_stage40_zero_tail(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));d=[.3,.7];V=[force_segment(),2*force_segment()]
        x=tail(b,force_segment(),0.,d,V)
        y=polytopic_multitone_envelope(b,d,V,np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(x.all_time_absolute_cap,y.all_time_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(x.after_profile_absolute_cap,y.after_profile_absolute_cap,atol=3e-17)
        self.assertIsNone(x.profile.all_time_absolute_cap)

    def test_02_zero_tail_vertices_allow_any_finite_mass(self):
        a=state();b=zero_bound(a);x=tail(b,np.zeros((1,7)),25.)
        y=polytopic_multitone_envelope(b,[1.],[np.zeros((1,7))],np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(x.all_time_absolute_cap,y.all_time_absolute_cap,atol=3e-17)
        self.assertEqual(x.tail_dose_cap,0.)

    def test_03_profile_content_uncertainty_is_carried_into_tail(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True))
        V=[np.stack((volume_vertex(.01),volume_vertex(.02))),np.stack((volume_vertex(-.02),volume_vertex(-.01)))]
        x=tail(b,np.stack((volume_vertex(.003),volume_vertex(.005))),1.,[1.,1.],V)
        self.assertAlmostEqual(x.mass_endpoint_centers_lower[1,2],-.007)
        self.assertAlmostEqual(x.mass_endpoint_centers_upper[1,2],.015)
        self.assertAlmostEqual(x.tail_center_lower[2],-.01)
        self.assertAlmostEqual(x.after_profile_absolute_cap[2],.015)
        self.assertAlmostEqual(x.all_time_absolute_cap[2],.02)

    def test_04_full_budget_endpoint_alone_misses_returning_center(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True))
        x=tail(b,volume_vertex(-.01)[None,:],1.,V=[volume_vertex(.01)[None,:]])
        self.assertAlmostEqual(x.mass_endpoint_absolute_caps[1,2],0.)
        self.assertAlmostEqual(x.mass_endpoint_absolute_caps[0,2],.01)
        self.assertAlmostEqual(x.after_profile_absolute_cap[2],.01)
        self.assertAlmostEqual(x.tail_center_lower[2],0.)
        self.assertAlmostEqual(x.tail_center_upper[2],.01)

    def test_05_upper_budget_is_not_actual_total_mass_or_known_terminal_state(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));x=tail(b,volume_vertex(.01)[None,:],2.)
        self.assertEqual(x.tail_center_lower[2],0.)
        self.assertAlmostEqual(x.tail_center_upper[2],.02)
        actual_pressure=.01*.5 # An allowed tail spending only .5, not 2.
        self.assertLess(actual_pressure,x.mass_endpoint_centers_lower[1,2])
        self.assertLessEqual(actual_pressure,x.after_profile_absolute_cap[2])

    def test_06_zero_power_seminorm_does_not_remove_center_budget(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));x=tail(b,volume_vertex(.01)[None,:],1.)
        self.assertEqual(x.tail_dose_cap,0.);self.assertEqual(x.residual_excess_energy_cap,0.)
        self.assertAlmostEqual(x.after_profile_absolute_cap[2],.01)

    def test_07_zero_dual_dose_without_integrable_center_can_drift_logarithmically(self):
        g=sealed_tents();u=volume_vertex(.01)[:5]
        self.assertEqual(forcing_dual_norm(g,u,np.zeros(2)),0.)
        t=np.array([1.,10.,100.,1000.]);p=.01*np.log1p(t)
        self.assertTrue(np.all(np.diff(p)>0.));self.assertGreater(p[-1],.06)
        # a(s)=1/(1+s) has infinite mass: NOT admitted by a finite J contract.
        with self.assertRaises(ValueError):tail(zero_bound(state(g,zero=True)),volume_vertex(.01)[None,:],np.inf)

    def test_08_nonzero_exponential_tail_has_bounded_but_nondecaying_state(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));F=.001;decay=.5
        x=tail(b,force_segment(F),1/decay);t=np.linspace(0.,201.,1001)
        actual=exponential_nodes(g,F,decay,t)
        self.assertTrue(np.all(np.abs(actual)<=x.all_time_absolute_cap+3e-17))
        E=.5*np.sum(actual[-1,5:7]**2)+.5*actual[-1,7:]@g.stiffness@actual[-1,7:]
        self.assertAlmostEqual(E,F*F/(2*(decay*decay+1/24)),delta=3e-20)
        self.assertGreater(E,.8*x.residual_excess_energy_cap)
        self.assertAlmostEqual(x.residual_excess_energy_cap,2e-6)

    def test_09_continuing_tones_profile_and_tail_keep_norm_cross_term(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g));d=[.3,.7];f=[[.0002,0.],[-.0001,0.]]
        V=[np.r_[np.zeros(5),F][None,:] for F in f];x=tail(b,force_segment(),2.,d,V)
        t=np.linspace(0.,301.,1201)
        for phases in ([0.,0.],[.3,1.2],[np.pi/2,np.pi/2]):
            actual=exact_sealed_nodes(g,b.references,phases,d,f,t)+exponential_nodes(g,.001,.5,t)
            self.assertTrue(np.all(np.abs(actual)<=x.all_time_absolute_cap+3e-17))
            self.assertTrue(np.all(np.abs(actual[t>=1.])<=x.after_profile_absolute_cap+3e-17))
        naive=x.profile.residual_excess_energy_caps[-1]+.5*x.tail_dose_cap**2
        self.assertGreater(x.residual_excess_energy_cap,naive)
        self.assertGreater(x.profile.tone_absolute_allowance[7],0.)

    def test_10_algebraic_nonzero_tail_can_leave_finite_nonzero_content(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));x=tail(b,volume_vertex(.01)[None,:],1.)
        s=np.array([0.,1.,10.,100.,10000.]);pressure=.01*s/(1+s)
        self.assertTrue(np.all(pressure<=x.after_profile_absolute_cap[2]))
        self.assertGreater(pressure[-1],.0099)
        # a(s)=(1+s)^-2 is nonzero at every finite s and has mass exactly 1.
        self.assertEqual(x.residual_excess_energy_cap,0.)

    def test_11_late_narrow_pulses_need_not_have_decaying_height(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));F=.001;x=tail(b,force_segment(F),1.)
        d=[];f=[];clock=0.;widths=[]
        for n in range(1,13):
            start=1.+n;width=2.**(-n);d.extend((start-clock,width));f.extend(([0.,0.],[F,0.]));widths.append(width);clock=start+width
        self.assertLess(sum(widths),1.) # Infinite geometric sum is exactly 1.
        t=np.unique(np.r_[np.linspace(0.,100.,501),np.cumsum(d)])
        actual=exact_sealed_nodes(g,b.references,[0.],d,f,t)
        self.assertTrue(np.all(np.abs(actual)<=x.all_time_absolute_cap+3e-17))
        self.assertTrue(all(Fv[0]==F for Fv in f[1::2]))

    def test_12_same_mass_can_be_spent_arbitrarily_late(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));x=tail(b,force_segment(),.4)
        for delay in (0.,25.,100.):
            d=[1.+delay,.4];t=np.linspace(0.,delay+150.,601)
            actual=exact_sealed_nodes(g,b.references,[0.],d,[[0.,0.],[.001,0.]],t)
            self.assertTrue(np.all(np.abs(actual)<=x.all_time_absolute_cap+3e-17))

    def test_13_joint_tail_volume_conservation_preserved_not_independent_boxes(self):
        g=geometry();b=zero_bound(state(g,zero=True));v=np.array([.001,-.001,0.,0.,0.,0.,0.]);x=tail(b,np.stack((v,-v)),2.)
        np.testing.assert_array_equal(x.tail_vertex_content_rates,np.zeros((2,1)))
        np.testing.assert_array_equal(x.tail_center_lower,x.tail_center_upper)
        self.assertGreater(x.tail_dose_cap,0.)

    def test_14_rescaling_vertex_normalization_and_inverse_mass_changes_no_bound(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));W=force_segment();x=tail(b,W,2.);y=tail(b,3*W,2/3)
        np.testing.assert_allclose(x.after_profile_absolute_cap,y.after_profile_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(x.tail_center_lower,y.tail_center_lower,atol=3e-17)
        self.assertAlmostEqual(x.residual_excess_energy_cap,y.residual_excess_energy_cap,delta=3e-20)

    def test_15_input_scaling_scales_readouts_linearly_and_energy_quadratically(self):
        g=sealed_tents();a=state(g,zero=True);out=[]
        for s in (1.,3.):
            b=multitone_content_bound(a,force_tones(g,s*.0001));out.append(tail(b,s*force_segment(),2.,V=[s*force_segment(.0002)]))
        np.testing.assert_allclose(out[1].all_time_absolute_cap,3*out[0].all_time_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(out[1].residual_excess_energy_cap,9*out[0].residual_excess_energy_cap,delta=3e-20)

    def test_16_growing_mass_budget_cannot_shrink_whole_future_cap(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));caps=[]
        for J in (0.,.25,.5,1.,1.5,2.,3.):
            x=tail(b,volume_vertex(-.01)[None,:],J,V=[volume_vertex(.01)[None,:]])
            caps.append(x.after_profile_absolute_cap)
        self.assertTrue(np.all(np.diff(caps,axis=0)>=-3e-17))

    def test_17_enlarging_joint_tail_set_cannot_shrink_cap(self):
        a=state();b=zero_bound(a);x=tail(b,force_segment(),1.);y=tail(b,2*force_segment(),1.)
        self.assertTrue(np.all(x.all_time_absolute_cap<=y.all_time_absolute_cap+3e-17))

    def test_18_disconnected_nonunit_impedance_directional_supports(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);b=zero_bound(state(g));W=np.array([[.001,-.002,.003,.004,-.005,.001,0.],[-.002,.001,0.,0.,.001,0.,.001]])
        R=np.eye(9);x=tail(b,W,2.,R=R)
        rates=np.array([[np.sum(v[list(c.nodes)]) for c in g.components] for v in W]);images=np.array([R@content_center(g,k) for k in rates])
        np.testing.assert_array_equal(x.tail_vertex_content_rates,rates)
        np.testing.assert_array_equal(x.tail_center_rate_lower,np.min(images,axis=0))
        np.testing.assert_array_equal(x.tail_center_rate_upper,np.max(images,axis=0))

    def test_19_invalid_integral_budgets_not_inferred_or_repaired(self):
        b=zero_bound(state())
        for J in (-1.,np.nan,np.inf,1j,True,'2',None,[1.],{}):
            with self.assertRaises(ValueError):tail(b,force_segment(),J)

    def test_20_joint_vertices_profile_and_readout_validation(self):
        b=zero_bound(state())
        for W in ([],np.zeros((0,7)),np.zeros((1,6)),np.zeros(7),np.full((1,7),np.nan),np.zeros((1,7),complex)):
            with self.assertRaises(ValueError):tail(b,W,1.)
        with self.assertRaises(ValueError):tail(None,force_segment(),1.)
        with self.assertRaises(ValueError):tail(b,force_segment(),1.,d=[0.])
        with self.assertRaises(ValueError):tail(b,force_segment(),1.,R=np.eye(8))
        with self.assertRaises(ValueError):integrable_multitone_tail(b,[1.],[np.zeros((1,7))],force_segment(),1.,np.eye(9),'')

    def test_21_initial_fields_unchanged_and_results_readonly(self):
        a=state();old=a.physical_state.copy();right=[h.right.copy() for h in a.histories];x=tail(zero_bound(a),force_segment(),2.)
        np.testing.assert_array_equal(a.physical_state,old)
        for h,r in zip(a.histories,right):np.testing.assert_array_equal(h.right,r)
        for v in (x.tail_vertices,x.tail_vertex_content_rates,x.tail_vertex_dual_norms,x.tail_center_lower,x.mass_endpoint_absolute_caps,x.all_time_absolute_cap):
            with self.assertRaises(ValueError):v.flat[0]=9.

    def test_22_occupied_counterwaves_are_not_reset_by_tail_budget(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001))
        x=tail(zero_bound(a),np.zeros((1,7)),2.)
        self.assertAlmostEqual(x.residual_excess_energy_cap,8e-6,delta=3e-20)
        self.assertGreater(x.after_profile_absolute_cap[7],0.)

    def test_23_phase_origin_and_constant_profile_refinement_do_not_change_bound(self):
        a=state();refs=tones(a.geometry);rot=tuple(periodic_reference(a.geometry,r.frequency,r.source_phasor[:5]*np.exp(1j*p),r.source_phasor[5:]*np.exp(1j*p)) for r,p in zip(refs,(.3,1.1)))
        out=[]
        for items,d in ((refs,[1.]),(rot,[.3,.7])):
            b=multitone_content_bound(a,items);out.append(tail(b,force_segment(),2.,d,[force_segment() for _ in d]))
        np.testing.assert_allclose(out[0].all_time_absolute_cap,out[1].all_time_absolute_cap,atol=3e-17)

    def test_24_mass_endpoint_convexity_covers_variable_spending_finite_extensions(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));d=[.2,.8];V=[force_segment(.0002),force_segment(.0001)]
        W=np.array([[.001,-.002,0.,0.,0.,.001,0.],[-.002,.001,.001,0.,0.,0.,-.001],[0.,0.,.002,0.,0.,0.,0.]])
        x=tail(b,W,1.,d,V)
        for scales,dt in (([.3,1.7,.2],[.4,.3,1.]),([0.,.5],[3.,1.])):
            self.assertLessEqual(np.dot(scales,dt),1.)
            ext=polytopic_multitone_envelope(b,d+dt,V+[s*W for s in scales],np.eye(9),'nodes')
            self.assertTrue(np.all(ext.prefix_absolute_caps[-1]<=x.all_time_absolute_cap+3e-17))
            self.assertTrue(np.all(ext.endpoint_absolute_caps[len(d):]<=x.after_profile_absolute_cap+3e-17))


if __name__=='__main__':unittest.main(verbosity=2)
