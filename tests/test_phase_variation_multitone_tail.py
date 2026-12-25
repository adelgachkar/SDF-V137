"""Phase-transport bounds, independent full-history integrals and controls."""
import unittest
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.special import jv
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_periodic_content_certificate import U,F,quadrature_residual
from test_multitone_content_bound import tones
from test_disturbed_multitone_envelope import zero_bound,force_tones
from test_polytopic_multitone_envelope import force_segment,volume_vertex
from test_integrable_multitone_tail import exponential_nodes
from constrained_delay_energy import content_energy
from periodic_content_certificate import periodic_reference
from phase_robust_content import phase_energy_model
from multitone_content_bound import multitone_content_bound
from phase_variation_multitone_tail import phase_variation_multitone_tail


def budget(b,V,d=(1.,),sets=None,W=None,J=0.,R=None):
    if sets is None:sets=[np.zeros((1,7)) for _ in d]
    if W is None:W=np.zeros((1,7))
    if R is None:R=np.eye(9)
    return phase_variation_multitone_tail(b,d,sets,W,J,V,R,'nodes')


def sealed_ramps(g,refs,phases,segments,times,initial=None):
    """Independent exact matrix exponentials; no envelope/reference states.

    segment=(duration, phase_slopes_per_pattern, constant_residual7).
    Physical p/v/q and oscillator quadratures are carried at every change,
    not restarted. Only oscillator frequencies/source commands change.
    All test trajectories here use the supplied SEALED tangent.
    """
    assert not g.tangent.edges
    t=g.tangent;A=np.zeros((9,9));B=np.zeros((9,7))
    A[:5,5:7]=-t.G/t.C[:,None];A[5:7,:5]=np.linalg.solve(t.M,t.G.T)
    A[5:7,7:]=-np.linalg.solve(t.M,t.geometric_tangent);A[7:,5:7]=np.eye(2)
    B[:5,:5]=np.diag(1/t.C);B[5:7,5:]=np.linalg.solve(t.M,np.eye(2))
    n=len(refs);y=np.zeros(10+2*n);y[-1]=1.
    if initial is not None:y[:9]=initial
    for j,p in enumerate(phases):y[9+2*j:11+2*j]=[np.cos(p),np.sin(p)]
    times=np.asarray(times);out=np.full((len(times),9),np.nan);start=0.
    for h,slopes,r in segments:
        M=np.zeros((len(y),len(y)));M[:9,:9]=A;M[:9,-1]=B@np.asarray(r)
        for j,(ref,slope) in enumerate(zip(refs,slopes)):
            c=9+2*j;s=c+1;nu=ref.frequency+slope
            M[:9,c]=B@ref.source_phasor.real;M[:9,s]=-B@ref.source_phasor.imag
            M[c,s]=-nu;M[s,c]=nu
        for k in np.flatnonzero((times>=start-1e-12)&(times<=start+h+1e-12)):
            out[k]=(expm(M*max(0.,times[k]-start))@y)[:9]
        y=expm(M*h)@y;start+=h
    assert np.all(np.isfinite(out))
    return out


class PhaseVariationTests(unittest.TestCase):
    def test_01_zero_variation_recovers_stage41(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));e=budget(b,[0.,0.],W=force_segment(),J=2.)
        np.testing.assert_array_equal(e.all_time_absolute_cap,e.baseline.all_time_absolute_cap)
        np.testing.assert_array_equal(e.after_profile_absolute_cap,e.baseline.after_profile_absolute_cap)
        self.assertEqual(e.phase_transport_norm_budget,0.)
        self.assertEqual(e.residual_excess_energy_cap,e.baseline.residual_excess_energy_cap)

    def test_02_zero_source_has_no_phase_transport_cost(self):
        e=budget(zero_bound(state()),[100.])
        self.assertEqual(e.phase_transport_norm_budget,0.)
        np.testing.assert_array_equal(e.phase_readout_allowance,np.zeros(9))

    def test_03_reference_self_budgets_follow_interleaved_frequency_groups(self):
        a=state();g=a.geometry
        refs=tuple(periodic_reference(g,w,s*U,s*F) for w,s in ((.7,1.),(.8,.4),(.7,-.7)))
        b=multitone_content_bound(a,refs);e=budget(b,[.1,.3,.7])
        expected=[phase_energy_model(a,r).reference_gram_eigenvalues[-1]/2 for r in refs]
        np.testing.assert_allclose(e.reference_energy_ceilings,expected,rtol=3e-15,atol=3e-20)
        self.assertAlmostEqual(e.phase_transport_norm_budget,np.dot([.1,.3,.7],np.sqrt(2*np.array(expected))),delta=3e-18)

    def test_04_reference_phase_norm_includes_complete_wave_history(self):
        a=state(zero=True);r=periodic_reference(a.geometry,.7,U,F);m=phase_energy_model(a,r)
        e=budget(multitone_content_bound(a,[r]),[1.])
        _,E=quadrature_residual(a,r,m.reference_energy_peak_phase/r.frequency)
        self.assertAlmostEqual(e.reference_norm_caps[0]**2/2,E,delta=3e-19)

    def test_05_exact_single_pattern_monotone_phase_ramp(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r])
        e=budget(b,[.8]);segments=[(1.,[0.],np.zeros(7)),(2.,[.4],np.zeros(7)),(100.,[0.],np.zeros(7))]
        t=np.linspace(0.,103.,161)
        for p in (0.,np.pi/2):
            x=sealed_ramps(g,b.references,[p],segments,t)
            self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_06_phase_variation_with_profile_force_and_noncutoff_tail(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g));forces=[[.0002,0.],[-.0001,0.]]
        sets=[np.r_[np.zeros(5),f][None,:] for f in forces]
        e=budget(b,[.7,.5],d=[.3,.7],sets=sets,W=force_segment(),J=2.)
        seg=[(.3,[0.,0.],np.r_[np.zeros(5),forces[0]]),(.7,[0.,0.],np.r_[np.zeros(5),forces[1]]),
             (1.,[.7,-.5],np.zeros(7)),(100.,[0.,0.],np.zeros(7))]
        t=np.linspace(0.,102.,161)
        x=sealed_ramps(g,b.references,[.3,1.1],seg,t)+exponential_nodes(g,.001,.5,t)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))
        self.assertTrue(np.all(np.abs(x[t>=1.])<=e.after_profile_absolute_cap+3e-16))

    def test_07_zero_energy_reference_still_has_phase_center_cost(self):
        g=sealed_tents();a=state(g,zero=True);u=np.array([0.,0.,.01,0.,0.]);r=periodic_reference(g,.7,u,np.zeros(2));b=multitone_content_bound(a,[r]);e=budget(b,[3.5])
        self.assertEqual(e.phase_transport_norm_budget,0.)
        self.assertAlmostEqual(e.phase_center_radius[2],.05)
        # Finite AC phase hold: theta=-.7*t for five units, then constant.
        seg=[(5.,[-.7],np.zeros(7)),(80.,[0.],np.zeros(7))]
        t=np.unique(np.r_[np.linspace(0.,85.,131),5.]);x=sealed_ramps(g,b.references,[0.],seg,t)
        self.assertAlmostEqual(x[np.where(t==5.)[0][0],2],.05,delta=3e-17)
        self.assertGreater(np.max(np.abs(x[:,2])),e.baseline.all_time_absolute_cap[2])
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_08_two_same_frequency_patterns_keep_separate_coherent_phases(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,.7,np.zeros(5),f) for f in ([.0001,0.],[.00004,.00006])]
        b=multitone_content_bound(a,refs);e=budget(b,[.6,.9]);seg=[(2.,[.3,-.45],np.zeros(7)),(80.,[0.,0.],np.zeros(7))]
        x=sealed_ramps(g,refs,[.2,2.1],seg,np.linspace(0.,82.,121))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_09_different_carriers_complex_patterns_and_reversing_phase(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,w,np.zeros(5),f) for w,f in ((.7,[.0001+.00002j,0.]),(.8,[.00003j,.00007]))]
        b=multitone_content_bound(a,refs);e=budget(b,[.8,.4]);seg=[(1.,[.4,-.2],np.zeros(7)),(1.,[-.4,.2],np.zeros(7)),(80.,[0.,0.],np.zeros(7))]
        x=sealed_ramps(g,refs,[.9,.3],seg,np.linspace(0.,82.,121))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_10_zero_net_phase_change_does_not_reset_mechanical_state(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r]);e=budget(b,[2.])
        seg=[(1.,[1.],np.zeros(7)),(1.,[-1.],np.zeros(7)),(40.,[0.],np.zeros(7))];t=np.array([2.,12.,42.])
        x=sealed_ramps(g,[r],[0.],seg,t);fixed=sealed_ramps(g,[r],[0.],[(42.,[0.],np.zeros(7))],t)
        self.assertGreater(np.linalg.norm(x[-1]-fixed[-1]),1e-6)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))
        self.assertGreater(e.phase_transport_norm_budget,0.)

    def test_11_full_turn_is_not_zero_wrapped_variation(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r]);e=budget(b,[2*np.pi])
        seg=[(2.,[np.pi],np.zeros(7)),(40.,[0.],np.zeros(7))];t=np.array([2.,12.,42.])
        x=sealed_ramps(g,[r],[0.],seg,t);fixed=sealed_ramps(g,[r],[0.],[(42.,[0.],np.zeros(7))],t)
        self.assertGreater(np.linalg.norm(x[-1]-fixed[-1]),1e-6)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_12_phase_change_may_arrive_arbitrarily_late(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r]);e=budget(b,[.6])
        for delay in (1.,30.):
            seg=[(delay,[0.],np.zeros(7)),(1.,[.6],np.zeros(7)),(40.,[0.],np.zeros(7))]
            x=sealed_ramps(g,[r],[.3],seg,np.linspace(0.,delay+41.,101))
            self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_13_norm_cross_term_is_not_dropped_from_residual_energy(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g));e=budget(b,[.6,.3],W=force_segment(),J=2.)
        naive=e.baseline.residual_excess_energy_cap+.5*e.phase_transport_norm_budget**2
        self.assertGreater(e.residual_excess_energy_cap,naive)
        self.assertAlmostEqual(e.residual_excess_energy_cap,.5*(e.baseline.residual_norm_cap+e.phase_transport_norm_budget)**2,delta=3e-20)

    def test_14_connected_reference_content_cannot_be_computed_from_nodes_only(self):
        a=state(zero=True);g=a.geometry;r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);e=budget(multitone_content_bound(a,[r]),[1.])
        wrong=np.array([g.tangent.C[list(c.nodes)]@r.physical_phasor[list(c.nodes)]+c.volume_gradient@r.physical_phasor[7:] for c in g.components])
        self.assertGreater(np.linalg.norm(wrong-r.content_phasor),1e-6)
        self.assertLess(np.max(e.phase_center_radius),1e-14)
        self.assertGreater(e.phase_transport_norm_budget,0.)

    def test_15_amplitude_scaling_readout_linear_energy_quadratic(self):
        g=sealed_tents();a=state(g,zero=True);out=[]
        for s in (1.,3.):
            b=multitone_content_bound(a,force_tones(g,s*.0001));out.append(budget(b,[.2,.4],W=s*force_segment(),J=2.))
        np.testing.assert_allclose(out[1].all_time_absolute_cap,3*out[0].all_time_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(out[1].residual_excess_energy_cap,9*out[0].residual_excess_energy_cap,delta=3e-20)

    def test_16_variation_budget_grows_allowance_linearly(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));x=budget(b,[.2,.4]);y=budget(b,[.6,1.2])
        np.testing.assert_allclose(y.phase_readout_allowance,3*x.phase_readout_allowance,atol=3e-17)
        self.assertTrue(np.all(x.all_time_absolute_cap<=y.all_time_absolute_cap))

    def test_17_reference_phase_origin_does_not_change_bound(self):
        a=state();refs=tones(a.geometry);rot=[periodic_reference(a.geometry,r.frequency,r.source_phasor[:5]*np.exp(1j*p),r.source_phasor[5:]*np.exp(1j*p)) for r,p in zip(refs,(.3,1.1))];out=[]
        for items in (refs,rot):out.append(budget(multitone_content_bound(a,items),[.2,.4]))
        np.testing.assert_allclose(out[0].all_time_absolute_cap,out[1].all_time_absolute_cap,atol=3e-17)

    def test_18_permuting_patterns_and_budgets_preserves_bound(self):
        a=state();refs=tones(a.geometry);x=budget(multitone_content_bound(a,refs),[.2,.4]);y=budget(multitone_content_bound(a,refs[::-1]),[.4,.2])
        np.testing.assert_allclose(x.all_time_absolute_cap,y.all_time_absolute_cap,atol=3e-17)

    def test_19_invalid_phase_caps_not_unwrapped_or_repaired(self):
        b=zero_bound(state())
        for V in ([],[1.,2.],[-1.],[np.inf],[np.nan],[1j],[True],['.2'],None,1.):
            with self.assertRaises(ValueError):budget(b,V)

    def test_20_old_profile_tail_and_readout_contracts_remain_required(self):
        b=zero_bound(state())
        with self.assertRaises(ValueError):budget(None,[0.])
        with self.assertRaises(ValueError):budget(b,[0.],J=np.inf)
        with self.assertRaises(ValueError):budget(b,[0.],d=[0.])
        with self.assertRaises(ValueError):budget(b,[0.],R=np.eye(8))
        with self.assertRaises(ValueError):phase_variation_multitone_tail(b,[1.],[np.zeros((1,7))],np.zeros((1,7)),0.,[0.],np.eye(9),'')

    def test_21_initial_fields_unchanged_and_output_arrays_readonly(self):
        a=state();old=a.physical_state.copy();right=[h.right.copy() for h in a.histories];b=multitone_content_bound(a,tones(a.geometry));e=budget(b,[.2,.4])
        np.testing.assert_array_equal(a.physical_state,old)
        for h,r in zip(a.histories,right):np.testing.assert_array_equal(h.right,r)
        for v in (e.phase_variation_caps,e.reference_energy_ceilings,e.reference_norm_caps,e.phase_center_radius,e.phase_readout_allowance,e.all_time_absolute_cap):
            with self.assertRaises(ValueError):v.flat[0]=9.

    def test_22_bounded_phase_excursion_alone_can_create_resonant_sideband(self):
        g=sealed_tents();a=state(g,zero=True);amp=.0001;w=.7;w0=1/np.sqrt(24);eps=.2;nu=w-w0
        r=periodic_reference(g,w,np.zeros(5),[amp,0.]);b=multitone_content_bound(a,[r]);fixed=budget(b,[0.])
        coefficient=jv(1,eps)
        self.assertGreater(coefficient,eps/2-eps**3/16);self.assertLess(coefficient,eps/2)
        t=np.linspace(0.,400.,1601)
        sol=solve_ivp(lambda s,x:[x[1],-w0*w0*x[0]+amp*np.cos(w*s+eps*np.sin(nu*s))],(0.,400.),[0.,0.],t_eval=t,method='DOP853',rtol=2e-11,atol=1e-13)
        self.assertTrue(sol.success)
        self.assertGreater(np.max(np.abs(sol.y[0])),4*fixed.all_time_absolute_cap[7])
        # theta=eps*sin(nu*t) stays bounded, but variation per period is 4eps.
        self.assertGreater(4*eps*5,2*eps)

    def test_23_existing_counterwaves_survive_zero_source_phase_budget(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));e=budget(zero_bound(a),[2.])
        self.assertAlmostEqual(e.residual_excess_energy_cap,8e-6,delta=3e-20)
        self.assertEqual(e.phase_transport_norm_budget,0.)

    def test_24_center_uncertainty_tones_tail_and_phase_center_all_survive(self):
        g=sealed_tents();a=state(g,zero=True);u=np.array([0.,0.,.01,0.,0.]);refs=[periodic_reference(g,w,s*u,np.zeros(2)) for w,s in ((.7,1.),(.8,-1.))]
        b=multitone_content_bound(a,refs);sets=[np.stack((volume_vertex(.01),volume_vertex(.02))),np.stack((volume_vertex(-.02),volume_vertex(-.01)))]
        e=budget(b,[.3,.4],d=[1.,1.],sets=sets,W=np.stack((volume_vertex(.003),volume_vertex(.005))),J=1.)
        self.assertEqual(e.phase_transport_norm_budget,0.)
        expected=.3*.01/.7+.4*.01/.8
        self.assertAlmostEqual(e.phase_center_radius[2],expected)
        self.assertAlmostEqual(e.after_profile_absolute_cap[2],.06857142857142857+expected)
        self.assertAlmostEqual(e.all_time_absolute_cap[2],.07357142857142858+expected)


if __name__=='__main__':unittest.main(verbosity=2)
