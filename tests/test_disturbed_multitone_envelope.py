"""Exact forced sealed controls and signed-content/dose regression checks."""
import unittest
import numpy as np
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_multitone_content_bound import tones
from constrained_delay_energy import content_energy
from periodic_content_certificate import periodic_reference
from forced_content_budget import piecewise_forcing_envelope
from multitone_content_bound import multitone_content_bound,multitone_readout_bound
from disturbed_multitone_envelope import disturbed_multitone_envelope


def force_tones(g,A=.0001):
    return tuple(periodic_reference(g,w,np.zeros(5),[A,0.]) for w in (.7,.71))


def zero_bound(a):
    return multitone_content_bound(a,[periodic_reference(a.geometry,.7,np.zeros(5),np.zeros(2))])


def exact_sealed_nodes(g,refs,phases,durations,forces,times,*,close=True):
    """Independent closed-form actual trajectory, initially zero, no ports.

    Particulars + retained homogeneous initial correction + causal step
    responses. The declared sealed control has M=I,K0=I/24 and zero content.
    No envelope functions are used to generate these node trajectories.
    """
    t=np.asarray(times);w0=1/np.sqrt(24);q=np.zeros((len(t),2));v=q.copy()
    for r,theta in zip(refs,phases):
        b=r.physical_phasor[7:]*np.exp(1j*theta);phase=np.exp(1j*r.frequency*t)[:,None]
        q+=np.real(phase*b)-np.cos(w0*t)[:,None]*b.real-np.sin(w0*t)[:,None]*np.real(1j*r.frequency*b)/w0
        v+=np.real(1j*r.frequency*phase*b)+w0*np.sin(w0*t)[:,None]*b.real-np.cos(w0*t)[:,None]*np.real(1j*r.frequency*b)
    start=0.;previous=np.zeros(2);changes=[]
    for h,F in zip(durations,np.asarray(forces)):
        changes.append((start,F-previous));previous=F;start+=h
    if close:changes.append((start,-previous))
    for start,change in changes:
        dt=np.maximum(t-start,0.)
        q+=(1-np.cos(w0*dt))[:,None]*change/(w0*w0)
        v+=np.sin(w0*dt)[:,None]*change/w0
    p=-q@g.tangent.G.T/g.tangent.C[None,:]
    return np.column_stack((p,v,q))


class DisturbedMultitoneTests(unittest.TestCase):
    def test_01_zero_residual_recovers_stage38_cap(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));old=multitone_readout_bound(b,np.eye(9),'nodes')
        e=disturbed_multitone_envelope(b,[1.,2.],np.zeros((2,5)),np.zeros((2,2)),np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(e.all_time_absolute_cap,old.uniform_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(e.residual_excess_energy_caps,b.uniform_excess_ceiling,atol=3e-19)

    def test_02_zero_tones_recover_stage34_residual_profile(self):
        a=state();u=np.array([[.001,-.002,.003,0.,0.],[-.001,.002,0.,0.,0.]]);f=np.array([[.001,0.],[0.,-.001]])
        args=([.2,.3],u,f,np.eye(9),'nodes')
        e=disturbed_multitone_envelope(zero_bound(a),*args,zero_residual_after=True)
        old=piecewise_forcing_envelope(a,*args,zero_after=True)
        np.testing.assert_allclose(e.residual_excess_energy_caps,old.excess_energy_caps,atol=3e-19)
        np.testing.assert_allclose(e.all_time_absolute_cap,old.all_time_absolute_cap,atol=3e-17)

    def test_03_adding_energy_ceilings_misses_positive_norm_cross_term(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_tones(g);b=multitone_content_bound(a,refs)
        durations=[.1];forces=[[-.001,0.]];phases=[np.pi/2,np.pi/2]
        e=disturbed_multitone_envelope(b,durations,np.zeros((1,5)),forces,np.eye(9),'nodes',zero_residual_after=True)
        t=.1;x=exact_sealed_nodes(g,refs,phases,durations,forces,[t])[0]
        particular=sum(np.real(r.physical_phasor*np.exp(1j*(r.frequency*t+p))) for r,p in zip(refs,phases))
        z=x-particular;E=.5*z[5:7]@z[5:7]+.5*z[7:]@g.stiffness@z[7:]
        wrong=b.uniform_excess_ceiling+.5*e.disturbance_dose[-1]**2
        self.assertGreater(E,wrong)
        self.assertLessEqual(E,e.residual_excess_energy_caps[-1]+3e-21)
        expected=.5*(np.sqrt(2*b.uniform_excess_ceiling)+e.disturbance_dose[-1])**2
        self.assertAlmostEqual(e.residual_excess_energy_caps[-1],expected,delta=3e-22)

    def test_04_exact_multitone_plus_nonharmonic_force_trajectories(self):
        g=sealed_tents();a=state(g,zero=True);refs=force_tones(g);b=multitone_content_bound(a,refs)
        d=[.7,1.1,.4];f=[[.0003,0.],[-.0002,.0001],[0.,0.]]
        e=disturbed_multitone_envelope(b,d,np.zeros((3,5)),f,np.eye(9),'nodes',zero_residual_after=True)
        t=np.linspace(0.,400.,2001)
        for phases in ([0.,0.],[.3,1.7],[np.pi/2,np.pi/2]):
            x=exact_sealed_nodes(g,refs,phases,d,f,t)
            self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-17))
            self.assertTrue(np.all(np.abs(x[t>=sum(d)])<=e.after_profile_absolute_cap+3e-17))

    def test_05_zero_net_force_impulse_does_not_erase_stored_energy(self):
        g=sealed_tents();a=state(g,zero=True);b=zero_bound(a);d=[1.,1.];f=np.array([[.001,0.],[-.001,0.]])
        e=disturbed_multitone_envelope(b,d,np.zeros((2,5)),f,np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_array_equal(np.asarray(d)@f,np.zeros(2))
        self.assertAlmostEqual(e.disturbance_dose[-1],.002)
        x=exact_sealed_nodes(g,b.references,[0.],d,f,[2.])[0]
        self.assertGreater(.5*x[5:7]@x[5:7]+.5*x[7:]@g.stiffness@x[7:],0.)
        self.assertGreater(e.after_profile_absolute_cap[7],0.)

    def test_06_zero_excess_energy_pressure_drift_is_still_bounded(self):
        g=sealed_tents();a=state(g,zero=True);u=np.array([0.,0.,.01,0.,0.])
        refs=tuple(periodic_reference(g,w,s*u,np.zeros(2)) for w,s in ((.7,1.),(.8,-1.)))
        b=multitone_content_bound(a,refs)
        e=disturbed_multitone_envelope(b,[1.,1.],[u,-u],np.zeros((2,2)),np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_array_equal(e.residual_excess_energy_caps,np.zeros(3))
        t=np.linspace(0.,8.,501);drift=.01*np.where(t<1.,t,np.where(t<2.,2.-t,0.))
        for phases in ((0.,0.),(.3,1.7)):
            p=drift.copy()
            for r,theta in zip(refs,phases):
                amp=r.source_phasor[2].real
                p+=amp/r.frequency*(np.sin(r.frequency*t+theta)-np.sin(theta))
            self.assertLessEqual(np.max(np.abs(p)),e.all_time_absolute_cap[2]+3e-17)
        # Zero excess dose alone does not control a continually moving center.
        open_profile=disturbed_multitone_envelope(b,[3.],[u],np.zeros((1,2)),np.eye(9),'nodes')
        self.assertEqual(open_profile.disturbance_dose[-1],0.)
        self.assertAlmostEqual(open_profile.prefix_absolute_caps[-1,2],e.tone_absolute_allowance[2]+.03)
        self.assertIsNone(open_profile.all_time_absolute_cap)

    def test_07_no_all_future_cap_without_explicit_residual_closure(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry))
        e=disturbed_multitone_envelope(b,[1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes')
        self.assertFalse(e.zero_residual_after_declared)
        self.assertIsNone(e.all_time_absolute_cap);self.assertIsNone(e.after_profile_absolute_cap)

    def test_08_zero_after_residual_does_not_switch_off_baseline_tones(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g))
        e=disturbed_multitone_envelope(b,[1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes',zero_residual_after=True)
        self.assertGreater(e.tone_absolute_allowance[7],0.)
        np.testing.assert_allclose(e.after_profile_absolute_cap,e.baseline.uniform_absolute_cap,atol=3e-17)

    def test_09_endpoint_maxima_cover_finite_profile_interior(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g));d=[.7,.9];f=[[.001,0.],[-.0003,0.]]
        e=disturbed_multitone_envelope(b,d,np.zeros((2,5)),f,np.eye(9),'nodes')
        for j in range(2):
            t=np.linspace(e.times[j],e.times[j+1],71)
            x=exact_sealed_nodes(g,b.references,[.5,1.4],d,f,t,close=False)
            cap=np.maximum(e.endpoint_absolute_caps[j],e.endpoint_absolute_caps[j+1])
            self.assertTrue(np.all(np.abs(x)<=cap+3e-17))
        self.assertIsNone(e.all_time_absolute_cap)

    def test_10_occupied_countergoing_history_is_not_reset(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001))
        e=disturbed_multitone_envelope(zero_bound(a),[1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(e.residual_excess_energy_caps,8e-6,atol=3e-20)
        self.assertGreater(e.readout_radii[-1,7],0.)

    def test_11_splitting_constant_residual_interval_changes_no_final_budget(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));u=np.array([.001,-.002,0.,0.,0.]);f=np.array([.001,-.002])
        e=disturbed_multitone_envelope(b,[1.],[u],[f],np.eye(9),'nodes',zero_residual_after=True)
        split=disturbed_multitone_envelope(b,[.2,.3,.5],[u,u,u],[f,f,f],np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(e.after_profile_absolute_cap,split.after_profile_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(e.all_time_absolute_cap,split.all_time_absolute_cap,atol=3e-17)

    def test_12_reversing_residual_keeps_dose_but_reverses_signed_drift(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));u=np.array([[.001,-.002,.003,0.,0.]]);f=np.array([[.001,-.002]])
        e=disturbed_multitone_envelope(b,[1.],u,f,np.eye(9),'nodes');r=disturbed_multitone_envelope(b,[1.],-u,-f,np.eye(9),'nodes')
        np.testing.assert_array_equal(e.disturbance_dose,r.disturbance_dose)
        np.testing.assert_allclose(e.drifted_initial_contents+r.drifted_initial_contents,
            np.broadcast_to(2*a.content,e.drifted_initial_contents.shape),atol=3e-18)

    def test_13_scaling_tones_and_residual_scales_energy_quadratically(self):
        g=sealed_tents();a=state(g,zero=True);outputs=[]
        for scale in (1.,3.):
            b=multitone_content_bound(a,force_tones(g,scale*.0001))
            e=disturbed_multitone_envelope(b,[1.],np.zeros((1,5)),[[scale*.001,0.]],np.eye(9),'nodes',zero_residual_after=True)
            outputs.append(e)
        np.testing.assert_allclose(outputs[1].all_time_absolute_cap,3*outputs[0].all_time_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(outputs[1].residual_excess_energy_caps,9*outputs[0].residual_excess_energy_caps,atol=3e-20)

    def test_14_unknown_phase_origin_change_preserves_disturbed_cap(self):
        a=state();refs=tones(a.geometry);rot=tuple(periodic_reference(a.geometry,r.frequency,
            r.source_phasor[:5]*np.exp(1j*p),r.source_phasor[5:]*np.exp(1j*p)) for r,p in zip(refs,(.3,1.1)))
        caps=[]
        for items in (refs,rot):
            b=multitone_content_bound(a,items)
            e=disturbed_multitone_envelope(b,[1.],np.zeros((1,5)),[[.001,0.]],np.eye(9),'nodes',zero_residual_after=True)
            caps.append(e.all_time_absolute_cap)
        np.testing.assert_allclose(*caps,atol=3e-17)

    def test_15_actual_state_unchanged_and_envelope_arrays_readonly(self):
        a=state();x=a.physical_state.copy();old=[h.right.copy() for h in a.histories]
        b=multitone_content_bound(a,tones(a.geometry));e=disturbed_multitone_envelope(b,[1.],np.zeros((1,5)),[[.001,0.]],np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_array_equal(a.physical_state,x)
        for h,right in zip(a.histories,old):np.testing.assert_array_equal(h.right,right)
        for value in (e.disturbance_dose,e.residual_excess_energy_caps,e.drifted_initial_contents,e.all_time_absolute_cap):
            with self.assertRaises(ValueError):value.flat[0]=9.

    def test_16_bad_duration_profile_is_not_repaired(self):
        a=state();b=zero_bound(a)
        for d in ([],[0.],[-1.],[np.nan]):
            with self.assertRaises(ValueError):disturbed_multitone_envelope(b,d,np.zeros((len(d),5)),np.zeros((len(d),2)),np.eye(9),'nodes')

    def test_17_input_residual_dimensions_and_finiteness_required(self):
        a=state();b=zero_bound(a)
        for u,f in ((np.zeros((1,4)),np.zeros((1,2))),(np.zeros((1,5)),[[np.nan,0.]])):
            with self.assertRaises(ValueError):disturbed_multitone_envelope(b,[1.],u,f,np.eye(9),'nodes')

    def test_18_future_closure_must_be_boolean(self):
        a=state();b=zero_bound(a)
        with self.assertRaises(ValueError):disturbed_multitone_envelope(b,[1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes',zero_residual_after='yes')

    def test_19_bound_and_explicit_readout_required(self):
        a=state();b=zero_bound(a);args=([1.],np.zeros((1,5)),np.zeros((1,2)))
        with self.assertRaises(ValueError):disturbed_multitone_envelope(None,*args,np.eye(9),'nodes')
        with self.assertRaises(ValueError):disturbed_multitone_envelope(b,*args,np.eye(8),'nodes')
        with self.assertRaises(ValueError):disturbed_multitone_envelope(b,*args,np.eye(9),'')

    def test_20_disconnected_nonunit_impedance_signed_component_drift(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);a=state(g);b=multitone_content_bound(a,tones(g))
        u=np.array([.001,-.002,.003,.004,-.005]);e=disturbed_multitone_envelope(b,[2.],[u],[[0.,0.]],np.eye(9),'nodes')
        rate=np.array([sum(u[list(c.nodes)]) for c in g.components])
        np.testing.assert_allclose(e.drifted_initial_contents[-1],a.content+2*rate,atol=3e-18)

    def test_21_after_profile_cap_distinct_from_whole_past_and_future_cap(self):
        g=sealed_tents();a=state(g,zero=True);b=zero_bound(a);u=np.array([0.,0.,.01,0.,0.])
        e=disturbed_multitone_envelope(b,[1.,1.],[u,-u],np.zeros((2,2)),np.eye(9),'nodes',zero_residual_after=True)
        self.assertAlmostEqual(e.all_time_absolute_cap[2],.01)
        self.assertEqual(e.after_profile_absolute_cap[2],0.)
        # The decrease here is signed content returning, NOT dissipation.
        np.testing.assert_array_equal(e.disturbance_dose,np.zeros(3))

    def test_22_zero_mean_residual_does_not_reset_nonnegative_dose(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));u=np.array([.001,-.002,0.,0.,0.]);f=np.array([.001,0.])
        e=disturbed_multitone_envelope(b,[1.,1.],[u,-u],[f,-f],np.eye(9),'nodes',zero_residual_after=True)
        np.testing.assert_allclose(e.drifted_initial_contents[-1],a.content,atol=3e-18)
        self.assertGreater(e.disturbance_dose[-1],0.)
        self.assertTrue(np.all(np.diff(e.residual_excess_energy_caps)>=0.))

    def test_23_initial_residual_budget_is_baseline_not_actual_initial_energy(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g))
        e=disturbed_multitone_envelope(b,[1.],np.zeros((1,5)),[[.001,0.]],np.eye(9),'nodes')
        self.assertEqual(a.excess_energy,0.)
        self.assertGreater(e.residual_excess_energy_caps[0],0.)
        self.assertAlmostEqual(e.residual_excess_energy_caps[0],b.uniform_excess_ceiling,delta=3e-22)

    def test_24_cutoff_residual_leaves_undamped_late_free_oscillations(self):
        g=sealed_tents();a=state(g,zero=True);b=zero_bound(a);w0=1/np.sqrt(24);F=.0001;T=np.pi/w0
        e=disturbed_multitone_envelope(b,[T],np.zeros((1,5)),[[F,0.]],np.eye(9),'nodes',zero_residual_after=True)
        t=T+np.arange(4)*(2*np.pi/w0);x=exact_sealed_nodes(g,b.references,[0.],[T],[[F,0.]],t)
        np.testing.assert_allclose(x[:,7],2*F/(w0*w0),atol=3e-17)
        self.assertTrue(np.all(np.abs(x)<=e.after_profile_absolute_cap+3e-17))
        self.assertGreater(e.residual_excess_energy_caps[-1],0.)


if __name__=='__main__':unittest.main(verbosity=2)
