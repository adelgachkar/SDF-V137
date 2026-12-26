"""BV command switches: full-history bounds and independent sealed controls."""
import unittest
import numpy as np
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_periodic_content_certificate import U,F,quadrature_residual
from test_multitone_content_bound import tones
from test_disturbed_multitone_envelope import zero_bound,force_tones
from test_polytopic_multitone_envelope import force_segment,volume_vertex
from test_integrable_multitone_tail import exponential_nodes
from test_phase_variation_multitone_tail import sealed_ramps,budget as ac_budget
from constrained_delay_energy import content_energy
from periodic_content_certificate import periodic_reference
from phase_robust_content import phase_energy_model
from multitone_content_bound import multitone_content_bound
from phasor_variation_multitone_tail import phasor_variation_multitone_tail,unit_phasor_jump_cost


def budget(b,caps,d=(1.,),sets=None,W=None,J=0.,R=None):
    if sets is None:sets=[np.zeros((1,7)) for _ in d]
    if W is None:W=np.zeros((1,7))
    if R is None:R=np.eye(9)
    return phasor_variation_multitone_tail(b,d,sets,W,J,caps,R,'nodes')


def command_variation(segments):
    """Exact contract for GIVEN piecewise-AC commands, not sampled data."""
    variation=np.zeros(len(segments[0][1]));previous=None
    for h,c,slopes,r in segments:
        c=np.asarray(c);slopes=np.asarray(slopes)
        if previous is not None:variation+=np.abs(c-previous)
        variation+=h*np.abs(slopes);previous=c*np.exp(1j*slopes*h)
    return variation


def sealed_commands(g,refs,segments,times,initial=None):
    """Carry physical state while changing only the supplied source commands.

    segment=(duration, right-limit unit modulators at segment start,
             continuous phase slopes, constant residual7).
    Calls the independently assembled physical matrix-exponential control.
    The source oscillators MAY jump; actual p/v/q are NOT reset.
    """
    times=np.asarray(times);out=np.full((len(times),9),np.nan)
    current=np.zeros(9) if initial is None else np.array(initial,copy=True);start=0.
    for h,c,slopes,r in segments:
        ids=np.flatnonzero((times>=start-1e-12)&(times<=start+h+1e-12))
        local=np.maximum(times[ids]-start,0.);query=np.r_[local,h]
        phases=[ref.frequency*start+np.angle(z) for ref,z in zip(refs,c)]
        result=sealed_ramps(g,refs,phases,[(h,slopes,r)],query,initial=current)
        out[ids]=result[:-1];current=result[-1];start+=h
    assert np.all(np.isfinite(out))
    return out


class PhasorVariationTests(unittest.TestCase):
    def test_01_zero_variation_recovers_stage41(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));e=budget(b,[0.,0.],W=force_segment(),J=2.)
        np.testing.assert_array_equal(e.all_time_absolute_cap,e.baseline.all_time_absolute_cap)
        self.assertEqual(e.phasor_transport_norm_budget,0.)

    def test_02_ac_subclass_agrees_with_stage42_without_relabeling_jumps(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));e=budget(b,[.3,.5]);old=ac_budget(b,[.3,.5])
        np.testing.assert_array_equal(e.all_time_absolute_cap,old.all_time_absolute_cap)
        np.testing.assert_array_equal(e.phasor_center_radius,old.phase_center_radius)
        self.assertEqual(e.residual_excess_energy_cap,old.residual_excess_energy_cap)

    def test_03_jump_cost_is_chord_and_invariant_under_common_rotation(self):
        for angle in (0.,.2,np.pi,1.5*np.pi,2*np.pi):
            a=np.exp(.7j);b=a*np.exp(1j*angle)
            self.assertAlmostEqual(unit_phasor_jump_cost(a,b),2*abs(np.sin(angle/2)),delta=8e-16)
            self.assertAlmostEqual(unit_phasor_jump_cost(a,b),unit_phasor_jump_cost(a*1j,b*1j),delta=8e-16)
        self.assertEqual(unit_phasor_jump_cost(1.,-1.),2.)

    def test_04_unchanged_command_is_not_a_continuously_traversed_turn(self):
        self.assertEqual(unit_phasor_jump_cost(1.,1.),0.)
        a=state();b=multitone_content_bound(a,tones(a.geometry));zero=budget(b,[0.,0.]);turn=budget(b,[2*np.pi,0.])
        self.assertGreater(turn.phasor_transport_norm_budget,zero.phasor_transport_norm_budget)
        # Polygonal variations tend to 2pi for a continuous full circle.
        polygon=1024*unit_phasor_jump_cost(1.,np.exp(2j*np.pi/1024))
        self.assertAlmostEqual(polygon,2*np.pi,delta=1e-5)

    def test_05_single_pi_command_jump_with_chord_not_angle_budget(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r]);e=budget(b,[2.]);loose=budget(b,[np.pi])
        seg=[(1.,[1.],[0.],np.zeros(7)),(100.,[-1.],[0.],np.zeros(7))]
        x=sealed_commands(g,[r],seg,np.linspace(0.,101.,161))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))
        self.assertGreater(np.max(np.abs(x[:,7])),e.baseline.all_time_absolute_cap[7])
        self.assertLess(e.all_time_absolute_cap[7],loose.all_time_absolute_cap[7])

    def test_06_comparison_residual_compensates_jump_actual_state_is_continuous(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);tau=1.
        before=sealed_commands(g,[r],[(tau,[1.],[0.],np.zeros(7))],[tau])[0]
        actual=sealed_commands(g,[r],[(tau,[1.],[0.],np.zeros(7)),(2.,[-1.],[0.],np.zeros(7))],[tau])[0]
        np.testing.assert_allclose(before,actual,atol=2e-18)
        ym=np.real(r.physical_phasor*np.exp(1j*.7*tau));yp=-ym
        zm=before-ym;zp=actual-yp
        np.testing.assert_allclose(zp-zm,-(yp-ym),atol=2e-18)
        self.assertGreater(np.linalg.norm((yp+zm)-actual),1e-6) # Wrong: no compensation.

    def test_07_mixed_continuous_ramp_and_jump(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r])
        seg=[(1.,[1.],[0.],np.zeros(7)),(2.,[-1.],[.3],np.zeros(7)),(80.,[-np.exp(.6j)],[0.],np.zeros(7))]
        caps=command_variation(seg);self.assertAlmostEqual(caps[0],2.6)
        e=budget(b,caps);x=sealed_commands(g,[r],seg,np.linspace(0.,83.,131))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_08_returning_command_does_not_return_mechanical_state(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r])
        seg=[(1.,[1.],[0.],np.zeros(7)),(1.,[1j],[0.],np.zeros(7)),(40.,[1.],[0.],np.zeros(7))]
        caps=command_variation(seg);self.assertAlmostEqual(caps[0],2*np.sqrt(2))
        x=sealed_commands(g,[r],seg,[42.]);fixed=sealed_commands(g,[r],[(42.,[1.],[0.],np.zeros(7))],[42.])
        self.assertGreater(np.linalg.norm(x-fixed),1e-6)
        self.assertTrue(np.all(np.abs(x)<=budget(b,caps).all_time_absolute_cap+3e-16))

    def test_09_simultaneous_same_carrier_coherent_pattern_jumps(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,.7,np.zeros(5),f) for f in ([.0001,0.],[.00004j,.00006])];b=multitone_content_bound(a,refs)
        seg=[(1.,[1.,1j],[0.,0.],np.zeros(7)),(80.,[-1.,-1j],[0.,0.],np.zeros(7))]
        e=budget(b,command_variation(seg));x=sealed_commands(g,refs,seg,np.linspace(0.,81.,121))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_10_different_carriers_complex_volume_and_force_patterns(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,w,s*U,s*F) for w,s in ((.7,.3),(.8,.5))];b=multitone_content_bound(a,refs)
        seg=[(1.,[1.,-1.],[0.,0.],np.zeros(7)),(1.,[1j,1.],[.2,-.3],np.zeros(7)),(60.,[1j*np.exp(.2j),np.exp(-.3j)],[0.,0.],np.zeros(7))]
        e=budget(b,command_variation(seg));x=sealed_commands(g,refs,seg,np.linspace(0.,62.,121))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_11_jumps_plus_profile_and_noncutoff_physical_tail(self):
        g=sealed_tents();a=state(g,zero=True);b=multitone_content_bound(a,force_tones(g));f1=np.r_[np.zeros(5),.0002,0.];f2=np.r_[np.zeros(5),-.0001,0.]
        seg=[(.3,[1.,1.],[0.,0.],f1),(.7,[1.,1.],[0.,0.],f2),(80.,[1j,-1.],[0.,0.],np.zeros(7))]
        e=budget(b,command_variation(seg),d=[.3,.7],sets=[f1[None,:],f2[None,:]],W=force_segment(),J=2.)
        t=np.linspace(0.,81.,131);x=sealed_commands(g,b.references,seg,t)+exponential_nodes(g,.001,.5,t)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))
        self.assertTrue(np.all(np.abs(x[t>=1.])<=e.after_profile_absolute_cap+3e-16))

    def test_12_zero_excess_norm_jump_still_changes_pressure_center_allowance(self):
        g=sealed_tents();a=state(g,zero=True);u=volume_vertex(.01)[:5];r=periodic_reference(g,.7,u,np.zeros(2));b=multitone_content_bound(a,[r]);e=budget(b,[2.]);tau=np.pi/(2*.7)
        seg=[(tau,[1.],[0.],np.zeros(7)),(2*np.pi/.7,[-1.],[0.],np.zeros(7))];t=np.unique(np.r_[np.linspace(0.,tau+2*np.pi/.7,131),3*np.pi/(2*.7)])
        x=sealed_commands(g,[r],seg,t)
        self.assertEqual(e.phasor_transport_norm_budget,0.)
        self.assertAlmostEqual(e.phasor_center_radius[2],2*.01/.7)
        self.assertAlmostEqual(np.max(x[:,2]),3*.01/.7,delta=3e-16)
        self.assertGreater(np.max(x[:,2]),e.baseline.all_time_absolute_cap[2])
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_13_same_jump_budget_may_be_used_arbitrarily_late(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);e=budget(multitone_content_bound(a,[r]),[2.])
        for tau in (1.,30.):
            seg=[(tau,[1.],[0.],np.zeros(7)),(40.,[-1.],[0.],np.zeros(7))]
            x=sealed_commands(g,[r],seg,np.linspace(0.,tau+40.,101))
            self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_14_countably_many_summable_jumps_have_a_finite_contract(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.]);b=multitone_content_bound(a,[r]);angle=0.;seg=[]
        for n in range(1,13):
            seg.append((1.,[np.exp(1j*angle)],[0.],np.zeros(7)));angle+=2.**(-n)
        seg.append((40.,[np.exp(1j*angle)],[0.],np.zeros(7)))
        self.assertLess(command_variation(seg)[0],1.) # Full infinite sum <=sum 2^-n=1.
        x=sealed_commands(g,[r],seg,np.linspace(0.,52.,131))
        self.assertTrue(np.all(np.abs(x)<=budget(b,[1.]).all_time_absolute_cap+3e-16))

    def test_15_unit_modulus_and_zero_endpoint_change_do_not_bound_variation(self):
        costs=[unit_phasor_jump_cost(1.,-1.),unit_phasor_jump_cost(-1.,1.)]
        self.assertEqual(sum(costs),4.);self.assertEqual(unit_phasor_jump_cost(1.,1.),0.)
        self.assertEqual(10*sum(costs),40.) # More cycles, same bounded unit values.
        with self.assertRaises(ValueError):budget(zero_bound(state()),[np.inf])

    def test_16_singular_continuous_variation_cannot_be_dropped(self):
        # For theta=alpha*Cantor(t), continuous traversal has variation alpha,
        # despite derivative zero a.e. and no jumps. Discrete approximations:
        alpha=.8;n=np.arange(1,11);atoms=2.**n
        sums=atoms*2*np.sin(alpha/(2*atoms));largest=2*np.sin(alpha/(2*atoms))
        self.assertTrue(np.all(np.diff(sums)>0.));self.assertLess(abs(sums[-1]-alpha),3e-8)
        self.assertLess(largest[-1],.001);self.assertGreater(sums[-1],.79)

    def test_17_jump_transport_reference_norm_keeps_full_histories(self):
        a=state(zero=True);r=periodic_reference(a.geometry,.7,U,F);m=phase_energy_model(a,r);cost=unit_phasor_jump_cost(1.,1j)
        e=budget(multitone_content_bound(a,[r]),[cost]);_,E=quadrature_residual(a,r,m.reference_energy_peak_phase/.7)
        self.assertAlmostEqual(e.phasor_transport_norm_budget**2/2,cost*cost*E,delta=3e-19)

    def test_18_energy_cross_term_and_source_scaling(self):
        g=sealed_tents();a=state(g,zero=True);out=[]
        for s in (1.,3.):
            b=multitone_content_bound(a,force_tones(g,s*.0001));out.append(budget(b,[2.,1.],W=s*force_segment(),J=2.))
        e=out[0];self.assertGreater(e.residual_excess_energy_cap,e.baseline.residual_excess_energy_cap+.5*e.phasor_transport_norm_budget**2)
        np.testing.assert_allclose(out[1].all_time_absolute_cap,3*e.all_time_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(out[1].residual_excess_energy_cap,9*e.residual_excess_energy_cap,delta=3e-20)

    def test_19_reference_phase_origin_and_pattern_order_invariance(self):
        a=state();refs=tones(a.geometry);rot=[periodic_reference(a.geometry,r.frequency,r.source_phasor[:5]*np.exp(1j*p),r.source_phasor[5:]*np.exp(1j*p)) for r,p in zip(refs,(.3,1.1))]
        x=budget(multitone_content_bound(a,refs),[.2,.4]);y=budget(multitone_content_bound(a,rot[::-1]),[.4,.2])
        np.testing.assert_allclose(x.all_time_absolute_cap,y.all_time_absolute_cap,atol=3e-17)

    def test_20_invalid_jump_endpoints_not_normalized(self):
        for v in (0.,.5,2.,np.nan,np.inf,True,'1',[1.],None,1+1j):
            with self.assertRaises(ValueError):unit_phasor_jump_cost(1.,v)

    def test_21_actual_fields_readonly_outputs_and_counterwaves_retained(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));old=a.physical_state.copy();right=[h.right.copy() for h in a.histories];e=budget(zero_bound(a),[2.])
        self.assertAlmostEqual(e.residual_excess_energy_cap,8e-6,delta=3e-20)
        np.testing.assert_array_equal(a.physical_state,old)
        for h,r in zip(a.histories,right):np.testing.assert_array_equal(h.right,r)
        for v in (e.phasor_variation_caps,e.reference_norm_caps,e.phasor_center_radius,e.phasor_readout_allowance,e.all_time_absolute_cap):
            with self.assertRaises(ValueError):v.flat[0]=9.

    def test_22_invalid_variation_caps_rejected(self):
        b=zero_bound(state())
        for caps in ([],[1.,2.],[-1.],[np.nan],[np.inf],[1j],[True],['.2'],None,1.):
            with self.assertRaises(ValueError):budget(b,caps)

    def test_23_existing_geometry_profile_tail_and_readout_contracts_retained(self):
        b=zero_bound(state())
        with self.assertRaises(ValueError):budget(None,[0.])
        with self.assertRaises(ValueError):budget(b,[0.],J=np.inf)
        with self.assertRaises(ValueError):budget(b,[0.],d=[0.])
        with self.assertRaises(ValueError):budget(b,[0.],R=np.eye(8))
        with self.assertRaises(ValueError):phasor_variation_multitone_tail(b,[1.],[np.zeros((1,7))],np.zeros((1,7)),0.,[0.],np.eye(9),'')

    def test_24_uncertain_content_profile_tail_and_modulator_center_all_retained(self):
        g=sealed_tents();a=state(g,zero=True);u=volume_vertex(.01)[:5];refs=[periodic_reference(g,w,s*u,np.zeros(2)) for w,s in ((.7,1.),(.8,-1.))];b=multitone_content_bound(a,refs)
        sets=[np.stack((volume_vertex(.01),volume_vertex(.02))),np.stack((volume_vertex(-.02),volume_vertex(-.01)))]
        e=budget(b,[2.,np.sqrt(2)],d=[1.,1.],sets=sets,W=np.stack((volume_vertex(.003),volume_vertex(.005))),J=1.)
        expected=2*.01/.7+np.sqrt(2)*.01/.8
        self.assertEqual(e.phasor_transport_norm_budget,0.)
        self.assertAlmostEqual(e.phasor_center_radius[2],expected)
        self.assertAlmostEqual(e.after_profile_absolute_cap[2],.06857142857142857+expected)
        self.assertAlmostEqual(e.all_time_absolute_cap[2],.07357142857142858+expected)


if __name__=='__main__':unittest.main(verbosity=2)
