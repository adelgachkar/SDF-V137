"""Independent full-history integrals and exact finite-tone controls."""
import unittest
import math
import numpy as np
from scipy.integrate import quad
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_periodic_content_certificate import U,F
from constrained_delay_energy import content_energy,content_readout_bounds,wave_history
from periodic_content_certificate import periodic_reference
from coherent_phase_family import coherent_phase_family,coherent_phase_readout_bound
from multitone_content_bound import (multitone_content_bound,multitone_residual_content,
    multitone_readout_bound)


def tones(g,frequencies=(.7,.8)):
    return tuple(periodic_reference(g,w,U*(1+.2j*j),F*(1-.1j*j)) for j,w in enumerate(frequencies))


def direct_residual(a,refs,phases):
    """Direct squared-field integrals, no shared quadrature/energy factors."""
    g=a.geometry;t=g.tangent;factors=np.exp(1j*np.asarray(phases))
    x=a.physical_state-sum((np.real(r.physical_phasor*p) for r,p in zip(refs,factors)),np.zeros(9))
    k=[];deviation=0.
    for c in g.components:
        ids=list(c.nodes);ell=float(t.C[ids]@x[ids]);pieces=[]
        for j in c.edges:
            h=a.histories[j];start=0.
            for duration,right,left in zip(h.durations,h.right,h.left):
                for index,value in ((2*j,right),(2*j+1,left)):
                    def fun(s,index=index,value=value):
                        return value-sum(np.real(r.outgoing_phasor[index]*p*np.exp(-1j*r.frequency*s)) for r,p in zip(refs,factors))
                    end=start+duration
                    ell+=quad(fun,start,end,epsabs=1e-14)[0]/np.sqrt(t.Z[2*j])
                    pieces.append((fun,start,end,t.Z[2*j]))
                start+=duration
        mean=ell/c.compliance;k.append(ell+c.volume_gradient@x[7:])
        deviation+=.5*float(t.C[ids]@((x[ids]-mean)**2))
        for fun,start,end,Z in pieces:
            offset=mean/(2*np.sqrt(Z))
            deviation+=quad(lambda s:(fun(s)-offset)**2,start,end,epsabs=1e-14)[0]
    k=np.asarray(k);rhs=sum((c.volume_gradient*k[i]/c.compliance for i,c in enumerate(g.components)),np.zeros(2))
    qe=np.linalg.solve(g.stiffness,rhs);dq=x[7:]-qe
    return k,.5*float(x[5:7]@t.M@x[5:7])+.5*float(dq@g.stiffness@dq)+deviation


class MultitoneTests(unittest.TestCase):
    def test_01_single_tone_recovers_previous_bound(self):
        a=state();refs=tones(a.geometry,(.7,));b=multitone_content_bound(a,refs);old=coherent_phase_family(a,refs)
        self.assertAlmostEqual(b.uniform_excess_ceiling,old.uniform_excess_ceiling,delta=3e-19)
        np.testing.assert_allclose(multitone_readout_bound(b,np.eye(9),'nodes').uniform_absolute_cap,
            coherent_phase_readout_bound(old,np.eye(9),'nodes').uniform_absolute_cap,atol=3e-17)

    def test_02_all_same_frequency_preserves_full_stage37_group(self):
        a=state();refs=tones(a.geometry,(.7,.7));b=multitone_content_bound(a,refs);old=coherent_phase_family(a,refs)
        self.assertEqual(b.frequency_groups,((0,1),));self.assertEqual(b.cross_frequency_allowance,0.)
        self.assertAlmostEqual(b.uniform_excess_ceiling,old.uniform_excess_ceiling,delta=3e-19)

    def test_03_different_frequencies_have_nonzero_conservative_allowance(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry));B=b.reference_group_energy_ceilings
        self.assertEqual(b.frequency_groups,((0,),(1,)))
        self.assertAlmostEqual(b.cross_frequency_allowance,2*np.sqrt(B[0])*np.sqrt(B[1]),delta=3e-22)
        self.assertGreater(b.cross_frequency_allowance,0.)

    def test_04_nearest_float_frequencies_are_separate_not_rounded_together(self):
        a=state();refs=tones(a.geometry,(.7,np.nextafter(.7,1.)))
        self.assertEqual(multitone_content_bound(a,refs).frequency_groups,((0,),(1,)))
        with self.assertRaises(ValueError):coherent_phase_family(a,refs)

    def test_05_direct_full_history_residual_is_below_analytic_ceiling(self):
        a=state();refs=tones(a.geometry);b=multitone_content_bound(a,refs)
        for phases in ((0.,0.),(.2,1.1),(1.7,4.2)):
            k,E=direct_residual(a,refs,phases)
            np.testing.assert_allclose(multitone_residual_content(b,phases),k,atol=8e-18)
            self.assertLessEqual(E,b.uniform_excess_ceiling+3e-19)

    def test_06_disconnected_nonunit_impedance_nonuniform_history(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);x=state(g).physical_state
        profiles=tuple(wave_history(g.tangent,j,tau*np.array([.1,.2,.3,.4]),
            .001*np.array([1.,-.2,.4,-1.]),.001*np.array([.2,-.3,.7,.4])*(j+1))
            for j,tau in enumerate(g.tangent.delays))
        a=content_energy(g,x[:5],x[5:7],x[7:],profiles);refs=tones(g);b=multitone_content_bound(a,refs)
        k,E=direct_residual(a,refs,[.3,1.1])
        np.testing.assert_allclose(multitone_residual_content(b,[.3,1.1]),k,atol=8e-18)
        self.assertLess(E,b.uniform_excess_ceiling)

    def test_07_mixed_groups_keep_same_frequency_gram_cross_terms(self):
        a=state();refs=tones(a.geometry,(.7,.8,.7));b=multitone_content_bound(a,refs)
        self.assertEqual(b.frequency_groups,((0,2),(1,)))
        fam=b.group_families[0]
        self.assertGreater(fam.pair_interaction_bounds[0,1],0.)
        expected=sum(fam.self_energy_ceilings)+fam.pair_interaction_bounds[0,1]
        self.assertAlmostEqual(b.reference_group_energy_ceilings[0],expected,delta=3e-22)

    def test_08_zero_tone_at_new_frequency_adds_no_initial_energy_or_cost(self):
        a=state();r=tones(a.geometry,(.7,))[0];z=periodic_reference(a.geometry,.8,np.zeros(5),np.zeros(2))
        one=multitone_content_bound(a,[r]);two=multitone_content_bound(a,[r,z])
        self.assertAlmostEqual(one.uniform_excess_ceiling,two.uniform_excess_ceiling,delta=3e-19)
        self.assertEqual(two.reference_group_energy_ceilings[1],0.)

    def test_09_all_zero_sources_recover_free_bound_without_duplicating_initial_state(self):
        a=state();refs=tuple(periodic_reference(a.geometry,w,np.zeros(5),np.zeros(2)) for w in (.7,.8,.9))
        b=multitone_content_bound(a,refs);out=multitone_readout_bound(b,np.eye(9),'nodes');old=content_readout_bounds(a,np.eye(9),'nodes')
        self.assertAlmostEqual(b.uniform_excess_ceiling,a.excess_energy,delta=3e-19)
        np.testing.assert_allclose(out.residual_radius,old.radius,atol=3e-17)
        np.testing.assert_array_equal(b.reference_group_energy_ceilings,np.zeros(3))

    def test_10_rephase_each_tone_preserves_all_phase_cap(self):
        a=state();refs=tones(a.geometry);rot=tuple(periodic_reference(a.geometry,r.frequency,
            r.source_phasor[:5]*np.exp(1j*p),r.source_phasor[5:]*np.exp(1j*p)) for r,p in zip(refs,(.4,1.2)))
        x=multitone_content_bound(a,refs);y=multitone_content_bound(a,rot)
        self.assertAlmostEqual(x.uniform_excess_ceiling,y.uniform_excess_ceiling,delta=3e-19)
        np.testing.assert_allclose(multitone_readout_bound(x,np.eye(9),'nodes').uniform_absolute_cap,
            multitone_readout_bound(y,np.eye(9),'nodes').uniform_absolute_cap,atol=4e-17)

    def test_11_input_order_does_not_change_mixed_group_ceiling(self):
        a=state();refs=tones(a.geometry,(.7,.8,.7));x=multitone_content_bound(a,refs);y=multitone_content_bound(a,refs[::-1])
        self.assertAlmostEqual(x.uniform_excess_ceiling,y.uniform_excess_ceiling,delta=3e-19)
        np.testing.assert_allclose(multitone_residual_content(x,[.2,.3,.4]),multitone_residual_content(y,[.4,.3,.2]),atol=8e-18)

    def test_12_cap_contains_known_actual_initial_nodes(self):
        a=state();b=multitone_readout_bound(multitone_content_bound(a,tones(a.geometry)),np.eye(9),'nodes')
        self.assertTrue(np.all(np.abs(a.physical_state)<=b.uniform_absolute_cap+3e-17))
        np.testing.assert_array_equal(b.constant_center,a.center_state)

    def test_13_exact_two_tone_trajectories_include_incommensurate_control(self):
        g=sealed_tents();a=state(g,zero=True);w0=1/np.sqrt(24);A=.0001
        for ws in ((.7,.71),(.7,.7*np.sqrt(2))):
            refs=tuple(periodic_reference(g,w,np.zeros(5),[A,0.]) for w in ws)
            b=multitone_readout_bound(multitone_content_bound(a,refs),np.eye(9),'nodes');t=np.linspace(0.,10000.,2001)
            for phases in ((0.,0.),(.3,1.7),(np.pi/2,np.pi/2)):
                q1=np.zeros(len(t));v1=np.zeros(len(t))
                for w,p in zip(ws,phases):
                    d=A/(w0*w0-w*w)
                    q1+=d*(np.cos(w*t+p)-np.cos(p)*np.cos(w0*t)+(w/w0)*np.sin(p)*np.sin(w0*t))
                    v1+=d*(-w*np.sin(w*t+p)+w0*np.cos(p)*np.sin(w0*t)+w*np.sin(p)*np.cos(w0*t))
                q=np.column_stack((q1,np.zeros(len(t))));v=np.column_stack((v1,np.zeros(len(t))));p=-q@g.tangent.G.T/g.tangent.C[None,:]
                self.assertTrue(np.all(np.abs(np.column_stack((p,v,q)))<=b.uniform_absolute_cap+4e-17))

    def test_14_distinct_frequencies_are_not_orthogonal_in_initial_energy(self):
        g=sealed_tents();a=state(g,zero=True);refs=tuple(periodic_reference(g,w,np.zeros(5),[.0001,0.]) for w in (.7,.71))
        b=multitone_content_bound(a,refs);_,E=direct_residual(a,refs,[np.pi/2,np.pi/2])
        self.assertGreater(E,np.sum(b.reference_group_energy_ceilings))
        self.assertAlmostEqual(E,b.uniform_excess_ceiling,delta=5e-23)

    def test_15_slow_beating_identity_does_not_require_a_growing_energy_ceiling(self):
        g=sealed_tents();a=state(g,zero=True);w0=1/np.sqrt(24);ws=(.7,.71);D=.0001
        refs=tuple(periodic_reference(g,w,np.zeros(5),[(w0*w0-w*w)*D,0.]) for w in ws)
        b=multitone_readout_bound(multitone_content_bound(a,refs),np.eye(9),'nodes')
        t=np.linspace(0.,4*np.pi/(ws[1]-ws[0]),2001)
        particular=sum(np.real(r.physical_phasor[7]*np.exp(1j*r.frequency*t)) for r in refs)
        envelope=2*D*np.cos((ws[1]-ws[0])*t/2)*np.cos((ws[1]+ws[0])*t/2)
        np.testing.assert_allclose(particular,envelope,atol=2e-17)
        actual=particular-2*D*np.cos(w0*t)
        self.assertLessEqual(np.max(np.abs(actual)),b.uniform_absolute_cap[7]+4e-17)

    def test_16_approaching_a_supplied_resonance_increases_not_regularizes_bound(self):
        g=sealed_tents();a=state(g,zero=True);w0=1/np.sqrt(24);ceilings=[]
        for delta in (.01,.001):
            refs=[periodic_reference(g,w0+delta,np.zeros(5),[.0001,0.])]
            ceilings.append(multitone_content_bound(a,refs).uniform_excess_ceiling)
        self.assertGreater(ceilings[1],50*ceilings[0])
        with self.assertRaises(ValueError):periodic_reference(g,w0,np.zeros(5),[.0001,0.])

    def test_17_zero_excess_pressure_centers_for_distinct_tones_are_not_removed(self):
        g=sealed_tents();a=state(g,zero=True);u=np.array([0.,0.,.01,0.,0.]);ws=(.7,.8)
        refs=tuple(periodic_reference(g,w,sign*u,np.zeros(2)) for w,sign in zip(ws,(1.,-1.)))
        b=multitone_content_bound(a,refs);out=multitone_readout_bound(b,np.eye(9),'nodes')
        self.assertEqual(b.uniform_excess_ceiling,0.)
        self.assertAlmostEqual(out.uniform_absolute_cap[2],2*.01*(1/ws[0]+1/ws[1]))

    def test_18_existing_counterwaves_remain_with_zero_multitone_input(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001))
        refs=tuple(periodic_reference(g,w,np.zeros(5),np.zeros(2)) for w in (.7,.8))
        b=multitone_content_bound(a,refs)
        self.assertAlmostEqual(b.uniform_excess_ceiling,8e-6,delta=3e-20)
        np.testing.assert_allclose(multitone_residual_content(b,[.4,.8]),0.,atol=1e-18)

    def test_19_invalid_empty_reference_sequence_and_wrong_geometry_refused(self):
        a=state()
        for refs in (None,[],[None],tones(geometry())):
            with self.assertRaises(ValueError):multitone_content_bound(a,refs)

    def test_20_nonpositive_actual_analysis_refused(self):
        with self.assertRaises(ValueError):multitone_content_bound(state(geometry(pressure=.15)),[])

    def test_21_content_phases_must_be_finite_real_and_one_per_pattern(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry))
        for phases in ([0.],[[0.,0.]],[np.nan,0.],[1j,0.]):
            with self.assertRaises(ValueError):multitone_residual_content(b,phases)

    def test_22_readout_dimension_and_explicit_name_required(self):
        a=state();b=multitone_content_bound(a,tones(a.geometry))
        with self.assertRaises(ValueError):multitone_readout_bound(b,np.eye(8),'nodes')
        with self.assertRaises(ValueError):multitone_readout_bound(b,np.eye(9),'')

    def test_23_actual_fields_unchanged_and_returned_arrays_readonly(self):
        a=state();x=a.physical_state.copy();old=[h.right.copy() for h in a.histories];b=multitone_content_bound(a,tones(a.geometry))
        np.testing.assert_array_equal(a.physical_state,x)
        for h,right in zip(a.histories,old):np.testing.assert_array_equal(h.right,right)
        for value in (b.initial_cross_bounds,b.reference_group_energy_ceilings,multitone_residual_content(b,[.2,.4])):
            with self.assertRaises(ValueError):value.flat[0]=9.

    def test_24_three_frequencies_mixed_groups_direct_full_history_check(self):
        a=state();refs=tones(a.geometry,(.7,.8,.7,.9));b=multitone_content_bound(a,refs);phases=[.3,1.2,2.1,3.4]
        self.assertEqual(b.frequency_groups,((0,2),(1,),(3,)))
        k,E=direct_residual(a,refs,phases)
        np.testing.assert_allclose(multitone_residual_content(b,phases),k,atol=1e-17)
        self.assertLess(E,b.uniform_excess_ceiling)

    def test_25_interleaved_groups_use_identical_scalar_initial_energy(self):
        a=state();refs=tones(a.geometry,(.7,.8,.7,.9))
        bound=multitone_content_bound(a,refs)
        initial=bound.group_families[0].factor[:,0]
        expected=.5*math.fsum(float(v)*float(v) for v in initial)
        for family in bound.group_families:
            np.testing.assert_array_equal(family.factor[:,0],initial)
            self.assertEqual(family.initial_excess_energy,expected)
        self.assertEqual(bound.initial_excess_energy,expected)
        reverse=multitone_content_bound(a,refs[::-1])
        self.assertEqual(reverse.initial_excess_energy,expected)


if __name__=='__main__':unittest.main(verbosity=2)
