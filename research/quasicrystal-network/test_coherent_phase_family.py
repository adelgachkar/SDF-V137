"""Joint relative-phase accounting without independent-energy assumptions."""
import unittest
import math
import numpy as np
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_periodic_content_certificate import U,F,quadrature_residual
from constrained_delay_energy import content_energy,wave_history
from periodic_content_certificate import periodic_reference,periodic_readout_certificate
from phase_robust_content import phase_energy_model,phase_robust_readout_bound
from coherent_phase_family import (coherent_phase_family,coherent_residual_energy,
    coherent_residual_content,coherent_phase_readout_bound)


U2=np.array([0.,.0004j,.0001,0.,-.0002]);F2=np.array([-.0002j,.0003+.0001j])


def patterns(g):
    return (periodic_reference(g,.7,U,F),periodic_reference(g,.7,U2,F2))


def aggregate(refs,phases):
    source=sum((r.source_phasor*np.exp(1j*p) for r,p in zip(refs,phases)),np.zeros(7,dtype=complex))
    return periodic_reference(refs[0].geometry,refs[0].frequency,source[:5],source[5:])


class CoherentFamilyTests(unittest.TestCase):
    def test_01_one_pattern_recovers_stage36_energy_ceiling(self):
        a=state();r=patterns(a.geometry)[0];old=phase_energy_model(a,r);fam=coherent_phase_family(a,[r])
        np.testing.assert_allclose(fam.factor,old.factor,atol=0.)
        self.assertAlmostEqual(fam.uniform_excess_ceiling,old.uniform_excess_ceiling,delta=2e-19)

    def test_02_one_pattern_recovers_stage36_readout_bound(self):
        a=state();r=patterns(a.geometry)[0]
        x=coherent_phase_readout_bound(coherent_phase_family(a,[r]),np.eye(9),'nodes')
        y=phase_robust_readout_bound(phase_energy_model(a,r),np.eye(9),'nodes')
        np.testing.assert_allclose(x.uniform_absolute_cap,y.uniform_absolute_cap,atol=3e-17)

    def test_03_joint_gram_keeps_nonzero_cross_pattern_block(self):
        a=state();fam=coherent_phase_family(a,patterns(a.geometry))
        np.testing.assert_array_equal(fam.gram,fam.factor.T@fam.factor)
        self.assertGreater(np.linalg.norm(fam.gram[1:3,3:5]),1e-10)
        self.assertGreater(fam.pair_interaction_bounds[0,1],0.)
        np.testing.assert_array_equal(fam.pair_interaction_bounds,fam.pair_interaction_bounds.T)

    def test_04_joint_energy_matches_new_solve_of_aggregate_source(self):
        a=state();refs=patterns(a.geometry);fam=coherent_phase_family(a,refs)
        for phases in ((0.,0.),(.2,1.1),(2.7,.4),(1.3,5.1)):
            r=aggregate(refs,phases);old=periodic_readout_certificate(a,r,np.eye(9),'nodes')
            self.assertAlmostEqual(coherent_residual_energy(fam,phases),old.residual_excess_energy,delta=3e-19)

    def test_05_nonuniform_wave_history_checked_by_independent_integrals(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);x=state(g).physical_state
        profiles=tuple(wave_history(g.tangent,j,tau*np.array([.1,.2,.3,.4]),
            .001*np.array([1.,-.2,.4,-1.]),.001*np.array([.2,-.3,.7,.4])*(j+1))
            for j,tau in enumerate(g.tangent.delays))
        a=content_energy(g,x[:5],x[5:7],x[7:],profiles);refs=patterns(g);fam=coherent_phase_family(a,refs)
        phases=(.3,1.1);r=aggregate(refs,phases);k,E=quadrature_residual(a,r,0.)
        self.assertAlmostEqual(coherent_residual_energy(fam,phases),E,delta=3e-19)
        np.testing.assert_allclose(coherent_residual_content(fam,phases),k,atol=6e-18)

    def test_06_analytic_ceiling_covers_joint_phase_samples_without_grid_optimization(self):
        a=state();fam=coherent_phase_family(a,patterns(a.geometry))
        # Regression points only: all-phase coverage follows the block norm inequality.
        for t in np.linspace(0.,2*np.pi,9):
            for s in np.linspace(0.,2*np.pi,7):
                self.assertLessEqual(coherent_residual_energy(fam,[t,s]),fam.uniform_excess_ceiling+3e-19)

    def test_07_identical_sources_can_quadruple_not_merely_double_energy(self):
        g=sealed_tents();a=state(g,zero=True);r=periodic_reference(g,.7,np.zeros(5),[.0001,0.])
        one=coherent_phase_family(a,[r]);two=coherent_phase_family(a,[r,r]);phase=np.pi/2
        E=coherent_residual_energy(one,[phase]);joint=coherent_residual_energy(two,[phase,phase])
        self.assertAlmostEqual(joint/E,4.,places=13)
        self.assertGreater(joint,2*E)
        self.assertAlmostEqual(two.uniform_excess_ceiling/one.uniform_excess_ceiling,4.,places=13)

    def test_08_opposed_input_commands_cancel_without_deleting_a_wave_channel(self):
        g=sealed_tents();a=state(g,zero=True)
        refs=(periodic_reference(g,.7,np.zeros(5),[.0001,0.]),periodic_reference(g,.7,np.zeros(5),[-.0001,0.]))
        fam=coherent_phase_family(a,refs)
        self.assertLess(coherent_residual_energy(fam,[0.,0.]),1e-35)
        self.assertGreater(coherent_residual_energy(fam,[np.pi/2,3*np.pi/2]),0.)

    def test_09_cancelled_commands_do_not_reset_opposed_existing_histories(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001))
        refs=(periodic_reference(g,.7,U,F),periodic_reference(g,.7,-U,-F))
        fam=coherent_phase_family(a,refs)
        self.assertGreater(a.excess_energy,0.)
        self.assertAlmostEqual(coherent_residual_energy(fam,[0.,0.]),a.excess_energy,delta=3e-20)

    def test_10_content_matches_actual_minus_complete_aggregate_reference(self):
        a=state();refs=patterns(a.geometry);fam=coherent_phase_family(a,refs);phases=[.8,2.1]
        r=aggregate(refs,phases)
        np.testing.assert_allclose(coherent_residual_content(fam,phases),a.content-r.content_phasor.real,atol=6e-18)

    def test_11_orthogonal_sealed_modes_do_not_acquire_spurious_interaction(self):
        g=sealed_tents();a=state(g,zero=True)
        refs=(periodic_reference(g,.7,np.zeros(5),[.0001,0.]),periodic_reference(g,.7,np.zeros(5),[0.,.0001]))
        fam=coherent_phase_family(a,refs)
        self.assertLess(fam.pair_interaction_bounds[0,1],1e-23)
        self.assertAlmostEqual(fam.uniform_excess_ceiling,np.sum(fam.self_energy_ceilings),delta=3e-23)

    def test_12_rephase_each_pattern_without_changing_unknown_relative_phase_cap(self):
        a=state();refs=patterns(a.geometry);shift=[.3,1.2]
        rotated=tuple(periodic_reference(a.geometry,.7,r.source_phasor[:5]*np.exp(1j*p),r.source_phasor[5:]*np.exp(1j*p)) for r,p in zip(refs,shift))
        x=coherent_phase_family(a,refs);y=coherent_phase_family(a,rotated)
        self.assertAlmostEqual(x.uniform_excess_ceiling,y.uniform_excess_ceiling,delta=3e-19)
        bx=coherent_phase_readout_bound(x,np.eye(9),'nodes');by=coherent_phase_readout_bound(y,np.eye(9),'nodes')
        np.testing.assert_allclose(bx.uniform_absolute_cap,by.uniform_absolute_cap,atol=4e-17)

    def test_13_pattern_order_does_not_change_energy_or_ceiling(self):
        a=state();refs=patterns(a.geometry);x=coherent_phase_family(a,refs);y=coherent_phase_family(a,refs[::-1])
        self.assertAlmostEqual(coherent_residual_energy(x,[.2,.9]),coherent_residual_energy(y,[.9,.2]),delta=2e-19)
        self.assertAlmostEqual(x.uniform_excess_ceiling,y.uniform_excess_ceiling,delta=2e-19)

    def test_14_zero_pattern_adds_no_fresh_initial_energy_or_cost(self):
        a=state();r=patterns(a.geometry)[0];zero=periodic_reference(a.geometry,.7,np.zeros(5),np.zeros(2))
        one=coherent_phase_family(a,[r]);two=coherent_phase_family(a,[r,zero])
        self.assertAlmostEqual(one.uniform_excess_ceiling,two.uniform_excess_ceiling,delta=2e-19)
        self.assertAlmostEqual(two.initial_excess_energy,a.excess_energy,delta=2e-19)

    def test_15_exact_two_source_sealed_trajectories_stay_inside_output_cap(self):
        g=sealed_tents();a=state(g,zero=True);w=.7;w0=1/np.sqrt(24);A=.0001;d=A/(w0*w0-w*w)
        refs=(periodic_reference(g,w,np.zeros(5),[A,0.]),periodic_reference(g,w,np.zeros(5),[-A,0.]))
        bound=coherent_phase_readout_bound(coherent_phase_family(a,refs),np.eye(9),'nodes')
        t=np.linspace(0.,300.,601)
        for phases in ((0.,0.),(.2,1.3),(np.pi/2,3*np.pi/2)):
            q1=np.zeros(len(t));v1=np.zeros(len(t))
            for sign,p in zip((1.,-1.),phases):
                q1+=sign*d*(np.cos(w*t+p)-np.cos(p)*np.cos(w0*t)+(w/w0)*np.sin(p)*np.sin(w0*t))
                v1+=sign*d*(-w*np.sin(w*t+p)+w0*np.cos(p)*np.sin(w0*t)+w*np.sin(p)*np.cos(w0*t))
            q=np.column_stack((q1,np.zeros(len(t))));v=np.column_stack((v1,np.zeros(len(t))));p=-q@g.tangent.G.T/g.tangent.C[None,:]
            self.assertTrue(np.all(np.abs(np.column_stack((p,v,q)))<=bound.uniform_absolute_cap+3e-17))

    def test_16_joint_center_amplitudes_remain_when_all_excess_energy_is_zero(self):
        g=sealed_tents();a=state(g,zero=True);w=.7;u=np.array([0.,0.,.01,0.,0.])
        refs=(periodic_reference(g,w,u,np.zeros(2)),periodic_reference(g,w,-u,np.zeros(2)))
        fam=coherent_phase_family(a,refs);b=coherent_phase_readout_bound(fam,np.eye(9),'nodes')
        self.assertEqual(fam.uniform_excess_ceiling,0.)
        self.assertAlmostEqual(b.uniform_absolute_cap[2],4*.01/w)
        actual=2*.01/w*(np.sin(np.pi+np.pi/2)-np.sin(np.pi/2))
        self.assertAlmostEqual(abs(actual),b.uniform_absolute_cap[2])

    def test_17_original_content_center_is_retained_once_not_per_pattern(self):
        a=state();fam=coherent_phase_family(a,patterns(a.geometry));b=coherent_phase_readout_bound(fam,np.eye(9),'nodes')
        np.testing.assert_allclose(fam.initial_content,a.content,atol=4e-18)
        np.testing.assert_allclose(b.constant_center,a.center_state,atol=3e-17)

    def test_18_distinct_even_nearby_frequencies_are_not_merged(self):
        a=state();r=patterns(a.geometry)[0]
        for w in (.8,np.nextafter(.7,1.)):
            other=periodic_reference(a.geometry,w,U2,F2)
            with self.assertRaisesRegex(ValueError,'SAME supplied frequency'):coherent_phase_family(a,[r,other])

    def test_19_geometry_substitution_or_nonpositive_initial_analysis_refused(self):
        a=state();r=periodic_reference(geometry(),.7,U,F)
        with self.assertRaises(ValueError):coherent_phase_family(a,[r])
        with self.assertRaises(ValueError):coherent_phase_family(state(geometry(pressure=.15)),[r])

    def test_20_empty_or_invalid_reference_family_is_refused(self):
        a=state()
        for refs in ([],[None]):
            with self.assertRaises(ValueError):coherent_phase_family(a,refs)

    def test_21_phase_vector_shape_and_finite_real_values_required(self):
        a=state();fam=coherent_phase_family(a,patterns(a.geometry))
        for phases in ([0.],[[0.,0.]],[np.nan,0.],[.2j,0.]):
            with self.assertRaises(ValueError):coherent_residual_energy(fam,phases)
            with self.assertRaises(ValueError):coherent_residual_content(fam,phases)

    def test_22_readout_shape_and_name_are_not_inferred(self):
        a=state();fam=coherent_phase_family(a,patterns(a.geometry))
        with self.assertRaises(ValueError):coherent_phase_readout_bound(fam,np.eye(8),'nodes')
        with self.assertRaises(ValueError):coherent_phase_readout_bound(fam,np.eye(9),'')

    def test_23_joint_outputs_readonly_and_actual_history_unchanged(self):
        a=state();x=a.physical_state.copy();h=a.histories[0].right.copy();fam=coherent_phase_family(a,patterns(a.geometry))
        np.testing.assert_array_equal(a.physical_state,x);np.testing.assert_array_equal(a.histories[0].right,h)
        for value in (fam.factor,fam.gram,fam.initial_cross_bounds,fam.pair_interaction_bounds):
            with self.assertRaises(ValueError):value.flat[0]=9.

    def test_24_three_patterns_keep_all_pair_blocks_and_complete_superposition(self):
        a=state();r1,r2=patterns(a.geometry);r3=periodic_reference(a.geometry,.7,.3*U-.2*U2,.3*F-.2*F2)
        refs=(r1,r2,r3);fam=coherent_phase_family(a,refs);phases=(.2,1.1,2.3)
        old=periodic_readout_certificate(a,aggregate(refs,phases),np.eye(9),'nodes')
        self.assertEqual(fam.gram.shape,(7,7));self.assertEqual(fam.pair_interaction_bounds.shape,(3,3))
        self.assertAlmostEqual(coherent_residual_energy(fam,phases),old.residual_excess_energy,delta=3e-19)
        self.assertLessEqual(coherent_residual_energy(fam,phases),fam.uniform_excess_ceiling)

    def test_25_initial_energy_reduction_is_independent_of_family_width(self):
        a=state();r1,r2=patterns(a.geometry)
        families=[coherent_phase_family(a,refs) for refs in ((r1,),(r1,r2),(r1,r2,r1))]
        initial=families[0].factor[:,0]
        expected=.5*math.fsum(float(v)*float(v) for v in initial)
        for family in families:
            np.testing.assert_array_equal(family.factor[:,0],initial)
            self.assertEqual(family.initial_excess_energy,expected)


if __name__=='__main__':unittest.main(verbosity=2)
