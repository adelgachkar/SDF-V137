"""24 checks: known continuum static minimum and unmodified conservative dynamics."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.linalg import solve
import paired_face_capacitance_reference as m


class PairedFaceCapacitanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=m.build_reference(8,16,4)
        cls.prepared=m.prepare_response(cls.model)
        cls.static=m.static_shape(cls.model)
        cls.cached=None

    @classmethod
    def studies(cls):
        if cls.cached is None:cls.cached=[m.study(2),m.study(3)]
        return cls.cached

    def test_01_only_compressible_receivers_enter_storage(self):
        r=m.static_reference(self.model)
        expected=sum(x['volume']/x['bulk_modulus'] for x in self.model['lines'])
        self.assertAlmostEqual(r['receiver_volume_compliance'],expected,places=14)
        self.assertGreater(self.model['volume_budget']['gap_volume'],0.)
        self.assertAlmostEqual(r['fluid_stiffness'],r['net_compression_area']**2/expected,places=13)

    def test_02_both_intrinsic_faces_and_work_dual_capacity(self):
        model=self.model;r=m.static_reference(model)
        f=m.bridge.base.face_integrals(model['edge'],model['degree'])
        self.assertEqual(model['solid_stiffness'],.5*f['bending_per_plate_rigidity'])
        self.assertEqual(model['solid_mass'],.5*f['area']*f['mass_fraction'])
        self.assertAlmostEqual(r['pressure_equivalent_volume_compliance'],
            r['net_compression_area']**2/r['effective_stiffness'],places=15)
        self.assertLess(r['pressure_equivalent_volume_compliance'],r['face_only_volume_compliance'])

    def test_03_static_minimizer_satisfies_force_equilibrium(self):
        s=self.static;unit=np.eye(self.model['size'])[0]
        np.testing.assert_allclose(self.model['K']@s['shape'],s['effective_stiffness']*unit,atol=1e-10)
        self.assertEqual(s['shape'][0],1.)
        self.assertGreater(s['effective_stiffness'],self.model['solid_stiffness'])

    def test_04_cauchy_energy_identity_for_arbitrary_not_just_static_states(self):
        rng=np.random.default_rng(4)
        for degree in (2,3):
            model=m.build_reference(8,16,4,degree=degree)
            q=rng.normal(size=model['size'])*1e-7;v=rng.normal(size=model['size'])*1e-7
            d=m.energy_split(model,q,v)
            self.assertGreaterEqual(d['acoustic_pressure_fluctuation'],0.)
            self.assertLess(abs(d['reconstruction_residual'])/d['total'],1e-11)
            self.assertLess(abs(d['content_residual']),1e-17)

    def test_05_geometric_content_identity_has_physical_pressure_mean(self):
        rng=np.random.default_rng(5);q=rng.normal(size=self.model['size'])*1e-6
        d=m.energy_split(self.model,q,np.zeros_like(q))
        self.assertLess(abs(d['content_residual']),1e-16)
        self.assertNotEqual(m.static_reference(self.model)['pressure_per_eta'],0.)

    def test_06_known_reference_gives_actual_static_not_self_comparison_error(self):
        for result in self.studies():
            rows=result['static_rows']
            self.assertTrue(all(r['stiffness_excess']>0 for r in rows))
            self.assertTrue(all(a['stiffness_excess']>b['stiffness_excess'] for a,b in zip(rows[:-1],rows[1:])))
            self.assertTrue(all(1.99<p<2.01 for p in result['static_orders']))
            self.assertLess(rows[-1]['relative_error'],2e-9)

    def test_07_static_error_is_pressure_nonuniformity_energy(self):
        for result in self.studies():
            for row in result['static_rows']:
                self.assertLess(row['identity_residual_absolute'],1e-11)
                self.assertAlmostEqual(row['stiffness_excess'],row['nonuniform_pressure_energy_twice'],places=11)

    def test_08_curved_asymmetric_geometry_and_bulk_moduli(self):
        model=m.build_reference(8,16,4,degree=3,closure_fraction=.2,
            receiver_areas=(.01,.02),bulk_moduli=(1.,1.5))
        s=m.static_shape(model);r=s['known_reference'];coarse=m.static_reference(model,16)
        self.assertLess(abs(r['effective_stiffness']-coarse['effective_stiffness']),1e-12)
        self.assertGreater(s['stiffness_excess'],-1e-11)
        self.assertLess(s['identity_residual_absolute'],1e-10)
        d=m.energy_split(model,s['shape']*1e-6,np.zeros(model['size']))
        self.assertLess(abs(d['reconstruction_residual'])/d['total'],1e-10)

    def test_09_static_port_refinement_control_is_not_dynamic_convergence(self):
        for result in self.studies():
            self.assertLess(result['static_port_8_to_32_relative'],1e-11)
            self.assertFalse(result['full_joint_convergence_demonstrated'])
            self.assertFalse(result['old_transient_one_percent_criterion_reclassified'])

    def test_10_static_gauge_does_not_destroy_circulation_states(self):
        model=self.model;q=self.static['shape'];n=model['loop_basis'][:,0]
        np.testing.assert_allclose(model['K']@(q+n),model['K']@q,atol=1e-10)
        self.assertGreater(m.bridge.energy(model,np.zeros_like(n),n),0.)
        for line,strain in zip(model['lines'],model['strains']):
            np.testing.assert_allclose(strain@(q+n),strain@q,atol=1e-12)

    def test_11_all_modes_retained_and_force_compatible(self):
        model=self.model;p=self.prepared
        self.assertEqual(sum(p['lam']==0),2*model['n']-1)
        self.assertEqual(sum(p['lam']>0),2*model['receiver_n'])
        np.testing.assert_allclose(p['modes'].T@model['M']@p['modes'],np.eye(model['size']),atol=1e-10)
        np.testing.assert_allclose(p['mechanical_load'][p['lam']==0],0.,atol=1e-10)

    def test_12_harmonic_response_matches_direct_dynamic_stiffness(self):
        p=self.prepared;model=self.model;omega=.7*min(p['omega'][p['omega']>0])
        direct=solve(model['K']-omega**2*model['M'],np.eye(model['size'])[0],assume_a='sym')[0]
        self.assertAlmostEqual(m.frequency_response(p,[omega])['displacement_per_force'][0],direct,places=10)
        for result in self.studies():self.assertLess(result['direct_frequency_relative_error'],1e-9)

    def test_13_zero_frequency_is_static_compliance_not_relaxation_to_equilibrium(self):
        h=m.frequency_response(self.prepared,[0.])['displacement_per_force'][0]
        self.assertAlmostEqual(h,self.static['compliance'],places=10)
        low=m.frequency_response(self.prepared,[1e-100])['displacement_per_force'][0]
        self.assertEqual(low,h)  # exact null-port compatibility, not tiny-coefficient/omega^2 drift

    def test_14_undamped_poles_are_refused_not_regularized(self):
        omega=self.prepared['omega'][self.prepared['omega']>0][0]
        with self.assertRaisesRegex(ValueError,'no regularization'):
            m.frequency_response(self.prepared,[omega])
        with self.assertRaisesRegex(ValueError,'no regularization'):
            m.frequency_response(self.prepared,[omega*(1+1e-11)])

    def test_15_resonance_is_not_a_monotone_rc_lowpass(self):
        for result in self.studies():
            rows=result['harmonic_samples']
            self.assertGreater(rows[3]['ratio_to_static'],1.5)
            self.assertLess(rows[4]['ratio_to_static'],0.)
            self.assertTrue(result['pole_identification_is_not_a_modal_filter'])
            self.assertFalse(result['physical_subject_phase_law_derived'])

    def test_16_high_frequency_has_inertial_not_first_order_asymptote(self):
        unit=np.eye(self.model['size'])[0]
        inverse_mass=solve(self.model['M'],unit,assume_a='pos')[0]
        self.assertAlmostEqual(float(np.sum(self.prepared['mechanical_load']**2)),inverse_mass,places=9)
        for result in self.studies():self.assertLess(abs(result['high_frequency_asymptotic_ratio']-1),1e-6)

    def test_17_causal_kernel_initial_values_and_observation_blocks(self):
        t=np.linspace(0,2,257);h=m.causal_kernel(self.prepared,t)
        self.assertEqual(h['displacement_kernel'][0],0.)
        self.assertEqual(h['acceleration_kernel'][0],0.)
        self.assertAlmostEqual(h['velocity_kernel'][0],sum(self.prepared['mechanical_load']**2),places=11)
        individual=m.causal_kernel(self.prepared,t[127:130])
        for name in ('displacement_kernel','velocity_kernel','acceleration_kernel'):
            np.testing.assert_allclose(individual[name],h[name][127:130],atol=1e-12)

    def test_18_green_convolution_matches_existing_analytic_same_pulse(self):
        for result in self.studies():
            self.assertLess(result['convolution_to_analytic_relative'],1e-10)
            self.assertLess(result['convolution_refinement_relative'],1e-10)
            self.assertEqual(result['dynamic_grids'],dict(gap_n=32,receiver_n=64,port_n=32))

    def test_19_impulse_energy_and_equation_not_an_added_cycle_source(self):
        p=self.prepared;times=np.linspace(0,2,129);impulse=1e-8
        q,v=m.impulse_state(p,times,impulse)
        unit=np.eye(self.model['size'])[0]
        np.testing.assert_allclose(v[0],impulse*solve(self.model['M'],unit,assume_a='pos'),atol=1e-18)
        np.testing.assert_allclose(q[:,0],impulse*m.causal_kernel(p,times)['displacement_kernel'],atol=1e-19)
        for result in self.studies():self.assertLess(result['impulse_energy_relative'],1e-9)

    def test_20_nonzero_circulation_velocity_is_not_erased_by_compliance_reduction(self):
        model=self.model;loop=model['loop_basis'][:,0]*1e-7
        p=m.pulse.prepare(model,m.bridge.initial_state(model,velocity=loop))
        times=np.linspace(0,2,33);z,zd,_=m.pulse.modal_state(p,times,m.pulse.Pulse(amplitude=0.))
        np.testing.assert_allclose(z@p['modes'].T,times[:,None]*loop,atol=1e-16)
        np.testing.assert_allclose(zd@p['modes'].T,np.broadcast_to(loop,(len(times),len(loop))),atol=1e-16)

    def test_21_existing_pulse_faces_thresholds_and_caps_are_unchanged(self):
        f=m.pulse.Pulse()
        self.assertEqual((f.amplitude,f.duration),(1e-4,1.))
        self.assertEqual((m.pulse.SPACE_TOLERANCE,m.pulse.PHASE_TOLERANCE),(.01,.01))
        for grids in ((64,64,32),(32,128,32),(32,64,64)):
            with self.assertRaises(ValueError):m.build_reference(*grids)
        with self.assertRaises(ValueError):m.refined.partitioned.build_partitioned_bridge(32,64,32)
        for result in self.studies():self.assertFalse(result['optical_stage64_started'])

    def test_22_budget_refusal_precedes_model_assembly(self):
        with patch.object(m.refined,'build_refined_receiver',side_effect=AssertionError('must not allocate')):
            with self.assertRaisesRegex(ValueError,'before assembly'):
                m.build_reference(32,64,32,memory_budget=128*1024**2)
        base=m.refined.allocation_plan(32,64,32)['working_set_policy_bytes']
        with self.assertRaisesRegex(ValueError,'before assembly'):
            m.allocation_plan(32,64,32,base)

    def test_23_predeclared_memory_plan_and_no_size_extension(self):
        p=m.allocation_plan(32,64,32)
        self.assertEqual((p['coordinates'],p['circulation_modes'],p['positive_modes']),(191,63,128))
        self.assertLess(p['working_set_policy_bytes'],512*1024**2)
        self.assertGreater(p['diagnostic_workspace_bytes'],0)
        self.assertIn('not an OS-enforced',p['note'])

    def test_24_invalid_inputs_are_explicitly_rejected(self):
        for frequency in ([],[-1.],[np.nan],[[1.]]):
            with self.assertRaises(ValueError):m.frequency_response(self.prepared,frequency)
        for tolerance in (True,0.,1.,np.nan):
            with self.assertRaises(ValueError):m.frequency_response(self.prepared,[1.],tolerance)
        for times in ([],[-1.],[np.inf],[[0.]]):
            with self.assertRaises(ValueError):m.causal_kernel(self.prepared,times)
        for kwargs in (dict(panels=0),dict(panels=True),dict(order=1),dict(order=33)):
            with self.assertRaises(ValueError):m.convolution_response(self.prepared,[0.,1.],m.pulse.Pulse(),**kwargs)
        with self.assertRaises(ValueError):m.static_reference(self.model,64)


if __name__=='__main__':unittest.main()
