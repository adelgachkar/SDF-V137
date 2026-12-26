"""24 checks for signed two-factor response attribution and integral flux recovery."""
import unittest
from unittest.mock import patch
import numpy as np
import coupled_port_receiver_resolution as m


def synthetic(a,b,c,d):
    values=dict(zip(m.CASES,(a,b,c,d)))
    return {key:dict(time=np.arange(len(value),dtype=float),
                    **{name:np.asarray(value,dtype=float).copy() for name in m.pulse.OBSERVABLES})
            for key,value in values.items()}


class CoupledPortReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=m.refined.build_refined_receiver(8,16,4)
        cls.cached=None

    @classmethod
    def studies(cls):
        if cls.cached is None:cls.cached=[m.run_experiment(2),m.run_experiment(3)]
        return cls.cached

    def test_01_signed_addition_not_error_share(self):
        result=m.signed_effects(synthetic([10,10],[11,12],[13,14],[15,18]))
        for r in result.values():
            self.assertEqual(r['signed_closure_absolute'],0.)
            self.assertEqual(r['signed_components_at_total_peak'],dict(receiver=2.,ports=4.,interaction=2.,total=8.))

    def test_02_opposite_effects_cancel_without_adding_norms(self):
        result=m.signed_effects(synthetic([10,10],[11,9],[9,11],[10,10]))
        for r in result.values():
            self.assertEqual(r['norms']['receiver']['relative'],.1)
            self.assertEqual(r['norms']['ports']['relative'],.1)
            self.assertEqual(r['norms']['total']['relative'],0.)
            self.assertEqual(r['cancellation_at_total_peak'],1.)

    def test_03_mixed_increment_is_not_assumed_zero(self):
        r=m.signed_effects(synthetic([0,0],[1,1],[2,2],[6,6]))['eta']
        self.assertEqual(r['norms']['interaction']['absolute'],3.)
        self.assertEqual(r['dominant_norm'],'interaction')

    def test_04_conditional_effects_close_both_paths(self):
        result=m.signed_effects(synthetic([2,3],[5,8],[9,10],[14,18]))
        for r in result.values():
            self.assertEqual(r['receiver_path_closure_absolute'],0.)
            self.assertEqual(r['port_path_closure_absolute'],0.)

    def test_05_common_finest_case_scale(self):
        r=m.signed_effects(synthetic([1,1],[2,2],[4,4],[8,8]))['eta']
        self.assertEqual(r['reference_case'],'D');self.assertEqual(r['reference_scale'],8.)
        self.assertEqual(r['norms']['receiver']['relative'],1/8)
        self.assertEqual(r['norms']['ports']['relative'],3/8)

    def test_06_peak_components_are_at_one_common_time(self):
        r=m.signed_effects(synthetic([0,0,0],[4,0,0],[0,3,0],[1,2,8]))['eta']
        self.assertEqual(r['total_peak_time'],2.)
        self.assertEqual(r['signed_components_at_total_peak']['receiver'],0.)
        self.assertEqual(r['signed_components_at_total_peak']['interaction'],8.)

    def test_07_all_zero_histories_have_zero_relative_effect(self):
        result=m.signed_effects(synthetic([0,0],[0,0],[0,0],[0,0]))
        for r in result.values():
            self.assertEqual(r['cancellation_at_total_peak'],0.)
            self.assertTrue(all(n['relative']==0. for n in r['norms'].values()))

    def test_08_zero_reference_scale_is_not_infinite_or_hidden(self):
        r=m.signed_effects(synthetic([1,1],[2,2],[3,3],[0,0]))['eta']
        self.assertIsNone(r['norms']['receiver']['relative'])
        self.assertGreater(r['norms']['total']['absolute'],0.)

    def test_09_missing_cases_and_unaligned_times_refused(self):
        data=synthetic([0,0],[1,1],[2,2],[3,3]);bad=dict(data);bad.pop('A')
        with self.assertRaises(ValueError):m.signed_effects(bad)
        data['B']['time']=np.array([0.,2.])
        with self.assertRaisesRegex(ValueError,'Identical physical times'):m.signed_effects(data)

    def test_10_nonfinite_or_mismatched_observable_refused(self):
        for value in ([1.],[np.nan,0.],[[1.,2.]]):
            data=synthetic([0,0],[1,1],[2,2],[3,3]);data['A']['eta']=value
            with self.assertRaisesRegex(ValueError,'Finite comparable'):m.signed_effects(data)

    def test_11_recovered_integral_flux_matches_arbitrary_compatible_velocity(self):
        rng=np.random.default_rng(11);v=rng.normal(size=(257,self.model['size']))*1e-7
        flow=v@self.model['injection_map'].T
        recovered=m.recover_half_edge_flux(self.model,v)
        np.testing.assert_allclose(recovered,flow[:,:2].sum(axis=1),rtol=1e-11,atol=1e-20)

    def test_12_recovery_preserves_circulation_and_half_edge_orientation(self):
        model=self.model;v=model['loop_basis'][:,0][None,:]*1e-7
        recovered=m.recover_half_edge_flux(model,v)
        direct=(v@model['injection_map'].T)[:,:model['n']//2].sum(axis=1)
        np.testing.assert_allclose(recovered,direct,atol=1e-20)
        np.testing.assert_allclose(m.recover_half_edge_flux(model,-v),-recovered,atol=1e-20)
        np.testing.assert_array_equal(m.recover_half_edge_flux(model,np.zeros_like(v)),[0.])

    def test_13_actual_design_and_all_mode_counts(self):
        expected=dict(A=(95,31,64),B=(159,31,128),C=(127,63,64),D=(191,63,128))
        for r in self.studies():
            self.assertEqual(r['configurations'],dict(A=[32,32,16],B=[32,64,16],C=[32,32,32],D=[32,64,32]))
            for key,row in r['rows'].items():
                self.assertEqual((row['size'],row['circulation_modes'],row['positive_modes']),expected[key])

    def test_14_same_force_times_tolerances_and_unfiltered_observables(self):
        for r in self.studies():
            self.assertEqual((r['force_amplitude'],r['force_duration']),(1e-4,1.))
            self.assertEqual(r['observation_interval'],[0.,2.])
            self.assertEqual((r['observation_count'],r['dense_observation_count']),(513,1025))
            self.assertEqual((r['space_tolerance'],r['phase_tolerance']),(.01,.01))
            self.assertEqual(set(r['effects']),set(m.pulse.OBSERVABLES))

    def test_15_actual_independent_work_pressure_and_content_controls(self):
        for r in self.studies():
            for row in r['rows'].values():
                self.assertLess(row['energy_work_relative'],1e-9)
                self.assertLess(row['work_quadrature_relative'],1e-9)
                self.assertLess(row['pressure_match_absolute']/row['pressure_scale'],1e-9)
                self.assertLess(row['global_volume_rate_identity_absolute'],1e-16)
                self.assertLess(row['material_content_absolute'],1e-16)
                self.assertLess(row['phase_quadrature_change'],1e-8)

    def test_16_actual_recovery_is_roundoff_level_not_a_replacement_readout(self):
        for r in self.studies():
            for row in r['rows'].values():self.assertLess(row['half_flux_recovery_relative'],1e-11)

    def test_17_signed_closure_in_actual_histories(self):
        for r in self.studies():
            for key in ('effects','effects_1025'):
                for effect in r[key].values():
                    for field in ('signed_closure_absolute','receiver_path_closure_absolute','port_path_closure_absolute'):
                        self.assertLess(effect[field],1e-16)
                    signed=effect['signed_components_at_total_peak']
                    self.assertAlmostEqual(sum(signed[k] for k in ('receiver','ports','interaction')),signed['total'],places=15)

    def test_18_dense_observation_does_not_change_pair_classifications(self):
        for r in self.studies():
            for key in m.COMPARISONS:
                a=r['comparisons'][key];b=r['comparisons_1025'][key]
                self.assertEqual(a['spatial_readouts_pass'],b['spatial_readouts_pass'])
                self.assertEqual(a['phase_error'],b['phase_error'])

    def test_19_dense_observation_preserves_effect_ranking(self):
        for r in self.studies():
            for name,e in r['effects'].items():
                d=r['effects_1025'][name]
                self.assertEqual(e['dominant_norm'],d['dominant_norm'])
                for key in ('receiver','ports','interaction','total'):
                    self.assertLess(abs(e['norms'][key]['relative']-d['norms'][key]['relative']),1e-4)

    def test_20_receiver_not_saturated_and_interface_not_uniquely_identified(self):
        for r in self.studies():
            self.assertFalse(r['receiver_saturation_demonstrated'])
            self.assertFalse(r['unique_interface_bottleneck_demonstrated'])
            self.assertFalse(r['continuum_error_bound_proved'])
            self.assertFalse(r['full_joint_convergence_demonstrated'])
            self.assertEqual(r['effects']['port_power']['dominant_norm'],'receiver')
            self.assertEqual(r['effects']['fluid_force']['dominant_norm'],'receiver')
            self.assertEqual(r['effects']['eta']['dominant_norm'],'ports')

    def test_21_joint_diagonal_can_partly_cancel_receiver_and_port_changes(self):
        u2,u3=self.studies()
        self.assertGreater(u2['effects']['port_power']['cancellation_at_total_peak'],.3)
        self.assertGreater(u3['effects']['port_power']['cancellation_at_total_peak'],.1)
        self.assertFalse(u2['comparisons']['joint_diagonal']['spatial_readouts_pass'])
        self.assertFalse(u3['comparisons']['joint_diagonal']['spatial_readouts_pass'])
        self.assertGreater(u2['comparisons']['receiver_at_ports32']['errors']['port_power']['relative'],.01)
        self.assertGreater(u3['comparisons']['receiver_at_ports32']['errors']['half_edge_flux']['relative'],.01)

    def test_22_whole_design_budget_refusal_precedes_any_assembly(self):
        with patch.object(m.refined,'build_refined_receiver',side_effect=AssertionError('must not allocate')):
            with self.assertRaisesRegex(ValueError,'before assembly'):
                m.run_experiment(memory_budget=500*1024**2)
        base=m.refined.allocation_plan(32,64,32)['working_set_policy_bytes']
        with self.assertRaisesRegex(ValueError,'before assembly'):m.allocation_plan(32,64,32,base)

    def test_23_resource_policy_and_existing_caps_are_preserved(self):
        plan=m.allocation_plan(32,64,32)
        self.assertLess(plan['working_set_policy_bytes'],512*1024**2)
        self.assertEqual((plan['coordinates'],plan['gap_nodes']),(191,561))
        for grids in ((32,128,32),(64,64,32),(32,64,64),(32,64,48),(32,48,16)):
            with self.assertRaises(ValueError):m.allocation_plan(*grids)
        with self.assertRaises(ValueError):m.refined.partitioned.build_partitioned_bridge(32,64,32)
        for r in self.studies():self.assertFalse(r['optical_stage64_started'])

    def test_24_recovery_input_shape_and_nonfinite_values_refused(self):
        for v in (np.zeros(3),np.zeros((2,3)),np.full((1,self.model['size']),np.nan)):
            with self.assertRaisesRegex(ValueError,'Finite velocity history'):m.recover_half_edge_flux(self.model,v)
        empty=m.recover_half_edge_flux(self.model,np.zeros((0,self.model['size'])))
        self.assertEqual(empty.shape,(0,))


if __name__=='__main__':unittest.main()
