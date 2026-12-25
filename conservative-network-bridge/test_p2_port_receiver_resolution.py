"""24 checks: nested volume ports/P2 embeddings and nondiagnonal acceptance."""
import unittest
from unittest.mock import patch
import numpy as np
import p2_port_receiver_resolution as m


class P2PortReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=m.p2.build_quadratic_bridge(8,4,4)
        cls.b=m.p2.build_quadratic_bridge(8,8,4)
        cls.d=m.p2.build_quadratic_bridge(8,8,8)
        cls.cached=None

    @classmethod
    def studies(cls):
        if cls.cached is None:cls.cached=[m.study(2),m.study(3)]
        return cls.cached

    def assert_audit(self,audit):
        for key in ('M','K','M_gap','injection','gap_loading','gap_potential','pressure_dual','half_edge_functional'):
            self.assertIsNotNone(audit[key]['relative']);self.assertLess(audit[key]['relative'],1e-11,key)
        for value in audit['content']:self.assertLess(value['relative'],1e-11)
        self.assertLess(audit['mapped_circulation_strain_max'],1e-11)

    def test_01_quadratic_interpolation_identity_and_polynomials(self):
        np.testing.assert_array_equal(m.quadratic_interpolation(8,8),np.eye(17))
        t=m.quadratic_interpolation(8,4);coarse=np.linspace(0.,1.,9);fine=np.linspace(0.,1.,17)
        for degree in (0,1,2):np.testing.assert_allclose(t@coarse**degree,fine**degree,atol=1e-15)
        rng=np.random.default_rng(1);values=rng.normal(size=9)
        np.testing.assert_allclose((t@values)[::2],values,atol=1e-15)

    def test_02_invalid_interpolation_or_coarsening_refused(self):
        for args in ((True,4),(8,False),(64,8),(8,3),(4,8),(8.,4)):
            with self.assertRaises(ValueError):m.quadratic_interpolation(*args)

    def test_03_port_total_volume_injection_and_half_edge_map(self):
        t=m.trial_prolongation(self.d,self.b);p=m.p2.partitioned.port_prolongation(8,4)
        np.testing.assert_allclose(self.d['injection_map']@t,p@self.b['injection_map'],atol=1e-15)
        np.testing.assert_allclose(p.sum(axis=0),1.,atol=1e-15)
        np.testing.assert_allclose(self.d['injection_map'][:4].sum(axis=0)@t,
                                   self.b['injection_map'][:2].sum(axis=0),atol=1e-15)

    def test_04_receiver_only_nested_congruence(self):
        self.assert_audit(m.embedding_audit(self.b,self.a))

    def test_05_port_only_nested_congruence(self):
        self.assert_audit(m.embedding_audit(self.d,self.b))

    def test_06_receiver_and_port_nested_congruence(self):
        audit=m.embedding_audit(self.d,self.a);self.assert_audit(audit)
        self.assertEqual(audit['mapped_circulation_dimension'],7)

    def test_07_two_prolongation_paths_commute(self):
        # A separate admissible rectangle: Ne8/16 x ports4/8, gap16.
        cases={(ne,p):m.p2.build_quadratic_bridge(16,ne,p) for ne in (8,16) for p in (4,8)}
        a,b,c,d=[cases[x] for x in ((8,4),(16,4),(8,8),(16,8))]
        left=m.trial_prolongation(d,b)@m.trial_prolongation(b,a)
        right=m.trial_prolongation(d,c)@m.trial_prolongation(c,a)
        np.testing.assert_array_equal(left,right)
        np.testing.assert_array_equal(left,m.trial_prolongation(d,a))

    def test_08_port_shape_density_and_pressure_dual_pullback(self):
        fine,coarse=self.d,self.b;t=m.trial_prolongation(fine,coarse)
        p=m.p2.partitioned.port_prolongation(fine['n'],coarse['n'])
        for f,c in zip(fine['inlet_basis'],coarse['inlet_basis']):np.testing.assert_array_equal(f@p[:8,:4],c)
        np.testing.assert_allclose(p.T@m.pressure_operator(fine)@t,m.pressure_operator(coarse),rtol=1e-13,atol=1e-12)

    def test_09_same_field_energy_and_pressure_work_with_nonzero_content(self):
        fine,coarse=self.d,self.a;t=m.trial_prolongation(fine,coarse)
        rng=np.random.default_rng(9);q=rng.normal(size=coarse['size'])*1e-6
        v=rng.normal(size=coarse['size'])*1e-7;p0=(1e-5,-3e-5)
        ec=m.bridge.energy(coarse,q,v,p0);ef=m.bridge.energy(fine,t@q,t@v,p0)
        self.assertLess(abs(ef/ec-1),1e-12)
        np.testing.assert_allclose(t.T@m.bridge.load(fine,p0),m.bridge.load(coarse,p0),atol=1e-19)

    def test_10_content_vectors_and_volume_rate_are_preserved(self):
        t=m.trial_prolongation(self.d,self.a)
        for f,c in zip(self.d['content_vectors'],self.a['content_vectors']):np.testing.assert_allclose(t.T@f,c,atol=3e-15)
        expected=np.zeros(self.d['size']);expected[0]=self.d['gap_wall_flux']
        np.testing.assert_allclose(self.d['injection_map'].sum(axis=0),expected,atol=1e-15)

    def test_11_all_coarse_circulations_embed_without_losing_new_directions(self):
        t=m.trial_prolongation(self.d,self.a);loops=t@self.a['loop_basis']
        self.assertEqual(np.linalg.matrix_rank(loops),7)
        self.assertEqual(np.linalg.matrix_rank(self.d['loop_basis']),15)
        for s in self.d['strains']:np.testing.assert_allclose(s@loops,0.,atol=1e-13)
        _,lam,_=m.bridge._spectral(self.d,False)
        self.assertEqual(np.sum(lam==0),15);self.assertEqual(np.sum(lam>0),32)

    def test_12_nonzero_circulating_velocities_continue_without_reset(self):
        t=m.trial_prolongation(self.d,self.a);rng=np.random.default_rng(12)
        q=self.a['loop_basis']@rng.normal(size=7)*1e-6;v=self.a['loop_basis']@rng.normal(size=7)*1e-7
        state=m.bridge.initial_state(self.d,t@q,t@v);final=m.bridge.advance_closed(self.d,state,.37)
        np.testing.assert_allclose(final['q'],t@(q+.37*v),atol=1e-17)
        np.testing.assert_allclose(final['v'],t@v,atol=1e-17)

    def test_13_mismatched_physics_or_space_is_not_called_an_embedding(self):
        for key,value in (('edge',2.),('degree',3),('gap_n',16),('receiver_order',1)):
            altered=dict(self.a);altered[key]=value
            with self.assertRaises(ValueError):m.trial_prolongation(self.d,altered)
        with self.assertRaises(ValueError):m.trial_prolongation(self.a,self.d)

    def test_14_uniform_pressure_content_not_removed_by_gap_gauge(self):
        p=1e-4;expected=np.zeros(self.d['size']);expected[0]=-p*self.d['net_compression_area']
        np.testing.assert_allclose(m.bridge.load(self.d,(p,p)),expected,atol=1e-19)

    def test_15_all_case_budget_preflight_precedes_any_builder(self):
        with patch.object(m.p2,'build_quadratic_bridge',side_effect=AssertionError('no assembly')):
            with self.assertRaisesRegex(ValueError,'before assembly'):m.study(memory_budget=500*1024**2)
        for budget in (True,0,1024*1024**2):
            with self.assertRaises(ValueError):m.study(memory_budget=budget)

    def test_16_old_caps_and_invalid_highest_rectangle_corner_remain(self):
        for args in ((32,16,32),(64,32,32),(32,64,32),(32,32,64),(32,32,48)):
            with self.assertRaises(ValueError):m.p2.allocation_plan(*args)
        with self.assertRaises(ValueError):m.p2.partitioned.build_partitioned_bridge(32,64,32)
        self.assertLess(m.p2.allocation_plan()['working_set_policy_bytes'],512*1024**2)

    def test_17_actual_five_cases_and_full_mode_counts(self):
        expected=dict(A=(79,15,64),B=(143,15,128),C=(95,31,64),D=(159,31,128),E=(191,63,128))
        for r in self.studies():
            self.assertEqual(r['configurations'],{k:list(v) for k,v in m.CONFIGURATIONS.items()})
            for key,row in r['rows'].items():self.assertEqual((row['size'],row['circulation_modes'],row['positive_modes']),expected[key])
            self.assertEqual(r['omitted_corner']['receiver_elements'],16);self.assertEqual(r['omitted_corner']['ports'],32)

    def test_18_actual_work_content_pressure_and_readout_controls(self):
        for r in self.studies():
            self.assertTrue(r['controls_pass'])
            for row in r['rows'].values():
                d=row['diagnostics']
                self.assertLess(d['energy_work_relative'],1e-9);self.assertLess(d['work_refinement_relative'],1e-9)
                self.assertLess(d['pressure_match_absolute']/d['pressure_scale'],1e-9)
                self.assertLess(d['content_identity_absolute'],1e-17)
                self.assertLess(row['half_flux_recovery_relative'],1e-11)
                self.assertLess(row['global_volume_rate_residual'],1e-17)
                self.assertLess(row['phase_quadrature_change'],1e-8)

    def test_19_same_thresholds_reveal_low_port_phase_failures(self):
        for r in self.studies():
            self.assertEqual((r['space_tolerance'],r['phase_tolerance']),(.01,.01))
            self.assertEqual((r['force_amplitude'],r['force_duration']),(1e-4,1.))
            self.assertGreater(r['comparisons']['ports_at_receiver32_low']['phase_error'],.01)
            self.assertFalse(r['comparisons']['ports_at_receiver32_low']['spatial_readouts_pass'])
            self.assertTrue(r['comparisons']['receiver_at_ports8']['spatial_readouts_pass'])
            self.assertTrue(r['comparisons']['receiver_at_ports16']['spatial_readouts_pass'])
        u2,u3=self.studies()
        self.assertTrue(u2['comparisons']['ports_at_receiver32_high']['spatial_readouts_pass'])
        self.assertFalse(u3['comparisons']['ports_at_receiver32_high']['spatial_readouts_pass'])

    def test_20_three_port_levels_give_observed_orders_not_error_bounds(self):
        for r in self.studies():
            for value in r['port_increment_orders'].values():
                self.assertGreater(value['first_increment_absolute'],value['last_increment_absolute'])
                self.assertTrue(np.isfinite(value['observed_order']))
            self.assertFalse(r['decision']['certified_continuum_error_bound'])
            self.assertFalse(r['unique_interface_bottleneck_proved'])
        self.assertGreater(self.studies()[1]['comparisons']['ports_at_receiver32_high']['errors']['half_edge_flux']['relative'],.01)

    def test_21_dense_sampling_keeps_all_directional_classifications(self):
        for r in self.studies():
            self.assertEqual((r['observation_count'],r['dense_observation_count']),(513,1025))
            for key in m.DIRECTIONAL_PAIRS:
                self.assertEqual(r['comparisons'][key]['spatial_readouts_pass'],r['comparisons_1025'][key]['spatial_readouts_pass'])
            for key,value in r['port_increment_orders'].items():
                self.assertLess(abs(value['observed_order']-r['port_increment_orders_1025'][key]['observed_order']),.01)

    def test_22_signed_factorial_closure_kept_separate_from_norms(self):
        for r in self.studies():
            for e in r['effects'].values():
                self.assertLess(e['signed_closure_absolute'],1e-16)
                signed=e['signed_components_at_total_peak']
                self.assertAlmostEqual(signed['receiver']+signed['ports']+signed['interaction'],signed['total'],places=15)
            self.assertFalse(r['decision']['full_joint_convergence_demonstrated'])

    def test_23_diagonal_cannot_override_directional_decision(self):
        values={key:dict(spatial_readouts_pass=False) for key in m.DIRECTIONAL_PAIRS}
        values.update({key:dict(spatial_readouts_pass=True) for key in m.DIAGONALS})
        self.assertFalse(m.directional_decision(values)['all_tested_directional_readouts_pass'])
        for key in m.DIRECTIONAL_PAIRS:values[key]['spatial_readouts_pass']=True
        for key in m.DIAGONALS:values[key]['spatial_readouts_pass']=False
        decision=m.directional_decision(values)
        self.assertTrue(decision['all_tested_directional_readouts_pass'])
        self.assertFalse(decision['acceptance_uses_diagonal'])
        self.assertFalse(decision['full_joint_convergence_demonstrated'])

    def test_24_full_case_embeddings_and_no_physical_or_optical_claim(self):
        for r in self.studies():
            for key,audit in r['embedding_audits'].items():
                self.assert_audit(audit)
                coarse=m.DIRECTIONAL_PAIRS[key][0]
                self.assertEqual(audit['mapped_circulation_dimension'],r['rows'][coarse]['circulation_modes'])
            self.assertFalse(r['physical_validation']);self.assertFalse(r['optical_stage64_started'])
            self.assertFalse(r['decision']['acceptance_uses_diagonal'])


if __name__=='__main__':unittest.main()
