"""30 checks of passive paired-port detail attribution, not physical validation."""
import hashlib
import unittest
from unittest.mock import patch
import numpy as np
import causal_port_detail_trace as m


class CausalPortDetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coarse = m.trace.baseline.p2.build_quadratic_bridge(8, 8, 4)
        cls.fine = m.trace.baseline.p2.build_quadratic_bridge(8, 8, 8)
        cls.context = m.trace.prepare_pair(cls.coarse, cls.fine)
        cls.details = m.prepare_details(cls.context)
        cls.cached = None

    @classmethod
    def studies(cls):
        if cls.cached is None:
            cls.cached = [m.study(2), m.study(3)]
        return cls.cached

    def relative(self, a, b, tolerance=1e-7):
        a = np.asarray(a); b = np.asarray(b)
        self.assertEqual(a.shape, b.shape)
        scale = float(np.max(abs(b))); self.assertGreater(scale, 0.)
        self.assertLess(float(np.max(abs(a-b)))/scale, tolerance)

    def test_01_additional_workspace_retains_every_previous_reservation(self):
        p = m.allocation_plan()
        self.assertEqual(p['working_set_policy_bytes'], p['previous_plan']['working_set_policy_bytes']+p['additional_workspace_bytes'])
        self.assertEqual(p['additional_workspace_bytes'], 289536)
        self.assertGreater(p['additional_workspace_bytes'], 0)
        self.assertLess(p['working_set_policy_bytes'], 512*1024**2)
        self.assertEqual(p['detail_dimensions'], 32)

    def test_02_entire_new_budget_checked_before_either_builder(self):
        with patch.object(m.trace, 'build_pair', side_effect=AssertionError('assembly forbidden')):
            with self.assertRaisesRegex(ValueError, 'before assembly'):
                m.build_pair(memory_budget=int(511.5*1024**2))

    def test_03_old_caps_invalid_corner_and_budget_cannot_be_bypassed(self):
        for b in (True, 0, -1, 512.*1024**2, 513*1024**2):
            with self.assertRaises(ValueError): m.allocation_plan(b)
        for grids in ((32, 16, 32), (64, 32, 32), (32, 64, 32), (32, 32, 64)):
            with self.assertRaises(ValueError): m.trace.baseline.p2.allocation_plan(*grids)

    def test_04_detail_count_is_the_exact_added_trial_space_dimension(self):
        d = self.details
        self.assertEqual(d['count'], self.fine['size']-self.coarse['size'])
        self.assertEqual(d['lift'].shape, (self.fine['size'], d['count']))
        self.assertEqual(d['extraction'].shape, (d['count'], self.fine['size']))

    def test_05_each_detail_is_opposite_total_volume_on_adjacent_ports(self):
        d = self.details; raw = self.fine['injection_map']@d['lift']
        expected = np.zeros_like(raw)
        for j in range(d['count']): expected[2*j, j] = 1.; expected[2*j+1, j] = -1.
        np.testing.assert_array_equal(raw, expected)
        np.testing.assert_array_equal(raw.reshape(2, self.fine['n'], -1).sum(axis=1), np.zeros((2, d['count'])))

    def test_06_detail_changes_no_receiver_total_content_or_face_coordinate(self):
        d = self.details
        np.testing.assert_array_equal(d['lift'][:2*self.fine['receiver_n']], 0.)
        for content in self.fine['content_vectors']:
            np.testing.assert_array_equal(content@d['lift'], np.zeros(d['count']))

    def test_07_detail_extraction_annihilates_coarse_space_and_inverts_lift(self):
        d = self.details
        np.testing.assert_array_equal(d['extraction']@self.context['lift'], 0.)
        np.testing.assert_array_equal(d['extraction']@d['lift'], np.eye(d['count']))

    def test_08_exact_full_coordinate_identity_and_coarse_restriction(self):
        rng = np.random.default_rng(8); x = rng.normal(size=(11, self.fine['size']))
        a = m.restrict_rows(self.context, x); b = x@self.details['extraction'].T
        self.relative(a@self.context['lift'].T+b@self.details['lift'].T, x, 1e-13)
        c = rng.normal(size=(11, self.coarse['size']))
        self.relative(m.restrict_rows(self.context, c@self.context['lift'].T), c, 1e-13)
        np.testing.assert_array_equal(m.restrict_rows(self.context, self.details['lift'].T), 0.)

    def test_09_nonmatching_receivers_or_non_doubled_ports_refused(self):
        other = m.trace.baseline.p2.build_quadratic_bridge(8, 4, 4)
        ctx = m.trace.prepare_pair(other, self.fine)
        with self.assertRaises(ValueError): m.prepare_details(ctx)
        ctx = m.trace.prepare_pair(self.coarse, self.coarse)
        with self.assertRaises(ValueError): m.prepare_details(ctx)

    def test_10_added_pair_details_are_not_assumed_to_be_circulation_modes(self):
        self.assertGreater(float(np.max(abs(self.fine['K']@self.details['lift']))), 0.)
        self.assertGreater(max(float(np.max(abs(s@self.details['lift']))) for s in self.fine['strains']), 0.)
        self.assertEqual(int(np.sum(self.context['fine']['lam'] == 0.)), self.fine['loop_basis'].shape[1])

    def test_11_independent_residual_parts_match_full_covector_restriction(self):
        t = [.2, .7, 1.3]; parts = m.detail_residual_parts(self.details, t)
        actual = m.trace.residual_samples(self.context, t)@self.details['lift']
        scale = max(float(np.max(abs(v))) for v in parts.values())
        self.assertGreater(scale, 0.)
        self.assertLess(float(np.max(abs(sum(parts.values())-actual)))/scale, 1e-9)

    def test_12_no_direct_external_force_in_zero_total_pair_directions(self):
        parts = m.detail_residual_parts(self.details, [.2, .7, 1.3])
        np.testing.assert_array_equal(parts['external'], np.zeros_like(parts['external']))
        initial = m.trace.bridge.initial_state(self.coarse, initial_pressures=(1e-5, -2e-5))
        d = m.prepare_details(m.trace.prepare_pair(self.coarse, self.fine, initial))
        np.testing.assert_array_equal(d['constant_external'], 0.)
        np.testing.assert_array_equal(d['point_external'], 0.)

    def test_13_all_zero_frequency_green_components_still_present(self):
        ctx = self.context; loops = self.fine['loop_basis']
        actual = m.trace.velocity_green(ctx['fine'], [0., .3, 1.7], ctx['h'])@self.fine['M']@loops
        expected = np.tile(ctx['h']@loops, (3, 1))
        self.relative(actual, expected, 1e-8)
        np.testing.assert_array_equal(m.trace.velocity_green(ctx['fine'], [-.1], ctx['h']), 0.)

    def test_14_no_future_history_with_a_delayed_pulse(self):
        ctx = m.trace.prepare_pair(self.coarse, self.fine, force=m.trace.pulse.Pulse(start=.4))
        out = m.decompose(m.prepare_details(ctx), .2)
        self.assertEqual(out['predicted_flux_difference'], 0.)
        self.assertTrue(all(v['end'] <= .2 for v in out['windows']))
        self.assertFalse(out['future_history_used'])

    def test_15_invalid_times_orders_blocks_and_shapes_refused(self):
        for t in (-.1, True, float('nan'), 3.):
            with self.assertRaises(ValueError): m.decompose(self.details, t)
        for order in (True, 0, 12, 32):
            with self.assertRaises(ValueError): m.decompose(self.details, 1., order)
        for times in ([.2, .1], [float('nan')], np.linspace(0., 1., 17)):
            with self.assertRaises(ValueError): m.detail_residual_parts(self.details, times)
        for x in (np.ones(self.fine['size']), np.zeros((17, self.fine['size'])), np.zeros((2, 3))):
            with self.assertRaises(ValueError): m.restrict_rows(self.context, x)
        delayed = m.trace.prepare_pair(self.coarse, self.fine, force=m.trace.pulse.Pulse(start=10.))
        with patch.object(m, '_window_edges', side_effect=AssertionError('allocation forbidden')):
            with self.assertRaisesRegex(ValueError, 'before history allocation'):
                m.decompose(m.prepare_details(delayed), 10.5)
        zero = m.decompose(self.details, 0.)
        self.assertEqual(zero['predicted_flux_difference'], 0.); self.assertEqual(zero['windows'], [])

    def test_16_causal_details_predict_the_unmodified_solved_flux_difference(self):
        for t in (.5, 1., 1.3, 2.):
            out = m.decompose(self.details, t)
            observed = m.trace.error_samples(self.context, [t])['flux_error'][0]
            self.relative(out['predicted_flux_difference'], observed, 1e-6)

    def test_17_detail_plus_coarse_leakage_equals_direct_residual_integral(self):
        out = m.decompose(self.details, 1.3)
        self.relative(out['predicted_flux_difference'], out['direct_residual_integral'], 1e-7)
        self.assertLess(out['adjoint_coordinate_identity_relative'], 1e-12)
        self.assertLess(out['residual_parts_relative_to_component_scale'], 1e-9)
        self.assertIsInstance(out['coarse_leakage'], float)

    def test_18_signed_components_pairs_and_time_windows_all_close(self):
        out = m.decompose(self.details, 1.3)
        signed = out['signed_detail_contribution']
        self.relative(sum(out['component_sums'].values()), signed, 1e-8)
        self.relative(sum(v['signed_contribution'] for v in out['pairs']), signed, 1e-8)
        self.relative(sum(v['signed_detail_contribution'] for v in out['windows']), signed, 1e-8)
        self.assertEqual(out['windows'][0]['begin'], 0.)
        self.assertEqual(out['windows'][-1]['end'], 1.3)
        self.assertFalse(any(v['begin'] < 1. < v['end'] for v in out['windows']))
        self.assertTrue(all(a['end'] == b['begin'] for a, b in zip(out['windows'][:-1], out['windows'][1:])))

    def test_19_predeclared_orders_agree_without_fitting(self):
        a = m.decompose(self.details, 1.3, 8); b = m.decompose(self.details, 1.3, 16)
        self.relative(a['predicted_flux_difference'], b['predicted_flux_difference'], 1e-7)

    def test_20_fine_error_is_not_used_as_a_source(self):
        a = m.decompose(self.details, .7)
        with patch.object(m.trace, 'error_samples', side_effect=AssertionError('fine solution forbidden')):
            b = m.decompose(self.details, .7)
        self.assertEqual(a['predicted_flux_difference'], b['predicted_flux_difference'])
        self.assertFalse(b['fine_solution_used_as_source'])

    def test_21_aggregate_is_invariant_under_detail_basis_mixing_and_scaling(self):
        rng = np.random.default_rng(21); n = self.details['count']
        rotation, _ = np.linalg.qr(rng.normal(size=(n, n)))
        change = rotation@np.diag(np.linspace(.5, 2., n)); inv = np.linalg.inv(change)
        d = dict(self.details, lift=self.details['lift']@change,
                 extraction=inv@self.details['extraction'],
                 inertial_modes=change.T@self.details['inertial_modes'],
                 elastic_modes=change.T@self.details['elastic_modes'],
                 constant_external=change.T@self.details['constant_external'],
                 point_external=self.details['point_external']@change)
        a = m.decompose(self.details, 1.3); b = m.decompose(d, 1.3)
        self.relative(a['predicted_flux_difference'], b['predicted_flux_difference'], 1e-7)
        for key in m.COMPONENTS: self.assertAlmostEqual(a['component_sums'][key], b['component_sums'][key], delta=1e-16)
        self.assertFalse(a['coordinate_shares_are_unique_physical_causes'])

    def test_22_nonzero_circulation_history_is_preserved_without_reset(self):
        rng = np.random.default_rng(22); loops = self.coarse['loop_basis']
        q = loops@rng.normal(size=loops.shape[1])*1e-6; v = loops@rng.normal(size=loops.shape[1])*1e-7
        initial = m.trace.bridge.initial_state(self.coarse, q, v)
        ctx = m.trace.prepare_pair(self.coarse, self.fine, initial, m.trace.pulse.Pulse(amplitude=0.))
        before = ctx['fine']['initial']['v'].copy(); m.decompose(m.prepare_details(ctx), .5)
        np.testing.assert_array_equal(ctx['coarse']['initial']['q'], q)
        np.testing.assert_array_equal(ctx['coarse']['initial']['v'], v)
        np.testing.assert_array_equal(ctx['fine']['initial']['v'], ctx['lift']@v)
        np.testing.assert_array_equal(ctx['fine']['initial']['v'], before)

    def test_23_arbitrary_common_initial_field_and_pressure_content_are_supported(self):
        rng = np.random.default_rng(23)
        q = rng.normal(size=self.coarse['size'])*1e-6; v = rng.normal(size=self.coarse['size'])*1e-7
        initial = m.trace.bridge.initial_state(self.coarse, q, v, (1e-5, -2e-5))
        ctx = m.trace.prepare_pair(self.coarse, self.fine, initial)
        out = m.decompose(m.prepare_details(ctx), .7)
        self.relative(out['predicted_flux_difference'], m.trace.error_samples(ctx, [.7])['flux_error'][0], 1e-6)
        self.assertEqual(tuple(ctx['fine']['initial']['initial_pressures']), (1e-5, -2e-5))

    def test_24_full_original_readouts_modes_and_controls_are_preserved(self):
        for result in self.studies():
            self.assertEqual(result['pair'], {'D': [32, 16], 'E': [32, 32]})
            self.assertEqual(result['detail_dimensions'], 32); self.assertTrue(result['original_controls_pass'])
            for key, zero, size in (('D', 31, 159), ('E', 63, 191)):
                row = result['rows'][key]
                self.assertEqual((row['circulation_modes'], row['positive_modes'], row['size']), (zero, 128, size))
                self.assertEqual(set(result['original_readouts'][key]), set(m.trace.pulse.OBSERVABLES))
                self.assertTrue(all(len(v) == 513 for v in result['original_readouts'][key].values()))
                self.assertLess(row['diagnostics']['half_flux_recovery_relative'], 1e-8)
                self.assertLess(row['diagnostics']['global_volume_rate_residual'], 1e-16)

    def test_25_full_original_u2_control_and_u3_failure_remain(self):
        a, b = self.studies()
        self.assertTrue(a['comparison']['spatial_readouts_pass']); self.assertFalse(b['comparison']['spatial_readouts_pass'])
        for r in (a, b):
            self.assertEqual(r['comparison']['spatial_readouts_pass'], r['comparison_1025']['spatial_readouts_pass'])
            self.assertEqual((r['space_tolerance'], r['phase_tolerance']), (.01, .01))
            self.assertEqual((r['force_amplitude'], r['force_duration']), (1e-4, 1.))
        self.assertAlmostEqual(a['comparison']['errors']['half_edge_flux']['relative'], .00745779206, delta=1e-10)
        self.assertAlmostEqual(b['comparison']['errors']['half_edge_flux']['relative'], .01378842955, delta=1e-10)
        self.assertEqual(b['flux_difference_peak_time'], 1.28125)

    def test_26_full_reconstruction_quadrature_and_decomposition_controls(self):
        for result in self.studies():
            p = result['peak']; scale = abs(p['observed_signed_flux_difference'])
            self.assertLess(p['reconstruction_relative_to_difference'], 1e-6)
            self.assertLess(p['quadrature_8_16_absolute']/scale, 1e-6)
            self.assertLess(p['decomposition_closure_absolute']/scale, 1e-6)
            self.assertLess(p['adjoint_coordinate_identity_relative'], 1e-12)
            self.assertLess(p['residual_parts_relative_to_component_scale'], 1e-9)

    def test_27_full_post_drive_history_keeps_its_signed_contribution(self):
        r = self.studies()[1]; p = r['peak']
        self.assertLess(r['driven_interval_contribution'], 0.)
        self.assertGreater(r['post_drive_interval_contribution'], 0.)
        self.relative(r['driven_interval_contribution']+r['post_drive_interval_contribution'], p['predicted_flux_difference'], 1e-8)
        self.assertEqual(p['component_sums']['external'], 0.)
        self.assertTrue(all(v['end'] <= p['time'] for v in p['windows']))

    def test_28_large_opposite_inertial_elastic_terms_are_not_removed(self):
        a, b = self.studies()
        self.assertGreater(a['peak']['component_sums']['inertial'], 0.)
        self.assertLess(a['peak']['component_sums']['elastic'], 0.)
        self.assertLess(b['peak']['component_sums']['inertial'], 0.)
        self.assertGreater(b['peak']['component_sums']['elastic'], 0.)
        for r in (a, b): self.assertGreater(r['peak']['signed_component_cancellation_ratio'], 100.)

    def test_29_leading_u3_pairs_straddle_the_unchanged_half_edge_cut(self):
        p = self.studies()[1]['peak']; ranked = sorted(p['pairs'], key=lambda v: -abs(v['signed_contribution']))
        self.assertEqual({v['coarse_cell'] for v in ranked[:2]}, {8, 9})
        self.assertTrue(all(v['receiver'] == 'receiver_plus' for v in ranked[:2]))
        self.assertEqual(ranked[0]['normalized_interval'], [.4375, .5])
        self.assertEqual(ranked[1]['normalized_interval'], [.5, .5625])
        self.assertTrue(all(v['signed_contribution'] > 0. for v in ranked[:2]))

    def test_30_passive_diagnosis_does_not_mutate_arrays_or_claim_physics(self):
        before = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in self.fine.items() if isinstance(v, np.ndarray)}
        m.decompose(self.details, .6)
        after = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in self.fine.items() if isinstance(v, np.ndarray)}
        self.assertEqual(before, after)
        for result in self.studies():
            for key in ('diagnostic_changes_solution', 'numerical_discrepancy_removed', 'certified_continuum_error_bound',
                        'full_joint_convergence_demonstrated', 'electromagnetic_potential_computed',
                        'physical_curtain_law_derived', 'unique_physical_cause_proved', 'optical_stage64_started'):
                self.assertFalse(result[key], key)
            m.print_summary(result)


if __name__ == '__main__':
    unittest.main()
