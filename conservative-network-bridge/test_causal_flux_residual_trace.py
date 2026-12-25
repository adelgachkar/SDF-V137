"""28 tests of read-only signed residual/retarded flux diagnosis, not physics."""
import unittest
from unittest.mock import patch
import numpy as np
import causal_flux_residual_trace as m


class CausalFluxResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coarse = m.baseline.p2.build_quadratic_bridge(8, 4, 4)
        cls.fine = m.baseline.p2.build_quadratic_bridge(8, 8, 8)
        cls.context = m.prepare_pair(cls.coarse, cls.fine)
        cls.cached = None

    @classmethod
    def studies(cls):
        if cls.cached is None:
            cls.cached = [m.study(2), m.study(3)]
        return cls.cached

    def assertRelative(self, value, reference, tolerance=1e-9):
        a = np.asarray(value); b = np.asarray(reference)
        self.assertEqual(a.shape, b.shape)
        scale = float(np.max(abs(b)))
        self.assertGreater(scale, 0., 'A relative assertion requires a nonzero reference')
        self.assertLess(float(np.max(abs(a-b)))/scale, tolerance)

    def test_01_additional_workspace_keeps_old_reservation_and_512_cap(self):
        plan = m.allocation_plan()
        old = max(p['working_set_policy_bytes'] for p in plan['existing_case_plans'].values())
        self.assertEqual(plan['working_set_policy_bytes'], old+plan['diagnostic_workspace_bytes'])
        self.assertGreater(plan['diagnostic_workspace_bytes'], 0)
        self.assertLess(plan['working_set_policy_bytes'], 512*1024**2)
        self.assertEqual(m.BLOCK, 16)

    def test_02_entire_experiment_preflight_precedes_either_builder(self):
        with patch.object(m.baseline.p2, 'build_quadratic_bridge', side_effect=AssertionError('assembly forbidden')):
            with self.assertRaisesRegex(ValueError, 'before assembly'):
                m.build_pair(memory_budget=511*1024**2)

    def test_03_invalid_or_relaxed_memory_budgets_refused(self):
        for budget in (True, 0, -1, 512.*1024**2, 513*1024**2):
            with self.assertRaises(ValueError):
                m.allocation_plan(budget)

    def test_04_invalid_old_corner_and_caps_remain_forbidden(self):
        for grids in ((32, 16, 32), (64, 32, 32), (32, 64, 32), (32, 32, 64)):
            with self.assertRaises(ValueError):
                m.baseline.p2.allocation_plan(*grids)

    def test_05_coordinate_groups_partition_every_degree_of_freedom(self):
        indices = np.concatenate([np.arange(self.fine['size'])[s] for s in m.coordinate_groups(self.fine).values()])
        np.testing.assert_array_equal(indices, np.arange(self.fine['size']))
        self.assertEqual(tuple(m.coordinate_groups(self.fine)), m.GROUP_NAMES)

    def test_06_original_half_flux_functional_is_exactly_preserved(self):
        self.assertRelative(self.context['h']@self.context['lift'], m.half_flux_row(self.coarse), 1e-13)
        self.assertLess(self.context['functional_pullback_absolute'], 1e-14)

    def test_07_direct_covector_residual_matches_matrix_definition(self):
        t = np.array([.2, .7, 1.3])
        z, _, za = m.pulse.modal_state(self.context['coarse'], t, self.context['force'])
        q = z@self.context['coarse']['modes'].T; a = za@self.context['coarse']['modes'].T
        lift = self.context['lift']
        expected = -a@lift.T@self.fine['M'].T-q@lift.T@self.fine['K'].T
        expected[:, 0] += self.context['force'].force(t)
        self.assertRelative(m.residual_samples(self.context, t), expected)

    def test_08_galerkin_residual_annihilates_coarse_test_space(self):
        r = m.residual_samples(self.context, [.2, .7, 1.3])
        self.assertLess(float(np.max(abs(r@self.context['lift'])))/float(np.max(abs(r))), 1e-8)

    def test_09_error_obeys_full_fine_equation(self):
        values = m.error_samples(self.context, [.2, .7, 1.3])
        self.assertLess(float(np.max(abs(values['equation_residual'])))/float(np.max(abs(values['residual']))), 1e-8)

    def test_10_green_is_zero_for_negative_lags(self):
        g = m.velocity_green(self.context['fine'], [-2., -.1], self.context['h'])
        np.testing.assert_array_equal(g, np.zeros_like(g))

    def test_11_green_jump_matches_independent_inverse_mass_solve(self):
        g = m.velocity_green(self.context['fine'], [0.], self.context['h'])[0]
        expected = np.linalg.solve(self.fine['M'], self.context['h'])
        self.assertRelative(g, expected, 1e-9)

    def test_12_green_keeps_every_zero_frequency_circulation(self):
        prepared = self.context['fine']; loops = self.fine['loop_basis']
        self.assertEqual(int(np.sum(prepared['lam'] == 0.)), loops.shape[1])
        expected = np.tile(self.context['h']@loops, (3, 1))
        actual = m.velocity_green(prepared, [0., .3, 1.7], self.context['h'])@self.fine['M']@loops
        self.assertRelative(actual, expected, 1e-8)

    def test_13_raw_original_simulation_matches_signed_error_readout(self):
        t = np.linspace(0., 2., 13)
        coarse = m.pulse.simulate(self.context['coarse'], t, self.context['force'])
        fine = m.pulse.simulate(self.context['fine'], t, self.context['force'])
        expected = fine['half_edge_flux']-coarse['half_edge_flux']
        self.assertRelative(m.error_samples(self.context, t)['flux_error'], expected, 1e-9)

    def test_14_retarded_convolution_reconstructs_small_model_discrepancy(self):
        for t in (.5, 1., 1.5, 2.):
            result = m.causal_reconstruction(self.context, t)
            observed = m.error_samples(self.context, [t])['flux_error'][0]
            self.assertRelative(result['predicted_flux_error'], observed, 1e-6)

    def test_15_signed_coordinate_and_time_contributions_close(self):
        result = m.causal_reconstruction(self.context, 1.5)
        predicted = result['predicted_flux_error']
        self.assertRelative(sum(result['contributions'].values()), predicted, 1e-12)
        self.assertRelative(sum(b['signed_flux_contribution'] for b in result['bins']), predicted, 1e-10)
        for b in result['bins']:
            scale = max(abs(v) for v in b['coordinate_contributions'].values())
            if scale:
                self.assertLess(abs(sum(b['coordinate_contributions'].values())-b['signed_flux_contribution'])/scale, 1e-12)

    def test_16_no_future_history_and_forcing_endpoint_is_split(self):
        result = m.causal_reconstruction(self.context, 1.28125)
        bins = result['bins']
        self.assertEqual(bins[0]['begin'], 0.)
        self.assertEqual(bins[-1]['end'], 1.28125)
        self.assertTrue(all(b['begin'] < b['end'] <= 1.28125 for b in bins))
        self.assertFalse(any(b['begin'] < 1. < b['end'] for b in bins))
        self.assertTrue(all(abs(a['end']-b['begin']) < 1e-15 for a, b in zip(bins[:-1], bins[1:])))

    def test_17_independent_quadrature_orders_agree_without_fitting(self):
        a = m.causal_reconstruction(self.context, 1.5, 8)
        b = m.causal_reconstruction(self.context, 1.5, 16)
        self.assertRelative(a['predicted_flux_error'], b['predicted_flux_error'], 1e-7)

    def test_18_error_energy_accounts_for_signed_residual_work_not_loss(self):
        result = m.causal_reconstruction(self.context, 1.5)
        energy = m.error_samples(self.context, [1.5])['energy'][0]
        self.assertGreater(energy, 0.)
        self.assertRelative(result['residual_work'], energy, 1e-7)

    def test_19_prediction_does_not_use_fine_solution_error_as_a_source(self):
        original = m.causal_reconstruction(self.context, .5)['predicted_flux_error']
        with patch.object(m, 'error_samples', side_effect=lambda ctx, times: {'residual_work_rate': np.zeros(len(times))}):
            changed = m.causal_reconstruction(self.context, .5)
        self.assertEqual(changed['predicted_flux_error'], original)
        self.assertEqual(changed['residual_work'], 0.)

    def test_20_zero_at_start_and_before_delayed_forcing(self):
        result = m.causal_reconstruction(self.context, 0.)
        self.assertEqual(result['predicted_flux_error'], 0.); self.assertEqual(result['bins'], [])
        delayed = m.prepare_pair(self.coarse, self.fine, force=m.pulse.Pulse(start=.4))
        np.testing.assert_array_equal(m.residual_samples(delayed, [.1, .2]), np.zeros((2, self.fine['size'])))
        self.assertEqual(m.causal_reconstruction(delayed, .2)['predicted_flux_error'], 0.)

    def test_21_nonzero_circulating_initial_positions_and_velocities_are_not_reset(self):
        rng = np.random.default_rng(21)
        q = self.coarse['loop_basis']@rng.normal(size=self.coarse['loop_basis'].shape[1])*1e-6
        v = self.coarse['loop_basis']@rng.normal(size=self.coarse['loop_basis'].shape[1])*1e-7
        initial = m.bridge.initial_state(self.coarse, q, v)
        ctx = m.prepare_pair(self.coarse, self.fine, initial, m.pulse.Pulse(amplitude=0.))
        np.testing.assert_array_equal(ctx['coarse']['initial']['q'], q)
        np.testing.assert_array_equal(ctx['coarse']['initial']['v'], v)
        np.testing.assert_array_equal(ctx['fine']['initial']['v'], ctx['lift']@v)
        z, zd, _ = m.pulse.modal_state(ctx['fine'], [.3], ctx['force'])
        self.assertRelative(z@ctx['fine']['modes'].T, (ctx['lift']@(q+.3*v))[None, :], 1e-8)
        self.assertRelative(zd@ctx['fine']['modes'].T, (ctx['lift']@v)[None, :], 1e-8)

    def test_22_initial_pressure_content_and_both_receivers_are_kept(self):
        initial = m.bridge.initial_state(self.coarse, initial_pressures=(1e-5, -3e-5))
        ctx = m.prepare_pair(self.coarse, self.fine, initial)
        self.assertEqual(tuple(ctx['fine']['initial']['initial_pressures']), (1e-5, -3e-5))
        self.assertEqual(len(ctx['fine']['model']['lines']), 2)
        self.assertRelative(ctx['constant_force'], m.bridge.load(self.fine, (1e-5, -3e-5)), 1e-13)

    def test_23_invalid_time_blocks_lags_and_orders_are_refused(self):
        for times in ([.2, .1], [float('nan')], np.linspace(0., 1., 17)):
            with self.assertRaises(ValueError): m.residual_samples(self.context, times)
        for t in (-.1, float('inf'), True, 3.):
            with self.assertRaises(ValueError): m.causal_reconstruction(self.context, t)
        for order in (True, 0, 12, 32):
            with self.assertRaises(ValueError): m.causal_reconstruction(self.context, 1., order)
        with self.assertRaises(ValueError): m.velocity_green(self.context['fine'], np.zeros(17), self.context['h'])
        with self.assertRaises(ValueError): m.velocity_green(self.context['fine'], [0.], [1.])

    def test_24_full_fixed_pair_preserves_original_readouts_and_controls(self):
        for result in self.studies():
            self.assertEqual(result['pair'], {'D': [32, 16], 'E': [32, 32]})
            self.assertEqual((result['space_tolerance'], result['phase_tolerance']), (.01, .01))
            self.assertEqual((result['force_amplitude'], result['force_duration']), (1e-4, 1.))
            self.assertTrue(result['original_controls_pass'])
            for key, modes, size in (('D', 31, 159), ('E', 63, 191)):
                row = result['rows'][key]
                self.assertEqual((row['circulation_modes'], row['positive_modes'], row['size']), (modes, 128, size))
                self.assertEqual(set(result['original_readouts'][key]), set(m.pulse.OBSERVABLES))
                self.assertTrue(all(len(v) == 513 for v in result['original_readouts'][key].values()))
                self.assertLess(row['diagnostics']['half_flux_recovery_relative'], 1e-9)
                self.assertLess(row['diagnostics']['global_volume_rate_residual'], 1e-16)

    def test_25_full_u3_failure_and_u2_control_remain_unchanged(self):
        a, b = self.studies()
        self.assertTrue(a['comparison']['spatial_readouts_pass'])
        self.assertFalse(b['comparison']['spatial_readouts_pass'])
        error = b['comparison']['errors']['half_edge_flux']['relative']
        self.assertGreater(error, .0137); self.assertLess(error, .0139)
        self.assertEqual(b['flux_difference_peak_time'], 1.28125)
        for r in (a, b):
            self.assertEqual(r['comparison']['spatial_readouts_pass'], r['comparison_1025']['spatial_readouts_pass'])

    def test_26_full_retarded_reconstruction_and_work_control(self):
        for r in self.studies():
            for p in r['reconstructions']:
                self.assertLess(p['reconstruction_relative_to_difference'], 1e-6)
                self.assertLess(p['error_energy_balance_relative'], 1e-6)
                self.assertLess(p['quadrature_8_16_absolute']/abs(p['observed_signed_flux_difference']), 1e-6)
            self.assertLess(r['residual_history']['galerkin_pullback_relative'], 1e-7)
            self.assertLess(r['residual_history']['error_equation_relative'], 1e-7)

    def test_27_post_drive_history_is_present_and_not_erased(self):
        r = self.studies()[1]
        p = next(x for x in r['reconstructions'] if x['time'] == r['flux_difference_peak_time'])
        self.assertLess(p['driven_interval_contribution'], 0.)
        self.assertGreater(p['post_drive_interval_contribution'], 0.)
        self.assertRelative(p['driven_interval_contribution']+p['post_drive_interval_contribution'],
                            p['predicted_signed_flux_difference'], 1e-10)
        self.assertTrue(any(b['begin'] >= 1. for b in p['causal_bins']))

    def test_28_no_solution_repair_em_curtain_or_convergence_claim(self):
        for r in self.studies():
            for field in ('diagnostic_changes_solution', 'numerical_discrepancy_removed',
                          'certified_continuum_error_bound', 'full_joint_convergence_demonstrated',
                          'electromagnetic_potential_computed', 'physical_curtain_law_derived',
                          'unique_physical_cause_proved', 'optical_stage64_started'):
                self.assertFalse(r[field], field)
            m.print_summary(r)


if __name__ == '__main__':
    unittest.main()
