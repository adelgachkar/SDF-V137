"""Pressure-preload functional tests; not SDF material/EP validation."""
import unittest
import numpy as np
from coherent_delay_response import mode_response
import pressure_preload_response as p


class PressurePreloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states={law:p.pressure_state(law=law) for law in p.LAWS}
        cls.modes={law:p.closed_modes(state) for law,state in cls.states.items()}

    def test_equilibrium_force_residual(self):
        for state in self.states.values():self.assertLess(state['equilibrium_residual'],1e-12)

    def test_static_line_compression_is_included(self):
        s=self.states['harmonic']
        expected=np.linalg.solve(s['base_stiffness']+s['static_line_stiffness'],s['pressure']*s['volume_levers'])
        np.testing.assert_allclose(s['theta'],expected,atol=1e-14)
        self.assertGreater(np.linalg.norm(s['theta']-np.linalg.solve(s['base_stiffness'],s['pressure']*s['volume_levers'])),.01)

    def test_both_faces_respond_to_pressure(self):
        for s in self.states.values():
            self.assertTrue(np.all(s['theta']>0))
            self.assertTrue(np.all(s['theta_q']>0))

    def test_equilibrium_derivative_matches_finite_difference(self):
        h=1e-5
        for law,s in self.states.items():
            fd=(p.pressure_state(h,law)['theta']-p.pressure_state(-h,law)['theta'])/(2*h)
            np.testing.assert_allclose(fd,s['theta_q'],rtol=2e-9,atol=1e-11)

    def test_tangent_derivative_matches_finite_difference(self):
        h=1e-5
        for law,s in self.states.items():
            fd=(p.pressure_state(h,law)['face_tangent']-p.pressure_state(-h,law)['face_tangent'])/(2*h)
            np.testing.assert_allclose(fd,s['face_tangent_q'],rtol=2e-8,atol=1e-10)

    def test_harmonic_tangent_has_no_preload_response(self):
        a=p.pressure_state(-.1,'harmonic');b=p.pressure_state(.1,'harmonic')
        np.testing.assert_array_equal(a['face_tangent'],b['face_tangent'])
        np.testing.assert_array_equal(a['face_tangent_q'],np.zeros((2,2)))

    def test_harmonic_mode_frequencies_unchanged(self):
        a=p.closed_modes(p.pressure_state(-.1,'harmonic'))
        b=p.closed_modes(p.pressure_state(.1,'harmonic'))
        np.testing.assert_allclose([r['omega'] for r in a],[r['omega'] for r in b],atol=1e-13)
        self.assertTrue(all(r['gamma']==0 for r in a))

    def test_hardening_increases_mode_frequencies(self):
        self.assertTrue(all(r['frequency_slope']>0 for r in self.modes['hardening']))

    def test_softening_decreases_mode_frequencies(self):
        self.assertTrue(all(r['frequency_slope']<0 for r in self.modes['softening']))

    def test_unbiased_even_elasticity_has_zero_linear_response(self):
        for law in ('hardening','softening'):
            s=p.pressure_state(law=law,bias=0.)
            np.testing.assert_array_equal(s['face_tangent_q'],np.zeros((2,2)))
            self.assertTrue(all(r['gamma']==0 for r in p.closed_modes(s)))

    def test_load_reversal_symmetry(self):
        for law,s in self.states.items():
            neg=p.pressure_state(law=law,bias=-1.)
            np.testing.assert_allclose(neg['theta'],-s['theta'],atol=1e-14)
            np.testing.assert_allclose(neg['face_tangent'],s['face_tangent'],atol=1e-14)

    def test_closed_mode_derivatives_match_followed_roots(self):
        h=1e-5
        for law in ('hardening','softening'):
            lo=p.closed_modes(p.pressure_state(-h,law));hi=p.closed_modes(p.pressure_state(h,law))
            numerical=(np.array([r['omega'] for r in hi])-np.array([r['omega'] for r in lo]))/(2*h)
            expected=np.array([r['frequency_slope'] for r in self.modes[law]])
            np.testing.assert_allclose(numerical,expected,rtol=4e-5,atol=3e-9)

    def test_mode_response_matches_unitary_phase_derivative(self):
        for law in ('hardening','softening'):
            state=self.states[law]
            for r in self.modes[law]:
                s=p.scattering(r['omega'],state)
                result=mode_response(r['omega'],s['S'],state['delays'],[0.,0.],
                                     junction_q=s['S_q'],junction_omega=s['S_omega'])
                self.assertAlmostEqual(result['gamma'],r['gamma'],places=11)

    def test_dynamic_matrix_monotone_between_poles(self):
        for w in (.2,1.5,3.,5.,7.):
            dw=p.closed_dynamic_matrix(w,self.states['hardening'])[1]
            self.assertTrue(np.all(np.linalg.eigvalsh(dw)<0))

    def test_zero_frequency_limit_is_static_hessian(self):
        s=self.states['hardening']
        d=p.closed_dynamic_matrix(1e-5,s)[0]
        np.testing.assert_allclose(d,s['equilibrium_hessian'],atol=2e-9)

    def test_no_spurious_zero_frequency_mode(self):
        for modes in self.modes.values():
            self.assertEqual(len(modes),9)
            self.assertGreater(modes[0]['omega'],1.)

    def test_frozen_scattering_is_lossless(self):
        for law in p.LAWS:
            s=p.scattering(1.7,p.pressure_state(.1,law))
            np.testing.assert_allclose(s['S'].conj().T@s['S'],np.eye(2),atol=3e-15)
            np.testing.assert_allclose(s['delay_matrix'],2*s['energy_matrix'],atol=2e-14)

    def test_declared_softening_potential_is_convex(self):
        c=self.states['softening']['base_stiffness'];a4,a6=p.LAWS['softening']
        lower=np.linalg.eigvalsh(c)[0]-np.max(9*a4*a4/(20*a6))
        self.assertGreater(lower,0.)
        for s in self.states.values():self.assertGreater(np.linalg.eigvalsh(s['face_tangent'])[0],0.)

    def test_pressure_normalization_rescales_charge_not_spectrum(self):
        s=p.pressure_state(bias=.5,pressure_scale=2.)
        other=p.closed_modes(s)
        for a,b in zip(self.modes['hardening'],other):
            self.assertAlmostEqual(a['omega'],b['omega'],places=12)
            self.assertAlmostEqual(2*a['gamma'],b['gamma'],places=12)

    def test_domain_guards(self):
        with self.assertRaises(ValueError):p.pressure_state(q=.3)
        with self.assertRaises(ValueError):p.pressure_state(law='invented')
        with self.assertRaises(ValueError):p.pressure_state(pressure_scale=0.)
        with self.assertRaises(ValueError):p.closed_modes(self.states['hardening'],omega_max=40.)
        with self.assertRaises(ValueError):p.closed_dynamic_matrix(0.,self.states['hardening'])

    def test_full_return_residuals(self):
        for modes in self.modes.values():self.assertLess(max(r['return_error'] for r in modes),2e-9)

    def test_positive_storage_is_not_negative_load_potential(self):
        for s in self.states.values():
            self.assertGreater(s['stored_face_energy'],0.)
            self.assertGreater(s['stored_line_energy'],0.)
            self.assertLess(s['load_potential'],0.)

    def test_envelope_work_includes_pressure_reservoir(self):
        h=1e-5
        for law,s in self.states.items():
            fd=(p.pressure_state(h,law)['load_potential']-p.pressure_state(-h,law)['load_potential'])/(2*h)
            self.assertAlmostEqual(fd,-s['pressure_scale']*s['volume_levers']@s['theta'],places=10)

    def test_unequal_modal_fractional_responses(self):
        gamma=[r['gamma'] for r in self.modes['softening']]
        self.assertGreater(max(gamma)/min(gamma),100.)
        a=p.pressure_state(-.1);b=p.pressure_state(.1)
        np.testing.assert_array_equal(a['delays'],b['delays'])
        np.testing.assert_array_equal(a['impedances'],b['impedances'])


if __name__=='__main__':unittest.main()
