"""Analytic/small-system readout tests; no ADDA executable or Windows solve."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import adda_dipole_readout as r


def green(displacement, k):
    distance = np.linalg.norm(displacement)
    n = displacement / distance
    q = k * distance
    return np.exp(1j*q) / distance**3 * (
        (q*q + 1j*q - 1)*np.eye(3) + (3 - 3j*q - q*q)*np.outer(n, n))


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[-.3, .1, -.2], [.25, -.2, .4]])
        self.p = np.array([[1+.2j, .3j, -.2], [.4j, -.1+.7j, .5]])

    def calc(self, xyz=None, p=None, chunk=64):
        return r.angular_readout(self.xyz if xyz is None else xyz,
                                 self.p if p is None else p, 1.1, 20, 40, chunk)

    def test_solid_angle_and_second_moments(self):
        n, w = r.angular_rule(12, 24)
        self.assertAlmostEqual(w.sum(), 4*np.pi, places=13)
        np.testing.assert_allclose(n.T @ (w[:, None]*n), np.eye(3)*4*np.pi/3, atol=2e-14)

    def test_single_complex_dipole_exact_power_and_zero_g(self):
        p = np.array([[1+2j, .3j, -.7]])
        q = r.angular_readout([[0, 0, 0]], p, 1.3, 12, 24)
        self.assertAlmostEqual(q['Csca_um2'], 8*np.pi/3*1.3**4*np.sum(abs(p)**2), places=11)
        np.testing.assert_allclose(q['g'], 0, atol=2e-15)

    def test_radiation_reaction_optical_theorem(self):
        k = 1.2
        alpha = 1/(80 - 2j*k**3/3)
        p, e = np.array([[alpha, 0, 0]]), np.array([[1, 0, 0]])
        q = r.angular_readout([[0, 0, 0]], p, k, 12, 24)
        self.assertAlmostEqual(r.extinction(p, e, k)/q['Csca_um2'], 1., places=13)

    def test_pair_radiation_matches_imaginary_green_identity(self):
        k = 1.1
        gp = np.array([green(self.xyz[0]-self.xyz[1], k) @ self.p[1],
                       green(self.xyz[1]-self.xyz[0], k) @ self.p[0]])
        exact = 4*np.pi*k*((2/3)*k**3*np.sum(abs(self.p)**2) + np.vdot(self.p, gp).imag)
        self.assertAlmostEqual(self.calc()['Csca_um2'], exact, places=11)

    def test_small_lossless_coupled_system_energy(self):
        k, alpha_cm = .9, .002
        alpha = 1/(1/alpha_cm - 2j*k**3/3)
        xyz = np.array([[0, 0, 0], [.4, 0, .2], [0, .5, .3]])
        matrix = np.eye(9, dtype=complex)/alpha
        for i in range(3):
            for j in range(3):
                if i != j:
                    matrix[3*i:3*i+3, 3*j:3*j+3] = -green(xyz[i]-xyz[j], k)
        incident = np.zeros((3, 3), complex)
        incident[:, 0] = np.exp(1j*k*xyz[:, 2])
        p = np.linalg.solve(matrix, incident.ravel()).reshape(3, 3)
        q = r.angular_readout(xyz, p, k, 20, 40)
        self.assertAlmostEqual(r.extinction(p, incident, k)/q['Csca_um2'], 1., places=12)

    def test_phase_sign_and_forward_recoil(self):
        xyz = [[0, 0, -.3], [0, 0, .3]]
        p = np.array([[1, 0, 0], [1j, 0, 0]])
        plus = r.angular_readout(xyz, p, 1., 20, 40)
        minus = r.angular_readout(xyz, p.conj(), 1., 20, 40)
        self.assertGreater(plus['g'][2], 0)
        self.assertAlmostEqual(plus['g'][2], -minus['g'][2], places=13)

    def test_translation_invariance(self):
        a, b = self.calc(), self.calc(xyz=self.xyz + [5.1, -2.3, .7])
        self.assertAlmostEqual(a['Csca_um2'], b['Csca_um2'], places=12)
        np.testing.assert_allclose(a['g'], b['g'], atol=2e-14)

    def test_complex_amplitude_scaling(self):
        a, b = self.calc(), self.calc(p=self.p*(2+3j))
        self.assertAlmostEqual(b['Csca_um2']/a['Csca_um2'], 13., places=12)
        np.testing.assert_allclose(a['g'], b['g'], atol=2e-14)

    def test_rotation_covariance(self):
        angle = .713
        rot = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                        [-np.sin(angle), 0, np.cos(angle)]])
        a, b = self.calc(), self.calc(xyz=self.xyz @ rot.T, p=self.p @ rot.T)
        self.assertAlmostEqual(a['Csca_um2'], b['Csca_um2'], places=11)
        np.testing.assert_allclose(np.array(a['g']) @ rot.T, b['g'], atol=2e-14)

    def test_chunk_and_order_independence(self):
        a, b = self.calc(chunk=7), self.calc(chunk=31)
        c = r.angular_readout(self.xyz, self.p, 1.1, 28, 56)
        for q in (b, c):
            self.assertAlmostEqual(a['Csca_um2'], q['Csca_um2'], places=11)
            np.testing.assert_allclose(a['g'], q['g'], atol=2e-14)

    def test_extinction_sign_and_conjugation(self):
        self.assertAlmostEqual(r.extinction([[2j, 0, 0]], [[1, 0, 0]], .7), 8*np.pi*.7)
        self.assertAlmostEqual(r.extinction([[2, 0, 0]], [[1j, 0, 0]], .7), -8*np.pi*.7)

    def test_force_does_not_assume_energy_closure(self):
        self.assertAlmostEqual(r.axial_ratio(2., 1., .1, 60.), .9)
        self.assertAlmostEqual(r.axial_ratio(1., 1., .3, 60.), .2)

    def test_bessel_axial_derivative(self):
        import adda_bessel_input as adapter
        xyz = np.array([[.2, -.4, .3], [-.5, .2, -.6]])
        delta = np.array([0., 0., 1e-5])
        e, _ = adapter.bessel_fields(xyz)
        plus, _ = adapter.bessel_fields(xyz + delta)
        minus, _ = adapter.bessel_fields(xyz - delta)
        expected = 1j*(2*np.pi/adapter.WAVELENGTH_UM)*math.cos(math.radians(adapter.CONE_DEGREES))*e
        np.testing.assert_allclose((plus-minus)/(2e-5), expected, rtol=1e-9, atol=2e-11)

    def test_bad_inputs_and_zero_power(self):
        for order in (True, 3, 4.5, 513):
            with self.assertRaises(ValueError):
                r.angular_rule(order, 16)
        for p in ([[np.nan, 0, 0]], [[0, 0, 0]]):
            with self.assertRaises(ValueError):
                r.angular_readout([[0, 0, 0]], p, 1., 8, 16)
        with self.assertRaises(ValueError):
            self.calc(xyz=self.xyz.astype(complex) + 1j)
        with self.assertRaises(ValueError):
            r.axial_ratio(1, 0, .1, 60)

    def test_saved_failure_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'qmr-controlled-solve.json').write_text(json.dumps({'linear_residual_passed': False}))
            with self.assertRaisesRegex(ValueError, 'did not pass'):
                r.load_case(path, 2.03)

    def test_diagnostic_never_promotes_force_or_mesh_acceptance(self):
        k = 2*np.pi/1.064
        alpha = 1/(1000 - 2j*k**3/3)
        p, e = np.array([[0, 0, alpha]]), np.array([[0, 0, 1]])
        ce = r.extinction(p, e, k)
        loaded = (np.zeros((1, 3)), p, e, {'linear_residual_passed': True}, 'Cext = %.12g\n' % ce)
        with patch.object(r, 'load_case', return_value=loaded), contextlib.redirect_stdout(io.StringIO()):
            q = r.case_readout(Path('unused'), 2.03)
        self.assertFalse(q['force_benchmark_passed'])
        self.assertFalse(q['mesh_convergence_assessed'])
        self.assertTrue(q['energy_balance_assessed'])
        self.assertEqual(len(q['angular_levels']), 3)
        for row in q['angular_levels']:
            self.assertLess(abs(row['energy_defect_relative_signed']), 1e-12)
            self.assertAlmostEqual(row['Fz_over_Psca_div_c'], math.cos(math.radians(78.5)), places=12)


if __name__ == '__main__':
    unittest.main()
