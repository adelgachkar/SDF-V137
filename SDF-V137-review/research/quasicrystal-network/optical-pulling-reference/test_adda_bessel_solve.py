"""Independent operator/unit tests; mocked orchestration is not native solving."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import adda_bessel_input as adapter
import adda_bessel_solve as solve
from test_adda_bessel_input import geometry_text


def direct_matrix(indices, spacing, k):
    """Small dense reference only: direct pairwise dyadic, no FFT calls."""
    positions = np.asarray(indices) * spacing
    matrix = np.zeros((3 * len(indices), 3 * len(indices)), dtype=complex)
    for i, x in enumerate(positions):
        for j, y in enumerate(positions):
            if i == j:
                continue
            r = x - y
            distance = np.linalg.norm(r)
            n = r / distance
            # Equivalent separated transverse/radial dipole field expression.
            tensor = (k ** 2 / distance * (np.eye(3) - np.outer(n, n)) +
                      (1 / distance ** 3 - 1j * k / distance ** 2) *
                      (3 * np.outer(n, n) - np.eye(3))) * np.exp(1j * k * distance)
            matrix[3*i:3*i+3, 3*j:3*j+3] = tensor
    return matrix


def write_vector(path, xyz, values):
    table = np.column_stack((xyz, np.sum(abs(values) ** 2, axis=1),
                             values[:, 0].real, values[:, 0].imag,
                             values[:, 1].real, values[:, 1].imag,
                             values[:, 2].real, values[:, 2].imag))
    np.savetxt(path, table, fmt='%.10g', header='native vector', comments='')


class OperatorTests(unittest.TestCase):
    def test_fft_matches_direct_for_even_and_odd_grids_and_boundaries(self):
        rng = np.random.default_rng(123)
        for grid in (4, 5):
            indices = np.array([[0, 0, 0], [grid-1, 0, grid-1], [1, 2, 3],
                                [2, 1, 0], [0, grid-1, 1]])
            p = rng.normal(size=(len(indices), 3)) + 1j * rng.normal(size=(len(indices), 3))
            for k in (0., 2 * math.pi / 1.064):
                actual = solve.green_apply_fft(indices, p, .2, k, grid)
                wanted = (direct_matrix(indices, .2, k) @ p.ravel()).reshape(-1, 3)
                np.testing.assert_allclose(actual, wanted, rtol=3e-13, atol=3e-11)

    def test_single_dipole_has_no_self_field(self):
        p = np.array([[1 + 2j, -.2j, .3]])
        value = solve.green_apply_fft([[1, 2, 3]], p, .2, 5., 4)
        np.testing.assert_allclose(value, 0, atol=2e-12)

    def test_longitudinal_and_transverse_pair_fields(self):
        indices = np.array([[0, 0, 0], [1, 0, 0]])
        r, k = .3, 5.
        for axis in (0, 1):
            p = np.zeros((2, 3), dtype=complex)
            p[0, axis] = 1
            e = solve.green_apply_fft(indices, p, r, k, 2)
            expected = (2 * (1 - 1j * k*r) if axis == 0 else
                        ((k*r)**2 + 1j*k*r - 1)) * np.exp(1j*k*r) / r**3
            self.assertAlmostEqual(abs(e[1, axis] - expected), 0., places=11)

    def test_row_permutations_do_not_change_physical_operator(self):
        indices = np.array([[0, 0, 0], [3, 2, 1], [1, 3, 2]])
        p = np.arange(9).reshape(3, 3) * (.1 + .2j)
        first = solve.green_apply_fft(indices, p, .2, 5., 4)
        order = [2, 0, 1]
        other = solve.green_apply_fft(indices[order], p[order], .2, 5., 4)
        np.testing.assert_allclose(other, first[order], rtol=2e-14, atol=2e-12)

    def test_rr_passivity_identity_for_real_material(self):
        k = 2 * math.pi / adapter.WAVELENGTH_UM
        alpha = solve.rr_polarizability(.13, k)
        self.assertAlmostEqual(alpha.imag / abs(alpha)**2, 2*k**3/3, places=10)

    def test_dense_linear_solution_has_small_independent_fft_residual(self):
        indices = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 1], [2, 1, 2]])
        d, k = .15, 2 * math.pi / adapter.WAVELENGTH_UM
        e, _ = adapter.bessel_fields(indices * d)
        alpha = solve.rr_polarizability(d, k)
        matrix = np.eye(12) / alpha - direct_matrix(indices, d, k)
        p = np.linalg.solve(matrix, e.ravel()).reshape(-1, 3)
        residual = p / alpha - solve.green_apply_fft(indices, p, d, k, 3) - e
        self.assertLess(np.linalg.norm(residual) / np.linalg.norm(e), 5e-14)

    def test_invalid_operator_inputs_and_memory_cap(self):
        for indices, p, d, k, grid in [
                ([[0, 0, 0]], [[1, 0, 0]], .1, 5., 33),
                ([[0, 0, 0], [0, 0, 0]], [[1, 0, 0], [1, 0, 0]], .1, 5., 4),
                ([[4, 0, 0]], [[1, 0, 0]], .1, 5., 4),
                ([[.5, 0, 0]], [[1, 0, 0]], .1, 5., 4),
                ([[0, 0, 0]], [[float('nan'), 0, 0]], .1, 5., 4),
                ([[0, 0, 0]], [[1, 0, 0]], 0., 5., 4)]:
            with self.assertRaises(ValueError):
                solve.green_apply_fft(indices, p, d, k, grid)


class ResultChecks(unittest.TestCase):
    def test_native_recalculated_residual(self):
        text = 'Required relative residual norm: 1e-05\nFinal (recalculated) residual norm: 9.123456E-06\n'
        self.assertAlmostEqual(solve.read_final_residual(text), 9.123456e-6)

    def test_target_alone_or_warning_or_large_residual_not_a_pass(self):
        for text in [
                'Required relative residual norm: 1e-05',
                'Final (recalculated) residual norm: nan',
                'Final (recalculated) residual norm: -1e-8',
                'Final (recalculated) residual norm: 2e-5',
                "Iterations haven't converged in 500 iterations.\nFinal (recalculated) residual norm: 9e-6",
                'Final (recalculated) residual norm: 1e-6\nFinal (recalculated) residual norm: 1e-6']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                solve.read_final_residual(text)

    def test_native_vector_rounding_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'vector'
            xyz = np.array([[.1, .2, .3], [-.5, .4, .1]])
            values = np.array([[.002 + .001j, -.003j, .04], [-.1j, .23, -.34j]])
            write_vector(path, xyz, values)
            np.testing.assert_allclose(solve.read_native_vector(path, xyz), values)
            with self.assertRaises(ValueError):
                solve.read_native_vector(path, xyz[::-1])
            table = np.loadtxt(path, skiprows=1)
            table[:, 3] *= 2
            np.savetxt(path, table, header='native', comments='')
            with self.assertRaises(ValueError):
                solve.read_native_vector(path, xyz)

    def test_complete_checker_on_small_directly_solved_system(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            grid, d = 3, .15
            indices = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 1], [2, 1, 2]])
            xyz = (indices - (grid - 1) / 2) * d
            e_inc, _ = adapter.bessel_fields(xyz)
            k = 2 * math.pi / adapter.WAVELENGTH_UM
            alpha = solve.rr_polarizability(d, k)
            matrix = np.eye(12) / alpha - direct_matrix(indices, d, k)
            p = np.linalg.solve(matrix, e_inc.ravel()).reshape(-1, 3)
            internal = p / (d**3 * (2.53 - 1) / (4 * math.pi))
            adapter.write_field(folder / 'IncBeam-Y', xyz)
            write_vector(folder / 'DipPol-Y', xyz, p)
            write_vector(folder / 'IntField-Y', xyz, internal)
            with patch.object(adapter, 'GRID', grid):
                result = solve.inspect_solution(folder, xyz, d,
                                                'Final (recalculated) residual norm: 1e-12')
            self.assertTrue(result['linear_residual_passed'])
            self.assertLess(result['independent_fft_relative_residual'], 1e-8)
            self.assertFalse(result['force_benchmark_passed'])

    def test_solution_requires_correct_constitutive_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            xyz = np.array([[.1, .2, .3], [-.5, .4, .1]])
            adapter.write_field(folder / 'IncBeam-Y', xyz)
            e = np.ones((2, 3), dtype=complex)
            write_vector(folder / 'IntField-Y', xyz, e)
            write_vector(folder / 'DipPol-Y', xyz, e)  # deliberately wrong P units
            with self.assertRaisesRegex(ValueError, 'Gaussian-CGS'):
                solve.inspect_solution(folder, xyz, .1,
                                       'Final (recalculated) residual norm: 1e-6')

    def test_large_independent_residual_is_rejected_even_native_claims_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            xyz = np.array([[.1, .2, .3], [-.5, .4, .1]])
            adapter.write_field(folder / 'IncBeam-Y', xyz)
            e = np.ones((2, 3), dtype=complex)
            d = .1
            scale = d**3 * (2.53 - 1) / (4 * math.pi)
            write_vector(folder / 'IntField-Y', xyz, e)
            write_vector(folder / 'DipPol-Y', xyz, e * scale)
            with patch.object(solve, 'green_apply_fft', return_value=np.zeros((2, 3))):
                with self.assertRaisesRegex(ValueError, 'Independent DDA'):
                    solve.inspect_solution(folder, xyz, d,
                                           'Final (recalculated) residual norm: 1e-6')


class PilotProvenanceAndControl(unittest.TestCase):
    def make_pilot(self, root):
        pilot = root / 'pilot'
        pilot.mkdir()
        meta = {'scope': 'INCIDENT_FIELD_IO_ONLY_NOT_A_FORCE_BENCHMARK',
                'grid': 32, 'wavelength_um': 1.064, 'relative_permittivity': 2.53,
                'cone_degrees': 78.5, 'tm_weight': 1, 'te_weight': 0, 'm': 0,
                'polarizability': 'rrc', 'interaction': 'poi', 'iterative_solver': 'cgnr',
                'native_binary_sha256': adapter.NATIVE_HASHES['adda.exe'],
                'input_roundtrip_passed': True, 'cases': []}
        for r in adapter.RADII_UM:
            label = f'r{r:.2f}'
            geom = pilot / (label + '-geometry')
            geom.mkdir()
            path = geom / 'sphere.geom'
            path.write_text(geometry_text('reverse'), encoding='ascii')
            xyz, _ = adapter.sphere_coordinates(path, r)
            beam = pilot / (label + '-bessel.dat')
            adapter.write_field(beam, xyz)
            readback = pilot / (label + '-readback')
            readback.mkdir()
            adapter.write_field(readback / 'IncBeam-Y', xyz)
            meta['cases'].append({'radius_um': r, 'geometry_sha256': adapter.sha256(path),
                                  'input_sha256': adapter.sha256(beam)})
        (pilot / 'input-roundtrip.json').write_text(json.dumps(meta), encoding='utf-8')
        return pilot

    def test_validated_pilot_and_tampered_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self.make_pilot(Path(tmp))
            self.assertEqual(len(solve.validate_pilot(pilot)), 2)
            with (pilot / 'r2.03-bessel.dat').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                solve.validate_pilot(pilot)

    def test_changed_physical_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self.make_pilot(Path(tmp))
            path = pilot / 'input-roundtrip.json'
            meta = json.loads(path.read_text())
            meta['cone_degrees'] = 78.
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'cone_degrees'):
                solve.validate_pilot(pilot)

    def test_mocked_native_budget_and_two_case_orchestration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot = self.make_pilot(root)
            calls = []
            def native(exe, args, cwd, log, timeout):
                calls.append(args)
                self.assertEqual(timeout, 300)
                self.assertIn('-recalc_resid', args)
                self.assertIn('-store_dip_pol', args)
                self.assertNotIn('-Cpr', args)
                self.assertEqual(args[args.index('-maxiter') + 1], '500')
                return 'mocked native output, not a native solve'
            checked = {'native_recalculated_relative_residual': 2e-6,
                       'independent_fft_relative_residual': 2e-6}
            with patch.object(adapter, 'verify_binary', return_value=root / 'adda.exe'), \
                    patch.object(adapter, 'native_run', side_effect=native), \
                    patch.object(solve, 'inspect_solution', side_effect=lambda *a: checked.copy()), \
                    redirect_stdout(io.StringIO()):
                result = solve.run_controlled(root / 'adda.exe', pilot, root / 'work')
            self.assertEqual(len(calls), 2)
            self.assertTrue(result['linear_residual_passed'])
            self.assertFalse(result['force_benchmark_passed'])
            self.assertFalse(result['mesh_convergence_assessed'])
            self.assertFalse(result['energy_balance_assessed'])

    def test_failure_stops_before_second_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot = self.make_pilot(root)
            with patch.object(adapter, 'verify_binary', return_value=root / 'adda.exe'), \
                    patch.object(adapter, 'native_run', side_effect=RuntimeError('timeout')) as native, \
                    redirect_stdout(io.StringIO()):
                result = solve.run_controlled(root / 'adda.exe', pilot, root / 'work')
            self.assertEqual(native.call_count, 1)
            self.assertFalse(result['linear_residual_passed'])
            self.assertIn('error', result)
            self.assertFalse(result['force_benchmark_passed'])


if __name__ == '__main__':
    unittest.main()
