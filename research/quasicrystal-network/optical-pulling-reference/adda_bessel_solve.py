"""Bounded ADDA grid-32 solve with independently checked linear residual.

NOT a force benchmark, mesh-convergence study, or tetrahedral model.
Requires the successful, unmodified adda_bessel_input.py pilot directory.
The previous six reference/adapter files are never changed.

Fixed native choices remain RRC/point-dipole/CGNR, eps_r=2.53, mu_r=1,
vacuum host, lambda=1.064 um, TM m=0, cone=78.5 deg, radii 2.03/2.19 um.
No fitted parameters. Default ADDA sphere-volume correction is retained.

Independent check: scipy.fft implements ordinary zero-padded linear convolution
of the established vacuum electric dyadic Green function, self entry zero:
 G(r) = exp(ikr)/r^3 * [((kr)^2+ikr-1) I
                        +(3-3ikr-(kr)^2) n n^T].
Gaussian-CGS conventions match ADDA: alpha_CM=3V(eps-1)/(4pi(eps+2)),
 alpha_RR^-1=alpha_CM^-1 - (2i/3) k^3; r = P/alpha_RR - G*P - Einc.
Only isotropic, homogeneous, cubic-dipole RRC/point systems are checked here.
This is an operator/readout check, NOT a replacement iterative solver.

Sources: ADDA v1.4.0 manual Eqs.(20),(23),(24), calculator.c polCM/
polMplusRR; iterative.c recalc_resid; CalculateE.c StoreIntFields.
https://github.com/adda-team/adda/tree/v1.4.0/src
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import tempfile
import time

import numpy as np
from scipy.fft import fftn, ifftn

import adda_bessel_input as adapter

ADAPTER_SHA256 = 'c274994ebf9d3a6669736726cf7ab3e3600d24895e83ff39b235156dc117b603'
TARGET = 1e-5
MAX_ITERATIONS = 500
TIMEOUT_SECONDS = 300


def read_final_residual(text):
    values = re.findall(r'Final \(recalculated\) residual norm:\s*([^\s]+)', text)
    if len(values) != 1:
        raise ValueError('Expected exactly one native RECALCULATED residual.')
    value = float(values[0])
    if not math.isfinite(value) or value < 0:
        raise ValueError('Native residual is nonfinite or negative.')
    if "Iterations haven't converged" in text or value > TARGET:
        raise ValueError(f'Native solve did not meet the residual target: {value:.12g}')
    return value


def rr_polarizability(spacing_um, k):
    if not math.isfinite(spacing_um) or spacing_um <= 0 or not math.isfinite(k) or k < 0:
        raise ValueError('Invalid spacing or wavenumber.')
    eps = adapter.EPSILON_R
    cm = 3 * spacing_um ** 3 * (eps - 1) / (4 * math.pi * (eps + 2))
    return 1 / (1 / cm - (2j / 3) * k ** 3)


def green_apply_fft(indices, polarization, spacing_um, k, grid):
    """Established zero-padded FFT convolution, O(grid^3 log grid).

    Includes neither the self term nor extra 4pi factors; dipole polarizations
    already include volume. Grid is capped at 32 to bound the pilot footprint.
    Single-worker SciPy FFTs avoid implicit multi-core resource assumptions.
    """
    if not isinstance(grid, (int, np.integer)) or not 1 <= grid <= 32:
        raise ValueError('Independent residual checker supports grids 1..32 only.')
    raw = np.asarray(indices)
    if raw.ndim != 2 or raw.shape[1] != 3 or not len(raw):
        raise ValueError('Expected a nonempty (N,3) lattice index array.')
    if not np.isfinite(raw).all() or not np.equal(raw, np.rint(raw)).all():
        raise ValueError('Lattice indices must be finite integers.')
    indices = raw.astype(int)
    if np.any(indices < 0) or np.any(indices >= grid):
        raise ValueError('Lattice index outside grid.')
    if len(np.unique(indices, axis=0)) != len(indices):
        raise ValueError('Duplicate lattice positions.')
    p = np.asarray(polarization, dtype=complex)
    if p.shape != indices.shape or not np.isfinite(p).all():
        raise ValueError('Invalid dipole polarization array.')
    if not math.isfinite(spacing_um) or spacing_um <= 0 or not math.isfinite(k) or k < 0:
        raise ValueError('Invalid spacing or wavenumber.')
    size = 2 * grid
    lag = np.arange(size, dtype=float)
    lag[grid:] -= size
    axes = np.meshgrid(lag * spacing_um, lag * spacing_um, lag * spacing_um,
                       indexing='ij', sparse=True)
    radius = np.sqrt(sum(a * a for a in axes))
    inv = np.divide(1., radius, out=np.zeros_like(radius), where=radius != 0)
    kr = k * radius
    common = np.exp(1j * kr) * inv ** 3
    isotropic = common * (kr ** 2 + 1j * kr - 1)
    radial = common * (3 - 3j * kr - kr ** 2)
    directions = [a * inv for a in axes]
    selector = tuple(indices.T)
    p_hat = []
    for axis in range(3):
        field = np.zeros((size,) * 3, dtype=complex)
        field[selector] = p[:, axis]
        p_hat.append(fftn(field, workers=1))
    e_hat = [np.zeros_like(p_hat[0]) for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            kernel = radial * directions[i] * directions[j]
            if i == j:
                kernel = kernel + isotropic
            # inv(0)=0 makes the singular/self entry exactly zero.
            transformed = fftn(kernel, workers=1)
            e_hat[i] += transformed * p_hat[j]
            if i != j:
                e_hat[j] += transformed * p_hat[i]
    return np.column_stack([ifftn(a, workers=1)[selector] for a in e_hat])


def read_native_vector(path, xyz):
    table = np.loadtxt(path, skiprows=1, comments='#', ndmin=2)
    if table.shape != (len(xyz), 10) or not np.isfinite(table).all():
        raise ValueError(f'Invalid native vector table: {path}')
    if not np.allclose(table[:, :3], xyz, rtol=1e-9, atol=2e-12):
        raise ValueError(f'Native coordinate/order mismatch: {path}')
    vector = table[:, 4::2] + 1j * table[:, 5::2]
    if not np.allclose(table[:, 3], np.sum(abs(vector) ** 2, axis=1),
                       rtol=2e-9, atol=np.finfo(float).tiny):
        raise ValueError(f'Native squared-vector column mismatch: {path}')
    return vector


def validate_pilot(pilot):
    pilot = Path(pilot).resolve()
    meta = json.loads((pilot / 'input-roundtrip.json').read_text(encoding='utf-8'))
    fixed = {
        'scope': 'INCIDENT_FIELD_IO_ONLY_NOT_A_FORCE_BENCHMARK',
        'grid': 32, 'wavelength_um': 1.064, 'relative_permittivity': 2.53,
        'cone_degrees': 78.5, 'tm_weight': 1, 'te_weight': 0, 'm': 0,
        'polarizability': 'rrc', 'interaction': 'poi', 'iterative_solver': 'cgnr',
        'native_binary_sha256': adapter.NATIVE_HASHES['adda.exe'],
    }
    if meta.get('error') or meta.get('input_roundtrip_passed') is not True:
        raise ValueError('Prior pilot did not pass.')
    for key, expected in fixed.items():
        if meta.get(key) != expected:
            raise ValueError('Prior pilot parameter mismatch: ' + key)
    cases = meta.get('cases', [])
    if len(cases) != 2 or [c.get('radius_um') for c in cases] != list(adapter.RADII_UM):
        raise ValueError('Prior pilot must contain both original radii, in order.')
    prepared = []
    for radius, record in zip(adapter.RADII_UM, cases):
        label = f'r{radius:.2f}'
        geometry = pilot / (label + '-geometry') / 'sphere.geom'
        beam = pilot / (label + '-bessel.dat')
        if record.get('geometry_sha256') != adapter.sha256(geometry):
            raise ValueError('Prior geometry hash mismatch: ' + label)
        if record.get('input_sha256') != adapter.sha256(beam):
            raise ValueError('Prior beam hash mismatch: ' + label)
        xyz, spacing = adapter.sphere_coordinates(geometry, radius)
        adapter.verify_export(beam, xyz)
        adapter.verify_export(pilot / (label + '-readback') / 'IncBeam-Y', xyz)
        prepared.append((radius, beam, xyz, spacing))
    return prepared


def inspect_solution(folder, xyz, spacing, text):
    native_residual = read_final_residual(text)
    folder = Path(folder)
    adapter.verify_export(folder / 'IncBeam-Y', xyz)
    p = read_native_vector(folder / 'DipPol-Y', xyz)
    electric = read_native_vector(folder / 'IntField-Y', xyz)
    scale = spacing ** 3 * (adapter.EPSILON_R - 1) / (4 * math.pi)
    norm_p = float(np.linalg.norm(p))
    if norm_p == 0 or not math.isfinite(norm_p):
        raise ValueError('Exported dipole polarization is zero or nonfinite.')
    constitutive_error = float(np.linalg.norm(p - scale * electric) / norm_p)
    if constitutive_error > 2e-9:
        raise ValueError('Exported P != V*chi*E_internal in ADDA Gaussian-CGS units.')
    k = 2 * math.pi / adapter.WAVELENGTH_UM
    indices = np.rint(xyz / spacing + (adapter.GRID - 1) / 2).astype(int)
    e_inc, _ = adapter.bessel_fields(xyz)
    scattered_at_dipoles = green_apply_fft(indices, p, spacing, k, adapter.GRID)
    residual = p / rr_polarizability(spacing, k) - scattered_at_dipoles - e_inc
    independent = float(np.linalg.norm(residual) / np.linalg.norm(e_inc))
    if not math.isfinite(independent) or independent > TARGET:
        raise ValueError(f'Independent DDA equation residual exceeds target: {independent:.12g}')
    return {
        'native_recalculated_relative_residual': native_residual,
        'independent_fft_relative_residual': independent,
        'native_independent_residual_difference': abs(native_residual - independent),
        'relative_P_VchiE_export_difference': constitutive_error,
        'linear_residual_passed': True,
        'mesh_convergence_assessed': False,
        'energy_balance_assessed': False,
        'force_benchmark_passed': False,
    }


def run_controlled(exe, pilot, work):
    if adapter.sha256(Path(adapter.__file__)) != ADAPTER_SHA256:
        raise ValueError('Previously verified input adapter file has changed.')
    exe = adapter.verify_binary(exe)
    cases = validate_pilot(pilot)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError('New controlled-solve directory must be empty.')
    result = {
        'scope': 'GRID32_LINEAR_SOLVE_ONLY_NOT_FORCE_VALIDATION',
        'target_relative_residual': TARGET, 'max_iterations': MAX_ITERATIONS,
        'per_native_call_timeout_seconds': TIMEOUT_SECONDS,
        'grid': 32, 'polarizability': 'rrc', 'interaction': 'poi', 'solver': 'cgnr',
        'pilot_directory': str(Path(pilot).resolve()), 'cases': [],
        'mesh_convergence_assessed': False, 'energy_balance_assessed': False,
        'force_benchmark_passed': False,
    }
    print('Work directory:', work, flush=True)
    try:
        for radius, beam, xyz, spacing in cases:
            label = f'r{radius:.2f}'
            folder = work / label
            print(f'SOLVING r={radius:.2f} um; grid=32; '
                  f'cap={MAX_ITERATIONS} iterations / {TIMEOUT_SECONDS}s', flush=True)
            started = time.monotonic()
            text = adapter.native_run(exe, adapter.base_arguments(radius) + [
                '-beam', 'read', str(beam), '-sym', 'enf',
                '-store_beam', '-store_dip_pol', '-store_int_field',
                '-eps', '5', '-recalc_resid', '-maxiter', str(MAX_ITERATIONS),
                '-dir', str(folder)], work, work / (label + '-console.txt'), TIMEOUT_SECONDS)
            elapsed = time.monotonic() - started
            check = inspect_solution(folder, xyz, spacing, text)
            check.update(radius_um=radius, spacing_um=spacing,
                         native_elapsed_seconds=elapsed, incident_file_sha256=adapter.sha256(beam))
            result['cases'].append(check)
            print(f'PASS LINEAR RESIDUAL r={radius:.2f}: '
                  f'ADDA={check["native_recalculated_relative_residual"]:.6e}; '
                  f'independent={check["independent_fft_relative_residual"]:.6e}', flush=True)
        result['linear_residual_passed'] = True
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        result['linear_residual_passed'] = False
        print('STOPPED:', result['error'], flush=True)
    with (work / 'controlled-solve.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adda', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--work', type=Path)
    args = parser.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix='SDF-ADDA-controlled-solve-'))
    try:
        result = run_controlled(args.adda, args.pilot, work)
    except Exception as exc:
        print(f'PREFLIGHT FAILED: {type(exc).__name__}: {exc}', flush=True)
        return 1
    print('Scope: LINEAR SYSTEM ONLY; NO ENERGY/FORCE/MESH VALIDATION.', flush=True)
    print('Work directory:', work.resolve(), flush=True)
    return 1 if result.get('error') else 0


if __name__ == '__main__':
    raise SystemExit(main())
