"""Chen TM,m=0 incident-field adapter and BOUNDED Windows ADDA I/O pilot.

This is NOT a force solver or a converged scattering benchmark. The pilot uses
one CGNR iteration solely to make ADDA read and re-export the incident field.
Any CrossSec files from that run are NOT accepted scientific results.

Fixed inputs: radii 2.03/2.19 um, wavelength 1.064 um, epsilon_r=2.53,
mu_r=1, vacuum host, cone 78.5 deg, eta_TM=1, eta_TE=0, exp(-i wt).
Ez(0)=1, as in optical_pulling_reference.incident_fields. No fitted phases.

ADDA v1.4.0 sources checked:
https://github.com/adda-team/adda/blob/v1.4.0/src/make_particle.c
 SaveGeometry and DipoleCoord use the SAME position[] row order. For a sphere
 with default volume correction, Nd^3=4*pi*a^3/3; center=(box-1)/2.
https://github.com/adda-team/adda/blob/v1.4.0/src/CalculateE.c
 CalculateE stores IncBeam BEFORE IterativeSolver; StoreFields uses %.10g.
https://github.com/adda-team/adda/blob/v1.4.0/src/iterative.c
 maxiter=1 is a hard iteration budget, NOT a convergence certificate.
Manual B.7: -beam read ignores coordinate columns and uses row order ONLY.
Manual p37: -Cpr/-store_force DO NOT support this non-plane incident beam.

The RRC polarizability and point interaction are established ADDA options,
explicitly chosen here to avoid the plane-direction-dependent LDR default.
This I/O choice is not an accuracy/convergence endorsement for a future solve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.special import j0, j1

RADII_UM = (2.03, 2.19)
WAVELENGTH_UM = 1.064
CONE_DEGREES = 78.5
EPSILON_R = 2.53
GRID = 32
EXPECTED_DIPOLES = 17256
NATIVE_HASHES = {
    'adda.exe': '90c5f6d41fb7c43bc4de3bacc80751fdc4bf93678982e1a7ded1d0c4ea8e2b7a',
    'libfftw3-3.dll': '001a835d2f25ac0661580d67db5622157c28481c06a7f3ef45ad939839bf54a1',
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _points(xyz):
    if np.iscomplexobj(xyz):
        raise ValueError('Spatial coordinates must be real, not complex.')
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Expected finite real coordinates with shape (N,3).')
    return xyz


def bessel_fields(xyz_um):
    """Return Cartesian (E, Z0*H), in the fixed reference normalization."""
    xyz = _points(xyz_um)
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    transverse = np.divide(xyz[:, :2], rho[:, None],
                           out=np.zeros((len(xyz), 2)), where=rho[:, None] != 0)
    theta = math.radians(CONE_DEGREES)
    s, c = math.sin(theta), math.cos(theta)
    k = 2 * math.pi / WAVELENGTH_UM
    phase = np.exp(1j * k * c * xyz[:, 2])
    b = -1j * j1(k * s * rho) * phase / s
    electric = np.empty((len(xyz), 3), dtype=complex)
    electric[:, :2] = c * b[:, None] * transverse
    electric[:, 2] = j0(k * s * rho) * phase
    magnetic = np.zeros_like(electric)
    magnetic[:, 0] = -b * transverse[:, 1]
    magnetic[:, 1] = b * transverse[:, 0]
    return electric, magnetic


def sphere_coordinates(geometry, radius_um):
    """Read ONLY native ADDA text sphere geometry; never sort its rows.

    Deliberately restricted to the grid-32 reference pilot, not a generic
    arbitrary-shape volume/spacing estimator.
    """
    if radius_um not in RADII_UM:
        raise ValueError('Only the two original reference radii are supported.')
    text = Path(geometry).read_text(encoding='ascii')
    if not re.search(r"^#shape:\s*'sphere'\s*$", text, re.M):
        raise ValueError('Expected ADDA native text sphere geometry.')
    box = re.search(r'^#box size:\s*(\d+)x(\d+)x(\d+)\s*$', text, re.M)
    if box is None or tuple(map(int, box.groups())) != (GRID,) * 3:
        raise ValueError('This pilot requires an unrotated 32x32x32 sphere.')
    spacings = re.search(r'^#lattice spacings:\s*1\s+1\s+1\s*$', text, re.M)
    if spacings is None:
        raise ValueError('Only unit-ratio cubic dipoles are supported.')
    lines = [line.strip() for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    if any(not re.fullmatch(r'\d+\s+\d+\s+\d+', line) for line in lines):
        raise ValueError('Expected three nonnegative integers per geometry row.')
    indices = np.array([list(map(int, line.split())) for line in lines], dtype=int)
    if indices.shape != (EXPECTED_DIPOLES, 3):
        raise ValueError(f'Expected {EXPECTED_DIPOLES} occupied dipoles.')
    if np.any(indices < 0) or np.any(indices >= GRID):
        raise ValueError('Geometry index outside the declared box.')
    if len(np.unique(indices, axis=0)) != len(indices):
        raise ValueError('Duplicate dipole positions.')
    # Verify the complete native analytic-sphere occupancy, independent of order.
    lattice = np.indices((GRID,) * 3).reshape(3, -1).T
    mask = np.sum((2 * lattice + 1 - GRID) ** 2, axis=1) < GRID ** 2
    expected_set = lattice[mask]
    encode = lambda a: (a[:, 0] * GRID + a[:, 1]) * GRID + a[:, 2]
    if not np.array_equal(np.sort(encode(indices)), np.sort(encode(expected_set))):
        raise ValueError('Geometry is not the complete original sphere dipole set.')
    # Match ADDA DEFAULT sphere-volume correction, NOT diameter/GRID spacing.
    spacing = (4 * math.pi * radius_um ** 3 / (3 * len(indices))) ** (1 / 3)
    xyz = (indices - (GRID - 1) / 2) * spacing
    return xyz, spacing


def write_field(path, xyz):
    xyz = _points(xyz)
    electric, _ = bessel_fields(xyz)
    table = np.column_stack((xyz, np.sum(abs(electric) ** 2, axis=1),
                             electric[:, 0].real, electric[:, 0].imag,
                             electric[:, 1].real, electric[:, 1].imag,
                             electric[:, 2].real, electric[:, 2].imag))
    # Exclusive creation: never silently replace a previous input.
    with Path(path).open('x', encoding='ascii', newline='\n') as stream:
        np.savetxt(stream, table, fmt='%.17g',
                   header='x y z |E|^2 Ex.r Ex.i Ey.r Ey.i Ez.r Ez.i', comments='')


def verify_export(path, xyz):
    xyz = _points(xyz)
    table = np.loadtxt(path, skiprows=1, comments='#', ndmin=2)
    if table.shape != (len(xyz), 10) or not np.isfinite(table).all():
        raise ValueError('Invalid native IncBeam dimensions or nonfinite values.')
    electric, _ = bessel_fields(xyz)
    exported = table[:, 4::2] + 1j * table[:, 5::2]
    # %.10g native output rounding: <=5e-10 relative component error.
    # Compare real/imag separately; do not let a large real part hide bad phase.
    checks = (
        ('coordinate / row order', table[:, :3], xyz),
        ('real electric components', exported.real, electric.real),
        ('imaginary electric components', exported.imag, electric.imag),
        ('electric intensity', table[:, 3], np.sum(abs(electric) ** 2, axis=1)),
    )
    for label, got, wanted in checks:
        if not np.allclose(got, wanted, rtol=1e-9, atol=2e-12):
            raise ValueError('Native round-trip mismatch: ' + label)
    return {
        'dipoles': len(xyz),
        'max_coordinate_error_um': float(np.max(abs(table[:, :3] - xyz))),
        'max_electric_component_error': float(np.max(abs(exported - electric))),
        'ascii_component_rtol': 1e-9,
        'ascii_component_atol': 2e-12,
        'input_roundtrip_passed': True,
        'force_benchmark_passed': False,
        'convergence_assessed': False,
    }


def verify_binary(exe):
    exe = Path(exe).resolve()
    if exe.name.lower() != 'adda.exe':
        raise ValueError('Use the verified sequential Windows adda.exe.')
    for name, expected in NATIVE_HASHES.items():
        if sha256(exe.parent / name) != expected:
            raise ValueError('ADDA 1.4.0 file hash mismatch: ' + name)
    return exe


def base_arguments(radius_um):
    return ['-shape', 'sphere', '-size', format(2 * radius_um, '.17g'),
            '-lambda', str(WAVELENGTH_UM), '-m', format(math.sqrt(EPSILON_R), '.17g'),
            '0', '-grid', str(GRID), '-opt', 'mem', '-scat_matr', 'none',
            '-pol', 'rrc', '-int', 'poi', '-iter', 'cgnr']


def native_run(exe, arguments, cwd, log_path, timeout):
    command = [str(exe)] + arguments
    with Path(log_path).open('x', encoding='utf-8') as stream:
        stream.write('COMMAND ' + json.dumps(command) + '\n')
        stream.flush()
        try:
            result = subprocess.run(command, cwd=cwd, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout,
                                    check=False)
        except subprocess.TimeoutExpired as exc:
            # subprocess.run kills and waits for its direct child on timeout.
            raise RuntimeError(f'Native time budget exceeded; stopped ADDA. See {log_path}') from exc
    text = Path(log_path).read_text(encoding='utf-8', errors='replace')
    if result.returncode != 0 or re.search(r'\bERROR:', text):
        raise RuntimeError(f'ADDA failed (exit {result.returncode}); see {log_path}')
    return text


def run_pilot(exe, work, timeout=180):
    exe = verify_binary(exe)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    # A new empty folder is mandatory; no old results can be mistaken for new.
    if any(work.iterdir()):
        raise ValueError('Pilot work directory must be empty.')
    result = {
        'scope': 'INCIDENT_FIELD_IO_ONLY_NOT_A_FORCE_BENCHMARK',
        'grid': GRID, 'max_iterations_per_case': 1,
        'wavelength_um': WAVELENGTH_UM, 'relative_permittivity': EPSILON_R,
        'cone_degrees': CONE_DEGREES, 'tm_weight': 1, 'te_weight': 0, 'm': 0,
        'polarizability': 'rrc', 'interaction': 'poi', 'iterative_solver': 'cgnr',
        'volume_correction': 'ADDA default equal-sphere-volume correction',
        'native_binary_sha256': sha256(exe), 'cases': [],
    }
    for radius in RADII_UM:
        label = f'r{radius:.2f}'
        geom_dir, field_dir = work / (label + '-geometry'), work / (label + '-readback')
        native_run(exe, base_arguments(radius) + [
            '-prognosis', '-save_geom', 'sphere.geom', '-sg_format', 'text',
            '-dir', str(geom_dir)], work, work / (label + '-geometry-console.txt'), timeout)
        xyz, spacing = sphere_coordinates(geom_dir / 'sphere.geom', radius)
        beam = work / (label + '-bessel.dat')
        write_field(beam, xyz)
        native_log = native_run(exe, base_arguments(radius) + [
            '-beam', 'read', str(beam), '-sym', 'enf', '-store_beam',
            '-maxiter', '1', '-dir', str(field_dir)], work,
            work / (label + '-readback-console.txt'), timeout)
        check = verify_export(field_dir / 'IncBeam-Y', xyz)
        check.update(radius_um=radius, spacing_um=spacing,
                     input_sha256=sha256(beam), geometry_sha256=sha256(geom_dir / 'sphere.geom'),
                     one_iteration_warning_seen="Iterations haven't converged" in native_log)
        result['cases'].append(check)
        print(f'PASS INPUT ROUNDTRIP r={radius:.2f} um; dipoles={len(xyz)}; '
              f'max|dE|={check["max_electric_component_error"]:.3e}', flush=True)
    result['input_roundtrip_passed'] = True
    result['force_benchmark_passed'] = False
    result['convergence_assessed'] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adda', required=True, type=Path)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--timeout', type=int, default=180,
                        help='Per native invocation wall-time cap, seconds (1..600).')
    args = parser.parse_args()
    if not 1 <= args.timeout <= 600:
        parser.error('--timeout must be between 1 and 600 seconds')
    work = args.work or Path(tempfile.mkdtemp(prefix='SDF-ADDA-bessel-io-'))
    work = work.resolve()
    result = {'scope': 'INCIDENT_FIELD_IO_ONLY_NOT_A_FORCE_BENCHMARK'}
    try:
        result = run_pilot(args.adda, work, args.timeout)
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        print('FAILED:', result['error'], flush=True)
    finally:
        # Do not overwrite any pre-existing user result on an invalid work path.
        if work.is_dir() and not (work / 'input-roundtrip.json').exists():
            with (work / 'input-roundtrip.json').open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
        print('Work directory:', work, flush=True)
        print('Scope: INPUT I/O ONLY; NO CONVERGED FORCE RESULT.', flush=True)
    return 1 if 'error' in result else 0


if __name__ == '__main__':
    raise SystemExit(main())
