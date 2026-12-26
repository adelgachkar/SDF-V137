"""Read saved, converged grid-32 ADDA dipoles; NEVER run ADDA.

Vacuum Gaussian-CGS, exp(-iwt), point dipoles with RRC, E0=1:
 A(n)=(I-nn) sum_j p_j exp(-ik n.r_j),
 Csca=k^4 integral |A|^2 dOmega, Cext=4pi k Im sum_j p_j.Einc_j*,
 gz=integral nz|A|^2 / integral |A|^2.
For the FIXED Bessel beam, d_z Einc=i k cos(theta0) Einc; hence
 Fz/(Psca/c)=cos(theta0)*Cext/Csca-gz. Do NOT assume Cext=Csca.
C quantities are ADDA's amplitude-normalized areas, not a finite-beam power
or the local Poynting intensity on the longitudinal-field beam axis.

Independent far-field quadrature, not ADDA's unsupported Bessel -Cpr.
No Mie coefficients, fitted parameters, iteration, or mesh refinement.
Angular differences and energy defects are REPORTED, not auto-accepted.
Force/mesh validation flags remain false even if the readout completes.
Source conventions: ADDA v1.4.0 src/crosssec.c CalcFieldFree/ExtCross/
ScaCross/gIntegrand (https://github.com/adda-team/adda/blob/v1.4.0/src/crosssec.c).
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
import numpy as np
from numpy.polynomial.legendre import leggauss

PINS = {
    'adda_bessel_input.py': 'c274994ebf9d3a6669736726cf7ab3e3600d24895e83ff39b235156dc117b603',
    'adda_bessel_solve.py': '99e0d11fa2b480cb6a195b06b1d477176216ce3765639dae8354698d3904d2d5',
}
LEVELS = (32, 48, 64)


def vectors(value, name, real=False):
    raw = np.asarray(value)
    if real and np.iscomplexobj(raw) and np.any(raw.imag != 0):
        raise ValueError(name + ' must be real')
    a = np.asarray(raw.real if real else raw, dtype=float if real else complex)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError('Invalid finite (N,3) array: ' + name)
    return a


def angular_rule(nmu, nphi):
    for v in (nmu, nphi):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 4 <= v <= 512:
            raise ValueError('Angular orders must be integers in 4..512')
    mu, w = leggauss(nmu)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    radial = np.sqrt(1 - mu * mu)
    directions = np.column_stack([(radial[:, None] * np.cos(phi)).ravel(),
                                  (radial[:, None] * np.sin(phi)).ravel(),
                                  np.repeat(mu, nphi)])
    return directions, np.repeat(w * (2 * np.pi / nphi), nphi)


def angular_readout(xyz, p, k, nmu, nphi, chunk=64):
    xyz, p = vectors(xyz, 'positions', True), vectors(p, 'dipoles')
    if p.shape != xyz.shape or not math.isfinite(k) or k <= 0:
        raise ValueError('Incompatible dipoles or nonpositive wavenumber')
    if isinstance(chunk, bool) or not isinstance(chunk, int) or not 1 <= chunk <= 256:
        raise ValueError('Chunk must be an integer in 1..256')
    directions, weights = angular_rule(nmu, nphi)
    total, momentum = 0., np.zeros(3)
    for start in range(0, len(weights), chunk):
        n, w = directions[start:start+chunk], weights[start:start+chunk]
        phase = np.exp(-1j * k * (n @ xyz.T))
        a = phase @ p
        a -= n * np.sum(n * a, axis=1)[:, None]
        intensity = np.sum(abs(a)**2, axis=1)
        total += float(w @ intensity)
        momentum += (w * intensity) @ n
    if not math.isfinite(total) or total <= 0 or not np.isfinite(momentum).all():
        raise ValueError('Zero or nonfinite scattered power')
    return {'nmu': nmu, 'nphi': nphi, 'Csca_um2': float(k**4 * total),
            'g': (momentum / total).tolist()}


def extinction(p, incident, k):
    p, incident = vectors(p, 'dipoles'), vectors(incident, 'incident')
    if p.shape != incident.shape or not math.isfinite(k) or k <= 0:
        raise ValueError('Invalid extinction inputs')
    return float(4 * np.pi * k * np.sum(p * incident.conj()).imag)


def axial_ratio(cext, csca, gz, cone_degrees):
    if not all(math.isfinite(x) for x in (cext, csca, gz, cone_degrees)) or csca <= 0:
        raise ValueError('Invalid force inputs')
    if not -1 <= gz <= 1 or not 0 <= cone_degrees <= 180:
        raise ValueError('Invalid direction cosine or cone angle')
    return math.cos(math.radians(cone_degrees)) * cext / csca - gz


def load_case(solved, radius):
    for name, expected in PINS.items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != expected:
            raise ValueError('Pinned source changed: ' + name)
    import adda_bessel_input as adapter
    import adda_bessel_solve as solve
    meta = json.loads((solved / 'qmr-controlled-solve.json').read_text(encoding='utf-8'))
    fixed = {'scope': 'GRID32_QMR1000_LINEAR_SOLVE_ONLY', 'solver': 'qmr', 'grid': 32,
             'target_relative_residual': 1e-5, 'source_sha256': PINS,
             'polarizability': 'rrc', 'interaction': 'poi',
             'wavelength_um': 1.064, 'relative_permittivity': 2.53, 'cone_degrees': 78.5}
    if meta.get('error') or meta.get('linear_residual_passed') is not True:
        raise ValueError('Saved solve did not pass')
    if any(meta.get(key) != value for key, value in fixed.items()):
        raise ValueError('Saved-solve settings differ from this fixed readout')
    records = meta.get('cases', [])
    if [c.get('radius_um') for c in records] != [2.03, 2.19] or any(
            c.get('status') != 'passed' or c.get('linear_residual_passed') is not True for c in records):
        raise ValueError('Both saved sphere cases must have passed')
    prepared = solve.validate_pilot(meta['pilot_directory'])
    index = [r for r, *_ in prepared].index(radius)
    _, beam, xyz, spacing = prepared[index]
    if adapter.sha256(beam) != records[index].get('beam_sha256'):
        raise ValueError('Saved solve beam hash differs from pilot')
    label = 'r%.2f' % radius
    text = (solved / (label + '-console.txt')).read_text(encoding='utf-8', errors='replace')
    check = solve.inspect_solution(solved / label, xyz, spacing, text)
    p = solve.read_native_vector(solved / label / 'DipPol-Y', xyz)
    incident, _ = adapter.bessel_fields(xyz)
    return xyz, p, incident, check, text


def case_readout(solved, radius):
    xyz, p, incident, check, text = load_case(solved, radius)
    k = 2 * np.pi / 1.064
    cext = extinction(p, incident, k)
    native = re.findall(r'^Cext\s*=\s*(\S+)', text, flags=re.M)
    if len(native) != 1 or not math.isfinite(float(native[0])):
        raise ValueError('Expected one finite native Cext')
    result = {'radius_um': radius, 'dipoles': len(p), 'linear_check': check,
              'Cext_um2': cext, 'native_Cext_um2': float(native[0]),
              'Cext_native_absolute_difference': abs(cext - float(native[0])),
              'energy_balance_assessed': True, 'force_benchmark_passed': False,
              'mesh_convergence_assessed': False, 'angular_levels': []}
    for order in LEVELS:
        row = angular_readout(xyz, p, k, order, 2*order)
        row['energy_defect_relative_signed'] = (cext - row['Csca_um2']) / row['Csca_um2']
        row['Fz_over_Psca_div_c'] = axial_ratio(cext, row['Csca_um2'], row['g'][2], 78.5)
        previous = result['angular_levels']
        if previous:
            row['Csca_relative_change'] = abs(row['Csca_um2'] / previous[-1]['Csca_um2'] - 1)
            row['gz_absolute_change'] = abs(row['g'][2] - previous[-1]['g'][2])
            row['force_ratio_absolute_change'] = abs(row['Fz_over_Psca_div_c'] - previous[-1]['Fz_over_Psca_div_c'])
        previous.append(row)
        print('r=%.2f angles=%dx%d Csca=%.10g energy_defect=%+.3e gz=%.10g Fz/(Psca/c)=%+.10g' %
              (radius, order, 2*order, row['Csca_um2'], row['energy_defect_relative_signed'],
               row['g'][2], row['Fz_over_Psca_div_c']), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solved', type=Path, required=True)
    parser.add_argument('--case', type=float, choices=(2.03, 2.19))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.case is not None:
        if args.out is None:
            parser.error('--case requires --out')
        result = case_readout(args.solved.resolve(), args.case)
        with args.out.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        return 0
    if args.out is not None:
        parser.error('--out is only for the bounded worker')
    work = Path(tempfile.mkdtemp(prefix='SDF-ADDA-dipole-readout-'))
    result = {'scope': 'SAVED_GRID32_ANGULAR_READOUT_DIAGNOSTIC', 'solved_directory': str(args.solved.resolve()),
              'worker_timeout_seconds': 300, 'cases': [], 'force_benchmark_passed': False,
              'mesh_convergence_assessed': False, 'completed': False}
    print('Readout directory:', work, flush=True)
    try:
        for radius in (2.03, 2.19):
            out = work / ('r%.2f.json' % radius)
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                            '--solved', str(args.solved.resolve()), '--case', str(radius), '--out', str(out)],
                           timeout=300, check=True)
            result['cases'].append(json.loads(out.read_text(encoding='utf-8')))
        result['completed'] = True
    except Exception as exc:
        result['error'] = type(exc).__name__ + ': ' + str(exc)
        print('STOPPED:', result['error'], flush=True)
    finally:
        with (work / 'readout.json').open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print('Readout directory:', work, flush=True)
        print('Diagnostic only: no force/mesh acceptance and no new ADDA solve.', flush=True)
    return 0 if result['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
