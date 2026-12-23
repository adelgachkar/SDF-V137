"""Restricted optical reference: Chen et al. 2011, arXiv:1102.4905, Figs 3-4.

Lossless homogeneous nonmagnetic sphere in vacuum/air (n_host=1), illuminated
on-axis by the m=0 TM Bessel beam of Eq. (6). Not an SDF constitutive law,
tetrahedron/gap solver, stochastic-field model, or derivation of gravity.

Time convention exp(-i omega t). Dimensionless field units: k_host=1, Z_host=1,
epsilon_host=mu_host=c_host=1, on-axis longitudinal electric amplitude E0=1.
All returned forces are normalized to scattered power/c, avoiding an assumed
interpretation of 'beam-center intensity' for a longitudinal Bessel beam.

Electric regular spherical modes: N_r=l(l+1) j_l(q) P_l(u)/q,
N_theta=[j_l(q)+q j'_l(q)] d_theta P_l/q; M_phi=-j_l d_theta P_l.
Their incident coefficients, obtained by expanding the cone's TM plane-wave
spectrum, are C_l=(2l+1) i^(l-1) P'_l(cos(theta0))/[l(l+1)]. Outgoing
coefficients are -a_l C_l, where a_l is the ordinary electric Mie coefficient.
The sphere/beam symmetry excites only electric m=0 modes. No dipole-only or
small-size expansion is used. Full finite-radius Maxwell stress and analytic
incident Bessel fields provide a second force evaluation independent of Eq. (1).
"""
from dataclasses import dataclass, asdict
from numbers import Real
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import spherical_jn, spherical_yn, j0, j1

PAPER_DOI = '10.1038/nphoton.2011.153'
PAPER_RADII_UM = (2.03, 2.19)


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(name + ' must be a real scalar')
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be positive and finite')
    return value


def _integer(value, minimum, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(name + ' must be an integer >= ' + str(minimum))
    return int(value)


def _cosines(values):
    raw = np.asarray(values)
    if raw.dtype.kind not in 'fiu' or raw.ndim != 1 or not raw.size:
        raise ValueError('cosines must be a nonempty real vector')
    u = raw.astype(float)
    if not np.all(np.isfinite(u)) or np.any(np.abs(u) > 1):
        raise ValueError('cosines must lie in [-1,1]')
    return u


def legendre_modes(u, nmax):
    """P_l and dP_l/du, l=1..nmax, including stable endpoint values."""
    u = _cosines(u)
    nmax = _integer(nmax, 1, 'nmax')
    p = np.empty((nmax + 1, len(u)))
    d = np.empty_like(p)
    p[0] = 1.; d[0] = 0.
    p[1] = u; d[1] = 1.
    for l in range(2, nmax + 1):
        p[l] = ((2*l-1)*u*p[l-1] - (l-1)*p[l-2])/l
        d[l] = ((2*l-1)*(p[l-1]+u*d[l-1]) - (l-1)*d[l-2])/l
    return p[1:], d[1:]


def electric_mie_coefficients(size_parameter, relative_permittivity, nmax):
    """Exact electric Mie a_l for REAL positive epsilon_r and mu_r=1 only."""
    x = _positive(size_parameter, 'size parameter')
    eps = _positive(relative_permittivity, 'relative permittivity')
    nmax = _integer(nmax, 1, 'nmax')
    l = np.arange(1, nmax+1)
    m = math.sqrt(eps)
    jx = spherical_jn(l, x); djx = spherical_jn(l, x, derivative=True)
    jm = spherical_jn(l, m*x); djm = spherical_jn(l, m*x, derivative=True)
    hx = jx + 1j*spherical_yn(l, x)
    dhx = djx + 1j*spherical_yn(l, x, derivative=True)
    psi = x*jx; dpsi = jx+x*djx
    psim = m*x*jm; dpsim = jm+m*x*djm
    xi = x*hx; dxi = hx+x*dhx
    a = (m*psim*dpsi - psi*dpsim)/(m*psim*dxi - xi*dpsim)
    if not np.all(np.isfinite(a)):
        raise FloatingPointError('Mie evaluation unresolved at supplied truncation')
    return a


def _cone(cone_degrees):
    angle = _positive(cone_degrees, 'cone angle')
    if angle >= 90:
        raise ValueError('this forward Bessel reference requires 0 < cone angle < 90 degrees')
    t = math.radians(angle)
    return math.cos(t), math.sin(t)


def beam_coefficients(cone_degrees, nmax):
    c0, _ = _cone(cone_degrees)
    _, d = legendre_modes([c0], nmax)
    l = np.arange(1, nmax+1)
    return (2*l+1)*1j**(l-1)*d[:, 0]/(l*(l+1))


def incident_fields(q, u, cone_degrees=78.5):
    """Exact Eq. (6) m=0, eta_TE=0, eta_TM=1; returns (Er,Etheta,Z Hphi)."""
    q = _positive(q, 'observation radius kR')
    u = _cosines(u)
    c0, s0 = _cone(cone_degrees)
    st = np.sqrt(1-u*u)
    arg = q*st*s0
    phase = np.exp(1j*q*u*c0)
    ez = j0(arg)*phase
    erho = -1j*(c0/s0)*j1(arg)*phase
    hphi = -1j*j1(arg)*phase/s0
    return erho*st+ez*u, erho*u-ez*st, hphi


def mode_fields(q, u, coefficients, outgoing):
    """Regular or outgoing vector spherical waves in the restricted m=0 TM sector."""
    q = _positive(q, 'observation radius kR')
    u = _cosines(u)
    coefficients = np.asarray(coefficients, dtype=complex)
    if coefficients.ndim != 1 or not len(coefficients) or not np.all(np.isfinite(coefficients)):
        raise ValueError('finite nonempty mode coefficients required')
    nmax = len(coefficients)
    l = np.arange(1, nmax+1)
    p, d = legendre_modes(u, nmax)
    dt = -np.sqrt(1-u*u)[None, :]*d
    z = spherical_jn(l, q).astype(complex)
    dz = spherical_jn(l, q, derivative=True).astype(complex)
    if outgoing:
        z += 1j*spherical_yn(l, q)
        dz += 1j*spherical_yn(l, q, derivative=True)
    er = (coefficients*l*(l+1)*z/q) @ p
    et = (coefficients*(z+q*dz)/q) @ dt
    hp = (1j*coefficients*z) @ dt
    return er, et, hp


def sphere_fields(q, u, size_parameter, relative_permittivity=2.53,
                  cone_degrees=78.5, nmax=64):
    """Incident/scattered fields on a closed surface OUTSIDE the sphere."""
    x = _positive(size_parameter, 'size parameter')
    if not math.isfinite(q) or q <= x:
        raise ValueError('stress surface must lie strictly outside sphere')
    a = electric_mie_coefficients(x, relative_permittivity, nmax)
    coeff = -a*beam_coefficients(cone_degrees, nmax)
    return incident_fields(q, u, cone_degrees), mode_fields(q, u, coeff, True)


def surface_integrals(q, u, weights, fields):
    """Time-averaged outward power and axial Maxwell-stress force; dimensionless."""
    er, et, hp = fields
    trr = .25*(np.abs(er)**2 - np.abs(et)**2 - np.abs(hp)**2)
    ttheta_r = .5*np.real(et*np.conj(er))
    traction_z = u*trr - np.sqrt(1-u*u)*ttheta_r
    force_z = 2*math.pi*q*q*float(weights @ traction_z)
    power = math.pi*q*q*float(weights @ np.real(et*np.conj(hp)))
    return power, force_z


def angular_amplitude(u, size_parameter, relative_permittivity=2.53,
                      cone_degrees=78.5, nmax=64):
    """Far scattered E_theta amplitude; common phase and exp(iq)/q suppressed."""
    u = _cosines(u)
    c0, _ = _cone(cone_degrees)
    a = electric_mie_coefficients(size_parameter, relative_permittivity, nmax)
    _, d0 = legendre_modes([c0], nmax)
    _, d = legendre_modes(u, nmax)
    l = np.arange(1, nmax+1)
    b = (2*l+1)*d0[:, 0]/(l*(l+1))
    return (a*b) @ (-np.sqrt(1-u*u)[None, :]*d)


@dataclass(frozen=True)
class OpticalReferenceResult:
    radius_um: float
    wavelength_um: float
    relative_permittivity: float
    cone_degrees: float
    size_parameter: float
    nmax: int
    quadrature: int
    surface_ratio: float
    incident_axial_cosine: float
    scattered_axial_cosine: float
    force_over_psca_c_far: float
    force_over_psca_c_stress: float
    force_disagreement: float
    scattered_power_dimensionless: float
    relative_energy_residual: float
    relative_scattered_power_disagreement: float
    incident_force_over_psca_c: float
    lossless_mie_residual: float

    def as_dict(self):
        return asdict(self)


def evaluate_reference(radius_um, wavelength_um=1.064,
                       relative_permittivity=2.53, cone_degrees=78.5,
                       nmax=64, quadrature=256, surface_ratio=1.4):
    radius = _positive(radius_um, 'radius')
    wavelength = _positive(wavelength_um, 'wavelength')
    eps = _positive(relative_permittivity, 'relative permittivity')
    nmax = _integer(nmax, 1, 'nmax')
    nq = _integer(quadrature, 8, 'quadrature')
    ratio = _positive(surface_ratio, 'surface ratio')
    if ratio <= 1:
        raise ValueError('surface ratio must exceed 1')
    c0, _ = _cone(cone_degrees)
    x = 2*math.pi*radius/wavelength
    u, w = leggauss(nq)
    amp = angular_amplitude(u, x, eps, cone_degrees, nmax)
    intensity = np.abs(amp)**2
    integral = float(w @ intensity)
    if not math.isfinite(integral) or integral <= 0:
        raise ValueError('nonzero scattering required to normalize force')
    psca_far = math.pi*integral  # dimensionless E0=1, k=1, Z=1
    g = float(w @ (u*intensity))/integral
    if abs(g) > 1+1e-12:
        raise FloatingPointError('angular mean not resolved')
    eta_far = c0-g
    q = ratio*x
    inc, sca = sphere_fields(q, u, x, eps, cone_degrees, nmax)
    total = tuple(a+b for a,b in zip(inc, sca))
    pi, fi = surface_integrals(q, u, w, inc)
    ps, _ = surface_integrals(q, u, w, sca)
    pt, ft = surface_integrals(q, u, w, total)
    a = electric_mie_coefficients(x, eps, nmax)
    return OpticalReferenceResult(
        radius, wavelength, eps, float(cone_degrees), x, nmax, nq, ratio,
        c0, g, eta_far, ft/psca_far, abs(ft/psca_far-eta_far),
        psca_far, abs(pt)/psca_far, abs(ps/psca_far-1),
        fi/psca_far, float(np.max(np.abs(np.real(a)-np.abs(a)**2))))
