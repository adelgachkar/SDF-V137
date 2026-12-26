"""Instantaneous quadratic-field boundary work in a FIXED canonical basis.

Conditional readout, NOT an SDF material model, Berry-curvature derivation,
valve scheduler, phase clock, pressure waveform or event integrator.

H = (momentum.T A(z) momentum + position.T K(z) position)/2.
A, K and ALL boundary derivatives must be explicitly supplied from the SAME
chosen Hamiltonian in the same fixed canonical coordinates. No physical mode,
inertia, normalization or constitutive coefficient is inferred or fitted.
An evolving modal basis needs its canonical/connection terms; this function
must not be used to silently omit them. State phase is not equated to Berry
phase. Coherent off-diagonal matrix contributions are retained.

The returned boundary force is -partial_z H at fixed canonical field state.
Do not add it to a pressure-traction force representing the same field work.
Mechanical face elasticity, own-cover geometry, cavity-flow momentum and all
occupied wave paths remain separate states; none is reset or replaced here.
"""
from dataclasses import dataclass
from numbers import Real
import math
import numpy as np


def _array(value, name):
    raw = np.asarray(value, dtype=object)
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Real)
           for x in raw.flat):
        raise ValueError(name + ' must contain real numbers, not bool/string/complex')
    try:
        a = raw.astype(float)
    except (ValueError, OverflowError):
        raise ValueError(name + ' must be finite') from None
    if not np.all(np.isfinite(a)):
        raise ValueError(name + ' must be finite')
    return a


def _symmetric(a, name):
    if not np.array_equal(a, a.T):
        raise ValueError(name + ' must be symmetric; no symmetrization repair')


@dataclass(frozen=True)
class QuadraticBoundarySnapshot:
    field_energy: float
    generalized_force: np.ndarray
    field_position_rate: np.ndarray
    field_momentum_rate: np.ndarray
    internal_field_power: float
    field_boundary_power: float
    mechanical_power: float
    power_residual: float


def quadratic_boundary_snapshot(position, momentum, kinetic_metric,
                                potential_metric, kinetic_derivatives,
                                potential_derivatives, boundary_rates):
    """Read a supplied field state; do not advance it or select an event.

    position,momentum: real nonempty N vectors.
    kinetic_metric,potential_metric: symmetric positive-definite NxN matrices
      for THIS restricted stable quadratic control (not a claim about SDF).
    *_derivatives: BxNxN symmetric derivatives w.r.t. B boundary coordinates,
      in the SAME fixed canonical basis; derivatives need NOT be positive.
    boundary_rates: B actual rates, not a phase gate or a fitted schedule.

    Outputs are floating evaluations, not interval-certified values. Generalized
    force units follow the supplied boundary coordinates, not an assumed angle.
    """
    x = _array(position, 'position')
    p = _array(momentum, 'momentum')
    A = _array(kinetic_metric, 'kinetic metric')
    K = _array(potential_metric, 'potential metric')
    dA = _array(kinetic_derivatives, 'kinetic derivatives')
    dK = _array(potential_derivatives, 'potential derivatives')
    v = _array(boundary_rates, 'boundary rates')
    if x.ndim != 1 or not len(x) or p.shape != x.shape:
        raise ValueError('matching nonempty field state vectors required')
    n = len(x)
    if A.shape != (n,n) or K.shape != (n,n):
        raise ValueError('field metric shapes must match the field state')
    if v.ndim != 1 or not len(v):
        raise ValueError('nonempty boundary rate vector required')
    if dA.shape != (len(v),n,n) or dK.shape != dA.shape:
        raise ValueError('matching B-by-N-by-N boundary derivatives required')
    for a, name in ((A,'kinetic metric'), (K,'potential metric')):
        _symmetric(a, name)
        try:
            np.linalg.cholesky(a)
        except np.linalg.LinAlgError as e:
            raise ValueError(name + ' must be positive definite in this control') from e
    for a in dA:
        _symmetric(a, 'kinetic derivative')
    for a in dK:
        _symmetric(a, 'potential derivative')
    with np.errstate(over='raise', invalid='raise'):
        xdot = A@p
        pdot = -K@x
        energy = .5*float(p@xdot-x@pdot)
        force = -.5*(np.einsum('i,bij,j->b',p,dA,p) +
                     np.einsum('i,bij,j->b',x,dK,x))
        internal = math.fsum((float((K@x)@xdot), float((A@p)@pdot)))
        mechanical = float(force@v)
        boundary = float((-force)@v)
        residual = math.fsum((internal,boundary,mechanical))
    scalars = (energy,internal,boundary,mechanical,residual)
    if (not all(math.isfinite(s) for s in scalars) or
            any(not np.all(np.isfinite(a)) for a in (force,xdot,pdot))):
        raise FloatingPointError('instantaneous boundary work not numerically resolved')
    return QuadraticBoundarySnapshot(energy,force,xdot,pdot,internal,
                                     boundary,mechanical,residual)
