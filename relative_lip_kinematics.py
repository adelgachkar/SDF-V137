"""Relative kinematics for EXPLICITLY PAIRED lip/opposing-boundary points.

Both boundaries may move. This routine does not find anatomical matches,
closest points, a fluid domain, contact patches or a hydraulic throat.
Normal directions and their time derivatives must BOTH be supplied; zero
normal_rates explicitly selects a fixed-normal control, not a default law.

The signed paired projection g=(x_other-x_lip).n is NOT global clearance.
Zero g with nonzero tangential offset need not mean contact or sealing.
Negative projections are retained; no clipping, projection, impact reset,
valve switching, constitutive law or change to a network/history is applied.
"""
from dataclasses import dataclass
from numbers import Real
import numpy as np


def _vectors(value, name):
    a = np.asarray(value, dtype=object)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError(name + ' requires nonempty N-by-3 vectors')
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Real)
           for x in a.flat):
        raise ValueError(name + ' requires real numeric vectors')
    try:
        a = a.astype(float)
    except (OverflowError, ValueError):
        raise ValueError(name + ' requires finite real vectors') from None
    if not np.all(np.isfinite(a)):
        raise ValueError(name + ' requires finite real vectors')
    return a


@dataclass(frozen=True)
class RelativeLipKinematics:
    separations: np.ndarray
    relative_velocities: np.ndarray
    signed_gaps: np.ndarray
    gap_rates: np.ndarray
    tangential_offsets: np.ndarray


def relative_lip_kinematics(lip_points, opposing_points, lip_velocities,
                            opposing_velocities, normals, normal_rates):
    """Evaluate g, gdot and tangential offsets for supplied material pairs.

    n must be a unit vector and ndot must be tangent to the unit sphere.
    Validation tolerance is floating numerical consistency only; no normal
    is normalized/repaired and no geometrical/contact tolerance is inferred.
    With moving pair selection rather than material pairs, its additional
    transport velocity must already be included in supplied point velocities.
    """
    values = [lip_points, opposing_points, lip_velocities,
              opposing_velocities, normals, normal_rates]
    names = ['lip points', 'opposing points', 'lip velocities',
             'opposing velocities', 'normals', 'normal rates']
    x, y, vx, vy, n, ndot = [_vectors(a, label) for a, label in zip(values, names)]
    if any(a.shape != x.shape for a in (y, vx, vy, n, ndot)):
        raise ValueError('all arrays must have the same N-by-3 shape')
    tolerance = 512*np.finfo(float).eps
    n2 = np.einsum('ij,ij->i', n, n)
    if np.any(np.abs(n2-1.) > tolerance):
        raise ValueError('unit normals required; no normalization repair')
    tangent_residual = np.abs(np.einsum('ij,ij->i', n, ndot))
    rate_norm = np.linalg.norm(ndot, axis=1)
    if not np.all(np.isfinite(rate_norm)):
        raise FloatingPointError('normal rate scale unresolved')
    if np.any(tangent_residual > tolerance*rate_norm):
        raise ValueError('normal rates must satisfy n dot ndot = 0')
    separation = y-x
    relative_velocity = vy-vx
    gap = np.einsum('ij,ij->i', separation, n)
    gap_rate = (np.einsum('ij,ij->i', relative_velocity, n) +
                np.einsum('ij,ij->i', separation, ndot))
    tangent = separation-gap[:, None]*n
    outputs = (separation, relative_velocity, gap, gap_rate, tangent)
    if any(not np.all(np.isfinite(a)) for a in outputs):
        raise FloatingPointError('relative kinematics not numerically resolved')
    return RelativeLipKinematics(*outputs)
