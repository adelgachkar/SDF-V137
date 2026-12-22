"""Precontact/impact/postcontact diagnostics for the both-open handoff.

Local single frictionless contact, frozen positive inertia, and negligible
external impulse during impact are conditional assumptions. No contact normal,
material inertia, pressure history or physical restitution is selected here.
The passive restitution envelope does not cover release of preloaded internal
energy during the collision. This is not a full tetrahedral contact solver.
"""
from dataclasses import dataclass
import math
import numpy as np
from valve_seating_conditions import first_seat_arrival


@dataclass(frozen=True)
class ApproachEvent:
    time: float
    gap_rate: float


def first_contact(gap,gap_rate,gap_acceleration):
    """Local constant-normal-acceleration approach; returns event, not a clock."""
    e=first_seat_arrival(gap,gap_rate,gap_acceleration,1.)
    return None if e is None else ApproachEvent(e.time,e.incoming_speed)


def contact_jacobian(normal,outlet_point_tangent,inlet_point_tangent):
    """g = normal dot (x_in-x_out), normal fixed at the contact instant.

    Tangents are point displacement derivatives w.r.t. opening coordinates.
    They must come from actual geometry, not fitted transmission factors.
    """
    n=np.asarray(normal,dtype=float)
    t1=np.asarray(outlet_point_tangent,dtype=float)
    t2=np.asarray(inlet_point_tangent,dtype=float)
    if n.shape!=(3,) or t1.shape!=(3,) or t2.shape!=(3,) or not np.isclose(n@n,1.):
        raise ValueError('unit contact normal and two three-dimensional tangents required')
    return np.array([-n@t1,n@t2])


def _contact(inertia,jacobian,velocity):
    M=np.asarray(inertia,dtype=float);n=np.asarray(jacobian,dtype=float)
    v=np.asarray(velocity,dtype=float)
    if n.ndim!=1 or v.shape!=n.shape or M.shape!=(len(n),len(n)):
        raise ValueError('matching inertia, contact Jacobian and velocity required')
    if not np.all(np.isfinite(M)) or not np.all(np.isfinite(n)) or not np.all(np.isfinite(v)):
        raise ValueError('finite data required')
    if not np.allclose(M,M.T) or np.any(np.linalg.eigvalsh(M)<=0):
        raise ValueError('positive symmetric inertia required')
    direction=np.linalg.solve(M,n);D=float(n@direction)
    if D<=0:raise ValueError('contact must have a nonzero effective lever')
    return M,n,v,direction,D


@dataclass(frozen=True)
class ImpactResult:
    velocity: np.ndarray
    impulse: float
    normal_speed_before: float
    normal_speed_after: float
    energy_to_unresolved_modes: float


def normal_impact(inertia,jacobian,velocity,restitution,*,gap):
    """Newton normal-impact family at g=0; restitution is supplied, not inferred.

    Energy absent from the resolved mechanical velocities is returned as an
    unresolved transfer budget; no receiving mode or heat law is fabricated.
    """
    M,n,v,direction,D=_contact(inertia,jacobian,velocity)
    if gap!=0:raise ValueError('direct impact is allowed only at the contact event g=0')
    if not 0<=restitution<=1:raise ValueError('this passive envelope uses 0<=e<=1 only')
    w=float(n@v)
    if w>=0:raise ValueError('impact requires an approaching, not separating, contact')
    impulse=-(1+restitution)*w/D
    vp=v+direction*impulse
    transfer=(1-restitution**2)*w*w/(2*D)
    return ImpactResult(vp,impulse,w,float(n@vp),transfer)


@dataclass(frozen=True)
class ImpactEnvelope:
    impulse_bounds: tuple
    velocity_lower: np.ndarray
    velocity_upper: np.ndarray
    max_unresolved_transfer: float


def passive_impact_envelope(inertia,jacobian,velocity,*,gap):
    """Exact affine velocity bounds over ALL e in [0,1], not an e fit."""
    r0=normal_impact(inertia,jacobian,velocity,0.,gap=gap)
    r1=normal_impact(inertia,jacobian,velocity,1.,gap=gap)
    return ImpactEnvelope((r0.impulse,r1.impulse),np.minimum(r0.velocity,r1.velocity),
                          np.maximum(r0.velocity,r1.velocity),r0.energy_to_unresolved_modes)


def resting_contact_reaction(inertia,jacobian,free_acceleration):
    """Local complementarity for g=0 and normal speed=0, frozen Jacobian.

    Returns the compressive contact force and corrected acceleration. Use only
    for a resting-contact candidate, not for a still approaching impact state.
    """
    _,n,af,direction,D=_contact(inertia,jacobian,free_acceleration)
    force=max(-float(n@af)/D,0.)
    return force,af+direction*force


def minimum_inlet_opening_bound(opening,speed,inertia,net_opening_force_lower_bound):
    """Sufficient turning-distance bound after impact, until first reversal.

    Requires a positive lower bound on TOTAL opening drive over the braking
    interval and no intervening contact. A negative return is not a physical
    negative aperture: it means this certificate cannot prevent reaching seat.
    """
    if opening<=0 or inertia<=0 or net_opening_force_lower_bound<=0:
        raise ValueError('positive opening, inertia and total opening-force bound required')
    return opening-inertia*min(speed,0.)**2/(2*net_opening_force_lower_bound)
