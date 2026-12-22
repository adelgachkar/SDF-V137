"""Forward closure certificates, not a zero-force or stopped-system model.

Forces, inertia and active-contact Jacobians must come from the actual model.
Certificates are conditional; they do not choose phase windows, contact shapes,
force ratios, pressure histories, restitution, or an irreversible seat reset.
"""
from dataclasses import dataclass
import math
import numpy as np
from valve_pair_impact import resting_contact_reaction
from valve_seating_conditions import first_seat_arrival


@dataclass(frozen=True)
class RestingContactDrive:
    free_acceleration: np.ndarray
    free_normal_acceleration: float
    contact_force: float
    constrained_acceleration: np.ndarray


def resting_contact_drive(inertia,net_force,contact_jacobian):
    """At h=0 and hdot=0 only: release or maintain this contact.

    No static locking is inferred from zero instantaneous speed. Other walls
    and constitutive forces must be included before a full-system assertion.
    """
    M=np.asarray(inertia,dtype=float);F=np.asarray(net_force,dtype=float)
    n=np.asarray(contact_jacobian,dtype=float)
    if M.shape!=(2,2) or F.shape!=(2,) or n.shape!=(2,):
        raise ValueError('two-coordinate inertia, force and contact Jacobian required')
    if not np.all(np.isfinite(np.r_[M.ravel(),F,n])) or not np.allclose(M,M.T) or np.any(np.linalg.eigvalsh(M)<=0):
        raise ValueError('finite data and positive symmetric inertia required')
    acceleration=np.linalg.solve(M,F)
    N,corrected=resting_contact_reaction(M,n,acceleration)
    return RestingContactDrive(acceleration,float(n@acceleration),N,corrected)


@dataclass(frozen=True)
class VirtualWorkCertificate:
    drive_work_per_parameter: float
    contact_gap_rates: np.ndarray
    excludes_static_balance: bool


def forward_work_certificate(net_force,active_contact_jacobians,trial_direction):
    """If J*d>=0 and F*d>0, F+J.T*lambda cannot vanish for lambda>=0.

    This direction is a virtual-work witness, not a prescribed motion or speed
    ratio. All active wall constraints and all actual net forces must be given;
    failure of one witness does not prove lock.
    """
    F=np.asarray(net_force,dtype=float);d=np.asarray(trial_direction,dtype=float)
    J=np.asarray(active_contact_jacobians,dtype=float)
    if J.ndim==1:J=J[None,:]
    if F.ndim!=1 or d.shape!=F.shape or J.ndim!=2 or J.shape[1]!=len(F):
        raise ValueError('matching force, direction and contact rows required')
    if not np.all(np.isfinite(np.r_[F,d,J.ravel()])):raise ValueError('finite data required')
    work=float(F@d);rates=J@d
    return VirtualWorkCertificate(work,rates,bool(work>0 and np.all(rates>=0)))


@dataclass(frozen=True)
class ClosureArrivalBound:
    time_upper_bound: float
    arrival_energy_lower_bound: float


def closure_arrival_bound(opening,opening_speed,inertia,net_closing_force_lower_bound):
    """First seat-arrival bound under I*addot <= -Cmin throughout free motion.

    Opening speed may be positive: cooperative acceleration can first reverse
    outward motion and then close. Time is a comparison bound, not a commanded
    delay. No state or kinetic energy is erased at arrival. Geometry/force
    bounds must remain valid over the whole interval, including any overshoot.
    """
    vals=(opening,opening_speed,inertia,net_closing_force_lower_bound)
    if not all(math.isfinite(x) for x in vals) or opening<=0 or inertia<=0 or net_closing_force_lower_bound<0:
        raise ValueError('positive opening/inertia and nonnegative closing-force bound required')
    C=net_closing_force_lower_bound
    event=first_seat_arrival(opening,opening_speed,-C,inertia)
    if event is None:return ClosureArrivalBound(math.inf,0.)
    # If the initial speed is opening, a stronger time-dependent closing drive
    # can remove that initial energy on the outbound leg. Do NOT count it as
    # a guaranteed energy lower bound at the eventual return to the seat.
    initial_inward_energy=.5*inertia*min(opening_speed,0.)**2
    return ClosureArrivalBound(event.time,initial_inward_energy+C*opening)
