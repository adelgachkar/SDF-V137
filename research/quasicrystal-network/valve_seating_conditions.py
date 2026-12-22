"""Conditional pressure/seat-event diagnostics, not an interlock controller.

Five distinct cavity pressure traces are retained. No pressure history, phase
window, restitution coefficient, material inertia or successful delay is fitted.
The rigid one-sided own-frame seat is an explicit TEST BRANCH, not a claim
that the proposed mutual-cover geometry has been established.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class FiveCavityPressureTraces:
    cavities: tuple
    gap_at_f1: float
    gap_at_f2: float

    def __post_init__(self):
        if len(self.cavities)!=5:
            raise ValueError('all five cavity traces must be retained')
        if not all(math.isfinite(x) for x in (*self.cavities,self.gap_at_f1,self.gap_at_f2)):
            raise ValueError('finite pressure traces required')

    @property
    def differences(self):
        return self.cavities[0]-self.gap_at_f1,self.cavities[4]-self.gap_at_f2


def opening_drives(fan,traces,other_opening_drives=(0.,0.)):
    """Opening coordinates a1=-q1 (outward), a2=-q2 (inward).

    Other drives are actual generalized forces if known, not adjustable gains.
    Zero selects only the pressure-only conditional subproblem.
    """
    d1,d5=traces.differences
    return fan.pressure_moment*np.array([d1,-d5])+np.asarray(other_opening_drives)


def stationary_seat_reaction(drive):
    """For a>=0, reaction lambda>=0: F+lambda=0 at a=adot=0.

    None means this unilateral own-frame seat cannot hold the given drive.
    A second covering contact, if present, is a different constraint.
    """
    return -drive if drive<=0 else None


def free_constant_drive_state(opening,speed,drive,inertia,elapsed):
    """Free motion; only physically admissible before the first contact event."""
    if inertia<=0 or elapsed<0:raise ValueError('positive inertia, nonnegative elapsed time required')
    acc=drive/inertia
    return opening+speed*elapsed+.5*acc*elapsed**2,speed+acc*elapsed


@dataclass(frozen=True)
class SeatArrival:
    time: float
    incoming_speed: float
    incoming_kinetic_energy: float


def first_seat_arrival(opening,speed,drive,inertia):
    """First a=0 arrival from a>0 under a CONSTANT supplied drive.

    Returns incoming state only: it NEVER resets speed or deletes impact energy.
    No constant drive is asserted as the actual physical pressure waveform.
    """
    if opening<=0 or inertia<=0:raise ValueError('positive initial opening and inertia required')
    acc=drive/inertia
    if acc<0:
        alpha=-acc;root=math.sqrt(speed*speed+2*alpha*opening)
        t=(speed+root)/alpha if speed>=0 else 2*opening/(root-speed)
    elif acc==0:
        if speed>=0:return None
        t=-opening/speed
    else:
        disc=speed*speed-2*acc*opening
        if speed>=0 or disc<0:return None
        root=math.sqrt(disc)
        t=2*opening/(-speed+root)
    _,v=free_constant_drive_state(opening,speed,drive,inertia,t)
    return SeatArrival(t,v,.5*inertia*v*v)


def contact_budget(inertia,incoming_speed,outgoing_speed):
    """Impulse and energy transfer for an externally specified contact outcome.

    The result is bookkeeping, NOT a restitution/impact law. Positive transfer
    must remain in identified wave/deformation/other states, not vanish as heat.
    """
    if inertia<=0 or incoming_speed>0 or outgoing_speed<0:
        raise ValueError('positive inertia, incoming nonpositive and outgoing nonnegative speed required')
    return (inertia*(outgoing_speed-incoming_speed),
            .5*inertia*(incoming_speed**2-outgoing_speed**2))
