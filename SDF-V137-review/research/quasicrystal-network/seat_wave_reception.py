"""Conditional compliant-seat energy reception by explicit lossless wave ports.

No substrate impedance, seat potential, physical coupling, return time, damping
constant or restitution is fitted. The receiving endpoint has no separate
lumped mass here; a massive endpoint needs its own contact dynamics first.
Positive coordinate points into the compliant seat, not through a rigid wall.
"""
from dataclasses import dataclass
import math
import numpy as np
from cavity_wave_handoff import _ports


@dataclass(frozen=True)
class SeatBoundary:
    reflected: np.ndarray
    compression: float
    incoming_power: float
    outgoing_power: float
    elastic_power: float


def seat_boundary(velocity,incident,impedances,kappas,elastic_force=0.):
    """Candidate closed-contact boundary; negative compression demands release.

    elastic_force is an actual supplied U'(s), not a chosen spring law.
    """
    a,Z,k=_ports(incident,impedances,kappas)
    if not all(math.isfinite(x) for x in (velocity,elastic_force)):
        raise ValueError('finite velocity and elastic force required')
    b=a-Z*k*velocity
    N=elastic_force+float(np.dot(Z,k*k))*velocity-2*float(k@a)
    return SeatBoundary(b,N,float(np.sum(a*a/Z)),float(np.sum(b*b/Z)),elastic_force*velocity)


class ContactReleaseRequired(ValueError):
    def __init__(self,time):
        self.time=time
        super().__init__(f'closed-contact candidate requires release at t={time}; do not propagate tensile contact')


@dataclass(frozen=True)
class SeatRadiationStep:
    velocity: float
    displacement: float
    incoming_energy: float
    outgoing_energies: np.ndarray
    mechanical_energy_change: float
    drive_work: float
    compression_initial: float
    compression_final: float
    duration: float
    rate: float
    equilibrium_velocity: float
    transient_velocity: float
    wave_constant: np.ndarray
    wave_exponential: np.ndarray

    def outgoing_wave(self,time):
        if not 0<=time<=self.duration:raise ValueError('time must lie inside this supplied-input segment')
        return self.wave_constant+self.wave_exponential*math.exp(-self.rate*time)

    def velocity_at(self,time):
        if not 0<=time<=self.duration:raise ValueError('time must lie inside this supplied-input segment')
        return self.equilibrium_velocity+self.transient_velocity*math.exp(-self.rate*time)


def radiative_seat_step(velocity,incident,impedances,kappas,mass,dt,closing_drive=0.):
    """Exact constant-input segment with U'=0, on the compressive contact branch.

    m*vdot + D*v = F + 2*k.a. F is drive OUTSIDE the explicitly listed ports;
    do not count the same pressure drive here and in the incoming waves twice.
    Returned waves retain sign and time dependence,
    not just an unresolved energy budget. No arrival velocity reset is used.
    If compression becomes negative, raises at the first release event; an
    independent free flap/receiver evolution is then required.
    """
    a,Z,k=_ports(incident,impedances,kappas)
    if not all(math.isfinite(x) for x in (velocity,mass,dt,closing_drive)) or mass<=0 or dt<=0:
        raise ValueError('finite data, positive mass and duration required')
    D=float(np.dot(Z,k*k));A=float(k@a);rate=D/mass
    N0=D*velocity-2*A
    if N0<0:raise ContactReleaseRequired(0.)
    release=math.inf
    if closing_drive<0:
        release=0. if N0==0 else -math.log(-closing_drive/(N0-closing_drive))/rate
    if dt>release:raise ContactReleaseRequired(release)
    veq=(closing_drive+2*A)/D;B=velocity-veq
    e=math.exp(-rate*dt)
    t1=-math.expm1(-rate*dt)/rate
    t2=-math.expm1(-2*rate*dt)/(2*rate)
    integral_v=veq*dt+B*t1
    integral_v2=veq**2*dt+2*veq*B*t1+B*B*t2
    v1=veq+B*e
    outgoing=a*a/Z*dt-2*a*k*integral_v+Z*k*k*integral_v2
    incoming=float(np.sum(a*a/Z)*dt)
    return SeatRadiationStep(v1,integral_v,incoming,outgoing,
        .5*mass*(v1*v1-velocity*velocity),closing_drive*integral_v,
        N0,D*v1-2*A,dt,rate,veq,B,a-Z*k*veq,-Z*k*B)


def pre_return_transfer_fraction(mass,wave_loading,first_return_time):
    """Zero drive/input, U'=0, until first return on initially empty receiving paths.

    Fraction of initial resolved kinetic energy transported into outgoing waves;
    not heat, irreversible absorption, or a statement all cavities are empty.
    """
    if not all(math.isfinite(x) for x in (mass,wave_loading,first_return_time)) or mass<=0 or wave_loading<=0 or first_return_time<0:
        raise ValueError('positive mass/loading and nonnegative finite return time required')
    return -math.expm1(-2*wave_loading*first_return_time/mass)


def incoming_impulse_bound(incoming_wave_energy,wave_loading,duration):
    """Cauchy bound |integral 2*k.a dt|<=2*sqrt(D*T*Ein).

    Total energy alone gives no pointwise pressure/force bound.
    """
    values=(incoming_wave_energy,wave_loading,duration)
    if not all(math.isfinite(x) for x in values) or incoming_wave_energy<0 or wave_loading<=0 or duration<0:
        raise ValueError('nonnegative energy/duration and positive loading required')
    return 2*math.sqrt(wave_loading*duration*incoming_wave_energy)
