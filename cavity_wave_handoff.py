"""Lossless wave/mechanical handoff identities, conditional on reduced ports.

This is not a complete tetrahedral valve solver. Positive line impedances,
modal mass, physical propagation path, and boundary constitutive laws are NOT
selected. A rigid opening flap needs a separate through-edge-flow branch.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np


def triangle_monomial_integral(area, powers):
    """Integral of barycentric monomial over a triangle."""
    if area <= 0 or len(powers) != 3 or any(int(p) != p or p < 0 for p in powers):
        raise ValueError('positive area and three nonnegative integer powers required')
    return 2*area*math.prod(math.factorial(int(p)) for p in powers)/math.factorial(int(sum(powers))+2)


def sealed_bubble_geometry(fan):
    """w=q*lambda_A*lambda_B*lambda_C, edges fixed, reference geometry only.

    Returns volume-work coefficient and uniform-sheet effective mass fraction.
    This trial shape is not asserted to be the actual substrate eigenmode.
    """
    kappa=triangle_monomial_integral(fan.area,(1,1,1))
    mass_fraction=triangle_monomial_integral(fan.area,(2,2,2))/fan.area
    return kappa,mass_fraction


def line_parameters(compliance_per_length, inertance_per_length):
    if compliance_per_length <= 0 or inertance_per_length <= 0:
        raise ValueError('positive distributed energy coefficients required')
    return (1/math.sqrt(compliance_per_length*inertance_per_length),
            math.sqrt(inertance_per_length/compliance_per_length))


def boundary_fields(incident, impedance, wall_flow):
    """p=a+b, Q=(a-b)/Z. Pressure waves; Q is toward the mechanical boundary."""
    if impedance <= 0:
        raise ValueError('positive wave impedance required')
    reflected=incident-impedance*wall_flow
    return incident+reflected, reflected


def _ports(incident, impedances, kappas):
    a=np.asarray(incident,dtype=float); Z=np.asarray(impedances,dtype=float)
    k=np.asarray(kappas,dtype=float)
    if a.ndim != 1 or a.size == 0 or a.shape != Z.shape or a.shape != k.shape:
        raise ValueError('matching nonempty port vectors required')
    if not np.all(np.isfinite([a,Z,k])) or np.any(Z<=0) or not np.any(k!=0):
        raise ValueError('finite port values, positive impedances, and nonzero coupling required')
    return a,Z,k


def scattering_matrix(omega, mass, impedances, kappas):
    """Power-normalized scattering, pure inertial mechanical limit, exp(i*w*t)."""
    _,Z,k=_ports(np.zeros(len(impedances)),impedances,kappas)
    if mass <= 0:raise ValueError('positive generalized mass required')
    g=np.sqrt(Z)*k; D=float(g@g)
    return np.eye(len(g))-2*np.outer(g,g)/(D+1j*omega*mass)


@dataclass(frozen=True)
class HandoffStep:
    velocity: float
    displacement: float
    incoming_energy: float
    outgoing_energies: np.ndarray
    mechanical_energy_change: float
    pressure_impulses: np.ndarray


def inertial_handoff_step(velocity, incident, impedances, kappas, mass, dt):
    """Exact constant-incident segment; no ODE time-stepping or valve timing law.

    m*v_dot + D*v = 2*sum(kappa_j*a_j), D=sum(Z_j*kappa_j^2).
    Other hinge/contact/elastic terms are absent in this inertial LIMIT ONLY.
    """
    a,Z,k=_ports(incident,impedances,kappas)
    if mass <= 0 or dt <= 0:raise ValueError('positive mass and duration required')
    D=float(np.dot(Z,k*k)); A=float(k@a); rate=D/mass
    equilibrium_velocity=2*A/D
    B=velocity-equilibrium_velocity
    e=math.exp(-rate*dt)
    t1=-math.expm1(-rate*dt)/rate
    t2=-math.expm1(-2*rate*dt)/(2*rate)
    v1=equilibrium_velocity+B*e
    Iv=equilibrium_velocity*dt+B*t1
    Iv2=equilibrium_velocity**2*dt+2*equilibrium_velocity*B*t1+B*B*t2
    Ein=float(np.sum(a*a/Z)*dt)
    Eout=a*a/Z*dt-2*a*k*Iv+Z*k*k*Iv2
    impulses=2*a*dt-Z*k*Iv
    return HandoffStep(v1,Iv,Ein,Eout,.5*mass*(v1*v1-velocity*velocity),impulses)


def midpoint_scatter(velocity, incident, impedances, kappas, mass, dt):
    """Power-conserving midpoint discretization for packet/line integration.

    Unlike inertial_handoff_step, this is a discrete midpoint approximation;
    returned outgoing pressures are midpoint port values, not exact waveforms.
    """
    a,Z,k=_ports(incident,impedances,kappas)
    if mass<=0 or dt<=0:raise ValueError('positive mass and duration required')
    D=float(np.dot(Z,k*k));A=float(k@a)
    v1=((mass-D*dt/2)*velocity+2*A*dt)/(mass+D*dt/2)
    vmid=(velocity+v1)/2
    return v1,a-Z*k*vmid


def zero_input_tail(velocity, impedances, kappas, mass):
    """Analytic infinite-time outgoing tail, provided no later returning input.

    A finite reflected path may violate that proviso: keep its delayed state.
    """
    _,Z,k=_ports(np.zeros(len(impedances)),impedances,kappas)
    if mass<=0:raise ValueError('positive mass required')
    D=float(np.dot(Z,k*k)); E=.5*mass*velocity**2
    displacement=mass*velocity/D
    return displacement,E*Z*k*k/D


class BidirectionalDelay:
    """Exact packet storage for a given integer-step path delay.

    Values are POWER-normalized waves (pressure/sqrt(Z)), not pressures.
    One-way physical delay must be independently supplied as steps*dt.
    """
    def __init__(self,steps,dt):
        if int(steps)!=steps or steps<1 or dt<=0:
            raise ValueError('positive integer steps and positive dt required')
        self.dt=dt
        self.right=deque([0.]*int(steps));self.left=deque([0.]*int(steps))

    @property
    def energy(self):
        return self.dt*(sum(x*x for x in self.right)+sum(x*x for x in self.left))

    def step(self,in_left,in_right):
        out_right=self.right.popleft();out_left=self.left.popleft()
        self.right.append(in_left);self.left.append(in_right)
        return out_left,out_right
