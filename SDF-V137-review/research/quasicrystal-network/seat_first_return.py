"""Closed first-return benchmark with self-generated waves and unilateral release.

One initially empty lossless path, a massless receiving endpoint, no spring or
independent drive. Reflection is either +1 (flow-closed) or -1 (pressure-release),
NOT a fitted substrate boundary. Exact piecewise evolution only for 0<=t<2*T;
beyond that the next wave history must be included. This is not the full cycle.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class FirstReturnState:
    time: float
    flap_position: float
    flap_velocity: float
    receiver_position: float
    receiver_velocity: float
    gap: float
    compression: float
    incident: float
    outgoing: float
    mode: str


class FirstReturnReceiver:
    def __init__(self,mass,impedance,kappa,round_trip_time,initial_velocity,reflection):
        vals=(mass,impedance,kappa,round_trip_time,initial_velocity,reflection)
        if not all(math.isfinite(x) for x in vals) or mass<=0 or impedance<=0 or kappa==0 or round_trip_time<=0 or initial_velocity<=0 or reflection not in (-1,1):
            raise ValueError('positive mass/impedance/time/speed, nonzero coupling and R=+1 or -1 required')
        self.mass=mass;self.Z=impedance;self.k=kappa
        self.T=round_trip_time;self.v0=initial_velocity;self.R=reflection
        self.D=impedance*kappa*kappa;self.gamma=self.D/mass
        self.A=math.exp(-self.gamma*self.T)

    @property
    def static_stiffness(self):
        """Field stiffness of the same finite path, not an added parallel spring."""
        return 2*self.D/self.T if self.R==1 else 0.

    @property
    def low_frequency_added_mass(self):
        return self.D*self.T/(6 if self.R==1 else 2)

    def laplace_load(self,s):
        """Linear path load N/V while coupled, with zero initial path state.

        Not a force to retain on the flap after unilateral contact releases.
        """
        s=complex(s)
        if not math.isfinite(s.real) or not math.isfinite(s.imag) or s.real<0:
            raise ValueError('finite Laplace frequency with nonnegative real part required')
        if s==0:
            if self.R==1:raise ValueError('closed path has K/s pole; use static_stiffness')
            return 0j
        delta=np.expm1(-s*self.T)
        denominator=-delta if self.R==1 else 2+delta
        numerator=2+delta if self.R==1 else -delta
        if denominator==0:raise ValueError('lossless path pole')
        return self.D*numerator/denominator

    @property
    def first_release_time(self):
        if self.R==-1:return self.T
        u=(1+self.A/2)/self.gamma
        return self.T+u if u<self.T else None

    @property
    def first_reversal_time(self):
        if self.R==-1:return None
        u=self.A/(2*self.gamma)
        return self.T+u if u<self.T else None

    def _closed_return(self,u):
        g=self.gamma;z=g*u;e=math.exp(-z)
        v=self.v0*e*(self.A-2*self.R*z)
        displacement=self.v0/g*(self.A*(-math.expm1(-z))
                     -2*self.R*(-math.expm1(-z)-z*e))
        x=self.v0/g*(1-self.A)+displacement
        N=self.D*self.v0*e*(self.A+2*self.R*(1-z))
        return x,v,N

    def state(self,time):
        if not math.isfinite(time) or not 0<=time<2*self.T:
            raise ValueError('exact first-return solution requires 0<=t<2*T')
        g=self.gamma
        if time<self.T:
            v=self.v0*math.exp(-g*time)
            x=self.v0/g*(-math.expm1(-g*time))
            return FirstReturnState(time,x,v,x,v,0.,self.D*v,0.,-self.Z*self.k*v,'contact')
        u=time-self.T;e=math.exp(-g*u)
        a=-self.R*self.Z*self.k*self.v0*e
        release=self.first_release_time
        if release is None or time<release:
            x,v,N=self._closed_return(u)
            return FirstReturnState(time,x,v,x,v,0.,N,a,a-self.Z*self.k*v,'contact')
        uc=release-self.T
        xc,vc,_=self._closed_return(uc)
        delta=time-release
        xf=xc+vc*delta
        vs=-2*self.R*self.v0*e
        if self.R==1:
            z=g*delta
            gap=2*self.v0*math.exp(-g*uc)/g*(z+math.expm1(-z))
        else:
            gap=2*self.v0/g*(-math.expm1(-g*u))-self.v0*self.A*u
        xs=xf+gap
        # N=0 fixes the free massless receiver velocity and b=-a; neither the
        # flap velocity nor the wave history is reset/deleted at release.
        return FirstReturnState(time,xf,vc,xs,vs,gap,0.,a,-a,'separated')

    def line_energy(self,time,order=48):
        """Independent Gauss quadrature of energy still in the finite path.

        Eline=int_{max(0,t-T)}^t b(s)^2/Z ds for |R|=1 and empty initial path.
        Quadrature is split at contact events; analytic motion is not stepped.
        """
        self.state(time)
        if int(order)!=order or order<2:raise ValueError('quadrature order >=2 required')
        lo=max(0.,time-self.T);hi=time
        if hi==lo:return 0.
        cuts=[lo,hi]
        for x in (self.T,self.first_release_time):
            if x is not None and lo<x<hi:cuts.append(x)
        cuts=sorted(cuts);nodes,weights=np.polynomial.legendre.leggauss(int(order))
        energy=0.
        for left,right in zip(cuts[:-1],cuts[1:]):
            mid=(left+right)/2;half=(right-left)/2
            energy+=half*sum(w*self.state(mid+half*x).outgoing**2/self.Z for x,w in zip(nodes,weights))
        return float(energy)

    def total_energy(self,time):
        s=self.state(time)
        return .5*self.mass*s.flap_velocity**2+self.line_energy(time)
