"""Analytic method-of-steps reference and untuned Gauss return-wave benchmark.

A two-cavity antisymmetric subcase embedded in the five-pressure network, not a
physical topology selection. Initial traveling fields are exactly constant, so
no changing sinusoidal-history projection contaminates the mesh comparison.
Pressure zero is a diagnostic marker, NOT Berry/internal phase or a valve event.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from numpy.polynomial import Polynomial
from gauss_wave_transport import GaussCavityNetwork,AffineCavityConnection,_duration


class AntisymmetricReturnReference:
    """C*p'=(2*a-p)/Z, a(t)=-b(t-tau), b=p-a; real exact initial fields."""
    def __init__(self,compliance=1.,impedance=1.,delay=.73,pressure=.2,incoming=0.):
        if not all(math.isfinite(x) for x in (compliance,impedance,delay,pressure,incoming)) or min(compliance,impedance,delay)<=0:
            raise ValueError('finite parameters and positive C,Z,tau required')
        self.C=compliance;self.Z=impedance;self.delay=_duration(delay);self.gamma=1/(compliance*impedance)
        self.pressure=pressure;self.incoming=incoming
        self.slabs=[(incoming,Polynomial([0.]),Polynomial([pressure-2*incoming]))]
    def _ensure(self,k):
        while len(self.slabs)<=k:
            A,P,Q=self.slabs[-1];p_end=2*A+math.exp(-self.gamma*float(self.delay))*Q(float(self.delay))
            newA=-A;newP=P-Q
            newQ=Polynomial([p_end-2*newA])+2*self.gamma*newP.integ()
            self.slabs.append((newA,newP,newQ))
    def values(self,time):
        if not math.isfinite(time) or time<0:raise ValueError('nonnegative finite time required')
        t=_duration(time);k=int(t//self.delay);s=float(t-k*self.delay);self._ensure(k)
        A,P,Q=self.slabs[k];e=math.exp(-self.gamma*s)
        a=float(A+e*P(s));p=float(2*A+e*Q(s))
        return p,a,p-a,self.gamma*(2*a-p)
    def first_pressure_zero(self):
        if self.incoming!=0 or self.pressure==0:raise ValueError('closed first-marker expression requires nonzero p0 and empty initial fields')
        local=math.exp(-self.gamma*float(self.delay))/(2*self.gamma)
        if not 0<local<float(self.delay):raise ValueError('first zero is not inside the first-return slab')
        return float(self.delay)+local


def scalar_gauss_prefix(pressure,incoming,slope,gamma,h):
    """Read-only scalar Gauss pressure for a linear incoming packet; no state reset."""
    if not all(math.isfinite(x) for x in (pressure,incoming,slope,gamma,h)) or gamma<=0 or h<0:
        raise ValueError('finite scalar data, gamma>0, h>=0 required')
    z=gamma*h;R=(1-z/2+z*z/12)/(1+z/2+z*z/12)
    particular=2*incoming-2*slope/gamma
    return particular+2*slope*h+(pressure-particular)*R


def scalar_gauss_pressure_zeros(pressure,incoming,slope,gamma,horizon):
    """All real positive prefix roots in one scalar slab, not a general event solver.

    Multiplication by the positive Padé denominator gives a cubic. No samples
    are used to claim general monotonicity and no pressure-zero state is installed.
    Roots are floating-point diagnostics, not validated time intervals.
    """
    scalar_gauss_prefix(pressure,incoming,slope,gamma,horizon)
    B=2*incoming-2*slope/gamma;L=2*slope
    coefficients=[pressure,L+gamma*(2*B-pressure)/2,
                  gamma*L/2+gamma*gamma*pressure/12,gamma*gamma*L/12]
    roots=Polynomial(coefficients).roots()
    return tuple(sorted(float(r.real) for r in roots if abs(r.imag)<=128*np.finfo(float).eps*max(1.,abs(r.real)) and 0<r.real<=horizon))


@dataclass(frozen=True)
class ReturnConvergenceResult:
    cells: int
    steps: int
    max_step: float
    pressure_error: float
    incoming_error: float
    marker_time: float
    marker_error: float
    relative_marker_error: float
    relative_energy_error: float
    antisymmetry_error: float
    initial_history_error: float


def run_return_benchmark(cells,returns=3,compliance=1.,impedance=1.,delay=.73,amplitude=.2):
    """Refine only the numerical mesh; C,Z,tau,amplitude and topology stay fixed.

    Errors are sampled at accepted endpoints, including right-sided incoming
    fronts. The marker uses all roots of a re-solved scalar Gauss prefix, avoiding
    an unrelated linear interpolation of pressure zeros. Exact reference is a
    separate exponential-polynomial recurrence, not a finer copy of this solver.
    """
    if not isinstance(cells,int) or cells<4 or cells&(cells-1):raise ValueError('power-of-two cells >=4 required for aligned binary-time benchmark')
    if not isinstance(returns,int) or returns<2:raise ValueError('at least two delay intervals required')
    if not math.isfinite(amplitude) or amplitude==0:raise ValueError('nonzero finite amplitude required')
    reference=AntisymmetricReturnReference(compliance,impedance,delay,amplitude,0.)
    marker_exact=reference.first_pressure_zero();tau=reference.delay;h=tau/cells
    edge=AffineCavityConnection(0,4,impedance,delay)
    pressure=np.zeros(5);pressure[0]=amplitude;pressure[4]=-amplitude
    network=GaussCavityNetwork(np.full(5,compliance),np.eye(2),np.zeros((5,2)),[edge],float(h),pressure,[0.,0.],[.1,.2])
    E0=network.stored_energy;pe=ae=ee=sym=0.;marker=None;steps=0;end=returns*tau
    while network.time<end:
        h_exact=min(h,end-network.time,network.front_limit);span=float(h_exact)
        if marker is None:
            d,a,b=network.lines[0].left[0]
            a0=a*math.sqrt(impedance);slope=(b-a)*math.sqrt(impedance)/float(d)
            roots=scalar_gauss_pressure_zeros(float(network.p[0]),a0,slope,reference.gamma,span)
            if roots:marker=float(network.time)+roots[0]
        network.step(h_exact);steps+=1
        p,a,_,_=reference.values(network.time)
        pe=max(pe,abs(network.p[0]-p),abs(network.p[4]+p))
        arrived=network.arrivals_at(0.)
        ae=max(ae,abs(arrived[0]-a),abs(arrived[1]+a))
        ee=max(ee,abs(network.stored_energy-E0)/E0)
        sym=max(sym,abs(network.p[0]+network.p[4]))
    if marker is None:raise ArithmeticError('first pressure diagnostic marker not resolved')
    error=abs(marker-marker_exact)
    return ReturnConvergenceResult(cells,steps,float(h),pe/abs(amplitude),ae/abs(amplitude),marker,error,
                                   error/float(tau),ee,sym/abs(amplitude),0.)


def observed_orders(results,field):
    values=[getattr(r,field) for r in results]
    return tuple(math.log(a/b,2) if a>0 and b>0 else math.nan for a,b in zip(values,values[1:]))
