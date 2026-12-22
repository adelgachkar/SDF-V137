"""Three-stage Gauss transport retaining quadratic real boundary-wave packets.

Shifted-Legendre packet coefficients store mean, slope AND curvature energy.
This changes numerical representation, not physical boundary laws or topology.
Port equality holds at the three nodes, not pointwise against cubic pressure.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np
from numpy.polynomial import Polynomial
from gauss_wave_transport import AffineDelay,GaussCavityNetwork,_duration
from returned_wave_convergence import AntisymmetricReturnReference,ReturnConvergenceResult


class QuadraticDelay(AffineDelay):
    """Packets are (duration,mean,linear,quadratic) in shifted Legendre basis."""
    def _profile(self,profile):
        if not len(profile):return deque([(self.delay,0.,0.,0.)])
        out=deque()
        for packet in profile:
            if len(packet)!=4:raise ValueError('duration and three real Legendre coefficients required')
            d,m,s,c=packet
            if any(np.iscomplexobj(x) for x in packet) or not all(math.isfinite(x) for x in packet) or d<=0:
                raise ValueError('positive durations and finite real coefficients required')
            out.append((_duration(d),float(m),float(s),float(c)))
        if not math.isclose(math.fsum(p[0] for p in out),self.delay,rel_tol=32*np.finfo(float).eps,abs_tol=0.):
            raise ValueError('profile must cover physical one-way delay')
        return out
    @staticmethod
    def value(coefficients,theta):
        m,s,c=coefficients
        return m+s*(2*theta-1)+c*(6*theta*theta-6*theta+1)
    @staticmethod
    def packet_energy(d,m,s,c):return float(d)*(m*m+s*s/3+c*c/5)
    @property
    def coverage_residuals(self):
        return tuple(sum((p[0] for p in q),_duration(0))-self.delay for q in (self.right,self.left))
    def arrivals_at(self,t):
        if not math.isfinite(t) or not 0<=t<=self.front_limit:raise ValueError('time beyond current incoming front')
        return tuple(self.value(p[1:],float(_duration(t)/p[0])) for p in (self.left[0],self.right[0]))
    def validate_step(self,h,left,right):
        if not math.isfinite(h) or not 0<h<=self.front_limit:raise ValueError('causal positive packet prefix required')
        if any(len(p)!=3 or any(np.iscomplexobj(x) for x in p) or not all(math.isfinite(x) for x in p) for p in (left,right)):
            raise ValueError('three real finite coefficients per emitted direction required')
        if not all(math.isfinite(self.packet_energy(h,*p)) for p in (left,right)):
            raise FloatingPointError('emitted energy is not finite')
    @staticmethod
    def _shift(q,h,coefficients):
        h=_duration(h);d,m,s,c=q.popleft()
        if d>h:
            r=float(h/d);v=float((d-h)/d)
            q.appendleft((d-h,m+r*s+c*r*(2*r-1),v*(s+3*r*c),c*v*v))
        a,b,c=map(float,coefficients)
        if q and b==c==0 and q[-1][2]==q[-1][3]==0 and q[-1][1]==a:
            old,_,_,_=q.pop();q.append((old+h,a,b,c))
        else:q.append((h,a,b,c))


@dataclass(frozen=True)
class QuadraticCavityConnection:
    left: int
    right: int
    impedance: float
    delay: float
    initial_right: tuple=()
    initial_left: tuple=()


def polynomial_minimum(coefficients):
    """Float extrema of the numerical polynomial, not an interval certificate."""
    p=Polynomial(coefficients);points=[0.,1.]
    for r in p.deriv().roots():
        if abs(r.imag)<=128*np.finfo(float).eps*max(1.,abs(r.real)) and 0<r.real<1:points.append(float(r.real))
    return min(float(p(t)) for t in points)


class QuadraticGaussNetwork(GaussCavityNetwork):
    nodes=np.array([.5-math.sqrt(15)/10,.5,.5+math.sqrt(15)/10])
    weights=np.array([5/18,4/9,5/18])
    tableau=np.array([[5/36,2/9-math.sqrt(15)/15,5/36-math.sqrt(15)/30],
                      [5/36+math.sqrt(15)/24,2/9,5/36-math.sqrt(15)/24],
                      [5/36+math.sqrt(15)/30,2/9+math.sqrt(15)/15,5/36]])
    delay_type=QuadraticDelay
    polynomial_minimum=staticmethod(polynomial_minimum)
    def _state_coefficients(self,x0,deriv,h):
        values=np.linalg.solve(np.vander(self.nodes,increasing=True),deriv)
        return np.vstack((x0,h*values/np.arange(1,4)[:,None]))
    def _outgoing_coefficients(self,outgoing):
        theta=self.nodes
        basis=np.column_stack((np.ones(3),2*theta-1,6*theta*theta-6*theta+1))
        return np.linalg.solve(basis,outgoing).T
    @classmethod
    def from_affine_network(cls,network):
        edges=[]
        for edge,line in zip(network.connections,network.lines):
            if type(line) is not AffineDelay:raise ValueError('snapshot conversion requires affine packet queues')
            def lift(queue):return tuple((d,a/2+b/2,(b-a)/2,0.) for d,a,b in queue)
            edges.append(QuadraticCavityConnection(edge.left,edge.right,edge.impedance,edge.delay,lift(line.right),lift(line.left)))
        out=cls(network.C,network.M,network.G,edges,network.max_step,network.p,network.v,network.q)
        out.time=_duration(network.time)
        return out
    @classmethod
    def from_constant_network(cls,network):
        return cls.from_affine_network(GaussCavityNetwork.from_constant_network(network))


def _scalar_numerator(pressure,incoming,linear,quadratic,gamma):
    # Stable expanded coefficients: no cancellation of particular solutions O(1/gamma^2).
    g=gamma;A=incoming;B=linear;D=quadratic;p=pressure
    return Polynomial([p,g*(2*A-p/2),g*B+g*g*p/10,
                       2*g*D/3+g*g*B/6+g**3*(A/30-p/120),
                       g*g*D/6+g**3*B/60,g**3*D/60])


def scalar_quadratic_gauss_prefix(pressure,incoming,linear,quadratic,gamma,h):
    if not all(math.isfinite(x) for x in (pressure,incoming,linear,quadratic,gamma,h)) or gamma<=0 or h<0:
        raise ValueError('finite scalar data, gamma>0 and h>=0 required')
    z=gamma*h;denominator=1+z/2+z*z/10+z*z*z/120
    return float(_scalar_numerator(pressure,incoming,linear,quadratic,gamma)(h)/denominator)


def scalar_quadratic_pressure_zeros(pressure,incoming,linear,quadratic,gamma,horizon):
    """Read-only roots of the scalar re-solved Gauss prefix, NOT valve events."""
    scalar_quadratic_gauss_prefix(pressure,incoming,linear,quadratic,gamma,horizon)
    roots=_scalar_numerator(pressure,incoming,linear,quadratic,gamma).roots()
    return tuple(sorted(float(r.real) for r in roots if abs(r.imag)<=128*np.finfo(float).eps*max(1.,abs(r.real)) and 0<r.real<=horizon))


def run_quadratic_return_benchmark(cells,returns=3,compliance=1.,impedance=1.,delay=.73,amplitude=.2):
    """Same exact initially-empty reference and fixed parameters as stage 19."""
    if not isinstance(cells,int) or cells<4 or cells&(cells-1):raise ValueError('power-of-two cells >=4 required')
    if not isinstance(returns,int) or returns<2:raise ValueError('at least two delay intervals required')
    if not math.isfinite(amplitude) or amplitude==0:raise ValueError('nonzero finite amplitude required')
    reference=AntisymmetricReturnReference(compliance,impedance,delay,amplitude,0.)
    target=reference.first_pressure_zero();tau=reference.delay;h=tau/cells
    p=np.zeros(5);p[0]=amplitude;p[4]=-amplitude
    network=QuadraticGaussNetwork(np.full(5,compliance),np.eye(2),np.zeros((5,2)),
        [QuadraticCavityConnection(0,4,impedance,delay)],float(h),p,[0.,0.],[.1,.2])
    E0=network.stored_energy;pe=ae=ee=sym=0.;marker=None;steps=0;end=returns*tau
    while network.time<end:
        exact=min(h,end-network.time,network.front_limit);span=float(exact)
        if marker is None:
            d,m,s,c=network.lines[0].left[0];root=math.sqrt(impedance)
            a0=root*(m-s+c);linear=root*(2*s-6*c)/float(d);quadratic=root*6*c/float(d)**2
            roots=scalar_quadratic_pressure_zeros(float(network.p[0]),a0,linear,quadratic,reference.gamma,span)
            if roots:marker=float(network.time)+roots[0]
        network.step(exact);steps+=1
        p,a,_,_=reference.values(network.time);arrived=network.arrivals_at(0.)
        pe=max(pe,abs(network.p[0]-p),abs(network.p[4]+p))
        ae=max(ae,abs(arrived[0]-a),abs(arrived[1]+a))
        ee=max(ee,abs(network.stored_energy-E0)/E0)
        sym=max(sym,abs(network.p[0]+network.p[4]))
    if marker is None:raise ArithmeticError('pressure diagnostic marker unresolved')
    error=abs(marker-target)
    return ReturnConvergenceResult(cells,steps,float(h),pe/abs(amplitude),ae/abs(amplitude),marker,error,
                                   error/float(tau),ee,sym/abs(amplitude),0.)
