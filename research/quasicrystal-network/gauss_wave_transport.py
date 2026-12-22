"""Two-stage Gauss node integration with explicitly affine real wave packets.

A numerical fixed-branch method, not a new boundary law or physical topology.
Outgoing trace is linearly represented through the two collocation values;
port matching is enforced there, NOT pointwise against the quadratic pressure
extension. Exact packet energy includes its slope. Global network order is not
claimed fourth order merely because the isolated node solver is fourth order.
Packet durations and the clock retain exact rational representations of supplied
binary times; node algebra stays floating point. No tiny packet is discarded to
make a rounded global clock advance. Serialized initial coverage is accepted only
within the stated floating-point input tolerance, never silently normalized.
"""
from collections import deque
from fractions import Fraction
from dataclasses import dataclass
import math
import numpy as np
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection,_vector
from cavity_network_contact import _roots
from certified_contact_arrival import ArrivalResolutionRequired


def _duration(value):
    return value if isinstance(value,Fraction) else Fraction(float(value))


class AffineDelay:
    def __init__(self,delay,initial_right=(),initial_left=()):
        if not math.isfinite(delay) or delay<=0:raise ValueError('positive physical delay required')
        self.delay=_duration(delay);self.right=self._profile(initial_right);self.left=self._profile(initial_left)
    def _profile(self,profile):
        if not len(profile):return deque([(self.delay,0.,0.)])
        out=deque()
        for d,a,b in profile:
            if np.iscomplexobj(a) or np.iscomplexobj(b) or not all(math.isfinite(x) for x in (d,a,b)) or d<=0:
                raise ValueError('positive durations and finite real endpoints required')
            out.append((_duration(d),float(a),float(b)))
        if not math.isclose(math.fsum(d for d,a,b in out),self.delay,rel_tol=32*np.finfo(float).eps,abs_tol=0.):
            raise ValueError('profile must cover physical one-way delay')
        return out
    @staticmethod
    def packet_energy(d,a,b):return d*((a/2+b/2)**2+(b-a)**2/12)
    @property
    def energy(self):return math.fsum(self.packet_energy(*p) for q in (self.right,self.left) for p in q)
    @property
    def coverage_residuals(self):
        return tuple(sum((d for d,a,b in q),Fraction(0))-self.delay for q in (self.right,self.left))
    @property
    def front_limit(self):return min(self.delay,self.right[0][0],self.left[0][0])
    def arrivals_at(self,t):
        if not math.isfinite(t) or not 0<=t<=self.front_limit:raise ValueError('time beyond current incoming front')
        return tuple(a+(b-a)*float(_duration(t)/d) for d,a,b in (self.left[0],self.right[0]))
    def validate_step(self,h,left,right):
        if not math.isfinite(h) or not 0<h<=self.front_limit:raise ValueError('causal positive packet prefix required')
        if any(len(p)!=2 or np.iscomplexobj(p) or not np.all(np.isfinite(p)) for p in (left,right)):
            raise ValueError('two real finite endpoints per emitted direction required')
        if not all(math.isfinite(self.packet_energy(h,*p)) for p in (left,right)):
            raise FloatingPointError('emitted energy is not finite')
    @staticmethod
    def _shift(q,h,endpoints):
        h=_duration(h);d,a,b=q.popleft()
        if d>h:q.appendleft((d-h,a+(b-a)*float(h/d),b))
        u,v=map(float,endpoints)
        if q and u==v and q[-1][1]==q[-1][2]==u:
            old,_,_=q.pop();q.append((old+h,u,v))
        else:q.append((h,u,v))
    def advance(self,h,left,right):
        self.validate_step(h,left,right)
        self._shift(self.right,h,left);self._shift(self.left,h,right)


@dataclass(frozen=True)
class AffineCavityConnection:
    left: int
    right: int
    impedance: float
    delay: float
    initial_right: tuple=()
    initial_left: tuple=()


@dataclass(frozen=True)
class GaussStep:
    duration: float
    stage_pressures: np.ndarray
    stage_velocities: np.ndarray
    stage_incoming: np.ndarray
    stage_outgoing: np.ndarray
    stage_reactions: np.ndarray
    external_work: float
    contact_work: float
    energy_before: float
    energy_after: float
    dense_gap_minima: np.ndarray
    dense_load_minima: np.ndarray


def _minimum(coefficients):
    c=np.pad(np.asarray(coefficients,dtype=float),(0,4-len(coefficients)))
    points=[0.,1.]+[s for s in _roots(3*c[3],2*c[2],c[1]) if 0<s<1]
    return min(float(np.polynomial.polynomial.polyval(s,c)) for s in points)


class GaussCavityNetwork(FiveCavityWaveNetwork):
    """Fixed contact branch; invalid dense geometry/load rejects atomically.

    This does not locate or cross an unresolved impact/release event. Contacts
    to retain must be supplied consistently; all gaps and held reactions are
    checked over the numerical polynomial extension, not just at the two nodes.
    """
    nodes=np.array([.5-math.sqrt(3)/6,.5+math.sqrt(3)/6])
    weights=np.array([.5,.5])
    tableau=np.array([[.25,.25-math.sqrt(3)/6],[.25+math.sqrt(3)/6,.25]])
    delay_type=AffineDelay
    polynomial_minimum=staticmethod(_minimum)
    def _state_coefficients(self,x0,deriv,h):
        d=self.nodes[1]-self.nodes[0]
        C1=h*(self.nodes[1]*deriv[0]-self.nodes[0]*deriv[1])/d
        C2=h*(deriv[1]-deriv[0])/(2*d)
        return np.stack((x0,C1,C2))
    def _outgoing_coefficients(self,outgoing):
        d=self.nodes[1]-self.nodes[0]
        begin=(self.nodes[1]*outgoing[0]-self.nodes[0]*outgoing[1])/d
        end=begin+(outgoing[1]-outgoing[0])/d
        return np.stack((begin,end),axis=1)
    def __init__(self,compliances,inertia,coupling,connections,max_step,pressures,velocities,coordinates):
        connections=tuple(connections)
        placeholders=[CavityConnection(c.left,c.right,c.impedance,1) for c in connections]
        super().__init__(compliances,inertia,coupling,placeholders,max_step,pressures,velocities,coordinates)
        self.connections=connections
        self.lines=[self.delay_type(c.delay,c.initial_right,c.initial_left) for c in connections]
        self.max_step=max_step;self.time=Fraction(0)
    @classmethod
    def from_constant_network(cls,network):
        edges=[]
        for c,line in zip(network.connections,network.lines):
            right=tuple((d,w,w) for d,w in line.right);left=tuple((d,w,w) for d,w in line.left)
            edges.append(AffineCavityConnection(c.left,c.right,c.impedance,c.delay,right,left))
        out=cls(network.C,network.M,network.G,edges,network.max_step,network.p,network.v,network.q)
        out.time=_duration(network.time)
        return out
    @property
    def front_limit(self):return min((line.front_limit for line in self.lines),default=math.inf)
    def arrivals_at(self,t):
        return np.asarray([w*math.sqrt(c.impedance) for c,line in zip(self.connections,self.lines) for w in line.arrivals_at(t)])
    def arrivals(self):
        raise ValueError('use arrivals_at(t); legacy midpoint/constant-input analyses do not apply to polynomial Gauss transport')
    def _commit_midpoint(self,*args,**kwargs):
        raise ValueError('use the Gauss step interface; midpoint commits are not compatible')
    def step(self,duration,normals=(),offsets=(),held_indices=(),volume_sources=None,other_forces=None,tolerance=1e-11):
        if not math.isfinite(duration) or duration<=0:raise ValueError('positive requested duration required')
        if not math.isfinite(tolerance) or tolerance<=0:raise ValueError('positive geometry resolution required')
        if np.iscomplexobj(normals):raise ValueError('real normals required')
        J=np.asarray(normals,dtype=float)
        if not J.size:J=np.empty((0,2))
        if J.ndim!=2 or J.shape[1]!=2 or not np.all(np.isfinite(J)):raise ValueError('finite n-by-2 normals required')
        c=_vector(offsets,len(J),'offsets');scale=np.linalg.norm(J,axis=1)
        if np.any(scale==0) or not np.all(np.isfinite(scale)):raise ValueError('nonzero finite normals required')
        held=tuple(held_indices)
        if len(held)>2 or len(set(held))!=len(held) or any(not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or i<0 or i>=len(J) for i in held):
            raise ValueError('up to two distinct independent held indices required')
        N=J/scale[:,None];g0=J@self.q+c
        if np.any(g0<0):raise ArrivalResolutionRequired(range(len(J)),'initial penetration')
        if held and (np.any(g0[list(held)]!=0) or np.any((J@self.v)[list(held)]!=0)):
            raise ArrivalResolutionRequired(held,'held boundary incompatible; no state projection allowed')
        u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
        f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
        h_exact=min(_duration(duration),_duration(self.max_step),self.front_limit)
        h=float(h_exact)
        if not math.isfinite(self.time+h_exact) or h<=0:raise FloatingPointError('clock cannot resolve positive step')
        if held:
            Nh=N[list(held)];_,s,V=np.linalg.svd(Nh,full_matrices=True)
            if np.sum(s>128*np.finfo(float).eps*max(1.,s[0]))!=len(held):raise ArrivalResolutionRequired(held,'dependent held normals')
            T=V[len(held):].T
        else:T=np.eye(2)
        k=T.shape[1];n=5+k;Q=np.zeros((7,n));Q[:5,:5]=np.eye(5);Q[5:,5:]=T
        E=Q.T@self.H@Q;W=(self.P/self.Z[None,:])@self.P.T;GT=self.G@T
        A=np.block([[-W,-GT],[GT.T,np.zeros((k,k))]])
        x0=np.concatenate((self.p,T.T@self.v))
        # A high-order polynomial extension must not hide an incompatible
        # INITIAL acceleration/jerk on a touching unheld constraint.
        free=[i for i in range(len(J)) if i not in held]
        if any(g0[i]==0 for i in free):
            Mt=T.T@self.M@T
            accel=T@np.linalg.solve(Mt,T.T@(self.G.T@self.p+f))
            pdot=(2*self.P@(self.arrivals_at(0.)/self.Z)-W@self.p-self.G@self.v+u)/self.C
            jerk=T@np.linalg.solve(Mt,GT.T@pdot)
            for i in free:
                if g0[i]!=0:continue
                w=float(N[i]@self.v);aa=float(N[i]@accel);jj=float(N[i]@jerk)
                if w<0 or (w==0 and aa<0) or (w==aa==0 and jj<=0):
                    raise ArrivalResolutionRequired((i,),'initial touching branch is incoming or higher-order unresolved')
        incoming=np.array([self.arrivals_at(h*t) for t in self.nodes])
        sources=np.array([Q.T@np.concatenate((2*self.P@(a/self.Z)+u,f)) for a in incoming])
        count=len(self.nodes)
        L=np.block([[(E if i==j else np.zeros_like(E))-h*self.tableau[i,j]*A for j in range(count)] for i in range(count)])
        deriv=np.linalg.solve(L,np.concatenate([A@x0+r for r in sources])).reshape((count,n))
        stages=x0+h*self.tableau@deriv;x1=x0+h*(self.weights@deriv)
        pressure=stages[:,:5];velocity=stages[:,5:]@T.T
        q1=self.q+h*(self.weights@velocity)
        # Integrate the collocation velocity for a kinematically consistent
        # coordinate polynomial. This is not an exact ODE path or event bridge.
        state_coeff=self._state_coefficients(x0,deriv,h)
        velocity_coeff=[self.v]+[T@row[5:] for row in state_coeff[1:]]
        gap_coeff=np.stack([g0]+[h*(J@v)/(i+1) for i,v in enumerate(velocity_coeff)],axis=1)
        gap_min=np.array([self.polynomial_minimum(row) for row in gap_coeff])
        free=[i for i in range(len(J)) if i not in held]
        if free and (np.any(gap_min[free]<0) or np.any((J@q1+c)[free]<0)):
            raise ArrivalResolutionRequired(free,'numerical dense path reaches an inadmissible gap')
        reactions=np.zeros((count,len(J)));load_min=np.empty(0)
        if held:
            if np.any(np.sum(np.abs(gap_coeff[list(held)]),axis=1)/scale[list(held)]>tolerance):
                raise ArrivalResolutionRequired(held,'held-coordinate roundoff is unresolved')
            K=Nh@np.linalg.solve(self.M,Nh.T)
            LP=-np.linalg.solve(K,Nh@np.linalg.solve(self.M,self.G.T))
            LF=-np.linalg.solve(K,Nh@np.linalg.solve(self.M,f))
            coeff=np.stack([LP@self.p+LF]+[LP@row[:5] for row in state_coeff[1:]],axis=1)
            load_min=np.array([self.polynomial_minimum(row) for row in coeff])
            if np.any(load_min<0):raise ArrivalResolutionRequired(held,'held load becomes tensile inside numerical step')
            reactions[:,list(held)]=(pressure@LP.T+LF)/scale[list(held)]
        outgoing=pressure@self.P-incoming
        traces=self._outgoing_coefficients(outgoing)
        before=self.stored_energy;external=h*float(self.weights@(pressure@u+velocity@f))
        work=h*float(self.weights@np.sum(reactions*(velocity@J.T),axis=1))
        node_after=.5*float(x1[:5]@(self.C*x1[:5]))+.5*float((T@x1[5:])@self.M@(T@x1[5:]))
        if not all(np.all(np.isfinite(a)) for a in (x1,q1,traces)) or not all(math.isfinite(a) for a in (before+external,node_after)):
            raise FloatingPointError('nonfinite proposal; no state committed')
        proposed=[]
        for j,(edge,line) in enumerate(zip(self.connections,self.lines)):
            root=math.sqrt(edge.impedance)
            left=tuple(traces[2*j]/root);right=tuple(traces[2*j+1]/root)
            line.validate_step(h_exact,left,right);proposed.append((left,right))
        for line,(left,right) in zip(self.lines,proposed):line.advance(h_exact,left,right)
        self.p=x1[:5].copy();self.v=T@x1[5:];self.q=q1;self.time+=h_exact
        return GaussStep(h,pressure,velocity,incoming,outgoing,reactions,external,work,before,self.stored_energy,gap_min,load_min)
