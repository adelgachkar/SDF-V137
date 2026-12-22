"""One certified continuous release handoff, including its unprojected wave trace.

Functional/atomic: returns a NEW analytic snapshot, never mutates the Gauss source.
Matrix exponentials are floating-point evaluations of a continuous linear model,
not interval arithmetic, substrate validation, or a complete return-event solver.
"""
from dataclasses import dataclass,field
from fractions import Fraction
import math
import numpy as np
from scipy.linalg import expm
from five_cavity_wave_network import _vector
from gauss_wave_transport import _duration
from quadratic_release_path import certify_quadratic_release_path,_ContinuousBranch,incoming_coefficients


def _real_array(value):
    if np.iscomplexobj(value):raise ValueError('finite real state-space data required')
    out=np.array(value,dtype=float,copy=True)
    if not np.all(np.isfinite(out)):raise ValueError('finite real state-space data required')
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class StateSpacePacket:
    """w(t)=row exp((t/duration)*K) initial; real signed normalized pressure."""
    duration: Fraction
    K: np.ndarray
    initial: np.ndarray
    row: np.ndarray
    energy: float=field(init=False)
    def __post_init__(self):
        if not math.isfinite(self.duration) or self.duration<=0:raise ValueError('positive finite duration required')
        K=_real_array(self.K);z=_real_array(self.initial);row=_real_array(self.row)
        if K.ndim!=2 or K.shape[0]!=K.shape[1] or K.shape[0]==0 or z.shape!=(len(K),) or row.shape!=z.shape:
            raise ValueError('square generator and matching real vectors required')
        duration=_duration(self.duration);n=len(K)
        block=np.block([[-K.T,np.outer(row,row)],[np.zeros_like(K),K]])
        lifted=expm(block);W=expm(K.T)@lifted[:n,n:];W=(W+W.T)/2
        energy=float(duration)*float(z@W@z)
        if not math.isfinite(energy) or energy<0:raise FloatingPointError('packet energy unresolved; no clipping or renormalization')
        if energy==0:
            jet=z
            for _ in range(n):
                if float(row@jet)!=0:raise FloatingPointError('nonzero packet energy underflow or cancellation')
                jet=K@jet
        for name,value in (('duration',duration),('K',K),('initial',z),('row',row),('energy',energy)):
            object.__setattr__(self,name,value)
    def value(self,time):
        if not math.isfinite(time) or not 0<=time<=self.duration:raise ValueError('time outside packet')
        out=float(self.row@expm(float(_duration(time)/self.duration)*self.K)@self.initial)
        if not math.isfinite(out):raise FloatingPointError('wave value not resolved')
        return out
    def prefix(self,duration):
        d=_duration(duration)
        if not 0<d<=self.duration:raise ValueError('positive packet prefix required')
        return StateSpacePacket(d,float(d/self.duration)*self.K,self.initial,self.row)
    def remainder(self,consumed):
        d=_duration(consumed)
        if not 0<d<self.duration:raise ValueError('proper positive prefix required')
        fraction=float(d/self.duration);remaining=self.duration-d
        return StateSpacePacket(remaining,float(remaining/self.duration)*self.K,
                                expm(fraction*self.K)@self.initial,self.row)
    @classmethod
    def from_quadratic(cls,packet):
        d,m,s,c=packet
        K=np.array([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.]])
        return cls(d,K,[1.,0.,0.],[m-s+c,2*s-6*c,6*c])


@dataclass(frozen=True)
class StateSpaceDelay:
    delay: Fraction
    right: tuple
    left: tuple
    def __post_init__(self):
        if not math.isfinite(self.delay) or self.delay<=0:raise ValueError('positive finite delay required')
        object.__setattr__(self,'delay',_duration(self.delay))
        for name in ('right','left'):
            queue=tuple(getattr(self,name))
            if not queue or any(not isinstance(p,StateSpacePacket) for p in queue):raise ValueError('nonempty state-space packet queues required')
            if not math.isclose(math.fsum(p.duration for p in queue),float(self.delay),rel_tol=32*np.finfo(float).eps,abs_tol=0.):
                raise ValueError('packet coverage differs from physical delay')
            object.__setattr__(self,name,queue)
    @property
    def energy(self):return math.fsum(p.energy for q in (self.right,self.left) for p in q)
    @property
    def front_limit(self):return min(self.delay,self.right[0].duration,self.left[0].duration)
    @property
    def coverage_residuals(self):
        return tuple(sum((p.duration for p in q),Fraction(0))-self.delay for q in (self.right,self.left))
    def arrivals_at(self,time):
        if not math.isfinite(time) or not 0<=time<=self.front_limit:raise ValueError('time beyond current wave front')
        return self.left[0].value(time),self.right[0].value(time)
    def shifted(self,duration,from_left,from_right):
        h=_duration(duration)
        if not 0<h<=self.front_limit or from_left.duration!=h or from_right.duration!=h:
            raise ValueError('causal equal-duration incoming/emitted prefixes required')
        def consume(queue,emission):
            first=queue[0];remaining=(() if h==first.duration else (first.remainder(h),))+queue[1:]
            return remaining+(emission,)
        return StateSpaceDelay(self.delay,consume(self.right,from_left),consume(self.left,from_right))
    @classmethod
    def from_quadratic(cls,line):
        return cls(line.delay,tuple(StateSpacePacket.from_quadratic(p) for p in line.right),
                   tuple(StateSpacePacket.from_quadratic(p) for p in line.left))


@dataclass(frozen=True)
class AnalyticCavitySnapshot:
    C: np.ndarray
    M: np.ndarray
    G: np.ndarray
    connections: tuple
    lines: tuple
    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    time: Fraction
    @property
    def cavity_energy(self):return .5*float(self.p@(self.C*self.p))
    @property
    def mechanical_energy(self):return .5*float(self.v@self.M@self.v)
    @property
    def wave_energy(self):return math.fsum(line.energy for line in self.lines)
    @property
    def stored_energy(self):return self.cavity_energy+self.mechanical_energy+self.wave_energy
    @property
    def front_limit(self):return min((line.front_limit for line in self.lines),default=math.inf)
    def arrivals_at(self,time):
        if not math.isfinite(time) or not 0<=time<=self.front_limit:raise ValueError('time beyond snapshot front')
        return np.asarray([w*math.sqrt(edge.impedance) for edge,line in zip(self.connections,self.lines) for w in line.arrivals_at(time)])
    def step(self,*args,**kwargs):
        raise NotImplementedError('implicit stepping disabled; use advance_analytic_branch with explicit geometry and fixed contacts')


@dataclass(frozen=True)
class LocalContinuousPath:
    horizon: Fraction
    generator: np.ndarray
    initial: np.ndarray
    Rinv: np.ndarray
    tangent: np.ndarray
    def evaluate(self,time):
        if not math.isfinite(time) or not 0<=time<=self.horizon:raise ValueError('time outside certified local path')
        z=expm(float(_duration(time)/self.horizon)*self.generator)@self.initial
        n=len(self.Rinv);x=self.Rinv@z[:n]
        return x[:5],self.tangent@x[5:],z[n+3:n+5],float(z[-1])


@dataclass(frozen=True)
class ContinuousHandoff:
    certificate: object
    state: AnalyticCavitySnapshot
    path: LocalContinuousPath
    incoming_energy: float
    outgoing_energy: float
    external_work: float
    conversion_energy_residual: float
    node_energy_residual: float
    field_energy_residual: float
    total_energy_residual: float
    held_gap_residual: np.ndarray
    held_speed_residual: np.ndarray


def handoff_certified_release(network,duration,normals,offsets,held_indices,releasing,
                               volume_sources=None,other_forces=None):
    """One causal handoff from quadratic input to an analytic state+wave snapshot.

    Revalidates the supplied boundary internally; cannot consume a stale external
    certificate. The old Gauss network is never stepped, projected or overwritten.
    Further fixed-branch evolution is a separate explicit operation:
    analytic_wave_continuation.advance_analytic_branch (no implicit events).
    """
    held_indices=tuple(held_indices)
    cert=certify_quadratic_release_path(network,duration,normals,offsets,held_indices,releasing,
                                      volume_sources,other_forces)
    J=np.asarray(normals,dtype=float);offsets=np.asarray(offsets,dtype=float);N=J/np.linalg.norm(J,axis=1)[:,None]
    u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
    f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
    incoming=incoming_coefficients(network);branch=_ContinuousBranch(network,N,cert.remaining,u,f,incoming)
    n=len(branch.D);h=float(cert.horizon);base=n+3
    # Dimensionless local time avoids a large 1/h nilpotent clock in packets.
    K=np.zeros((base,base));K[:n,:n]=h*branch.D
    K[:n,n:]=np.column_stack((h*branch.sources[0],h*h*branch.sources[1],h**3*branch.sources[2]))
    K[n+1,n]=1.;K[n+2,n+1]=2.
    z0=np.concatenate((branch.jets[0],[1.,0.,0.]))
    velocity=np.zeros((2,n));velocity[:,5:]=branch.T
    pressure=np.zeros((5,n));pressure[:,:5]=np.eye(5)
    pressure=pressure@branch.Rinv;velocity=velocity@branch.Rinv
    augmented=np.zeros((base+3,base+3));augmented[:base,:base]=K
    augmented[base:base+2,:n]=h*velocity
    workrow=np.concatenate((u,branch.T.T@f))@branch.Rinv
    augmented[-1,:n]=h*workrow
    initial=np.concatenate((z0,network.q,[0.]))
    path=LocalContinuousPath(cert.horizon,_real_array(augmented),_real_array(initial),
                             _real_array(branch.Rinv),_real_array(branch.T))
    p,v,q,work=path.evaluate(cert.horizon)
    if not all(np.all(np.isfinite(a)) for a in (p,v,q)) or not math.isfinite(work):raise FloatingPointError('local state unresolved')
    gaps=J@q+offsets;speeds=J@v
    other=tuple(i for i in range(len(J)) if i not in held_indices)
    if gaps[releasing]<=0 or speeds[releasing]<=0 or (other and np.any(gaps[list(other)]<=0)):
        raise FloatingPointError('positive endpoint not representable; no position or speed correction')
    loads=branch.Lp@p+branch.lf
    if not np.all(np.isfinite(loads)) or np.any(loads<=0):raise FloatingPointError('remaining endpoint loads unresolved')
    remaining=list(cert.remaining)
    gapscale=np.linalg.norm(J,axis=1)*(np.linalg.norm(q)+h*np.linalg.norm(v))+np.abs(offsets)
    speedscale=np.linalg.norm(J,axis=1)*np.linalg.norm(v)
    eps=4096*np.finfo(float).eps
    if (np.any(np.abs(gaps[remaining])>eps*np.maximum(gapscale[remaining],np.finfo(float).tiny)) or
        np.any(np.abs(speeds[remaining])>eps*np.maximum(speedscale[remaining],np.finfo(float).tiny))):
        raise FloatingPointError('held geometry roundoff unresolved; no projection')
    rows=np.zeros((len(network.Z),base));rows[:,:n]=network.P.T@pressure
    rows[:,n:]=-incoming.T*np.array([1.,h,h*h])[None,:]
    rows=rows/network.sqrtZ[:,None]
    emitted=[StateSpacePacket(cert.horizon,K,z0,row) for row in rows]
    oldlines=tuple(StateSpaceDelay.from_quadratic(line) for line in network.lines)
    consumed=math.fsum(packet.prefix(cert.horizon).energy for line in oldlines for packet in (line.left[0],line.right[0]))
    lines=tuple(line.shifted(cert.horizon,emitted[2*i],emitted[2*i+1]) for i,line in enumerate(oldlines))
    state=AnalyticCavitySnapshot(_real_array(network.C),_real_array(network.M),_real_array(network.G),
        tuple(network.connections),lines,_real_array(p),_real_array(v),_real_array(q),_duration(network.time)+cert.horizon)
    oldfield=math.fsum(line.energy for line in oldlines);outgoing=math.fsum(packet.energy for packet in emitted)
    converted=oldfield-network.wave_energy
    node_residual=state.cavity_energy+state.mechanical_energy-network.cavity_energy-network.mechanical_energy-consumed+outgoing-work
    field_residual=state.wave_energy-oldfield-outgoing+consumed
    total=state.stored_energy-network.stored_energy-work
    scale=abs(state.stored_energy)+abs(network.stored_energy)+abs(work)
    budget=4096*np.finfo(float).eps*max(scale,np.finfo(float).tiny)
    if any(not math.isfinite(r) or abs(r)>budget for r in (converted,node_residual,field_residual,total)):
        raise FloatingPointError('state/field energy ledger unresolved; no renormalization or state committed')
    return ContinuousHandoff(cert,state,path,consumed,outgoing,work,converted,node_residual,field_residual,total,
                              _real_array(gaps[remaining]),_real_array(speeds[remaining]))
