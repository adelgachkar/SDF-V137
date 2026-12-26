"""Causal fixed-branch continuation with unprojected state-space incoming waves.

One explicit branch per call; no collision, contact activation or release choice.
Sufficient whole-window signs use Taylor/Bernstein bounds, evaluated in floats,
NOT validated intervals. Dimension limits reject rather than truncate modes.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from fractions import Fraction
import math
import numpy as np
from scipy.linalg import expm
from five_cavity_wave_network import _vector
from gauss_wave_transport import _duration
from quadratic_wave_transport import QuadraticGaussNetwork
from quadratic_release_path import _ContinuousBranch,bernstein_lower
from certified_contact_arrival import ArrivalResolutionRequired
from continuous_wave_handoff import (StateSpacePacket,StateSpaceDelay,AnalyticCavitySnapshot,
                                     _real_array)


class RepresentationLimitRequired(RuntimeError):
    """The exact stored realization exceeds the caller's computational budget."""


def _frame(state):
    if not isinstance(state,AnalyticCavitySnapshot):raise ValueError('analytic snapshot required; lift quadratic histories explicitly')
    C=_vector(state.C,5,'compliances');p=_vector(state.p,5,'pressures')
    v=_vector(state.v,2,'velocities');q=_vector(state.q,2,'coordinates')
    M=_real_array(state.M);G=_real_array(state.G)
    if np.any(C<=0) or M.shape!=(2,2) or not np.array_equal(M,M.T) or G.shape!=(5,2):
        raise ValueError('positive compliances, symmetric 2x2 inertia and 5x2 coupling required')
    try:np.linalg.cholesky(M)
    except np.linalg.LinAlgError as error:raise ValueError('positive definite inertia required') from error
    if not math.isfinite(state.time) or state.time<0:raise ValueError('nonnegative finite clock required')
    if len(state.connections)!=len(state.lines):raise ValueError('one analytic delay per connection required')
    P=np.zeros((5,2*len(state.lines)));Z=[]
    for i,(edge,line) in enumerate(zip(state.connections,state.lines)):
        if not isinstance(line,StateSpaceDelay):raise ValueError('state-space delay queues required')
        if not all(isinstance(k,(int,np.integer)) and not isinstance(k,(bool,np.bool_)) and 0<=k<5 for k in (edge.left,edge.right)):
            raise ValueError('integer cavity endpoints required')
        if not math.isfinite(edge.impedance) or edge.impedance<=0:raise ValueError('positive finite impedance required')
        if not math.isfinite(edge.delay) or edge.delay<=0 or line.delay!=_duration(edge.delay):raise ValueError('physical connection/queue delays must agree')
        P[edge.left,2*i]=1.;P[edge.right,2*i+1]=1.;Z.extend((edge.impedance,edge.impedance))
    return SimpleNamespace(C=C,p=p,v=v,q=q,M=M,G=G,P=P,Z=np.asarray(Z),sqrtZ=np.sqrt(Z))


def lift_quadratic_snapshot(network):
    """Change representation only: no time advance or release/event permission."""
    if not isinstance(network,QuadraticGaussNetwork):raise ValueError('quadratic Gauss source required')
    state=AnalyticCavitySnapshot(*(_real_array(getattr(network,k)) for k in ('C','M','G')),
        tuple(network.connections),tuple(StateSpaceDelay.from_quadratic(line) for line in network.lines),
        *(_real_array(getattr(network,k)) for k in ('p','v','q')),_duration(network.time))
    _frame(state)
    before=network.stored_energy;after=state.stored_energy;scale=abs(after)+abs(before)
    if (not all(math.isfinite(v) for v in (before,after,scale)) or
        abs(after-before)>4096*np.finfo(float).eps*max(scale,np.finfo(float).tiny)):
        raise FloatingPointError('representation conversion energy unresolved; no normalization')
    return state


@dataclass(frozen=True)
class AnalyticBranchCertificate:
    horizon: Fraction
    held_indices: tuple
    open_indices: tuple
    gap_lower: np.ndarray
    load_lower: np.ndarray
    tail_bounds: np.ndarray
    taylor_order: int=6


@dataclass(frozen=True)
class AnalyticContinuation:
    state: AnalyticCavitySnapshot
    path: 'AnalyticContinuationPath'
    certificate: AnalyticBranchCertificate
    incoming_energy: float
    outgoing_energy: float
    external_work: float
    node_energy_residual: float
    field_energy_residual: float
    total_energy_residual: float
    generator_dimension: int
    distinct_input_generators: int
    held_gap_residual: np.ndarray
    held_speed_residual: np.ndarray


def _whole_window_lower(K,initial,rows):
    """Degree-6 Taylor polynomial minus an analytic uniform exponential tail.

    For scalar r*exp(theta*K)*z, bound the tail by exp(||K||inf)/7!
    times the smaller of ||r||_1||K^7*z||inf and ||r*K^7||_1||z||inf.
    Commutation gives both bounds; Bernstein bounds the polynomial on [0,1].
    Bounds have ordinary floating-point evaluation, not outward rounding.
    """
    if not len(rows):return np.empty(0),np.empty(0)
    jets=[initial]
    for _ in range(7):jets.append(K@jets[-1])
    if not np.all(np.isfinite(jets)):raise FloatingPointError('continuous sign jets unresolved')
    norm=float(np.linalg.norm(K,np.inf));jetnorm=float(np.linalg.norm(jets[7],np.inf))
    if not math.isfinite(norm) or norm>700:raise ArrivalResolutionRequired((), 'window sign bound unresolved, not an identified event')
    left=rows.copy()
    for _ in range(7):left=left@K
    factors=np.minimum(np.linalg.norm(rows,ord=1,axis=1)*jetnorm,
                       np.linalg.norm(left,ord=1,axis=1)*np.linalg.norm(initial,np.inf))
    tail=factors*math.exp(norm)/math.factorial(7)
    tail*=1+128*np.finfo(float).eps
    coefficients=np.array([rows@jets[k]/math.factorial(k) for k in range(7)]).T
    lower=np.array([bernstein_lower(c) for c in coefficients])-tail
    return lower,tail


def advance_analytic_branch(state,duration,normals,offsets,held_indices=(),
                            volume_sources=None,other_forces=None,*,max_generator_dimension=256):
    """Advance one supplied fixed branch, at most to the first input front.

    All unheld gaps must start strictly open and stay so by a sufficient bound;
    all supplied held contacts start exactly compatible and strictly compressive.
    Failure of a sign bound is NOT a located impact/release. No state projection,
    approximate model reduction, fitted phase, adaptive event choice, or mutation.
    max_generator_dimension includes coordinate/work integrators, not physics.
    """
    frame=_frame(state)
    if not math.isfinite(duration) or duration<=0:raise ValueError('positive finite duration required')
    if (not isinstance(max_generator_dimension,(int,np.integer)) or isinstance(max_generator_dimension,(bool,np.bool_)) or max_generator_dimension<1):
        raise ValueError('positive integer computational dimension limit required')
    J=_real_array(normals)
    if J.shape==(0,):J=J.reshape((0,2))
    if J.ndim!=2 or J.shape[1]!=2:raise ValueError('finite n-by-2 normals required')
    offsets=_vector(offsets,len(J),'offsets');scales=np.linalg.norm(J,axis=1)
    if np.any(scales==0) or not np.all(np.isfinite(scales)):raise ValueError('finite nonzero normals required')
    N=J/scales[:,None];held=tuple(held_indices)
    if len(held)>2 or len(set(held))!=len(held) or any(not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or not 0<=i<len(J) for i in held):
        raise ValueError('up to two distinct contact indices required')
    other=tuple(i for i in range(len(J)) if i not in held)
    gaps=J@frame.q+offsets;speeds=J@frame.v
    if not np.all(np.isfinite(gaps)) or not np.all(np.isfinite(speeds)):raise FloatingPointError('initial geometry unresolved')
    if held and (np.any(gaps[list(held)]!=0) or np.any(speeds[list(held)]!=0)):
        raise ArrivalResolutionRequired(held,'held state not exactly compatible; no projection')
    if other and np.any(gaps[list(other)]<=0):raise ArrivalResolutionRequired(other,'unheld gaps must start strictly open; no event chosen')
    u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
    f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
    branch=_ContinuousBranch(frame,N,held,u,f,np.zeros((3,len(frame.Z))))
    if np.any(branch.loads<=0):raise ArrivalResolutionRequired(held,'held compression must start strictly positive; no release chosen')
    horizon=min(_duration(duration),state.front_limit);h=float(horizon)
    if h<=0 or not math.isfinite(h):raise FloatingPointError('positive local window not representable')
    # Share only componentwise-identical input generators and initial states. No SVD,
    # pole removal, zero-amplitude heuristic, or approximate packet merging.
    groups=[];ports=[]
    for edge,line in zip(state.connections,state.lines):
        for packet in (line.left[0],line.right[0]):
            ratio=float(horizon/packet.duration)
            generator=ratio*packet.K
            if np.any((packet.K!=0)&(generator==0)):raise FloatingPointError('nonzero input generator underflow; no flattening')
            index=next((i for i,(K,z) in enumerate(groups) if np.array_equal(K,generator) and np.array_equal(z,packet.initial)),None)
            if index is None:index=len(groups);groups.append((generator,packet.initial))
            ports.append((index,math.sqrt(edge.impedance)*packet.row))
    n=len(branch.D);base=n+1+sum(len(K) for K,z in groups)
    if base+3>max_generator_dimension:raise RepresentationLimitRequired(f'exact generator needs {base+3} coordinates; limit {max_generator_dimension}; no truncation')
    K=np.zeros((base,base));K[:n,:n]=h*branch.D;K[:n,n]=h*branch.sources[0]
    initial=list(branch.jets[0])+[1.];sections=[];cursor=n+1
    for generator,z in groups:
        size=len(generator);section=slice(cursor,cursor+size);sections.append(section)
        K[section,section]=generator;initial.extend(z);cursor+=size
    arrivals=np.zeros((len(ports),base))
    for j,(i,row) in enumerate(ports):arrivals[j,sections[i]]=row
    force=np.zeros((n,len(ports)));force[:5]=2*frame.P/frame.Z[None,:]
    K[:n,:]+=h*(branch.Rinv.T@force)@arrivals
    initial=np.asarray(initial)
    pressure=np.zeros((5,n));pressure[:,:5]=np.eye(5);pressure=pressure@branch.Rinv
    velocity=np.zeros((2,n));velocity[:,5:]=branch.T;velocity=velocity@branch.Rinv
    augmented=np.zeros((base+3,base+3));augmented[:base,:base]=K
    augmented[base:base+2,:n]=h*velocity
    augmented[-1,:n]=h*(np.concatenate((u,branch.T.T@f))@branch.Rinv)
    start=np.concatenate((initial,frame.q,[0.]))
    # Geometry/load outputs include the same constant coordinate as all forcing.
    rows=[]
    for i in other:
        row=np.zeros(base+3);row[base:base+2]=N[i];row[n]=offsets[i]/scales[i];rows.append(row)
    for i in range(len(held)):
        row=np.zeros(base+3);row[:n]=branch.Lp[i]@pressure;row[n]=branch.lf[i];rows.append(row)
    rows=np.asarray(rows).reshape((-1,base+3));lower,tail=_whole_window_lower(augmented,start,rows)
    if not np.all(np.isfinite(lower)) or np.any(lower<=0):
        raise ArrivalResolutionRequired(other+held,'whole-window sign not certified; no impact or release located')
    cert=AnalyticBranchCertificate(horizon,held,other,_real_array(lower[:len(other)]),_real_array(lower[len(other):]),_real_array(tail))
    # Parent blocks have variable size: record their boundary explicitly;
    # never read them as the fixed three-clock layout of stage22.
    path=AnalyticContinuationPath(horizon,_real_array(augmented),_real_array(start),
                                 _real_array(branch.Rinv),_real_array(branch.T),base)
    p,v,q,work=path.evaluate(horizon)
    if not all(np.all(np.isfinite(a)) for a in (p,v,q)) or not math.isfinite(work):raise FloatingPointError('endpoint state unresolved')
    endpoint=J@q+offsets;normal_speed=J@v;loads=branch.Lp@p+branch.lf
    if not np.all(np.isfinite(endpoint)) or not np.all(np.isfinite(normal_speed)):raise FloatingPointError('endpoint geometry unresolved')
    if (other and np.any(endpoint[list(other)]<=0)) or np.any(loads<=0) or not np.all(np.isfinite(loads)):
        raise FloatingPointError('strict endpoint signs unresolved; no correction')
    eps=4096*np.finfo(float).eps
    gapscale=np.linalg.norm(J,axis=1)*(np.linalg.norm(q)+h*np.linalg.norm(v))+np.abs(offsets)
    speedscale=np.linalg.norm(J,axis=1)*np.linalg.norm(v)
    if (np.any(np.abs(endpoint[list(held)])>eps*np.maximum(gapscale[list(held)],np.finfo(float).tiny)) or
        np.any(np.abs(normal_speed[list(held)])>eps*np.maximum(speedscale[list(held)],np.finfo(float).tiny))):
        raise FloatingPointError('held geometry roundoff unresolved; no projection')
    outgoing=-arrivals.copy();outgoing[:,:n]+=frame.P.T@pressure
    emitted=[StateSpacePacket(horizon,K,initial,row/root) for row,root in zip(outgoing,frame.sqrtZ)]
    consumed=math.fsum(packet.prefix(horizon).energy for line in state.lines for packet in (line.left[0],line.right[0]))
    lines=tuple(line.shifted(horizon,emitted[2*i],emitted[2*i+1]) for i,line in enumerate(state.lines))
    new=AnalyticCavitySnapshot(*(_real_array(getattr(frame,k)) for k in ('C','M','G')),tuple(state.connections),lines,
        _real_array(p),_real_array(v),_real_array(q),_duration(state.time)+horizon)
    outenergy=math.fsum(packet.energy for packet in emitted)
    node=new.cavity_energy+new.mechanical_energy-state.cavity_energy-state.mechanical_energy-consumed+outenergy-work
    field=new.wave_energy-state.wave_energy-outenergy+consumed;total=new.stored_energy-state.stored_energy-work
    budget=eps*max(abs(new.stored_energy)+abs(state.stored_energy)+abs(work),np.finfo(float).tiny)
    if any(not math.isfinite(r) or abs(r)>budget for r in (node,field,total)):
        raise FloatingPointError('continuous state/field ledger unresolved; no normalization')
    return AnalyticContinuation(new,path,cert,consumed,outenergy,work,node,field,total,base,len(groups),
                                _real_array(endpoint[list(held)]),_real_array(normal_speed[list(held)]))


@dataclass(frozen=True)
class AnalyticContinuationPath:
    horizon: Fraction
    generator: np.ndarray
    initial: np.ndarray
    Rinv: np.ndarray
    tangent: np.ndarray
    node_and_input_dimension: int
    def evaluate(self,time):
        if not math.isfinite(time) or not 0<=time<=self.horizon:raise ValueError('time outside guarded analytic branch')
        z=expm(float(_duration(time)/self.horizon)*self.generator)@self.initial
        n=len(self.Rinv);base=self.node_and_input_dimension;x=self.Rinv@z[:n]
        return x[:5],self.tangent@x[5:],z[base:base+2],float(z[-1])
