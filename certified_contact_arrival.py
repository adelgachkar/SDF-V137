"""Sufficient-bound first-arrival brackets for an initially open free branch.

Each root evaluation re-solves a midpoint prefix from the SAME initial state.
Analytic energy-norm bounds establish monotonicity or exclusion; if they are
inconclusive, no state is changed. Bounds are evaluated in floating point, NOT
validated interval arithmetic. Results concern the numerical prefix family,
not exact continuous substrate motion, grazing/turning branches or impact laws.
"""
from dataclasses import dataclass
import math
import numpy as np
from five_cavity_wave_network import _vector


class ArrivalResolutionRequired(ValueError):
    def __init__(self,indices,reason):
        self.indices=tuple(int(i) for i in indices)
        super().__init__(reason+'; no state or transport committed')


@dataclass(frozen=True)
class ArrivalBracket:
    status: str
    initial_time: float
    horizon: float
    local_lower: float
    local_upper: float
    possible_first: tuple
    committed_duration: float
    step_result: object
    near_gaps: np.ndarray
    near_normal_speeds: np.ndarray
    derivative_upper: np.ndarray
    clearance_lower: np.ndarray
    root_evaluations: int


class _PrefixFamily:
    def __init__(self,network,u,f,J,c):
        self.net=network;self.J=J;self.c=c
        self.x0=np.concatenate((network.p,network.v));self.q0=network.q.copy()
        self.source=np.concatenate((2*network.P@(network.arrivals()/network.Z)+u,f))
        self.D=np.linalg.solve(network.H,network.A)
        self.y0=np.linalg.solve(network.H,network.A@self.x0+self.source)
        T=np.linalg.cholesky(network.H).T
        Ti=np.linalg.solve(T,np.eye(7))
        # Small roundoff margin is not a physical parameter or an interval proof.
        pad=1+64*np.finfo(float).eps
        self.Y=float(np.linalg.norm(T@self.y0))*pad
        self.Dnorm=float(np.linalg.norm(T@self.D@Ti,2))*pad
        j=np.zeros((len(J),7));j[:,5:]=J
        self.dual=np.linalg.norm(j@Ti,axis=1)*pad
        self.evaluations=0

    def state(self,h):
        self.evaluations+=1
        if h==0:return self.x0.copy(),self.q0.copy()
        n=self.net
        x=np.linalg.solve(n.H-h*n.A/2,(n.H+h*n.A/2)@self.x0+h*self.source)
        q=self.q0+h*(self.x0[5:]+x[5:])/2
        return x,q

    def gaps(self,h):return self.J@self.state(h)[1]+self.c


def approach_first_arrival(network,duration,normals,offsets,volume_sources=None,
                           other_forces=None,time_rtol=1e-10,time_atol=0.,
                           geometry_tolerance=1e-11,max_iterations=100):
    """Analyze ONE causal window, then commit only an excluded-contact prefix.

    All supplied gaps must initially be open beyond geometric solver resolution.
    Initially held contacts, uncertified turning/grazing possibilities and failed
    refinement are rejected atomically. Possible simultaneous arrivals retain
    overlapping brackets, not an imposed valve order. No velocity projection,
    restitution or impact jump is applied. Clear means clear only to `horizon`.
    """
    if not math.isfinite(duration) or duration<=0:raise ValueError('positive horizon required')
    if not math.isfinite(time_rtol) or not 0<time_rtol<1 or not math.isfinite(time_atol) or time_atol<0:
        raise ValueError('relative time tolerance in (0,1) and nonnegative absolute tolerance required')
    if not math.isfinite(geometry_tolerance) or geometry_tolerance<=0:
        raise ValueError('positive numerical geometry resolution required')
    if not isinstance(max_iterations,int) or max_iterations<1:raise ValueError('positive iteration limit required')
    if np.iscomplexobj(normals):raise ValueError('real normals required')
    J=np.asarray(normals,dtype=float)
    if J.size==0:J=np.empty((0,2))
    if J.ndim!=2 or J.shape[1]!=2 or not np.all(np.isfinite(J)):raise ValueError('finite n-by-2 normals required')
    c=_vector(offsets,len(J),'offsets');scales=np.linalg.norm(J,axis=1)
    if np.any(scales==0) or not np.all(np.isfinite(scales)):raise ValueError('nonzero finite normal lengths required')
    g0=J@network.q+c
    unresolved=np.flatnonzero(g0/scales<=geometry_tolerance)
    if len(unresolved):raise ArrivalResolutionRequired(unresolved,'initial gaps are not on a resolved open free branch')
    u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
    f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
    h=min(duration,network.max_step,network.front_limit)
    if not math.isfinite(network.time+h) or network.time+h<=network.time:
        raise FloatingPointError('clock cannot resolve the analysis window')
    # A+A.T must be negative semidefinite for the energy-resolvent certificate.
    if np.max(np.linalg.eigvalsh((network.A+network.A.T)/2))>0:
        raise ArrivalResolutionRequired(range(len(J)),'supplied generator is not dissipative in its energy metric')
    family=_PrefixFamily(network,u,f,J,c)
    rates=J@network.v;LY=family.dual*family.Y
    upper=rates+LY*(h+h*h*family.Dnorm/4)
    lower=np.minimum(g0,g0+h*rates-h*h*LY/2)
    monotone=upper<0
    excluded=lower>0
    bad=np.flatnonzero(~(monotone|excluded))
    if len(bad):raise ArrivalResolutionRequired(bad,'neither decreasing arrival nor exclusion is certified')
    endpoint=family.gaps(h)
    candidates=np.flatnonzero(monotone & (endpoint<=0))
    brackets=[];time_tol=max(time_atol,time_rtol*h)
    for i in candidates:
        lo=0.;hi=h
        for _ in range(max_iterations):
            if hi-lo<=time_tol:break
            mid=(lo+hi)/2
            if mid<=lo or mid>=hi:raise ArithmeticError('root bracket below floating-point resolution; no state committed')
            value=family.gaps(mid)[i]
            if not math.isfinite(value):raise FloatingPointError('nonfinite prefix trial')
            if value>0:lo=mid
            else:hi=mid
        if hi-lo>time_tol:raise ArithmeticError('arrival refinement exhausted; no state committed')
        brackets.append((lo,hi,int(i)))
    start=network.time
    if brackets:
        lo=min(t[0] for t in brackets);hi=min(t[1] for t in brackets)
        possible=tuple(i for l,r,i in brackets if l<=hi)
        # Stay on the safe side also of the stage-13 endpoint/root roundoff guard.
        padding=max(4*time_tol,2*geometry_tolerance*h,16*np.finfo(float).eps*h)
        commit_h=max(0.,lo-padding);status='bracketed'
    else:
        lo=hi=h;possible=();commit_h=h;status='clear'
    result=None
    if commit_h>0:
        result=network.step(commit_h,J,c,volume_sources=u,other_forces=f,tolerance=geometry_tolerance)
        if result.duration!=commit_h:raise AssertionError('causal cap changed during a read-only arrival trial')
    return ArrivalBracket(status,start,h,lo,hi,possible,commit_h,result,
                          J@network.q+c,J@network.v,upper,lower,family.evaluations)
