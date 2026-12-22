"""First arrival OR load-zero boundary on a strictly loaded held-contact branch.

Tangent reduction retains all five pressures and their reciprocal coupling.
No impact receiver, constitutive coefficient or contact schedule is introduced.
Analytic sufficient bounds are floating-point evaluations, not validated interval
arithmetic. A load-zero bracket is a boundary of this branch, not a solved release
transition. Dependent normals and unresolved branches are rejected, never fitted.
"""
from dataclasses import dataclass
import copy
import math
import numpy as np
from five_cavity_wave_network import _vector
from certified_contact_arrival import ArrivalResolutionRequired


@dataclass(frozen=True)
class HeldEventBracket:
    status: str
    initial_time: float
    horizon: float
    local_lower: float
    local_upper: float
    possible_first: tuple
    committed_duration: float
    step_result: object
    near_reactions: np.ndarray
    near_gaps: np.ndarray
    near_normal_speeds: np.ndarray
    tangent_dimension: int
    derivative_upper: np.ndarray
    clearance_lower: np.ndarray
    root_evaluations: int


class HeldContactFamily:
    """Read-only midpoint family with independent, initially loaded contacts."""
    def __init__(self,network,J,c,held,u,f,tolerance):
        self.net=network;self.J=J;self.c=c;self.held=tuple(held)
        self.open=tuple(i for i in range(len(J)) if i not in held)
        scales=np.linalg.norm(J,axis=1);N=J/scales[:,None]
        Na=N[list(held)]
        _,sing,Vh=np.linalg.svd(Na,full_matrices=True)
        eps=128*np.finfo(float).eps
        if np.sum(sing>eps*max(1.,sing[0]))!=len(held):
            raise ArrivalResolutionRequired(held,'dependent held normals do not determine a unique load split')
        if np.max(np.abs((J@network.q+c)[list(held)]/scales[list(held)]))>tolerance:
            raise ArrivalResolutionRequired(held,'a proposed held constraint is open or penetrated')
        normal_speed=Na@network.v
        dot_scale=np.abs(Na)@np.abs(network.v)
        if not np.all(np.isfinite(dot_scale)) or np.any(np.abs(normal_speed)>eps*dot_scale):
            raise ArrivalResolutionRequired(held,'initial normal velocity is nonzero; no projection or impact law supplied')
        self.T=Vh[len(held):,:].T;self.k=self.T.shape[1]
        Q=np.zeros((7,5+self.k));Q[:5,:5]=np.eye(5);Q[5:,5:]=self.T
        self.E=Q.T@network.H@Q
        if np.max(np.linalg.eigvalsh((network.A+network.A.T)/2))>0:
            raise ArrivalResolutionRequired(held,'full generator is not dissipative')
        # Assemble the projected reciprocal blocks directly, avoiding roundoff
        # asymmetry from multiplying opposite skew blocks independently.
        W=(network.P/network.Z[None,:])@network.P.T;GT=network.G@self.T
        self.A=np.block([[-W,-GT],[GT.T,np.zeros((self.k,self.k))]])
        fullsource=np.concatenate((2*network.P@(network.arrivals()/network.Z)+u,f))
        self.source=Q.T@fullsource
        self.x0=np.concatenate((network.p,self.T.T@network.v));self.q0=network.q.copy()
        self.D=np.linalg.solve(self.E,self.A)
        self.y=np.linalg.solve(self.E,self.A@self.x0+self.source)
        # M is the supplied inertia, not a time-step Schur complement.
        K=Na@np.linalg.solve(network.M,Na.T)
        self.Lp=-np.linalg.solve(K,Na@np.linalg.solve(network.M,network.G.T))
        self.lf=-np.linalg.solve(K,Na@np.linalg.solve(network.M,f))
        self.load0=self.Lp@network.p+self.lf
        if np.any(self.load0<=0):
            raise ArrivalResolutionRequired(held,'held branch is not initially strictly compressive')
        B=np.linalg.cholesky(self.E).T;Bi=np.linalg.solve(B,np.eye(5+self.k))
        pad=1+64*np.finfo(float).eps
        self.Y=float(np.linalg.norm(B@self.y))*pad
        self.W=float(np.linalg.norm(B@self.D@self.y))*pad
        self.d=float(np.linalg.norm(B@self.D@Bi,2))*pad
        self.gap_rows=np.zeros((len(self.open),5+self.k))
        self.gap_rows[:,5:]=J[list(self.open)]@self.T
        self.load_rows=np.zeros((len(held),5+self.k));self.load_rows[:,:5]=self.Lp
        self.gap_dual=np.linalg.norm(self.gap_rows@Bi,axis=1)*pad
        self.load_dual=np.linalg.norm(self.load_rows@Bi,axis=1)*pad
        self.scales=scales;self.evaluations=0
        self.events=tuple(('arrival',i) for i in self.open)+tuple(('load_zero',i) for i in held)

    def state(self,h):
        self.evaluations+=1
        x=np.linalg.solve(self.E-h*self.A/2,(self.E+h*self.A/2)@self.x0+h*self.source)
        v=self.T@x[5:]
        q=self.q0+h*self.T@(self.x0[5:]+x[5:])/2
        return x,q,v

    def values(self,h):
        x,q,_=self.state(h)
        return np.concatenate(((self.J@q+self.c)[list(self.open)],self.Lp@x[:5]+self.lf))

    def bounds(self,h):
        g0=(self.J@self.q0+self.c)[list(self.open)]
        w0=self.J[list(self.open)]@self.net.v
        gap_upper=w0+self.gap_dual*self.Y*(h+h*h*self.d/4)
        gap_lower=np.minimum(g0,g0+h*w0-h*h*self.gap_dual*self.Y/2)
        slope=self.load_rows@self.y
        load_upper=slope+h*self.load_dual*self.W
        load_lower=np.minimum(self.load0,self.load0+h*slope-h*h*self.load_dual*self.W/2)
        return np.concatenate((gap_upper,load_upper)),np.concatenate((gap_lower,load_lower))


def approach_held_event(network,duration,normals,offsets,held_indices,
                        volume_sources=None,other_forces=None,time_rtol=1e-10,
                        time_atol=0.,geometry_tolerance=1e-11,max_iterations=100):
    """Commit only a certified prefix before arrival OR loss of held load.

    All unheld constraints must start resolved open. Held normals must be
    independent and loads strictly positive. Load-zero is not automatically
    release, nor does an arrival automatically seat or transfer impact energy.
    Trials preserve state, clock and occupied queues; only a safe prefix commits
    through the existing unilateral-contact and fractional-wave implementation.
    """
    if not math.isfinite(duration) or duration<=0:raise ValueError('positive horizon required')
    if not math.isfinite(time_rtol) or not 0<time_rtol<1 or not math.isfinite(time_atol) or time_atol<0:
        raise ValueError('valid numerical time tolerances required')
    if not math.isfinite(geometry_tolerance) or geometry_tolerance<=0:raise ValueError('positive geometry resolution required')
    if not isinstance(max_iterations,int) or max_iterations<1:raise ValueError('positive iteration cap required')
    if np.iscomplexobj(normals):raise ValueError('real normals required')
    J=np.asarray(normals,dtype=float)
    if J.ndim!=2 or J.shape[1]!=2 or not np.all(np.isfinite(J)):raise ValueError('finite n-by-2 normals required')
    c=_vector(offsets,len(J),'offsets');scales=np.linalg.norm(J,axis=1)
    if np.any(scales==0) or not np.all(np.isfinite(scales)):raise ValueError('nonzero finite normals required')
    held=tuple(held_indices)
    if not 1<=len(held)<=2 or len(set(held))!=len(held) or any(
        not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or i<0 or i>=len(J) for i in held):
        raise ValueError('one or two distinct existing contact indices required')
    other=[i for i in range(len(J)) if i not in held]
    if other and np.any(((J@network.q+c)/scales)[other]<=geometry_tolerance):
        raise ArrivalResolutionRequired(other,'all unheld constraints must initially be resolved open')
    u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
    f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
    h=min(duration,network.max_step,network.front_limit)
    if not math.isfinite(network.time+h) or network.time+h<=network.time:
        raise FloatingPointError('clock cannot resolve analysis window')
    family=HeldContactFamily(network,J,c,held,u,f,geometry_tolerance)
    upper,lower=family.bounds(h);decreasing=upper<0
    bad=np.flatnonzero(~(decreasing | (lower>0)))
    if len(bad):raise ArrivalResolutionRequired(bad,'arrival or held-load boundary cannot be excluded or uniquely bracketed')
    end=family.values(h);candidates=np.flatnonzero(decreasing & (end<=0))
    roots=[];tol=max(time_atol,time_rtol*h)
    for i in candidates:
        lo=0.;hi=h
        for _ in range(max_iterations):
            if hi-lo<=tol:break
            mid=(lo+hi)/2
            if mid<=lo or mid>=hi:raise ArithmeticError('time precision exhausted; no state committed')
            value=family.values(mid)[i]
            if not math.isfinite(value):raise FloatingPointError('nonfinite held-branch trial')
            if value>0:lo=mid
            else:hi=mid
        if hi-lo>tol:raise ArithmeticError('refinement exhausted; no state committed')
        roots.append((lo,hi,int(i)))
    start=network.time
    if roots:
        lo=min(a for a,b,i in roots);hi=min(b for a,b,i in roots)
        possible=tuple(family.events[i] for a,b,i in roots if a<=hi)
        padding=max(4*tol,2*geometry_tolerance*h,16*np.finfo(float).eps*h)
        commit=max(0.,lo-padding);status='bracketed'
    else:lo=hi=h;possible=();commit=h;status='clear'
    step=None
    if commit>0:
        # The finite-resolution complementarity solver must resolve the SAME
        # strictly loaded branch; a tolerated tiny free drift is not persistence.
        trial=copy.deepcopy(network)
        checked=trial.step(commit,J,c,volume_sources=u,other_forces=f,tolerance=geometry_tolerance)
        if set(checked.contact.active_basis)!=set(held) or np.any(checked.contact.reactions[list(held)]<=0):
            raise ArrivalResolutionRequired(held,'commit solver cannot resolve the certified held branch at this tolerance')
        step=network.step(commit,J,c,volume_sources=u,other_forces=f,tolerance=geometry_tolerance)
    loads=np.zeros(len(J));loads[list(held)]=(family.Lp@network.p+family.lf)/scales[list(held)]
    return HeldEventBracket(status,start,h,lo,hi,possible,commit,step,loads,
        J@network.q+c,J@network.v,family.k,upper,lower,family.evaluations)
