"""Sustained unilateral contact and noncommitting event guards for stage 12.

Affine local clearances g=J*q+c>=0 must come from admissible geometry. This is
NOT an impact law: a closing arrival raises ContactEventRequired, preserving all
states/queues. Events refer to the midpoint scheme's quadratic dense path, not
an exact continuous physical trajectory. Normals are normalized internally only
for numerical resolution; returned reactions are conjugate to the supplied g.
"""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np
from five_cavity_wave_network import _vector,NetworkStep


class ContactEventRequired(ValueError):
    def __init__(self,fraction,dt,index,coordinate,velocity,kind):
        self.fraction=float(fraction);self.time=float(fraction*dt)
        self.index=int(index);self.coordinate=coordinate.copy();self.velocity=velocity.copy()
        self.kind=kind
        super().__init__(f'{kind} event on constraint {index} at trial fraction {fraction}; no state or wave queue committed')


@dataclass(frozen=True)
class ContactNetworkStep:
    network_step: NetworkStep
    reactions: np.ndarray
    gaps_before: np.ndarray
    gaps_after: np.ndarray
    active_basis: tuple
    contact_work: float


def _roots(A,B,C):
    if A==0:return [] if B==0 else [-C/B]
    discriminant=B*B-4*A*C
    if discriminant<0:return []
    root=math.sqrt(discriminant)
    q=-.5*(B+math.copysign(root,B))
    if q==0:return [0.]
    return sorted((q/A,C/q))


def contact_network_step(network,normals,offsets,volume_sources=None,other_forces=None,tolerance=1e-11):
    """One fixed-geometry midpoint step with only nonnegative contact reactions.

    Sustained candidates begin touching with zero normal velocity (to numerical
    resolution). Separating contacts cannot pull. Open gaps get no reaction.
    Entering an affine constraint anywhere on the quadratic dense path raises
    BEFORE any mutation, even when both endpoint gaps would have been positive.
    tolerance is numerical resolution in normalized local coordinates, never a
    physical contact thickness, restitution, compliance, or valve timing rule.
    """
    if not math.isfinite(tolerance) or tolerance<=0:raise ValueError('positive numerical tolerance required')
    if np.iscomplexobj(normals):raise ValueError('real geometric normals required')
    J=np.asarray(normals,dtype=float)
    if J.size==0:J=np.empty((0,2))
    if J.ndim!=2 or J.shape[1]!=2 or not np.all(np.isfinite(J)):
        raise ValueError('finite n-by-2 geometric normals required')
    c=_vector(offsets,len(J),'offsets');scales=np.linalg.norm(J,axis=1)
    if np.any(scales==0):raise ValueError('nonzero geometric normals required')
    N=J/scales[:,None];d=c/scales
    gaps_before=J@network.q+c
    g0=N@network.q+d;vn0=N@network.v;h=network.dt;tol=tolerance
    if np.any(g0 < -tol):raise ValueError('initial geometry already penetrates a constraint')
    touching=np.flatnonzero(g0<=tol)
    for i in touching:
        if vn0[i]<-tol:
            raise ContactEventRequired(0.,h,i,network.q,network.v,'impact')
    eligible=tuple(i for i in touching if abs(vn0[i])<=tol)
    u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
    f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
    a=network.arrivals();x0=np.concatenate((network.p,network.v))
    L=network.H-h*network.A/2
    rhs=(network.H+h*network.A/2)@x0+h*np.concatenate((2*network.P@(a/network.Z)+u,f))
    free=np.linalg.solve(L,rhs)
    E=np.zeros((7,len(J)));E[5:,:]=N.T
    response=h*np.linalg.solve(L,E)
    W=N@response[5:,:]/2
    wfree=N@(network.v+free[5:])/2
    chosen=None
    # Two mechanical DOFs need at most two independent normal generators.
    # Dependent contact samples are permitted, but their force split is not unique.
    for count in range(min(2,len(eligible))+1):
        for basis in combinations(eligible,count):
            lam=np.zeros(len(J))
            if basis:
                ids=list(basis)
                if np.linalg.matrix_rank(N[ids],tol=tol)!=count:continue
                try:lam[ids]=np.linalg.solve(W[np.ix_(ids,ids)],-wfree[ids])
                except np.linalg.LinAlgError:continue
            if np.any(lam<0):continue
            x1=free+response@lam
            mid_normal=N@(network.v+x1[5:])/2
            if eligible and np.any(mid_normal[list(eligible)] < -tol):continue
            if basis and np.max(np.abs(mid_normal[list(basis)]))>tol:continue
            chosen=(x1,lam,basis);break
        if chosen is not None:break
    if chosen is None:raise ArithmeticError('contact complementarity unresolved at supplied numerical resolution')
    x1,lam,basis=chosen
    # Dense output: v(theta)=v0+theta*(v1-v0), q(theta)=q0+h*theta*v0+
    # h*theta^2*(v1-v0)/2. Check all roots, not only the step endpoints.
    candidates=[]
    for i in range(len(J)):
        A=.5*h*float(N[i]@(x1[5:]-network.v));B=h*vn0[i];C=g0[i]
        # A sustained constraint identically zero to solver resolution is not
        # a new grazing event manufactured by roundoff in a tiny polynomial.
        if i in eligible and abs(A)+abs(B)+abs(C)<=tol:continue
        for theta in _roots(A,B,C):
            if theta<=tol or theta>1+tol:continue
            theta=min(theta,1.)
            speed=(B+2*A*theta)/h
            if speed<=tol:candidates.append((theta,i,speed))
    if candidates:
        theta,i,speed=min(candidates)
        velocity=network.v+theta*(x1[5:]-network.v)
        coordinate=network.q+h*theta*network.v+h*theta**2*(x1[5:]-network.v)/2
        raise ContactEventRequired(theta,h,i,coordinate,velocity,'impact' if speed < -tol else 'grazing')
    v_mid=(network.v+x1[5:])/2
    q1=network.q+h*v_mid
    if np.any(N@q1+d < -tol):raise ArithmeticError('unresolved penetration; no state committed')
    contact_work=h*float(lam@(N@v_mid))
    result=network._commit_midpoint(x1,a,u,f)
    return ContactNetworkStep(result,lam/scales,gaps_before,
                              J@network.q+c,tuple(basis),contact_work)
