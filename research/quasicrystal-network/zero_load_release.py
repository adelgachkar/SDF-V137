"""Conditional smooth release from a supplied compatible zero-load boundary.

Not a bridge that projects a stage-16 near-side bracket onto a contact surface.
A finite-horizon energy-norm certificate covers cubic continuous opening and a
separate midpoint prefix. Bounds use floating point, not validated intervals.
No impulse, restitution, material stiffness or contact schedule is selected.
"""
from dataclasses import dataclass
import copy
import math
import numpy as np
from five_cavity_wave_network import _vector
from certified_contact_arrival import ArrivalResolutionRequired


class _Branch:
    def __init__(self,n,N,held,u,f):
        self.held=tuple(held)
        if held:
            Na=N[list(held)]
            _,s,V=np.linalg.svd(Na,full_matrices=True)
            if np.sum(s>128*np.finfo(float).eps*max(1.,s[0]))!=len(held):
                raise ArrivalResolutionRequired(held,'dependent initial contact normals')
            self.T=V[len(held):].T
        else:self.T=np.eye(2)
        k=self.T.shape[1];Q=np.zeros((7,5+k));Q[:5,:5]=np.eye(5);Q[5:,5:]=self.T
        self.E=Q.T@n.H@Q
        W=(n.P/n.Z[None,:])@n.P.T;GT=n.G@self.T
        self.A=np.block([[-W,-GT],[GT.T,np.zeros((k,k))]])
        self.x0=np.concatenate((n.p,self.T.T@n.v))
        r=Q.T@np.concatenate((2*n.P@(n.arrivals()/n.Z)+u,f))
        self.D=np.linalg.solve(self.E,self.A)
        self.y=np.linalg.solve(self.E,self.A@self.x0+r)
        B=np.linalg.cholesky(self.E).T;self.Bi=np.linalg.solve(B,np.eye(5+k))
        pad=1+64*np.finfo(float).eps
        self.Y=float(np.linalg.norm(B@self.y))*pad
        self.Y2=float(np.linalg.norm(B@self.D@self.D@self.y))*pad
        self.Lp=np.empty((0,5));self.lf=np.empty(0)
        if held:
            K=Na@np.linalg.solve(n.M,Na.T)
            self.Lp=-np.linalg.solve(K,Na@np.linalg.solve(n.M,n.G.T))
            self.lf=-np.linalg.solve(K,Na@np.linalg.solve(n.M,f))
        self.loads=self.Lp@n.p+self.lf

    def row(self,j):
        out=np.zeros(len(self.y));out[5:]=j@self.T
        return out

    def dual(self,rows):
        return np.linalg.norm(rows@self.Bi,axis=-1)*(1+64*np.finfo(float).eps)


@dataclass(frozen=True)
class ReleaseCertificate:
    horizon: float
    released: int
    remaining: tuple
    held_load_rate: float
    effective_mobility: float
    normal_jerk: float
    identity_residual: float
    fourth_derivative_bound: float
    continuous_gap_lower: float
    continuous_speed_lower: float
    midpoint_gap_lower: float
    remaining_load_lower: np.ndarray
    other_gap_lower: np.ndarray


@dataclass(frozen=True)
class ReleasedStep:
    certificate: ReleaseCertificate
    accepted_step: object


def certify_zero_load_release(network,duration,normals,offsets,held_indices,releasing,
                              volume_sources=None,other_forces=None,geometry_tolerance=1e-11):
    """Read-only sufficient certificate; exact represented boundary required.

    g=0, J*v=0 and released load=0 are compatibility hypotheses, not tolerances
    used to invent an event state. A positive near-side stage-16 load is rejected.
    One contact releases; remaining independent contacts must stay compressive.
    No simultaneous zero-load branch or unresolved higher-order onset is chosen.
    """
    if not math.isfinite(duration) or duration<=0:raise ValueError('positive horizon required')
    if not math.isfinite(geometry_tolerance) or geometry_tolerance<=0:raise ValueError('positive geometry resolution required')
    if np.iscomplexobj(normals):raise ValueError('real normals required')
    J=np.asarray(normals,dtype=float)
    if J.ndim!=2 or J.shape[1]!=2 or not np.all(np.isfinite(J)):raise ValueError('finite n-by-2 normals required')
    c=_vector(offsets,len(J),'offsets');scales=np.linalg.norm(J,axis=1)
    if np.any(scales==0) or not np.all(np.isfinite(scales)):raise ValueError('nonzero finite normals required')
    held=tuple(held_indices)
    if not 1<=len(held)<=2 or len(set(held))!=len(held) or any(
        not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or i<0 or i>=len(J) for i in held):
        raise ValueError('one or two distinct held indices required')
    if not isinstance(releasing,(int,np.integer)) or isinstance(releasing,(bool,np.bool_)) or releasing not in held:
        raise ValueError('one initially held index must be proposed for release')
    gaps=J@network.q+c
    if np.any(gaps[list(held)]!=0.) or np.any((J@network.v)[list(held)]!=0.):
        raise ArrivalResolutionRequired(held,'compatible zero-gap zero-normal-speed boundary not supplied; no projection allowed')
    other=tuple(i for i in range(len(J)) if i not in held)
    if other and np.any((gaps/scales)[list(other)]<=geometry_tolerance):
        raise ArrivalResolutionRequired(other,'other constraints are not resolved open')
    u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
    f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
    h=min(duration,network.max_step,network.front_limit)
    if not math.isfinite(network.time+h) or network.time+h<=network.time:raise FloatingPointError('clock cannot resolve release window')
    if np.max(np.linalg.eigvalsh((network.A+network.A.T)/2))>0:
        raise ArrivalResolutionRequired(held,'generator is not dissipative')
    N=J/scales[:,None];initial=_Branch(network,N,held,u,f)
    pos=held.index(releasing);remaining=tuple(i for i in held if i!=releasing)
    if initial.loads[pos]!=0.:
        raise ArrivalResolutionRequired((releasing,),'released load is not zero; a near-side state is not a boundary state')
    if any(initial.loads[k]<=0 for k,i in enumerate(held) if i!=releasing):
        raise ArrivalResolutionRequired(remaining,'remaining initial loads are not strictly positive')
    branch=_Branch(network,N,remaining,u,f)
    row=branch.row(N[releasing]);a0=float(row@branch.y)
    if float(row@branch.x0)!=0. or a0!=0.:
        raise ArrivalResolutionRequired((releasing,),'normal speed or acceleration not resolved exactly zero at supplied boundary')
    pdot=(network.A[:5,:]@np.concatenate((network.p,network.v))+
          2*network.P@(network.arrivals()/network.Z)+u)/network.C
    rate=float(initial.Lp[pos]@pdot)
    mobility=np.linalg.solve(network.M,np.eye(2))
    if remaining:
        Nb=N[list(remaining)];response=np.linalg.solve(network.M,Nb.T)
        mobility=mobility-response@np.linalg.solve(Nb@response,Nb@mobility)
    mu=float(N[releasing]@mobility@N[releasing])
    jerk=float(row@branch.D@branch.y)
    if rate>=0 or jerk<=0 or mu<=0:
        raise ArrivalResolutionRequired((releasing,),'decreasing held load and cubic opening are not established')
    remainder=float(branch.dual(row))*branch.Y2
    if jerk-h*remainder/2<=0:
        raise ArrivalResolutionRequired((releasing,),'window too large for sufficient opening bound')
    load_rows=np.zeros((len(remaining),len(branch.y)));load_rows[:,:5]=branch.Lp
    load_lower=branch.loads-h*branch.dual(load_rows)*branch.Y
    if np.any(load_lower<=0):raise ArrivalResolutionRequired(remaining,'remaining contacts not certified compressive')
    open_rows=np.asarray([branch.row(J[i]) for i in other]).reshape((len(other),len(branch.y)))
    w0=(J@network.v)[list(other)]
    gap_lower=np.minimum(gaps[list(other)],gaps[list(other)]+h*w0-h*h*branch.dual(open_rows)*branch.Y/2)
    if np.any(gap_lower<=0):raise ArrivalResolutionRequired(other,'another contact cannot be excluded during release')
    cg=h**3*(jerk/6-h*remainder/24);cv=h*h*(jerk/2-h*remainder/6)
    mg=h**3*(jerk/4-h*remainder/8)
    if not all(math.isfinite(x) and x>0 for x in (cg,cv,mg)):
        raise FloatingPointError('positive opening bounds cannot be represented; no state committed')
    return ReleaseCertificate(h,int(releasing),remaining,rate,mu,jerk,jerk+mu*rate,
        remainder,cg,cv,mg,load_lower,gap_lower)


def step_zero_load_release(network,duration,normals,offsets,held_indices,releasing,
                           volume_sources=None,other_forces=None,geometry_tolerance=1e-11):
    """Advance the certified midpoint branch from a supplied compatible boundary.

    Continuous cubic opening and midpoint opening have different coefficients;
    this is not exact continuous transport or an automatic stage-16 event bridge.
    A trial copy must resolve the intended branch before any real mutation.
    """
    cert=certify_zero_load_release(network,duration,normals,offsets,held_indices,releasing,
                                  volume_sources,other_forces,geometry_tolerance)
    trial=copy.deepcopy(network)
    checked=trial.step(cert.horizon,normals,offsets,volume_sources=volume_sources,
                       other_forces=other_forces,tolerance=geometry_tolerance)
    J=np.asarray(normals,dtype=float);c=np.asarray(offsets,dtype=float)
    if (set(checked.contact.active_basis)!=set(cert.remaining) or
        checked.contact.reactions[releasing]!=0. or
        float(J[releasing]@trial.q+c[releasing])<=0 or float(J[releasing]@trial.v)<=0):
        raise ArrivalResolutionRequired((releasing,),'commit solver cannot resolve certified separating branch')
    accepted=network.step(cert.horizon,normals,offsets,volume_sources=volume_sources,
                          other_forces=other_forces,tolerance=geometry_tolerance)
    return ReleasedStep(cert,accepted)
