"""Read-only continuous-ODE release bounds for the current quadratic wave front.

Does NOT repair a Gauss dense path, commit any state, or create an event boundary.
Analytic sufficient inequalities are evaluated in floating point, NOT intervals.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from five_cavity_wave_network import _vector
from certified_contact_arrival import ArrivalResolutionRequired
from gauss_wave_transport import _duration
from quadratic_wave_transport import QuadraticDelay,QuadraticGaussNetwork


def bernstein_lower(coefficients):
    """Sufficient minimum on theta in [0,1] by the Bernstein convex hull."""
    coefficients=np.asarray(coefficients,dtype=float);n=len(coefficients)-1
    values=[sum(coefficients[k]*math.comb(j,k)/math.comb(n,k) for k in range(j+1)) for j in range(n+1)]
    return float(min(values))


def incoming_coefficients(network):
    """Real pressure coefficients a0+a1*t+a2*t^2 until the first queued front."""
    out=[]
    for edge,line in zip(network.connections,network.lines):
        if not isinstance(line,QuadraticDelay):raise ValueError('quadratic packet queues required')
        root=math.sqrt(edge.impedance)
        for d,m,s,c in (line.left[0],line.right[0]):
            duration=float(d)
            out.append((root*(m-s+c),root*(2*s-6*c)/duration,root*6*c/duration**2))
    return np.asarray(out,dtype=float).reshape((-1,3)).T


class _ContinuousBranch:
    def __init__(self,network,N,held,u,f,incoming):
        if held:
            Nh=N[list(held)];_,singular,V=np.linalg.svd(Nh,full_matrices=True)
            if np.sum(singular>128*np.finfo(float).eps*max(1.,singular[0]))!=len(held):
                raise ArrivalResolutionRequired(held,'dependent held normals')
            self.T=V[len(held):].T
        else:self.T=np.eye(2)
        T=self.T;k=T.shape[1];n=5+k;Mr=T.T@network.M@T
        E=np.zeros((n,n));E[:5,:5]=np.diag(network.C);E[5:,5:]=Mr
        W=(network.P/network.Z[None,:])@network.P.T;GT=network.G@T
        A=np.block([[-W,-GT],[GT.T,np.zeros((k,k))]])
        R=np.linalg.cholesky(E).T;self.Rinv=np.linalg.solve(R,np.eye(n))
        self.D=self.Rinv.T@A@self.Rinv
        sources=[]
        for power,a in enumerate(incoming):
            pressure=2*network.P@(a/network.Z)+(u if power==0 else np.zeros(5))
            mechanical=T.T@f if power==0 else np.zeros(k)
            sources.append(self.Rinv.T@np.concatenate((pressure,mechanical)))
        self.sources=np.asarray(sources)
        y0=R@np.concatenate((network.p,T.T@network.v))
        y1=self.D@y0+self.sources[0]
        y2=self.D@y1+self.sources[1]
        y3=self.D@y2+2*self.sources[2]
        y4=self.D@y3
        self.jets=np.array([y0,y1,y2,y3,y4])
        if not np.all(np.isfinite(self.jets)):raise FloatingPointError('continuous derivative data not resolved')
        self.pad=1+128*np.finfo(float).eps
        self.third_norm=float(np.linalg.norm(y3))*self.pad
        self.fourth_norm=float(np.linalg.norm(y4))*self.pad
        self.Lp=np.empty((0,5));self.lf=np.empty(0)
        if held:
            response=np.linalg.solve(network.M,Nh.T);K=Nh@response
            self.Lp=-np.linalg.solve(K,Nh@np.linalg.solve(network.M,network.G.T))
            self.lf=-np.linalg.solve(K,Nh@np.linalg.solve(network.M,f))
        self.loads=self.Lp@network.p+self.lf
    def velocity_row(self,normal):
        row=np.zeros(len(self.D));row[5:]=normal@self.T
        return row@self.Rinv
    def pressure_row(self,row):
        physical=np.zeros(len(self.D));physical[:5]=row
        return physical@self.Rinv
    def norm(self,row):return float(np.linalg.norm(row))*self.pad


@dataclass(frozen=True)
class ContinuousReleasePath:
    horizon: Fraction
    releasing: int
    remaining: tuple
    jerk: float
    fourth_derivative: float
    fifth_derivative_bound: float
    held_load_rate: float
    effective_mobility: float
    identity_residual: float
    gap_factor_lower: float
    speed_factor_lower: float
    remaining_load_lower: np.ndarray
    other_gap_lower: np.ndarray
    def gap_bounds(self,time):
        if not math.isfinite(time) or not 0<=time<=self.horizon:raise ValueError('time outside certified front')
        t=float(time);base=self.jerk+self.fourth_derivative*t/4;error=self.fifth_derivative_bound*t*t/20
        values=t**3/6*(base-error),t**3/6*(base+error)
        if time>0 and not all(math.isfinite(v) and v>0 for v in values):raise FloatingPointError('positive gap bounds not representable')
        return values
    def speed_bounds(self,time):
        if not math.isfinite(time) or not 0<=time<=self.horizon:raise ValueError('time outside certified front')
        t=float(time);base=self.jerk+self.fourth_derivative*t/3;error=self.fifth_derivative_bound*t*t/12
        values=t*t/2*(base-error),t*t/2*(base+error)
        if time>0 and not all(math.isfinite(v) and v>0 for v in values):raise FloatingPointError('positive speed bounds not representable')
        return values


def certify_quadratic_release_path(network,duration,normals,offsets,held_indices,releasing,
                                   volume_sources=None,other_forces=None):
    """Bound the continuous supplied branch, never authorize a Gauss commit.

    Requires an exact represented zero-gap/speed/load release boundary, with
    independent remaining contacts strictly compressive. No rounding of near-side
    state, implicit impact law, simultaneous release priority, or hidden source.
    """
    if not isinstance(network,QuadraticGaussNetwork):raise ValueError('quadratic Gauss state required')
    if not math.isfinite(duration) or duration<=0:raise ValueError('positive finite horizon required')
    if np.iscomplexobj(normals):raise ValueError('real normals required')
    J=np.asarray(normals,dtype=float)
    if J.ndim!=2 or J.shape[1]!=2 or not np.all(np.isfinite(J)):raise ValueError('finite n-by-2 normals required')
    offsets=_vector(offsets,len(J),'offsets');scales=np.linalg.norm(J,axis=1)
    if np.any(scales==0) or not np.all(np.isfinite(scales)):raise ValueError('nonzero finite normals required')
    held=tuple(held_indices)
    if not 1<=len(held)<=2 or len(set(held))!=len(held) or any(not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or not 0<=i<len(J) for i in held):
        raise ValueError('one or two distinct held indices required')
    if not isinstance(releasing,(int,np.integer)) or isinstance(releasing,(bool,np.bool_)) or releasing not in held:
        raise ValueError('one initially held index must be proposed for release')
    gaps=J@network.q+offsets;velocities=J@network.v
    if not np.all(np.isfinite(gaps)) or not np.all(np.isfinite(velocities)):raise FloatingPointError('finite initial geometry required')
    if np.any(gaps[list(held)]!=0) or np.any(velocities[list(held)]!=0):
        raise ArrivalResolutionRequired(held,'compatible zero-gap/speed boundary not supplied; no projection')
    other=tuple(i for i in range(len(J)) if i not in held)
    if other and np.any(gaps[list(other)]<=0):raise ArrivalResolutionRequired(other,'other gaps must be strictly open')
    u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
    f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
    exact=min(_duration(duration),_duration(network.max_step),network.front_limit);h=float(exact)
    if h<=0 or not math.isfinite(h):raise FloatingPointError('positive window cannot be represented')
    incoming=incoming_coefficients(network)
    if not np.all(np.isfinite(incoming)):raise FloatingPointError('incoming coefficients not resolved')
    N=J/scales[:,None];initial=_ContinuousBranch(network,N,held,u,f,incoming)
    position=held.index(releasing);remaining=tuple(i for i in held if i!=releasing)
    if initial.loads[position]!=0:raise ArrivalResolutionRequired((releasing,),'released load is nonzero; no rounding to boundary')
    if any(initial.loads[k]<=0 for k,i in enumerate(held) if i!=releasing):
        raise ArrivalResolutionRequired(remaining,'remaining initial contacts must be strictly compressive')
    branch=_ContinuousBranch(network,N,remaining,u,f,incoming);row=branch.velocity_row(N[releasing])
    T=branch.T;Mr=T.T@network.M@T
    acceleration=T@np.linalg.solve(Mr,T.T@(network.G.T@network.p+f))
    if float(N[releasing]@acceleration)!=0:raise ArrivalResolutionRequired((releasing,),'zero initial acceleration not established')
    jerk=float(row@branch.jets[2]);fourth=float(row@branch.jets[3]);bound=branch.norm(row)*branch.fourth_norm
    pdot=(2*network.P@(incoming[0]/network.Z)-(network.P/network.Z[None,:])@network.P.T@network.p-network.G@network.v+u)/network.C
    rate=float(initial.Lp[position]@pdot)
    mobility=np.linalg.solve(network.M,np.eye(2))
    if remaining:
        Nb=N[list(remaining)];response=np.linalg.solve(network.M,Nb.T)
        mobility=mobility-response@np.linalg.solve(Nb@response,Nb@mobility)
    mu=float(N[releasing]@mobility@N[releasing])
    if jerk<=0 or rate>=0 or mu<=0:raise ArrivalResolutionRequired((releasing,),'decreasing held load and cubic opening unresolved')
    gapfactor=min(jerk,jerk+fourth*h/4-bound*h*h/20)
    speedfactor=min(jerk,jerk+fourth*h/3-bound*h*h/12)
    if min(gapfactor,speedfactor)<=0:raise ArrivalResolutionRequired((releasing,),'window too large for sufficient continuous bounds')
    loads=[]
    for i,lambda0 in enumerate(branch.loads):
        loadrow=branch.pressure_row(branch.Lp[i])
        loads.append(bernstein_lower([lambda0,h*(loadrow@branch.jets[1]),h*h*(loadrow@branch.jets[2])/2,
                                      -h**3*branch.norm(loadrow)*branch.third_norm/6]))
    if any(not math.isfinite(value) or value<=0 for value in loads):raise ArrivalResolutionRequired(remaining,'remaining compression not certified')
    others=[]
    for i in other:
        gaprow=branch.velocity_row(N[i]);_,y1,y2,y3,_=branch.jets
        others.append(bernstein_lower([gaps[i]/scales[i],h*velocities[i]/scales[i],h*h*(gaprow@y1)/2,
            h**3*(gaprow@y2)/6,h**4*(gaprow@y3)/24,-h**5*branch.norm(gaprow)*branch.fourth_norm/120]))
    if any(not math.isfinite(value) or value<=0 for value in others):raise ArrivalResolutionRequired(other,'other arrivals cannot be excluded')
    result=ContinuousReleasePath(exact,int(releasing),remaining,jerk,fourth,bound,rate,mu,jerk+mu*rate,
                                  gapfactor,speedfactor,np.asarray(loads),np.asarray(others))
    bounds=(*result.gap_bounds(exact),*result.speed_bounds(exact))
    if not all(math.isfinite(v) and v>0 for v in bounds):raise FloatingPointError('positive bounds not representable; no state committed')
    return result
