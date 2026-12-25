"""Exact environment elimination in a SUPPLIED finite unitary reference.

This is a diagnostic layer over stage27's full occupied-wave propagator, not a
new SDF constitutive law. A chosen coordinate subspace is an observation, not
necessarily a whole physical crystal. No damping, thermal entropy, material
stress, Berry force, contact switch or infinite bath is inferred. Complex
states are the linear extension/two-quadrature diagnostic of the real model.
The fixed-coefficient energy coordinates omit q, as explained in stage27;
this is NOT a complete state reduction for geometry-dependent dynamics.
"""
from dataclasses import dataclass
import numpy as np


def _finite(value,*,real=False):
    if real and np.iscomplexobj(value):raise ValueError('real energy ledger required')
    answer=np.array(value,dtype=float if real else complex,copy=True)
    if not np.all(np.isfinite(answer)):raise ValueError('finite states and coefficients required')
    answer.setflags(write=False)
    return answer


def _count(value,name,*,positive=False):
    if not isinstance(value,(int,np.integer)) or isinstance(value,(bool,np.bool_)) or value<(1 if positive else 0):
        raise ValueError(f'{name} must be a {"positive" if positive else "nonnegative"} integer')
    return int(value)


def _vector(value,size):
    answer=_finite(value)
    if answer.shape!=(size,):raise ValueError('full declared state dimension required')
    return answer


def _energy(value):
    energy=.5*float(np.vdot(value,value).real)
    if not np.isfinite(energy):raise FloatingPointError('energy scale unresolved')
    return energy


@dataclass(frozen=True)
class EnvironmentPartition:
    U: np.ndarray
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    local_indices: tuple
    environment_indices: tuple
    unitarity_residual: float


def partition_propagator(propagator,local_indices):
    """Split U into [[A,B],[C,D]] without dropping any coordinate or mode.

    Ordering of the explicitly chosen local indices is retained. The complement
    is the environment in original coordinate order. Unitarity is checked at
    floating precision; U is never normalized, fitted or repaired.
    """
    U=_finite(propagator)
    if U.ndim!=2 or U.shape[0]!=U.shape[1] or U.shape[0]==0:
        raise ValueError('nonempty square propagator required')
    local=tuple(local_indices);n=len(U)
    if not local or any(not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or not 0<=i<n for i in local):
        raise ValueError('nonempty distinct integer observation indices required')
    if len(set(local))!=len(local):raise ValueError('duplicate observation index')
    residual=float(np.linalg.norm(U.conjugate().T@U-np.eye(n),ord=2))
    if not np.isfinite(residual) or residual>512*np.finfo(float).eps*n:
        raise ValueError('unitarity not numerically resolved; no repair')
    environment=tuple(i for i in range(n) if i not in local)
    A=_finite(U[np.ix_(local,local)]);B=_finite(U[np.ix_(local,environment)])
    C=_finite(U[np.ix_(environment,local)]);D=_finite(U[np.ix_(environment,environment)])
    return EnvironmentPartition(U,A,B,C,D,local,environment,residual)


def split_state(partition,full_state):
    x=_vector(full_state,len(partition.U))
    return (_finite(x[list(partition.local_indices)]),
            _finite(x[list(partition.environment_indices)]))


def join_state(partition,local_state,environment_state):
    x=_vector(local_state,len(partition.A));y=_vector(environment_state,len(partition.D))
    full=np.empty(len(partition.U),dtype=complex)
    full[list(partition.local_indices)]=x;full[list(partition.environment_indices)]=y
    return _finite(full)


@dataclass(frozen=True)
class ExchangeReadout:
    local_next: np.ndarray
    environment_next: np.ndarray
    local_before: float
    local_after: float
    environment_before: float
    environment_after: float
    empty_environment_loss: float
    environment_response_energy: float
    interference: float
    local_identity_residual: float
    total_energy_residual: float


def exchange_readout(partition,local_state,environment_state):
    """Exact coordinate-energy budget, not an independently fitted port flux.

    Delta E_local = -||C*x||^2/2 + ||B*y||^2/2 + Re((A*x)^* B*y).
    Only with y=0 is the loss necessarily nonnegative. The separate terms
    need not be physical currents through a particular material surface.
    """
    p=partition;x=_vector(local_state,len(p.A));y=_vector(environment_state,len(p.D))
    ax=p.A@x;by=p.B@y;cx=p.C@x
    xn=ax+by;yn=cx+p.D@y
    before=_energy(x);after=_energy(xn);eb=_energy(y);ea=_energy(yn)
    loss=_energy(cx);response=_energy(by);interference=float(np.vdot(ax,by).real)
    local_residual=after-before+loss-response-interference
    return ExchangeReadout(_finite(xn),_finite(yn),before,after,eb,ea,loss,response,
        interference,float(local_residual),float(after+ea-before-eb))


def memory_kernels(partition,count,*,max_entries=2_000_000):
    """Return EVERY K_j=B D^j C through the requested finite horizon.

    The ceiling rejects an oversized request; it never cuts a tail, discards a
    small kernel, or approximates the bath by a damping rate.
    """
    count=_count(count,'kernel count');ceiling=_count(max_entries,'entry ceiling',positive=True)
    p=partition;k=len(p.A)
    if count*k*k>ceiling:raise ValueError('full kernel request exceeds computational ceiling; no truncation')
    result=np.empty((count,k,k),dtype=complex);evolved=np.array(p.C,copy=True)
    for j in range(count):
        result[j]=p.B@evolved;evolved=p.D@evolved
    return _finite(result)


@dataclass(frozen=True)
class MemoryTrace:
    local_states: np.ndarray
    kernels: np.ndarray
    initial_environment_forcing: np.ndarray


def memory_trace(partition,local_initial,environment_initial,steps,*,max_steps=4096,max_entries=2_000_000):
    """Compute local motion from the exact causal history equation ONLY.

    x[n+1]=A*x[n]+B*D^n*y[0]+sum(j=0..n-1) K[j]*x[n-1-j].
    No full-state iteration is used to generate this local result. The supplied
    initial environment is retained, not replaced by a fresh zero environment.
    """
    steps=_count(steps,'steps');ceiling=_count(max_steps,'step ceiling',positive=True)
    if steps>ceiling:raise ValueError('full history exceeds computational ceiling; no truncation')
    p=partition;x0=_vector(local_initial,len(p.A));y0=_vector(environment_initial,len(p.D))
    kernels=memory_kernels(p,max(0,steps-1),max_entries=max_entries)
    forcing=np.empty((steps,len(p.A)),dtype=complex);yn=np.array(y0,copy=True)
    for n in range(steps):
        forcing[n]=p.B@yn;yn=p.D@yn
    local=np.empty((steps+1,len(p.A)),dtype=complex);local[0]=x0
    for n in range(steps):
        local[n+1]=p.A@local[n]+forcing[n]
        if n:local[n+1]+=np.einsum('jab,jb->a',kernels[:n],local[n-1::-1])
    return MemoryTrace(_finite(local),kernels,_finite(forcing))


def restore_environment(partition,local_history,environment_initial):
    """Reconstruct the retained complement for an independent full-energy audit.

    y[n+1]=C*x[n]+D*y[n]. No mode is removed because it is unobserved locally.
    """
    p=partition;x=_finite(local_history);y0=_vector(environment_initial,len(p.D))
    if x.ndim!=2 or len(x)==0 or x.shape[1]!=len(p.A):
        raise ValueError('nonempty local state history in declared dimension required')
    env=np.empty((len(x),len(p.D)),dtype=complex);env[0]=y0
    for n in range(len(x)-1):env[n+1]=p.C@x[n]+p.D@env[n]
    return _finite(env)


@dataclass(frozen=True)
class FreshEnvironmentControl:
    local_states: np.ndarray
    discarded_per_step: np.ndarray
    discarded_cumulative: np.ndarray
    energy_ledger_residual: np.ndarray


def fresh_environment_control(partition,local_initial,steps,*,max_steps=4096):
    """COUNTERFACTUAL: reset the complement to zero after EVERY step.

    This is explicitly NOT the same closed system with its environment
    eliminated. x[n+1]=A*x[n] discards C*x[n] every time. Its removed energy is
    recorded, not called entropy/irreversible thermal loss and not hidden by
    rescaling. No actual FiveCavityWaveNetwork or input state is modified.
    """
    steps=_count(steps,'steps');ceiling=_count(max_steps,'step ceiling',positive=True)
    if steps>ceiling:raise ValueError('control exceeds computational step ceiling')
    p=partition;x0=_vector(local_initial,len(p.A));initial=_energy(x0)
    local=np.empty((steps+1,len(p.A)),dtype=complex);local[0]=x0
    discarded=np.empty(steps);cumulative=np.zeros(steps+1);residual=np.zeros(steps+1)
    for n in range(steps):
        discarded[n]=_energy(p.C@local[n]);local[n+1]=p.A@local[n]
        cumulative[n+1]=cumulative[n]+discarded[n]
        residual[n+1]=_energy(local[n+1])+cumulative[n+1]-initial
    return FreshEnvironmentControl(_finite(local),_finite(discarded,real=True),
        _finite(cumulative,real=True),_finite(residual,real=True))
