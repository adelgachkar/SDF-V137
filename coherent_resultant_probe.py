"""Full-resultant and redistribution diagnostics on a declared linear reference.

This is NOT a new SDF constitutive/phase law. The existing five-cavity fixed-
coefficient midpoint/occupied-delay model supplies the propagation. Its graph,
compliances, inertia, coupling, impedance and delays are user-supplied controls,
not inferred quasicrystal neighbors or fitted material values. Contact switching,
whole-crystal rotation, Berry coupling, entropy and irreversible relaxation are
not computed. Preserving a declared linear mode decomposition is not evidence
of microscopic/quantum coherence in SDF.
"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np
from five_cavity_wave_network import FiveCavityWaveNetwork


def _array(value, *, real=False):
    if real and np.iscomplexobj(value):
        raise ValueError('real time-domain state required')
    out=np.array(value,dtype=float if real else complex,copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError('finite data required')
    out.setflags(write=False)
    return out


def _positive(value,name):
    if isinstance(value,(bool,np.bool_)) or np.iscomplexobj(value):
        raise ValueError(f'positive finite real {name} required')
    try:answer=float(value)
    except (TypeError,ValueError,OverflowError) as error:
        raise ValueError(f'positive finite real {name} required') from error
    if not math.isfinite(answer) or answer<=0:
        raise ValueError(f'positive finite real {name} required')
    return answer


@dataclass(frozen=True)
class WaveResultant:
    pressure: np.ndarray
    flow: np.ndarray
    net_power: np.ndarray
    directional_power_sum: np.ndarray


def wave_resultant(positive,negative,impedance):
    """Same-carrier RMS phasors on ONE declared two-way reference line.

    a,b are power-normalized directional amplitudes, not independent jobs.
    p=sqrt(Z)*(a+b), Q=(a-b)/sqrt(Z). Mean power Re(p*conj(Q))
    equals |a|^2-|b|^2. The SUM of directional powers is not stored energy
    without the line's occupied extent/duration. No single final phase is
    assigned at a cancellation node; different carriers require separate modes.
    """
    a=_array(positive);b=_array(negative);Z=_positive(impedance,'impedance')
    if a.shape!=b.shape:raise ValueError('matching directional amplitude shapes required')
    root=math.sqrt(Z);p=root*(a+b);q=(a-b)/root
    net=np.real(p*np.conjugate(q));total=np.abs(a)**2+np.abs(b)**2
    return WaveResultant(_array(p),_array(q),_array(net,real=True),_array(total,real=True))


def recover_waves(pressure,flow,impedance):
    """Invert the FULL local pair (p,Q), not a pressure-only cancellation."""
    p=_array(pressure);q=_array(flow);Z=_positive(impedance,'impedance')
    if p.shape!=q.shape:raise ValueError('matching pressure/flow shapes required')
    root=math.sqrt(Z)
    return _array((p/root+root*q)/2),_array((p/root-root*q)/2)


@dataclass(frozen=True)
class ModeDecode:
    amplitudes: np.ndarray
    singular_values: np.ndarray
    condition_number: float
    residual_norm: float
    roundoff_allowance: float


def decode_modes(response,measured,*,condition_limit=1e10):
    """Resolve ONLY declared independent modes from a sufficient readout.

    response columns specify known mode signatures in caller-normalized units.
    This does not discover arbitrary subjects from their sum, label identical
    overlapping modes, or recover information from a deficient scalar readout.
    An inconsistent component is rejected, NOT projected away. The condition
    ceiling is a computational guard, not a physical decoherence threshold.
    """
    B=_array(response);y=_array(measured)
    ceiling=_positive(condition_limit,'condition ceiling')
    if ceiling<1:raise ValueError('condition ceiling must be at least one')
    if B.ndim!=2 or not B.shape[1] or B.shape[0]<B.shape[1] or y.shape!=(B.shape[0],):
        raise ValueError('at least as many measured rows as declared modes required')
    U,s,Vh=np.linalg.svd(B,full_matrices=False)
    cutoff=128*np.finfo(float).eps*max(B.shape)*s[0]
    if s[0]==0 or s[-1]<=cutoff:
        raise ValueError('declared modes are not resolved by this readout')
    condition=float(s[0]/s[-1])
    if condition>ceiling:raise FloatingPointError('mode inversion numerically unresolved; no truncation')
    amplitudes=Vh.conjugate().T@((U.conjugate().T@y)/s)
    residual=float(np.linalg.norm(B@amplitudes-y))
    scale=float(np.linalg.norm(B)*np.linalg.norm(amplitudes)+np.linalg.norm(y))
    allowance=512*np.finfo(float).eps*max(B.shape)*scale
    if not all(math.isfinite(v) for v in (condition,residual,allowance)):
        raise FloatingPointError('mode reconstruction scale unresolved')
    if residual>allowance:
        raise ValueError('readout contains an unresolved component; no projection')
    return ModeDecode(_array(amplitudes),_array(s,real=True),condition,residual,allowance)


def _frame(network):
    if type(network) is not FiveCavityWaveNetwork:
        raise ValueError('explicit FiveCavityWaveNetwork fixed-branch reference required')
    C=_array(network.C,real=True);M=_array(network.M,real=True)
    if C.shape!=(5,) or np.any(C<=0) or M.shape!=(2,2) or not np.array_equal(M,M.T):
        raise ValueError('positive compliances and symmetric inertia required')
    try:L=np.linalg.cholesky(M)
    except np.linalg.LinAlgError as error:raise ValueError('positive definite inertia required') from error
    h=_positive(network.dt,'timestep')
    if len(network.lines)!=len(network.connections):raise ValueError('one occupied delay per edge required')
    for edge,line in zip(network.connections,network.lines):
        if len(line.right)!=edge.delay_steps or len(line.left)!=edge.delay_steps:
            raise ValueError('occupied delay length does not match declared path')
        if line.dt!=h:raise ValueError('network and occupied-delay timesteps differ')
    return C,L,h


def energy_state(network):
    """Encode p,v and EVERY occupied wave sample with E=||x||^2/2.

    Positions q are deliberately NOT an energy mode of this fixed-coefficient
    reference. They are retained in the actual network and in traces. This
    omission is invalid for a geometry-dependent/contact-switching model.
    """
    C,L,h=_frame(network);p=_array(network.p,real=True);v=_array(network.v,real=True)
    if p.shape!=(5,) or v.shape!=(2,):raise ValueError('five pressures and two velocities required')
    pieces=[np.sqrt(C)*p,L.T@v]
    for line in network.lines:
        pieces.extend((math.sqrt(2*h)*_array(line.right,real=True),
                       math.sqrt(2*h)*_array(line.left,real=True)))
    return _array(np.concatenate(pieces),real=True)


def with_energy_state(network,state):
    """Install an explicitly requested REFERENCE state on a copy, never project.

    Used to build/test the linear propagator. It is not a modification of an
    evolving physical state or an admissibility certificate for its contacts.
    """
    C,L,h=_frame(network);old=energy_state(network);x=_array(state,real=True)
    if x.shape!=old.shape:raise ValueError('full occupied-state dimension required')
    answer=deepcopy(network);answer.p=np.array(x[:5]/np.sqrt(C));answer.v=np.linalg.solve(L.T,x[5:7])
    cursor=7
    for line in answer.lines:
        size=len(line.right)
        line.right=deque(x[cursor:cursor+size]/math.sqrt(2*h));cursor+=size
        line.left=deque(x[cursor:cursor+size]/math.sqrt(2*h));cursor+=size
    return answer


def energy_propagator(network,*,max_dimension=256):
    """One unforced DISCRETE step, including waves, in energy coordinates.

    Repeated basis trials all use copies and the same supplied coefficients.
    Orthogonality tests discrete energy/information retention, NOT continuous
    phase accuracy, correct SDF dynamics, global entropy or an optical metric.
    """
    size=len(energy_state(network))
    if not isinstance(max_dimension,(int,np.integer)) or isinstance(max_dimension,(bool,np.bool_)) or max_dimension<1:
        raise ValueError('positive integer computational dimension ceiling required')
    if size>max_dimension:raise ValueError('full state exceeds computational ceiling; no mode deletion')
    eye=np.eye(size);columns=[]
    for index in range(size):
        trial=with_energy_state(network,eye[:,index]);trial.step()
        columns.append(energy_state(trial))
    return _array(np.column_stack(columns),real=True)


@dataclass(frozen=True)
class LocalEnergyExchange:
    change_form: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    trace: float
    unitarity_residual: float
    sign_tolerance: float
    resolved_two_way: bool


def local_energy_exchange(propagator,local_weights):
    """Read E_local(U*x)-E_local(x)=x^* B x/2 in energy coordinates.

    For an EXACT unitary finite U, B=U^* P U-P has trace zero. If B is
    nonzero it has both positive and negative eigenvalues: nontrivial local
    redistribution cannot be a decreasing Lyapunov energy for EVERY state.
    Floating-point witnesses below are not validated-interval certificates.
    P is a declared diagonal energy readout, NOT entropy or material stress.
    No propagator is repaired to make it unitary.
    """
    U=_array(propagator);w=_array(local_weights,real=True)
    if U.ndim!=2 or not len(U) or U.shape[0]!=U.shape[1] or w.shape!=(len(U),):
        raise ValueError('square propagator and one energy weight per coordinate required')
    if np.any(w<0) or np.any(w>1):raise ValueError('local energy weights must be in [0,1]')
    tolerance=512*np.finfo(float).eps*len(U)
    residual=float(np.linalg.norm(U.conjugate().T@U-np.eye(len(U)),ord=2))
    if not math.isfinite(residual) or residual>tolerance:
        raise ValueError('supplied propagator is not resolved as unitary; no repair')
    P=np.diag(w);B=U.conjugate().T@P@U-P
    # The Hermitian part defines the real quadratic energy change exactly;
    # this is not a projection or modification of the physical propagator.
    B=(B+B.conjugate().T)/2
    values,vectors=np.linalg.eigh(B);sign_tolerance=2048*np.finfo(float).eps*len(U)
    both=bool(values[0]<-sign_tolerance and values[-1]>sign_tolerance)
    return LocalEnergyExchange(_array(B),_array(values,real=True),_array(vectors),
        float(np.trace(B).real),residual,sign_tolerance,both)


@dataclass(frozen=True)
class RedistributionTrace:
    times: np.ndarray
    pressures: np.ndarray
    coordinates: np.ndarray
    energy_states: np.ndarray
    observed_cavity_energy: np.ndarray
    complementary_energy: np.ndarray
    total_energy: np.ndarray
    energy_residual: np.ndarray


def redistribution_trace(network,steps,*,observed_cavities):
    """Unforced propagation on a COPY; no smoothing, damping or energy reset.

    Observed energy is the supplied cavities' compression energy, NOT fabric
    stress/strain energy. Its complement includes all other cavities, inertia
    and occupied paths. Local decrease need not be monotonic or permanent;
    finite closed references can return energy. No entropy is inferred.
    """
    _frame(network)
    if not isinstance(steps,(int,np.integer)) or isinstance(steps,(bool,np.bool_)) or steps<0:
        raise ValueError('nonnegative integer number of steps required')
    observed=tuple(observed_cavities)
    if len(set(observed))!=len(observed) or any(not isinstance(i,(int,np.integer)) or isinstance(i,(bool,np.bool_)) or not 0<=i<5 for i in observed):
        raise ValueError('distinct declared cavity indices in 0..4 required')
    other=[i for i in range(5) if i not in observed];indices=list(observed)
    trial=deepcopy(network);states=[];pressures=[];coordinates=[];local=[];outside=[];total=[]
    for index in range(steps+1):
        x=energy_state(trial);states.append(x);pressures.append(trial.p.copy());coordinates.append(trial.q.copy())
        local.append(.5*float(np.sum(trial.C[indices]*trial.p[indices]**2)))
        outside.append(.5*float(np.sum(trial.C[other]*trial.p[other]**2))+trial.mechanical_energy+trial.wave_energy)
        total.append(trial.stored_energy)
        if index<steps:trial.step()
    total=np.asarray(total)
    return RedistributionTrace(*(_array(a,real=True) for a in (
        np.arange(steps+1)*network.dt,pressures,coordinates,states,local,outside,total,total-total[0])))
