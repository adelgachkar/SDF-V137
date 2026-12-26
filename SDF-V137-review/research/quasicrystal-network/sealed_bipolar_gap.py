"""Fixed-period bipolar source cells away from the shifted resonance.

A positive gap from -1, not from +1, controls sum(-z)^k. Exact half-turn
branches retain stage52's correlation/zero/growth distinctions. This does
NOT cover a different period at each cycle merely because each local gap
is positive. Physical state, complete modal basis and signed centers stay.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from sealed_rotating_force_bound import _data
from sealed_rotating_source_bound import sealed_rotating_source_bound,SealedRotatingSourceBound
from sealed_periodic_cell import CellSamples


def even_turn_gap(phase_half_width):
    """Analytic gap formula for a DECLARED fixed-phase window.

    Premise: omega*T=2*pi*m+delta, |delta|<=Delta<pi; then
    |1+exp(-i*omega*T)|>=2*cos(Delta/2)>0. This does not establish
    the premise, source-cell disks/prefixes uniformly over a family,
    or a bound for cycle-dependent delta_n. Float, not interval proof.
    """
    Delta=float(_data(phase_half_width,()))
    if not 0<=Delta<math.pi:raise ValueError('fixed even-turn phase half-width in [0,pi) required')
    return 2*math.cos(Delta/2)


@dataclass(frozen=True)
class BipolarGapBound:
    initial: SealedRotatingSourceBound
    base_period: float
    half_turns: tuple
    phase_gap_lower: np.ndarray
    cycle_integral_centers: np.ndarray
    cycle_integral_errors: np.ndarray
    cycle_prefix_caps: np.ndarray
    center_cycle_increment: np.ndarray
    center_cycle_errors: np.ndarray
    center_prefix_lower: np.ndarray
    center_prefix_upper: np.ndarray
    pair_center_prefix_lower: np.ndarray
    pair_center_prefix_upper: np.ndarray
    mismatch_primitive_caps: np.ndarray
    mismatch_center_lower: np.ndarray
    mismatch_center_upper: np.ndarray
    modal_status: tuple
    global_primitive_caps: tuple
    global_excess_energy_cap: object
    global_envelope: object


def sealed_bipolar_gap(analysis,frequencies,modes,base_period,half_turns,phase_gap_lower,
                        cycle_integral_centers,cycle_integral_errors,cycle_prefix_caps,
                        center_cycle_increment,center_cycle_errors,center_prefix_lower,
                        center_prefix_upper,mismatch_primitive_caps,mismatch_center_lower,
                        mismatch_center_upper,observable,observable_name):
    """Whole real source: s(nT+tau)=(-1)^n*s0(tau)+residual(t), FIXED T.

    Each mode: exact positive integer h declares omega*T=pi*h with gap0;
    alternatively h=None requires independent eta<=|1+exp(-iomega*T)|>0.
    Numeric checks do not prove exact turns or the independently supplied gap.
    No rounding of near resonance into exact resonance or zero source disks.

    With Dup=|Dhat|+error, gap branch B=P+2*Dup/eta+E; even exact h gives
    P+Dup+E (matching52); odd exact h reuses zero/growth/unresolved logic.
    In particular there is NO artificial 1/(1-z) pole near a full turn:
    use sum(-z)^k directly instead of separately bounding (1-z)/(1-z*z).

    Shared-center pair increment is exactly0; signed pair-prefix union is
    retained independently of modal phase. E and center mismatch intervals
    are independent ALL-PREFIX budgets as in52, not small per-cell errors.
    A phase window alone never authorizes cycle-to-cycle clock jitter.
    """
    T=float(_data(base_period,()))
    if T<=0 or not math.isfinite(2*T):raise ValueError('resolved positive fixed base period required')
    R=_data(observable);m=len(R);zero=np.zeros(m)
    base=sealed_rotating_source_bound(analysis,frequencies,modes,[0.,0.],zero,zero,R,observable_name)
    try:turns=tuple(half_turns)
    except TypeError:raise ValueError('two exact positive integer half-turns or None required') from None
    if len(turns)!=2:raise ValueError('two exact positive integer half-turns or None required')
    eta=_data(phase_gap_lower,(2,));D=_data(cycle_integral_centers,(2,),complex_data=True)
    err=_data(cycle_integral_errors,(2,));P=_data(cycle_prefix_caps,(2,))
    mu=_data(center_cycle_increment,(m,));muerr=_data(center_cycle_errors,(m,))
    lo=_data(center_prefix_lower,(m,));hi=_data(center_prefix_upper,(m,))
    E=_data(mismatch_primitive_caps,(2,));elo=_data(mismatch_center_lower,(m,));ehi=_data(mismatch_center_upper,(m,))
    if np.any(err<0) or np.any(P<0) or np.any(muerr<0) or np.any(E<0):raise ValueError('nonnegative integral error/prefix/mismatch caps required')
    if np.any(np.abs(D)+err>P):raise ValueError('base endpoint disks must lie inside all-prefix caps')
    if np.any(lo>0) or np.any(hi<0) or np.any(mu-muerr<lo) or np.any(mu+muerr>hi):raise ValueError('center prefixes must include zero and endpoint intervals')
    if np.any(elo>0) or np.any(ehi<0):raise ValueError('all-prefix center mismatch intervals must include zero')
    angles=base.frequencies*T
    if not np.all(np.isfinite(angles)):raise FloatingPointError('base phases unresolved')
    caps=[];statuses=[]
    for j,h in enumerate(turns):
        upper=abs(D[j])+err[j]
        if h is None:
            gap=abs(1+np.exp(-1j*angles[j]))
            if not 0<eta[j]<=2 or eta[j]>gap:raise ValueError('independently justified positive gap from -1 required')
            cap=P[j]+2*upper/eta[j];status='bounded_phase_gap'
        else:
            if isinstance(h,(bool,np.bool_)) or not isinstance(h,(int,np.integer)) or h<1:raise ValueError('positive INTEGER exact half-turn, not float/Boolean, required')
            expected=math.pi*int(h)
            if not math.isfinite(expected) or abs(angles[j]-expected)>8192*np.finfo(float).eps*max(1.,abs(expected)):
                raise ValueError('exact half-turn declaration numerically inconsistent; no frequency repair')
            if eta[j]!=0:raise ValueError('exact half-turn branch requires zero gap entry')
            if int(h)%2==0:cap=P[j]+upper;status='bounded_even_turn'
            elif upper==0:cap=P[j];status='compatible_zero_cell'
            else:cap=None;status='secular_growth' if abs(D[j])>err[j] else 'unresolved_cell'
        if cap is not None:
            cap=float(cap+E[j])
            if not math.isfinite(cap):raise FloatingPointError('bipolar global cap unresolved')
        caps.append(cap);statuses.append(status)
    pairlo=real(np.minimum(lo,mu-muerr-hi));pairhi=real(np.maximum(hi,mu+muerr-lo))
    energy=None;envelope=None
    if all(b is not None for b in caps):
        envelope=sealed_rotating_source_bound(analysis,base.frequencies,base.modes,caps,pairlo+elo,pairhi+ehi,R,observable_name)
        energy=envelope.excess_energy_cap
    turns=tuple(None if h is None else int(h) for h in turns)
    return BipolarGapBound(base,T,turns,eta,D,err,P,mu,muerr,lo,hi,pairlo,pairhi,E,elo,ehi,
        tuple(statuses),tuple(caps),energy,envelope)


def gap_stroboscopic_bounds(cell,base_cycles):
    """Physical W=e^(in*omega*T)(W0+D*sum(-z)^k), no phase erasure.

    For gap branches, use expm1 on the principal argument beta of -z,
    so small SHIFTED detuning is not lost in 1-q cancellation. Physical
    rotation=(-1)^n exp(-i*n*beta) is consistent with the same q. This
    improves floating evaluation; it is NOT an all-time phase-error proof.
    Exact half-turn branches use integer parity, not sin(n*pi).
    """
    if not isinstance(cell,BipolarGapBound):raise ValueError('declared fixed-period bipolar gap cell required')
    try:ns=tuple(base_cycles)
    except TypeError:raise ValueError('nonempty resolved integer base-cycle indices required') from None
    if not ns or any(isinstance(n,(bool,np.bool_)) or not isinstance(n,(int,np.integer)) or n<0 or n>2**53 for n in ns):raise ValueError('resolved nonnegative integer base-cycle indices required')
    n=np.asarray(ns,dtype=float);odd=np.array([int(x)%2 for x in ns],dtype=float);positive=(n>0).astype(float)
    S=np.empty((len(n),2),complex);rot=np.empty_like(S);base=cell.initial
    for j,h in enumerate(cell.half_turns):
        if h is None:
            angle=base.frequencies[j]*cell.base_period;beta=math.atan2(math.sin(angle),-math.cos(angle))
            den=np.expm1(1j*beta)
            if den==0:raise FloatingPointError('shifted phase numerically unresolved; no resonant rounding')
            S[:,j]=np.expm1(1j*n*beta)/den;rot[:,j]=(1-2*odd)*np.exp(-1j*n*beta)
        elif h%2==0:S[:,j]=odd;rot[:,j]=1.
        else:S[:,j]=n;rot[:,j]=1-2*odd
    W0=base.initial_modal_velocities+1j*base.frequencies*base.initial_modal_coordinates
    nominal=_complex_array(rot*(W0+S*cell.cycle_integral_centers))
    radii=real(np.abs(S)*cell.cycle_integral_errors+positive[:,None]*cell.mismatch_primitive_caps)
    lower=real(.5*np.sum(np.maximum(np.abs(nominal)-radii,0.)**2,axis=1))
    upper=real(.5*np.sum((np.abs(nominal)+radii)**2,axis=1))
    center=base.initial_readout_centers+odd[:,None]*cell.center_cycle_increment;spread=odd[:,None]*cell.center_cycle_errors
    lo=real(center-spread+positive[:,None]*cell.mismatch_center_lower)
    hi=real(center+spread+positive[:,None]*cell.mismatch_center_upper)
    return CellSamples(tuple(int(x) for x in ns),nominal,radii,lower,upper,lo,hi)
