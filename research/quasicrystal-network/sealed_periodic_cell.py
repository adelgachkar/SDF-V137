"""Exact-cell accumulation in the positive WAVE-FREE reference.

Periodicity is a supplied SOURCE law, never a reset of the physical state.
Cell-integral disks, within-cell prefix bounds, and exact resonant turns or
nonresonant phase-gap bounds are independent mathematical contracts. Floating
residual checks do NOT prove exact resonance, zero integrals or error radii.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from sealed_rotating_force_bound import _data
from sealed_rotating_source_bound import sealed_rotating_source_bound,SealedRotatingSourceBound


@dataclass(frozen=True)
class PeriodicCellBound:
    initial: SealedRotatingSourceBound
    period: float
    resonant_turns: tuple
    phase_gap_lower: np.ndarray
    cycle_integral_centers: np.ndarray
    cycle_integral_errors: np.ndarray
    cycle_prefix_caps: np.ndarray
    center_cycle_increment: np.ndarray
    center_cycle_errors: np.ndarray
    center_prefix_lower: np.ndarray
    center_prefix_upper: np.ndarray
    modal_status: tuple
    center_status: tuple
    global_primitive_caps: tuple
    global_excess_energy_cap: object
    global_envelope: object


def sealed_periodic_cell(analysis,frequencies,modes,period,resonant_turns,
                          phase_gap_lower,cycle_integral_centers,cycle_integral_errors,
                          cycle_prefix_caps,center_cycle_increment,center_cycle_errors,
                          center_prefix_lower,center_prefix_upper,observable,observable_name):
    """Repeated ordinary seven-source cell s(nT+tau)=s(tau), 0<=tau<T.

    D_j=integral_0^T exp(-i omega_j*t)d_j(t)dt, d=h-iOmega*gamma,
    lies in supplied complex disks (Dcenter,error). P_j bounds EVERY
    within-cell prefix integral, not only its endpoint. Center contracts
    are for declared R rows, relative to the actual initial center.

    For each mode supply integer m>=1 declaring EXACT omega*T=2pi*m, or
    None with an independently justified eta<=|1-exp(-i omega*T)|, eta>0.
    Near resonance is NEVER rounded into resonance. Numerically consistent
    exact-turn declarations remain assumptions, not interval certificates.

    I(nT+tau)=D*sum_(k=0)^(n-1)z^k+z^n*J(tau), z=exp(-i omega*T).
    Nonresonant: all-prefix B=P+2*(|Dcenter|+error)/eta. Resonant exactzero
    disk: B=P. Resonant disk excluding zero: secular growth. Disk including
    zero but not exactly zero: unresolved, NOT automatically bounded/growing.
    Signed center increments accumulate n times separately. Global excess
    energy needs only modal caps; a global R envelope additionally requires
    all R center-cycle increments certified exactly zero. No tolerance-based
    zeroing.

    Admission requires entire supplied endpoint disks inside prefix bounds;
    this conservative condition can refuse otherwise compatible loose data.
    """
    T=float(_data(period,()))
    if T<=0:raise ValueError('positive declared source-cell period required')
    R=_data(observable)
    # Validate the ACTUAL state/basis and retain its center, velocity and phase.
    base=sealed_rotating_source_bound(analysis,frequencies,modes,[0.,0.],np.zeros(len(R)),np.zeros(len(R)),R,observable_name)
    try:turns=tuple(resonant_turns)
    except TypeError:raise ValueError('two exact integer turns or None declarations required') from None
    if len(turns)!=2:raise ValueError('two modal turn declarations required')
    eta=_data(phase_gap_lower,(2,));D=_data(cycle_integral_centers,(2,),complex_data=True)
    err=_data(cycle_integral_errors,(2,));P=_data(cycle_prefix_caps,(2,));m=len(R)
    mu=_data(center_cycle_increment,(m,));muerr=_data(center_cycle_errors,(m,))
    lo=_data(center_prefix_lower,(m,));hi=_data(center_prefix_upper,(m,))
    if np.any(err<0) or np.any(P<0) or np.any(muerr<0):raise ValueError('nonnegative source-integral error/prefix caps required')
    if np.any(np.abs(D)+err>P):raise ValueError('endpoint disks must lie inside within-cell prefix caps')
    if np.any(lo>0) or np.any(hi<0) or np.any(mu-muerr<lo) or np.any(mu+muerr>hi):raise ValueError('center prefix intervals must contain zero and endpoint disks')
    angle=base.frequencies*T
    if not np.all(np.isfinite(angle)):raise FloatingPointError('cycle phase unresolved')
    statuses=[];caps=[]
    for j,k in enumerate(turns):
        if k is not None:
            if isinstance(k,(bool,np.bool_)) or not isinstance(k,(int,np.integer)) or k<1:raise ValueError('positive INTEGER exact turns, not Boolean/float, required')
            expected=2*math.pi*int(k)
            if not math.isfinite(expected) or abs(angle[j]-expected)>8192*np.finfo(float).eps*max(1.,abs(expected)):
                raise ValueError('declared exact turn is numerically inconsistent; no frequency repair')
            if eta[j]!=0:raise ValueError('exact resonant turn requires zero gap entry')
            upper=abs(D[j])+err[j];lower=max(abs(D[j])-err[j],0.)
            if upper==0:statuses.append('compatible_zero_cell');caps.append(float(P[j]))
            elif lower>0:statuses.append('secular_growth');caps.append(None)
            else:statuses.append('unresolved_cell');caps.append(None)
        else:
            gap=abs(np.expm1(-1j*angle[j]))
            if not 0<eta[j]<=2 or eta[j]>gap:raise ValueError('positive justified nonresonant phase-gap lower bound required')
            cap=float(P[j]+2*(abs(D[j])+err[j])/eta[j])
            if not math.isfinite(cap):raise FloatingPointError('detuned global cap unresolved')
            statuses.append('bounded_detuned');caps.append(cap)
    cstatus=[]
    for x,e in zip(mu,muerr):
        cstatus.append('zero_drift' if x==0 and e==0 else 'linear_drift' if abs(x)>e else 'unresolved_drift')
    envelope=None;energy_cap=None
    if all(x is not None for x in caps):
        rho=base.initial_modal_radii+np.asarray(caps);energy_cap=.5*float(rho@rho)
        if not math.isfinite(energy_cap):raise FloatingPointError('global cycle energy cap unresolved')
        if all(x=='zero_drift' for x in cstatus):
            envelope=sealed_rotating_source_bound(analysis,base.frequencies,base.modes,caps,lo,hi,R,observable_name)
    return PeriodicCellBound(base,T,turns,eta,D,err,P,mu,muerr,lo,hi,tuple(statuses),tuple(cstatus),tuple(caps),energy_cap,envelope)


@dataclass(frozen=True)
class CellSamples:
    cycles: tuple
    modal_state_centers: np.ndarray
    modal_error_radii: np.ndarray
    energy_lower: np.ndarray
    energy_upper: np.ndarray
    center_lower: np.ndarray
    center_upper: np.ndarray


def stroboscopic_bounds(cell,cycles):
    """Sample-time bounds only; global envelopes additionally use prefix caps.

    The SAME cell uncertainty repeats; its error is multiplied by |sum z^k|,
    not by sqrt(n) or a fresh stochastic independence assumption.
    """
    if not isinstance(cell,PeriodicCellBound):raise ValueError('declared periodic cell required')
    try:ns=tuple(cycles)
    except TypeError:raise ValueError('nonempty integer cycle indices required') from None
    if not ns or any(isinstance(n,(bool,np.bool_)) or not isinstance(n,(int,np.integer)) or n<0 or n>2**53 for n in ns):raise ValueError('resolved nonnegative integer cycle indices required')
    n=np.asarray(ns,dtype=float);w=cell.initial.frequencies;W0=cell.initial.initial_modal_velocities+1j*w*cell.initial.initial_modal_coordinates
    S=np.empty((len(n),2),complex);rot=np.empty_like(S)
    for j,k in enumerate(cell.resonant_turns):
        if k is not None:S[:,j]=n;rot[:,j]=1.
        else:
            angle=w[j]*cell.period
            S[:,j]=np.expm1(-1j*n*angle)/np.expm1(-1j*angle);rot[:,j]=np.exp(1j*n*angle)
    nominal=_complex_array(rot*(W0+S*cell.cycle_integral_centers));radii=real(np.abs(S)*cell.cycle_integral_errors)
    lower=real(.5*np.sum(np.maximum(np.abs(nominal)-radii,0.)**2,axis=1))
    upper=real(.5*np.sum((np.abs(nominal)+radii)**2,axis=1))
    center=cell.initial.initial_readout_centers+n[:,None]*cell.center_cycle_increment
    spread=n[:,None]*cell.center_cycle_errors
    return CellSamples(tuple(int(x) for x in ns),nominal,radii,lower,upper,real(center-spread),real(center+spread))


@dataclass(frozen=True)
class ResonantSweepCell:
    period: float
    frequency: float
    amplitude: float
    curvature: float
    linear_rate: float
    phase_rate_lower: float
    phase_rate_upper: float
    integral_center: complex
    integral_error: float
    prefix_cap: float


def resonant_sweep_cell(period,frequency,amplitude,curvature):
    """Analytic one-mode force control, NOT an extracted SDF cycle.

    Caller declares T*omega=2pi. Repeat f=F cos(phi(tau)), where
    phi=-omega*tau+a*tau*(tau-T), 0<=tau<T. Phase advances -2pi per cell;
    force is continuous (indeed C1) at cell boundaries, bounded in amplitude,
    and carrier phase derivative stays between -omega±|a|T forever.
    This is NOT a strictly bandlimited waveform; repetition adds harmonics.

    Baseline resonant cosine integral is F*T/2. Since |cos(x+e)-cos(x)|<=|e|,
    |D-F*T/2|<=|F*a|*T³/6; every prefix <=|F|T. These are analytic source
    bounds, NOT a quadrature error estimate. Nonzero growth is certified when
    |a|T²<3. Repeating a finite sweep is not one unlimited quadratic sweep.
    """
    T=float(_data(period,()));w=float(_data(frequency,()));F=float(_data(amplitude,()));a=float(_data(curvature,()))
    if T<=0 or w<=0:raise ValueError('positive supplied period/frequency required')
    if abs(T*w-2*math.pi)>8192*np.finfo(float).eps*2*math.pi:raise ValueError('exact one-turn relation must be declared consistently')
    b=-w-a*T;bounds=sorted((b,b+2*a*T));error=abs(F*a)*T**3/6;P=abs(F)*T
    if not all(math.isfinite(x) for x in (*bounds,error,P)):raise FloatingPointError('sweep cell bounds unresolved')
    if F!=0 and (P==0 or F*T/2==0 or (a!=0 and error==0)):
        raise FloatingPointError('nonzero sweep integral/error underflow; no exact-zero certificate')
    return ResonantSweepCell(T,w,F,a,b,bounds[0],bounds[1],complex(F*T/2),float(error),float(P))
