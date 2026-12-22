"""Bipolar WHOLE-source cells: cancellation is phase-selective, not damping.

s(nT+tau)=(-1)^n s0(tau)+residual(t). This is an explicitly supplied
seven-source control, not an identified flap/pressure/torsion/Berry law.
The SAME uncertain cell is reversed: its errors are correlated, not fresh
independent errors. Physical state and history are never reset.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from sealed_rotating_force_bound import _data
from sealed_rotating_source_bound import sealed_rotating_source_bound
from sealed_periodic_cell import sealed_periodic_cell,PeriodicCellBound,CellSamples


@dataclass(frozen=True)
class BipolarCellBound:
    base_period: float
    half_turns: tuple
    pair_cell: PeriodicCellBound
    base_integral_centers: np.ndarray
    base_integral_errors: np.ndarray
    base_prefix_caps: np.ndarray
    base_center_increment: np.ndarray
    base_center_errors: np.ndarray
    base_center_prefix_lower: np.ndarray
    base_center_prefix_upper: np.ndarray
    mismatch_primitive_caps: np.ndarray
    mismatch_center_lower: np.ndarray
    mismatch_center_upper: np.ndarray
    global_primitive_caps: tuple
    global_excess_energy_cap: object
    global_envelope: object


def sealed_bipolar_cell(analysis,frequencies,modes,base_period,half_turns,
                         cycle_integral_centers,cycle_integral_errors,cycle_prefix_caps,
                         center_cycle_increment,center_cycle_errors,center_prefix_lower,
                         center_prefix_upper,mismatch_primitive_caps,
                         mismatch_center_lower,mismatch_center_upper,observable,observable_name):
    """Exact half-turn declarations omega_j*T=pi*h_j, positive INTEGER h_j.

    Admission is restricted to these supplied exact relations, not arbitrary
    detuning; float residuals are only consistency checks. Source sign reverses
    the COMPLETE real volume5/force2 pattern, not selected ports independently.

    Put z=(-1)^h. Two-cell rotating integral is (1-z)D: EXACT0 for even h,
    2D for odd h. Common-cell uncertainty cancels in the even case; adding two
    independent error disks would wrongly destroy this exact relation. Pair
    prefixes <=|Dhat|+err+P. Pair center increment is EXACT0 regardless of mu,
    with prefix union [lo,hi] and [mu-err-hi,mu+err-lo]. Reuse stage51 at2T.

    Residual sources are ordinary additive seven-inputs. Supplied E bounds
    |integral_0^t exp(-iomega*s)delta_d(s)ds| for EVERY t>=0; center lo/hi are
    independent all-prefix increments. These are NOT per-cell error amplitudes
    or budgets inferred from observed sign balance. A persistent tiny bias can
    violate them. Finite E cannot remove genuine asymptotic secular growth.
    """
    T=float(_data(base_period,()))
    if T<=0 or not math.isfinite(2*T):raise ValueError('resolved positive base period required')
    try:turns=tuple(half_turns)
    except TypeError:raise ValueError('two exact positive integer half-turn declarations required') from None
    if len(turns)!=2 or any(isinstance(h,(bool,np.bool_)) or not isinstance(h,(int,np.integer)) or h<1 for h in turns):
        raise ValueError('two exact positive INTEGER half-turn declarations required')
    R=_data(observable);m=len(R)
    D=_data(cycle_integral_centers,(2,),complex_data=True);err=_data(cycle_integral_errors,(2,));P=_data(cycle_prefix_caps,(2,))
    mu=_data(center_cycle_increment,(m,));muerr=_data(center_cycle_errors,(m,))
    lo=_data(center_prefix_lower,(m,));hi=_data(center_prefix_upper,(m,))
    E=_data(mismatch_primitive_caps,(2,));elo=_data(mismatch_center_lower,(m,));ehi=_data(mismatch_center_upper,(m,))
    if np.any(err<0) or np.any(P<0) or np.any(muerr<0) or np.any(E<0):raise ValueError('nonnegative base/error/all-prefix mismatch caps required')
    if np.any(np.abs(D)+err>P):raise ValueError('base endpoint disks must lie within prefix caps')
    if np.any(lo>0) or np.any(hi<0) or np.any(mu-muerr<lo) or np.any(mu+muerr>hi):raise ValueError('base center prefixes must include zero and endpoint intervals')
    if np.any(elo>0) or np.any(ehi<0):raise ValueError('all-prefix mismatch center intervals must include zero')
    factor=np.array([0. if int(h)%2==0 else 2. for h in turns])
    pairD=_complex_array(factor*D);pairerr=real(factor*err);pairP=real(np.abs(D)+err+P)
    pairlo=real(np.minimum(lo,mu-muerr-hi));pairhi=real(np.maximum(hi,mu+muerr-lo));zero=np.zeros(m)
    pair=sealed_periodic_cell(analysis,frequencies,modes,2*T,turns,[0.,0.],pairD,pairerr,pairP,
        zero,zero,pairlo,pairhi,R,observable_name)
    caps=tuple(None if b is None else float(b+e) for b,e in zip(pair.global_primitive_caps,E))
    envelope=None;energy=None
    if all(b is not None for b in caps):
        envelope=sealed_rotating_source_bound(analysis,pair.initial.frequencies,pair.initial.modes,caps,
            pairlo+elo,pairhi+ehi,R,observable_name)
        energy=envelope.excess_energy_cap
    return BipolarCellBound(T,tuple(int(h) for h in turns),pair,D,err,P,mu,muerr,lo,hi,E,elo,ehi,caps,energy,envelope)


def bipolar_stroboscopic_bounds(cell,base_cycles):
    """Bounds at ORIGINAL half-cell boundaries, including odd boundaries.

    Effective sum is sum(-z)^k: parity-bounded for even h, n for odd h.
    Actual physical W still rotates by z^(-n); initial phase is retained.
    Common unknown mu/D cancels at even endpoints of a balanced pair only
    when the appropriate modal phase permits it. Additive residual errors
    need not cancel, and are bounded by their independent all-prefix budgets.
    """
    if not isinstance(cell,BipolarCellBound):raise ValueError('declared bipolar cell required')
    try:ns=tuple(base_cycles)
    except TypeError:raise ValueError('nonempty integer base-cycle indices required') from None
    if not ns or any(isinstance(n,(bool,np.bool_)) or not isinstance(n,(int,np.integer)) or n<0 or n>2**53 for n in ns):raise ValueError('resolved nonnegative integer base-cycle indices required')
    n=np.asarray(ns,dtype=float);odd=np.array([int(x)%2 for x in ns],dtype=float);positive=(n>0).astype(float)
    base=cell.pair_cell.initial;w=base.frequencies;W0=base.initial_modal_velocities+1j*w*base.initial_modal_coordinates
    S=np.empty((len(n),2));rot=np.empty_like(S)
    for j,h in enumerate(cell.half_turns):
        if h%2==0:S[:,j]=odd;rot[:,j]=1.
        else:S[:,j]=n;rot[:,j]=1-2*odd
    nominal=_complex_array(rot*(W0+S*cell.base_integral_centers))
    radii=real(S*cell.base_integral_errors+positive[:,None]*cell.mismatch_primitive_caps)
    lower=real(.5*np.sum(np.maximum(np.abs(nominal)-radii,0.)**2,axis=1))
    upper=real(.5*np.sum((np.abs(nominal)+radii)**2,axis=1))
    center=base.initial_readout_centers+odd[:,None]*cell.base_center_increment
    spread=odd[:,None]*cell.base_center_errors
    clo=real(center-spread+positive[:,None]*cell.mismatch_center_lower)
    chi=real(center+spread+positive[:,None]*cell.mismatch_center_upper)
    return CellSamples(tuple(int(x) for x in ns),nominal,radii,lower,upper,clo,chi)
