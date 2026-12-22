"""Imperfect source-clock factorization: retain, bound, NEVER erase defects.

Defects are algebraic cell-integral remainders, not physical state kicks.
Their rotating partial sums need an independent all-future budget. The
primary intracycle prefix bound must cover the ACTUAL imperfect source.
All routines evaluate conditional formulas in floats, not outward-rounded
interval certificates, and do not identify an SDF timing/noise/material law.
"""
from dataclasses import dataclass
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from sealed_rotating_force_bound import _data
from sealed_rotating_source_bound import sealed_rotating_source_bound,SealedRotatingSourceBound


@dataclass(frozen=True)
class ClockDefectBound:
    initial: SealedRotatingSourceBound
    envelope: SealedRotatingSourceBound
    minimum_cell_duration: float
    initial_response_caps: np.ndarray
    response_absolute_caps: np.ndarray
    response_variation_caps: np.ndarray
    defect_rotating_prefix_caps: np.ndarray
    actual_cell_prefix_caps: np.ndarray
    mismatch_primitive_caps: np.ndarray
    source_center_lower: np.ndarray
    source_center_upper: np.ndarray
    mismatch_center_lower: np.ndarray
    mismatch_center_upper: np.ndarray
    primitive_caps: np.ndarray


def sealed_clock_defect_bound(analysis,frequencies,modes,minimum_cell_duration,
                                initial_response_caps,response_absolute_caps,response_variation_caps,
                                defect_rotating_prefix_caps,actual_cell_prefix_caps,
                                source_center_lower,source_center_upper,mismatch_primitive_caps,
                                mismatch_center_lower,mismatch_center_upper,observable,observable_name):
    """Stage54 with rho_n=D_n-(1-q_n)A_n, not exact factorization.

    q_n=-exp(-iomega*Tn),r0=1,r_(n+1)=q_n*r_n. Reference A is algebraic,
    NOT a replacement physical state/source. Given a0,M,TV(A)<=V and
      sup_N |sum_(n<N) r_n*rho_n|<=K,
    EVERY-time primitive cap is B=a0+M+V+K+Pactual+E. K is not a single
    cell's error cap or a claim of fresh independent noise. It can be finite
    even if sum|rho_n| is infinite through known coherent cancellation.

    Pactual bounds all within-cell prefixes of the ACTUAL primary source,
    including its factorization defect. Zero boundary defect says nothing
    about intracycle motion. E is reserved for a SEPARATE ordinary additive
    source not already included in D/Pactual. Never reinterpret rho as a
    delta impulse or an all-time source budget, and never double-count it.
    Signed cumulative center intervals and positive all-future Tmin remain
    independent premises. No finite prefix proves any future K/P/center law.
    """
    Tmin=float(_data(minimum_cell_duration,()))
    if Tmin<=0:raise ValueError('positive independent all-future duration lower bound required')
    R=_data(observable);m=len(R);zero=np.zeros(m)
    base=sealed_rotating_source_bound(analysis,frequencies,modes,[0.,0.],zero,zero,R,observable_name)
    a0=_data(initial_response_caps,(2,));M=_data(response_absolute_caps,(2,));V=_data(response_variation_caps,(2,))
    K=_data(defect_rotating_prefix_caps,(2,));P=_data(actual_cell_prefix_caps,(2,));E=_data(mismatch_primitive_caps,(2,))
    lo=_data(source_center_lower,(m,));hi=_data(source_center_upper,(m,))
    elo=_data(mismatch_center_lower,(m,));ehi=_data(mismatch_center_upper,(m,))
    if np.any(a0<0) or np.any(M<a0) or np.any(V<0) or np.any(K<0) or np.any(P<0) or np.any(E<0):
        raise ValueError('nonnegative independent future caps with a0<=M required')
    if np.any(lo>0) or np.any(hi<0) or np.any(elo>0) or np.any(ehi<0):
        raise ValueError('ALL-PREFIX signed center increment intervals must contain zero')
    B=real(a0+M+V+K+P+E)
    envelope=sealed_rotating_source_bound(analysis,base.frequencies,base.modes,B,lo+elo,hi+ehi,R,observable_name)
    return ClockDefectBound(base,envelope,Tmin,a0,M,V,K,P,E,lo,hi,elo,ehi,B)


@dataclass(frozen=True)
class ClockDefectDisks:
    nominal_durations: np.ndarray
    duration_errors: np.ndarray
    phase_centers: np.ndarray
    phase_error_caps: np.ndarray
    defect_centers: np.ndarray
    defect_error_caps: np.ndarray
    defect_absolute_caps: np.ndarray


def clock_defect_disks(frequencies,nominal_durations,duration_errors,
                        integral_centers,integral_errors,response_centers,response_errors):
    """Finite INPUT uncertainty propagation, not future/timing inference.

    Same real duration interval is used by both modes. With |T-That|<=dt,
    qhat=-exp(-iw*That), epsq=min(2,w*dt). All actual durations must be
    positive. D/A disks must ALREADY hold uniformly over those durations;
    changing T does not justify reusing a zero D error from nominal T.

    rhohat=Dhat-(1-qhat)Ahat; its disk radius is
      epsD+|1-qhat|*epsA+epsq*(|Ahat|+epsA).
    The last product term is essential. No statistical independence or
    cancellation of shared errors is inferred. Arithmetic is floating,
    not certified outward rounding. Supplied uncertainty radii/premises
    require independent justification beyond quadrature/fit residuals.
    """
    w=_data(frequencies,(2,));T=_data(nominal_durations)
    if np.any(w<=0) or T.ndim!=1 or not len(T) or np.any(T<=0):raise ValueError('positive fixed reference frequencies and duration vector required')
    N=len(T);dt=_data(duration_errors,(N,))
    D=_data(integral_centers,(N,2),complex_data=True);ed=_data(integral_errors,(N,2))
    A=_data(response_centers,(N,2),complex_data=True);ea=_data(response_errors,(N,2))
    if np.any(dt<0) or np.any(T-dt<=0) or np.any(ed<0) or np.any(ea<0):raise ValueError('nonnegative uncertainty caps and strictly positive duration intervals required')
    angle=T[:,None]*w
    if not np.all(np.isfinite(angle)):raise FloatingPointError('nominal cell phases unresolved')
    q=_complex_array(-np.exp(-1j*angle));eq=real(np.minimum(2.,dt[:,None]*w))
    rho=_complex_array(D-(1-q)*A);er=real(ed+abs(1-q)*ea+eq*(abs(A)+ea))
    return ClockDefectDisks(T,dt,q,eq,rho,er,real(abs(rho)+er))


@dataclass(frozen=True)
class AbsoluteDefectBudget:
    prefix_absolute_sums: np.ndarray
    remaining_absolute_caps: np.ndarray
    rotating_prefix_caps: np.ndarray


def defect_budget_from_disks(disks,remaining_absolute_caps):
    """Safe L1 route: finite sum of disk caps PLUS independent future tail.

    The tail argument is REQUIRED, including an explicit zero only when a
    zero future tail is independently justified. No future is extrapolated.
    This sufficient route may lose genuine common-error cancellations.
    """
    if not isinstance(disks,ClockDefectDisks):raise ValueError('finite declared clock-defect disks required')
    tail=_data(remaining_absolute_caps,(2,))
    if np.any(tail<0):raise ValueError('nonnegative independently justified future absolute-defect caps required')
    prefix=real(np.sum(disks.defect_absolute_caps,axis=0))
    return AbsoluteDefectBudget(prefix,tail,real(prefix+tail))


def square_defect_tail_caps(coefficients,first_index):
    """Declared |rho_n|<=C/(n+1)^2, tail n>=N: <=2C if N0, else C/N.

    Real-variable integral comparison proves the formula; no finite prefix
    establishes the decay law. Refuse underflow masquerading as zero tail.
    """
    C=_data(coefficients,(2,))
    if np.any(C<0) or isinstance(first_index,(bool,np.bool_)) or not isinstance(first_index,(int,np.integer)) or first_index<0 or first_index>2**53:
        raise ValueError('nonnegative coefficients and resolved nonnegative integer first index required')
    with np.errstate(over='ignore',under='ignore'):
        cap=2*C if first_index==0 else C/first_index
    if not np.all(np.isfinite(cap)) or np.any((C>0)&(cap==0)):raise FloatingPointError('nonzero future defect budget unresolved; no zero-tail certificate')
    return real(cap)
