"""Variable source-cell clocks: bounded variation of the JOINT response.

This is the positive SEALED WAVE-FREE reference, not an extracted SDF clock.
Local phase gaps alone do not suffice. The all-future factorization and
variation budgets below are independent input contracts, never inferred
from a finite prefix or a small floating residual. Physical state survives.
"""
from dataclasses import dataclass
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from sealed_rotating_force_bound import _data
from sealed_rotating_source_bound import sealed_rotating_source_bound,SealedRotatingSourceBound


@dataclass(frozen=True)
class ClockResponseBudget:
    initial_caps: np.ndarray
    absolute_caps: np.ndarray
    variation_caps: np.ndarray


def response_budget_from_gap(initial_integral_caps,integral_absolute_caps,
                              integral_variation_caps,phase_variation_caps,phase_gap_lower):
    """Optional sufficient budget; keep joint A variation instead when known.

    Given |D0|<=d0, sup|Dn|<=M, TV(D)<=VD, TV(q)<=Vq and
    inf|1-q|>=eta>0: |A0|<=d0/eta, sup|A|<=M/eta,
    TV(A)<=VD/eta+M*Vq/eta² for A=D/(1-q).
    These are all-future premises, NOT measurements from finite samples.
    """
    d0=_data(initial_integral_caps,(2,));M=_data(integral_absolute_caps,(2,))
    VD=_data(integral_variation_caps,(2,));Vq=_data(phase_variation_caps,(2,));eta=_data(phase_gap_lower,(2,))
    if np.any(d0<0) or np.any(M<d0) or np.any(VD<0) or np.any(Vq<0) or np.any(eta<=0) or np.any(eta>2):
        raise ValueError('nonnegative future budgets, d0<=M and gap in (0,2] required')
    return ClockResponseBudget(real(d0/eta),real(M/eta),real(VD/eta+M*Vq/eta**2))


@dataclass(frozen=True)
class ClockVariationBound:
    initial: SealedRotatingSourceBound
    envelope: SealedRotatingSourceBound
    minimum_cell_duration: float
    initial_response_caps: np.ndarray
    response_absolute_caps: np.ndarray
    response_variation_caps: np.ndarray
    uniform_cell_prefix_caps: np.ndarray
    mismatch_primitive_caps: np.ndarray
    source_center_lower: np.ndarray
    source_center_upper: np.ndarray
    mismatch_center_lower: np.ndarray
    mismatch_center_upper: np.ndarray
    primitive_caps: np.ndarray


def sealed_clock_variation(analysis,frequencies,modes,minimum_cell_duration,
                             initial_response_caps,response_absolute_caps,response_variation_caps,
                             uniform_cell_prefix_caps,source_center_lower,source_center_upper,
                             mismatch_primitive_caps,mismatch_center_lower,mismatch_center_upper,
                             observable,observable_name):
    """Conditional all-time bound for cells [t_n,t_(n+1)), Tn>=Tmin>0.

    Real source =(-1)^n*s_n(t-t_n)+residual(t). Shapes may now differ.
    Dn=int_0^Tn exp(-i*w*tau)d_n(tau)dtau; qn=-exp(-i*w*Tn).
    Require an independently justified JOINT factorization Dn=(1-qn)An,
    with |A0|<=a0, sup|An|<=M, sum|A_(n+1)-An|<=V, and a uniform
    within-cell primitive bound P. A can exist even when q=1 if D=0;
    no division, local positive gap or rounding is required by this theorem.

    r0=1,r_(n+1)=qn*rn gives
      I(t_n)=A0-r_n*A_(n-1)+sum_(k=1)^(n-1)r_k*(Ak-A_(k-1)).
    Thus B=a0+M+V+P+E bounds EVERY prefix; E is a separate all-prefix
    residual-source budget. Tmin prevents infinitely many cells before a
    finite time. Center lo/hi MUST bound cumulative source-center increments
    for ALL times, not single-cell endpoints; variable durations do not
    automatically cancel the centers. Residual center intervals are separate.

    All contracts concern the SAME actual input, not independent errors.
    Finite samples cannot establish future V/P/center/Tmin premises.
    """
    Tmin=float(_data(minimum_cell_duration,()))
    if Tmin<=0:raise ValueError('positive all-future cell-duration lower bound required')
    R=_data(observable);m=len(R);zero=np.zeros(m)
    base=sealed_rotating_source_bound(analysis,frequencies,modes,[0.,0.],zero,zero,R,observable_name)
    a0=_data(initial_response_caps,(2,));M=_data(response_absolute_caps,(2,));V=_data(response_variation_caps,(2,))
    P=_data(uniform_cell_prefix_caps,(2,));E=_data(mismatch_primitive_caps,(2,))
    lo=_data(source_center_lower,(m,));hi=_data(source_center_upper,(m,))
    elo=_data(mismatch_center_lower,(m,));ehi=_data(mismatch_center_upper,(m,))
    if np.any(a0<0) or np.any(M<a0) or np.any(V<0) or np.any(P<0) or np.any(E<0):
        raise ValueError('nonnegative future caps with initial response cap<=absolute cap required')
    if np.any(lo>0) or np.any(hi<0) or np.any(elo>0) or np.any(ehi<0):
        raise ValueError('ALL-PREFIX signed center increment intervals must include zero')
    B=real(a0+M+V+P+E)
    envelope=sealed_rotating_source_bound(analysis,base.frequencies,base.modes,B,lo+elo,hi+ehi,R,observable_name)
    return ClockVariationBound(base,envelope,Tmin,a0,M,V,P,E,lo,hi,elo,ehi,B)


@dataclass(frozen=True)
class ClockPrefixAccount:
    initial: SealedRotatingSourceBound
    durations: np.ndarray
    boundary_times: np.ndarray
    cell_integrals: np.ndarray
    cell_responses: np.ndarray
    phase_weights: np.ndarray
    rotating_primitives: np.ndarray
    abel_primitives: np.ndarray
    factorization_residuals: np.ndarray
    response_absolute_caps: np.ndarray
    response_prefix_variation: np.ndarray
    modal_state_values: np.ndarray
    excess_energy_values: np.ndarray
    readout_center_values: np.ndarray


def clock_prefix_account(analysis,frequencies,modes,durations,cell_integrals,cell_responses,
                           center_cell_increments,observable,observable_name):
    """FINITE declared prefix, not an all-future certificate or error disk.

    D and A are supplied separately. State values use DIRECT D sums even if
    D!=(1-q)A. Residuals and Abel sums are diagnostics only; a tiny floating
    residual NEVER establishes the exact factorization or future variation.
    center_cell_increments are signed R-center increments of the ACTUAL
    source cells, including (-1)^n, not the unsigned canonical s_n cells.
    No unprovided intracycle behavior or continuation is invented.
    """
    R=_data(observable);zero=np.zeros(len(R))
    base=sealed_rotating_source_bound(analysis,frequencies,modes,[0.,0.],zero,zero,R,observable_name)
    T=_data(durations)
    if T.ndim!=1 or not len(T) or np.any(T<=0):raise ValueError('nonempty vector of positive common-clock cell durations required')
    N=len(T);D=_data(cell_integrals,(N,2),complex_data=True);A=_data(cell_responses,(N,2),complex_data=True)
    centers=_data(center_cell_increments,(N,len(R)))
    times=np.r_[0.,np.cumsum(T)]
    if not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):raise FloatingPointError('finite resolved strictly increasing boundary times required')
    angles=T[:,None]*base.frequencies
    if not np.all(np.isfinite(angles)):raise FloatingPointError('cell phases unresolved')
    q=-np.exp(-1j*angles);r=np.ones((N+1,2),complex);direct=np.zeros_like(r);abel=np.zeros_like(r)
    correction=np.zeros(2,complex)
    for k in range(N):
        r[k+1]=r[k]*q[k];direct[k+1]=direct[k]+r[k]*D[k]
        if k:correction+=r[k]*(A[k]-A[k-1])
        abel[k+1]=A[0]-r[k+1]*A[k]+correction
    residual=_complex_array(D-(1-q)*A)
    variation=np.vstack((np.zeros(2),np.cumsum(abs(np.diff(A,axis=0)),axis=0)))
    rotation=(-1.)**np.arange(N+1)[:,None]*r.conjugate()
    W0=base.initial_modal_velocities+1j*base.frequencies*base.initial_modal_coordinates
    W=_complex_array(rotation*(W0+direct));energy=real(.5*np.sum(abs(W)**2,axis=1))
    center=real(base.initial_readout_centers+np.vstack((zero,np.cumsum(centers,axis=0))))
    return ClockPrefixAccount(base,T,real(times),D,A,_complex_array(r),_complex_array(direct),_complex_array(abel),
        residual,real(np.max(abs(A),axis=0)),real(variation),W,energy,center)
