"""Finite ACTUAL-cell horizon with uncertain clocks and source integrals.

Unlike stages54/55 this declares NO infinite-future budget/continuation.
Bounds require uniformly justified source disks and intracycle contracts
for exactly the supplied N cells. Same clock for both given sealed modes.
Float evaluations are NOT outward-rounded interval certificates.
"""
from dataclasses import dataclass
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from sealed_rotating_force_bound import _data
from sealed_rotating_source_bound import sealed_rotating_source_bound,SealedRotatingSourceBound


@dataclass(frozen=True)
class ClockHorizonBound:
    scope: str
    initial: SealedRotatingSourceBound
    cell_count: int
    nominal_boundary_times: np.ndarray
    boundary_time_lower: np.ndarray
    boundary_time_upper: np.ndarray
    boundary_time_error_caps: np.ndarray
    phase_weight_centers: np.ndarray
    phase_weight_error_caps: np.ndarray
    rotating_primitive_centers: np.ndarray
    rotating_primitive_error_caps: np.ndarray
    nominal_modal_state_values: np.ndarray
    modal_state_error_caps: np.ndarray
    boundary_modal_radius_caps: np.ndarray
    boundary_energy_lower_bounds: np.ndarray
    boundary_energy_caps: np.ndarray
    nominal_readout_values: np.ndarray
    boundary_readout_error_caps: np.ndarray
    cell_energy_caps: np.ndarray
    cell_readout_absolute_caps: np.ndarray
    horizon_energy_cap: float
    horizon_readout_absolute_cap: np.ndarray


def sealed_clock_horizon(analysis,frequencies,modes,nominal_durations,duration_errors,
                           integral_centers,integral_errors,actual_cell_prefix_caps,
                           center_increment_centers,center_increment_errors,
                           center_cell_prefix_lower,center_cell_prefix_upper,
                           observable,observable_name):
    """Conditional finite-horizon uncertainty account, NOT a future theorem.

    Real source in actual cell n =(-1)^n*s_n(t-t_n); D is the unsigned
    canonical rotating integral. ALL ordinary source errors are included in
    D/P/center contracts, not separately counted again. |D-Dhat|<=eD must
    hold uniformly over T in That+-dt; dt does not manufacture a D radius.
    P[n] covers every prefix of the actual source cell (including endpoint).

    Center increments are SIGNED increments of R*center of actual source,
    already including (-1)^n. Chat+-eC covers full cell increments; lo/hi
    cover ALL its within-cell center increments relative to its start and
    contain zero. Center uncertainties are accumulated, not silently reset.

    Put delta_t[n]=sum_(k<n)dt[k], er[n]=min(2,w*delta_t[n]),
      Ihat[n]=sum_(k<n)rhat[k]*Dhat[k],
      eI[n]=sum_(k<n)(eD[k]+er[k]*|Dhat[k]|).
    Because ACTUAL r is unit, this requires no er*eD product or statistical
    independence. Physical W at actual t_n is enclosed around
      What[n]=exp(i*w*that_n)*(W0+Ihat[n])
    with eW=eI+er*|W0+Ihat|. Initial-state phase uncertainty is retained.
    Energy uses |W|=|W0+I| and does NOT need the endpoint phase term er.
    Within each actual cell, add P to its start modal-radius cap.

    No A, factorization, total variation, summable tail or infinite-horizon
    stability is assumed. Results are at actual event boundaries/in their
    actual cells, NOT at a common nominal wall time. No extrapolation past
    actual t_N. Fixed supplied modes/frequencies, not material uncertainty.
    """
    R=_data(observable);m=len(R);zero=np.zeros(m)
    base=sealed_rotating_source_bound(analysis,frequencies,modes,[0.,0.],zero,zero,R,observable_name)
    T=_data(nominal_durations)
    if T.ndim!=1 or not len(T) or np.any(T<=0):raise ValueError('nonempty positive nominal duration vector required')
    N=len(T);dt=_data(duration_errors,(N,))
    D=_data(integral_centers,(N,2),complex_data=True);eD=_data(integral_errors,(N,2));P=_data(actual_cell_prefix_caps,(N,2))
    C=_data(center_increment_centers,(N,m));eC=_data(center_increment_errors,(N,m))
    lo=_data(center_cell_prefix_lower,(N,m));hi=_data(center_cell_prefix_upper,(N,m))
    if np.any(dt<0) or np.any(T-dt<=0) or np.any(eD<0) or np.any(P<0) or np.any(eC<0):
        raise ValueError('nonnegative uncertainty/prefix caps and positive duration intervals required')
    if np.any(lo>0) or np.any(hi<0):raise ValueError('signed intracycle center intervals must contain zero')
    if np.any(abs(D)-eD>P):raise ValueError('integral disk and actual intracycle prefix contract are disjoint')
    if np.any(C-eC>hi) or np.any(C+eC<lo):raise ValueError('center endpoint and intracycle contracts are disjoint')
    times=np.r_[0.,np.cumsum(T)];lower=np.r_[0.,np.cumsum(T-dt)];upper=np.r_[0.,np.cumsum(T+dt)];et=np.r_[0.,np.cumsum(dt)]
    if not all(np.all(np.isfinite(x)) for x in (times,lower,upper,et)) or any(np.any(np.diff(x)<=0) for x in (times,lower,upper)):
        raise FloatingPointError('finite resolved strictly increasing boundary-time intervals required')
    angles=times[:,None]*base.frequencies
    if not np.all(np.isfinite(angles)):raise FloatingPointError('nominal boundary phases unresolved')
    r=_complex_array((-1.)**np.arange(N+1)[:,None]*np.exp(-1j*angles))
    er=real(np.minimum(2.,et[:,None]*base.frequencies))
    Ihat=_complex_array(np.vstack((np.zeros(2),np.cumsum(r[:-1]*D,axis=0))))
    eI=real(np.vstack((np.zeros(2),np.cumsum(eD+er[:-1]*abs(D),axis=0))))
    W0=base.initial_modal_velocities+1j*base.frequencies*base.initial_modal_coordinates
    U=W0+Ihat;W=_complex_array(np.exp(1j*angles)*U);eW=real(eI+er*abs(U))
    radius=real(abs(U)+eI);floor=real(.5*np.sum(np.maximum(0.,abs(U)-eI)**2,axis=1));energy=real(.5*np.sum(radius**2,axis=1))
    center=base.initial_readout_centers+np.vstack((zero,np.cumsum(C,axis=0)))
    ecenter=real(np.vstack((zero,np.cumsum(eC,axis=0))))
    t=analysis.geometry.tangent;phi=base.modes;w=base.frequencies
    Q=np.vstack((-(t.G@phi)/t.C[:,None],np.zeros((2,2)),phi));V=np.vstack((np.zeros((5,2)),phi,np.zeros((2,2))))
    readout=real(center+W.real@(R@V).T+(W.imag/w)@(R@Q).T)
    ereadout=real(ecenter+eW@base.modal_readout_norms.T)
    cell_radius=real(radius[:-1]+P);cell_energy=real(.5*np.sum(cell_radius**2,axis=1))
    cell_lower=center[:-1]-ecenter[:-1]+lo;cell_upper=center[:-1]+ecenter[:-1]+hi
    cell_center_cap=np.maximum(abs(cell_lower),abs(cell_upper))
    cell_cap=real(cell_center_cap+cell_radius@base.modal_readout_norms.T)
    return ClockHorizonBound('finite_actual_cell_horizon_only',base,N,real(times),real(lower),real(upper),real(et),r,er,Ihat,eI,W,eW,radius,floor,energy,readout,ereadout,cell_energy,cell_cap,float(np.max(cell_energy)),real(np.max(cell_cap,axis=0)))
