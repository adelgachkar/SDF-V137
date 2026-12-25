"""A supplied finite integral budget replaces an exactly zero residual tail.

After the finite stage40 profile, assume r(T+s)=a(s)*z(s), a>=0,
z(s) in conv(W) for COMPLETE joint real [du5,df2] vertices W, and
integral_0^infinity a(s) ds <= J < infinity. These are FUTURE INPUT DATA,
not inferred decay, damping, noise statistics or a material law. Tones
continue. a need not converge pointwise to zero; narrow late pulses are
allowed. Ordinary measurable integrable functions, not Dirac impulses.
Fixed positive tangent, known initial state/histories. Floating bounds only.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from forced_content_budget import forcing_dual_norm,content_center
from constrained_delay_energy import content_readout_dual_norms
from polytopic_multitone_envelope import PolytopicMultitoneEnvelope,polytopic_multitone_envelope


@dataclass(frozen=True)
class IntegrableMultitoneTail:
    profile: PolytopicMultitoneEnvelope
    tail_vertices: np.ndarray
    tail_mass_cap: float
    tail_vertex_content_rates: np.ndarray
    tail_vertex_dual_norms: np.ndarray
    tail_dose_rate_cap: float
    tail_center_rate_lower: np.ndarray
    tail_center_rate_upper: np.ndarray
    tail_dose_cap: float
    total_dose_cap: float
    residual_norm_cap: float
    residual_excess_energy_cap: float
    mass_endpoint_centers_lower: np.ndarray
    mass_endpoint_centers_upper: np.ndarray
    tail_center_lower: np.ndarray
    tail_center_upper: np.ndarray
    mass_endpoint_readout_radii: np.ndarray
    mass_endpoint_absolute_caps: np.ndarray
    after_profile_absolute_cap: np.ndarray
    all_time_absolute_cap: np.ndarray


def integrable_multitone_tail(bound,durations,residual_vertices,tail_vertices,
                             tail_mass_cap,observable,observable_name):
    """Cover all future tails with the explicitly supplied joint mass budget.

    For spent mass sigma(s)=integral_0^s a in [0,J], convexity gives
    additional dose <= sigma*b, b=max_W beta(v). Signed center rates are
    min/max_W R center(Sdu(v)), computed from whole joint vertices.
    For each row, K(sigma)=max(abs(c_lo+sigma*amin),
    abs(c_hi+sigma*amax))+tone_allowance+(A_T+sigma*b)*dualnorm.
    K is convex: max(K(0),K(J)) covers ALL future time, regardless of when
    the mass is spent. K(J) ALONE is unsafe for a one-sided returning center.
    J is an UPPER bound, not known total mass or a physical end time.

    tail_center_lower/upper include ALL sigma in [0,J], hence include zero
    spending. Fixed-mass endpoint supports are separate fields, not claimed
    actual final states. Rows are marginal bounds, not jointly reachable
    state-box corners. Accumulated profile energy, uncertainty and occupied
    histories are retained, never reset or counted twice. J=0 recovers the
    stage40 zero-tail declaration; J>0 does not require finite-time cutoff.
    This sufficient condition does not prove decay/convergence of the state.
    """
    if isinstance(tail_mass_cap,(bool,np.bool_,str,bytes)):
        raise ValueError('finite nonnegative supplied scalar integral budget required')
    try:J=float(real(tail_mass_cap,()))
    except (TypeError,ValueError,OverflowError):
        raise ValueError('finite nonnegative supplied scalar integral budget required') from None
    if J<0:raise ValueError('finite nonnegative supplied scalar integral budget required')
    W=real(tail_vertices)
    if W.ndim!=2 or W.shape[1]!=7 or not len(W):
        raise ValueError('nonempty joint tail vertices with columns du5,df2 required')
    R=real(observable)
    profile=polytopic_multitone_envelope(bound,durations,residual_vertices,R,observable_name)
    g=bound.initial_analysis.geometry;norms=content_readout_dual_norms(g,R)
    rates=real([[np.sum(v[list(c.nodes)]) for c in g.components] for v in W])
    betas=real([forcing_dual_norm(g,v[:5],v[5:]) for v in W])
    directional=real([R@content_center(g,k) for k in rates])
    amin=real(np.min(directional,axis=0));amax=real(np.max(directional,axis=0))
    b=float(np.max(betas));dose=J*b;total=float(profile.dose_caps[-1])+dose
    amplitude=float(profile.residual_norm_caps[-1])+dose;energy=.5*amplitude*amplitude
    if not all(math.isfinite(v) for v in (b,dose,total,amplitude,energy)):
        raise FloatingPointError('integrable tail budget scale unresolved')
    lo0=profile.drifted_readout_center_lower[-1];hi0=profile.drifted_readout_center_upper[-1]
    lo=real([lo0,lo0+J*amin]);hi=real([hi0,hi0+J*amax])
    rad=real([profile.readout_radii[-1],amplitude*norms])
    endpoints=real(np.maximum(np.abs(lo),np.abs(hi))+profile.tone_absolute_allowance[None,:]+rad)
    after=real(np.max(endpoints,axis=0))
    alltime=real(np.maximum(profile.prefix_absolute_caps[-1],after))
    return IntegrableMultitoneTail(profile,W,J,rates,betas,b,amin,amax,dose,total,
        amplitude,energy,lo,hi,real(np.min(lo,axis=0)),real(np.max(hi,axis=0)),rad,
        endpoints,after,alltime)
