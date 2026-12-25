"""Unknown additive waveforms inside supplied joint input polytopes.

Vertices specify COMPLETE real [du5,df2] vectors, not independent coordinate
ranges and not a probability distribution. Actual residuals may vary
measurably inside their convex hull throughout each declared time window.
Use convexity of the existing forcing dual norm and directional support of
content-center rates. No input trace, noise spectrum, material/coupling law
or statistical independence is inferred. Fixed positive tangent only.
Floating evaluations are NOT interval/outward-rounded certificates.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from forced_content_budget import forcing_dual_norm,content_center
from constrained_delay_energy import content_readout_dual_norms
from multitone_content_bound import (MultitoneBound,MultitoneReadoutBound,
    multitone_readout_bound)


@dataclass(frozen=True)
class PolytopicMultitoneEnvelope:
    baseline: MultitoneReadoutBound
    times: np.ndarray
    residual_vertices: tuple
    vertex_content_rates: tuple
    vertex_dual_norms: tuple
    segment_dose_rate_caps: np.ndarray
    segment_center_rate_lower: np.ndarray
    segment_center_rate_upper: np.ndarray
    dose_caps: np.ndarray
    residual_norm_caps: np.ndarray
    residual_excess_energy_caps: np.ndarray
    drifted_readout_center_lower: np.ndarray
    drifted_readout_center_upper: np.ndarray
    tone_absolute_allowance: np.ndarray
    readout_radii: np.ndarray
    endpoint_absolute_caps: np.ndarray
    prefix_absolute_caps: np.ndarray
    zero_residual_after_declared: bool
    after_profile_absolute_cap: object
    all_time_absolute_cap: object


def polytopic_multitone_envelope(bound,durations,residual_vertices,observable,
                                observable_name,*,zero_residual_after=False):
    """Cover ALL measurable residuals r(t) in conv(V_k) on window k.

    beta is a convex seminorm, so beta(r)<=max_vertex beta(v)=b_k.
    For each readout row, a(v)=R center(component_sum(du(v))) is LINEAR;
    min_vertex a(v)<=a(r)<=max_vertex a(v). Integrate these SIGNED row
    supports directly; NEVER propagate a coordinate box of component content
    and reconstruct a joint fictitious source. Lower/upper readout supports
    are marginal bounds, not a jointly attainable output box.

    E_res<=.5*(sqrt(2*Ebar)+sum h_k*b_k)^2. Bound actual node readouts by
    max(abs(center_lower),abs(center_upper))+tone_allowance+dual_radius.
    Per-window support/dose envelopes are affine; their absolute cap is
    convex, so endpoint maxima cover each ENTIRE window, including arbitrary
    within-window variation. No phase grid or time sampling proves coverage.

    Future caps require explicit zero residual after the last window. The
    supplied nominal tones CONTINUE and all accumulated uncertainty, energy
    and occupied histories remain. Without closure: finite horizon ONLY.
    Amplitude-bounded persistent forcing need not yield bounded response.
    """
    if not isinstance(bound,MultitoneBound):raise ValueError('supplied multitone bound required')
    if not isinstance(zero_residual_after,(bool,np.bool_)):
        raise ValueError('explicit Boolean zero-residual-after declaration required')
    d=real(durations)
    if d.ndim!=1 or not len(d) or np.any(d<=0):raise ValueError('positive finite window durations required')
    try:raw=tuple(residual_vertices)
    except TypeError:raise ValueError('one nonempty joint vertex array per window required') from None
    if len(raw)!=len(d):raise ValueError('one joint input polytope per declared window required')
    vertices=[]
    for value in raw:
        V=real(value)
        if V.ndim!=2 or V.shape[1]!=7 or not len(V):
            raise ValueError('nonempty joint vertices with columns du5,df2 required')
        vertices.append(V)
    R=real(observable);base=multitone_readout_bound(bound,R,observable_name)
    g=bound.initial_analysis.geometry;norms=content_readout_dual_norms(g,R)
    times=[0.];doses=[0.];lo=[base.constant_center];hi=[base.constant_center]
    betas=[];content_rates=[];bmax=[];amin=[];amax=[]
    for h,V in zip(d,vertices):
        rates=real([[np.sum(v[list(c.nodes)]) for c in g.components] for v in V])
        beta=real([forcing_dual_norm(g,v[:5],v[5:]) for v in V])
        output_rates=real([R@content_center(g,k) for k in rates])
        low=np.min(output_rates,axis=0);high=np.max(output_rates,axis=0);b=float(np.max(beta))
        content_rates.append(rates);betas.append(beta);bmax.append(b);amin.append(low);amax.append(high)
        lo.append(lo[-1]+h*low);hi.append(hi[-1]+h*high)
        doses.append(doses[-1]+h*b);times.append(times[-1]+h)
    dose=real(doses);lo=real(lo);hi=real(hi)
    amplitude=real(math.sqrt(2)*math.sqrt(bound.uniform_excess_ceiling)+dose)
    energies=real(.5*amplitude*amplitude)
    tones=real(np.sum(base.pattern_content_amplitudes+base.pattern_particular_amplitudes,axis=0))
    radii=real(amplitude[:,None]*norms[None,:])
    endpoints=real(np.maximum(np.abs(lo),np.abs(hi))+tones[None,:]+radii)
    prefix=real(np.maximum.accumulate(endpoints,axis=0));zero=bool(zero_residual_after)
    return PolytopicMultitoneEnvelope(base,real(times),tuple(vertices),tuple(content_rates),
        tuple(betas),real(bmax),real(amin),real(amax),dose,amplitude,energies,lo,hi,tones,
        radii,endpoints,prefix,zero,real(endpoints[-1]) if zero else None,
        real(prefix[-1]) if zero else None)
