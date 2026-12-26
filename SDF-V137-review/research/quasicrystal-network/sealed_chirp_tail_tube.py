"""Causal tail tubes and asymptotically FREE motion, NOT relaxation.

Same wave-free positive reference as stages48/49. Retain the actual state at
an absolute anchor T; compare its future with its own unforced continuation.
Remaining weighted variation is an independently justified future contract.
No source is cut off, no field/history reset, and no equilibrium is selected.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from shared_phasor_multitone_tail import _partition
from sealed_rotating_force_bound import _data
from sealed_weighted_modulation import (sealed_weighted_modulation_bound,
    square_time_jump_budget,SealedWeightedModulationBound)


def first_square_jump_after(scale,anchor_time):
    """First n>=1 with scale*n²>anchor, with exact rational float comparison.

    The future variation interval is OPEN at the retained anchor. A jump at
    the anchor is already in the right-continuous command, not a future atom.
    Avoid sqrt rounding that would omit a jump just after the anchor.
    """
    T=float(_data(scale,()));r=float(_data(anchor_time,()))
    if T<=0 or r<0:raise ValueError('positive schedule scale and nonnegative anchor required')
    ratio=Fraction(r)/Fraction(T)
    return math.isqrt(ratio.numerator//ratio.denominator)+1


def square_time_tail_budget(curvature,linear_rate,scale,anchor_time):
    """Future integral_(anchor,infty) w(a,b;r)|dc| for jumps ONLY at scale*n².

    Same schedule/admission contract as stage49; arbitrary unit jumps <=2.
    For N=first future index, sum_(n=N)^infty 1/n² <= min(zeta2,1/N+1/N²).
    Thus this supplied mathematical schedule has tail caps O(anchor^-1/2).
    It is not a physical clock, noise model, or estimate from observed data.
    """
    total=square_time_jump_budget(curvature,linear_rate,scale)
    N=first_square_jump_after(scale,anchor_time)
    inv=float(Fraction(1,N))
    value=total*min(1.,(inv+inv*inv)/(math.pi*math.pi/6))
    if not math.isfinite(value) or value<=0:raise FloatingPointError('positive weighted tail budget unresolved; no underflow-to-zero certificate')
    return float(value)


@dataclass(frozen=True)
class SealedChirpTailTube:
    anchor_time: float
    shifted_source_bound: SealedWeightedModulationBound
    original_curvatures: np.ndarray
    original_linear_rates: np.ndarray
    observable: np.ndarray
    unforced_deviation_caps: np.ndarray
    limiting_center_lower: np.ndarray
    limiting_center_upper: np.ndarray
    local_rotating_amplitude_centers: np.ndarray
    local_rotating_amplitude_radii: np.ndarray
    modal_radius_lower: np.ndarray
    future_energy_lower: float
    future_energy_upper: float
    energy_change_absolute_cap: float


def sealed_chirp_tail_tube(analysis_at_anchor,anchor_time,frequencies,modes,
                            curvatures,linear_rates,source_phasors,modulation_groups,
                            remaining_sideband_variation_caps,
                            remaining_center_variation_caps,observable,observable_name):
    """All-future tube from ACTUAL state at absolute T, not from a fitted limit.

    Original carrier a*t²+b*t becomes a*tau²+(b+2*a*T)*tau; its constant
    phase is absorbed into the unknown UNIT common group modulator. Supplied
    Krem bound integral_(T,infty) C(a,b-/+omega+2*a*r)|dc|(r), and similarly
    the unshifted center. Do NOT reuse a spent budget as remaining variation.

    B(T) bounds each rotating source integral from T to EVERY future time;
    H(T) bounds the center increment. For free evolution of the actual state,
    |R(x(T+tau)-xfree_T(tau))|<=H(T)+weights*B(T). Original state/energy stay
    in shifted_source_bound.envelope; no zero-state replacement is made.

    Finite weighted total variation also implies existence of the improper
    source integrals: w(T)->0 and TRUE remaining weighted variation ->0.
    Thus center limits and local rotating amplitude A_T exist. A_T lies in
    disks centered at W(T), radii B(T); limit-center rows lie in retained
    center(T)+[-H,H]. Bounds also hold for every intermediate future prefix.
    Loose supplied caps need not shrink; narrowing a numerical tube requires
    a justified family of caps tending to zero, not merely bounded caps.

    Energy lower=.5 sum max(|W(T)|-B,0)^2, upper=.5 sum(|W(T)|+B)^2.
    A positive lower bound rules out rest, not a continuing energy supply or
    stress resonance. Floats are evaluations, NOT outward-rounded proofs.
    """
    T=float(_data(anchor_time,()))
    if T<0:raise ValueError('nonnegative absolute anchor required')
    a=_data(curvatures);b=_data(linear_rates)
    if a.ndim!=1 or not len(a) or b.shape!=a.shape:raise ValueError('matched nonempty carrier vectors required')
    groups=_partition(modulation_groups,len(a))
    for ids in groups:
        if any(a[j]!=a[ids[0]] or b[j]!=b[ids[0]] for j in ids):
            raise ValueError('shared groups require EXACT original carriers before local floating shifts')
    with np.errstate(over='ignore',invalid='ignore'):shifted=b+2*a*T
    if not np.all(np.isfinite(shifted)):raise FloatingPointError('local carrier shift unresolved')
    R=_data(observable)
    result=sealed_weighted_modulation_bound(analysis_at_anchor,frequencies,modes,
        a,shifted,source_phasors,groups,remaining_sideband_variation_caps,
        remaining_center_variation_caps,R,observable_name)
    e=result.envelope;B=e.primitive_caps;H=e.center_increment_upper;r=e.initial_modal_radii
    radius_lower=real(np.maximum(r-B,0.))
    lower=.5*float(radius_lower@radius_lower)
    delta=float(r@B+.5*(B@B))
    if not math.isfinite(lower) or not math.isfinite(delta):raise FloatingPointError('future energy tube unresolved')
    deviation=real(H+e.modal_readout_norms@B)
    W=_complex_array(e.initial_modal_velocities+1j*e.frequencies*e.initial_modal_coordinates)
    return SealedChirpTailTube(T,result,a,b,R,deviation,e.center_readout_lower,e.center_readout_upper,
        W,B,radius_lower,lower,e.excess_energy_cap,delta)


def unforced_continuation(tube,elapsed_times):
    """Physical p5/v2/q2 of the comparison orbit, retaining the actual anchor.

    This is NOT the forced trajectory or a computed limiting orbit. Only
    rows R carried by the tube have the reported forced-minus-free bounds.
    """
    if not isinstance(tube,SealedChirpTailTube):raise ValueError('declared tail tube required')
    times=_data(elapsed_times)
    if times.ndim!=1 or not len(times) or np.any(times<0):raise ValueError('nonempty nonnegative elapsed-time vector required')
    e=tube.shifted_source_bound.envelope;a=e.initial_analysis;t=a.geometry.tangent
    with np.errstate(over='ignore',invalid='ignore'):phase=np.outer(times,e.frequencies)
    if not np.all(np.isfinite(phase)):raise FloatingPointError('free continuation phase unresolved')
    W=np.exp(1j*phase)*tube.local_rotating_amplitude_centers
    P=np.vstack((-(t.G@e.modes)/t.C[:,None],np.zeros((2,2)),e.modes))
    V=np.vstack((np.zeros((5,2)),e.modes,np.zeros((2,2))))
    return real(a.center_state+(W.imag/e.frequencies)@P.T+W.real@V.T)
