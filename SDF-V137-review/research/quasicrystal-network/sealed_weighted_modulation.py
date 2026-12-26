"""Locally BV unit modulation with FINITE WEIGHTED, not total, variation.

Auxiliary positive SEALED source reference only. A supplied common modulator
acts on an entire coherent seven-source group. Infinite total variation is
allowed when late changes have summable shifted-integral weights. The BV
measure occurs in a proof about an ordinary input integral, NOT as physical
impulses, a state reset, or a new timing/noise law.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from shared_phasor_multitone_tail import _partition
from sealed_rotating_force_bound import _basis,_data,quadratic_primitive_cap
from sealed_rotating_source_bound import _source_maps,sealed_rotating_source_bound,SealedRotatingSourceBound
from constrained_delay_energy import content_readout_dual_norms


def shifted_chirp_weight(curvature,linear_rate,start):
    """Uniform-in-future |integral_start^t exp(i(a*s²+b*s))ds|, t>=start.

    Time shift gives C(a,b+2*a*start). This proven positive weight is
    nonincreasing and eventually O(1/start); it is not a sampled tail.
    """
    a=float(_data(curvature,()));b=float(_data(linear_rate,()));r=float(_data(start,()))
    if a==0 or r<0:raise ValueError('nonzero curvature and nonnegative start required')
    shifted=b+2*a*r
    if not math.isfinite(shifted):raise FloatingPointError('shifted phase scale unresolved')
    return quadratic_primitive_cap(a,shifted)


def square_time_jump_budget(curvature,linear_rate,scale):
    """All-future integral weight*|dc| for unit jumps ONLY at scale*n²,n>=1.

    Caller declares piecewise-constant unit c with no other variation; each
    jump chord is <=2, not an angle in radians. Require first jump beyond
    the stationary point. With d=2|a|scale and lambda=sign(a)*b,
    weight(scale*n²)<=2/[(d+min(lambda,0))*n²]. Sum 2*weight using zeta(2).
    This is a mathematical CONTROL schedule, not a substrate clock law.
    Refusal of an early jump does not diagnose instability (split it off).
    """
    a=float(_data(curvature,()));b=float(_data(linear_rate,()));T=float(_data(scale,()))
    if a==0 or T<=0:raise ValueError('nonzero curvature and positive supplied jump scale required')
    denominator=2*abs(a)*T+min(math.copysign(1.,a)*b,0.)
    if not math.isfinite(denominator) or denominator<=0:raise ValueError('all declared jumps must be beyond the stationary point at resolved scales')
    value=4*(math.pi*math.pi/6)/denominator
    if not math.isfinite(value):raise FloatingPointError('weighted jump budget unresolved')
    return float(value)


@dataclass(frozen=True)
class SealedWeightedModulationBound:
    envelope: SealedRotatingSourceBound
    original_curvatures: np.ndarray
    original_linear_rates: np.ndarray
    original_source_phasors: np.ndarray
    modulation_groups: tuple
    grouped_curvatures: np.ndarray
    grouped_linear_rates: np.ndarray
    grouped_source_phasors: np.ndarray
    weighted_sideband_variation_caps: np.ndarray
    weighted_center_variation_caps: np.ndarray
    positive_sideband_phasors: np.ndarray
    negative_sideband_phasors: np.ndarray
    base_sideband_caps: np.ndarray
    modulated_sideband_caps: np.ndarray
    primitive_caps_by_group: np.ndarray
    base_center_caps: np.ndarray
    modulated_center_caps: np.ndarray
    center_increment_caps_by_group: np.ndarray


def sealed_weighted_modulation_bound(analysis,frequencies,modes,curvatures,linear_rates,
                                      source_phasors,modulation_groups,
                                      weighted_sideband_variation_caps,
                                      weighted_center_variation_caps,observable,observable_name):
    """s=Re sum_G shat_G exp(i(a_G*t²+b_G*t))*c_G(t), |c_G|=1.

    c_G is right-continuous, BV on every FINITE interval; total variation on
    [0,infinity) need not be finite. Same (a,b) within each explicitly SHARED
    modulation group; equal carriers alone do NOT authorize merging groups.
    Initial phases may be unknown. No independence/phase locking is inferred.

    Supplied ALL-FUTURE budgets K_Gj,minus/plus bound integral_(0,infinity)
    C(a,b-/+omega_j+2*a*r)|dc_G|(r). Center budget K_G0 uses C(a,b+2*a*r).
    These have TIME units, NOT the dimensionless units of total variation.
    For J(r,t)=integral_r^t g(s)ds, finite-interval BV integration gives
    integral_0^t c(s)g(s)ds = c(0)J(0,t)+integral_(0,t] J(r,t)dc(r).
    Hence modulus <= C(a,lambda)+K_lambda. Conjugate c has the SAME weights.
    No integral of |g|, derivative of u, physical atom or infinite-past reset.

    Preserve BOTH nonconjugate coefficients H-i omega G and conjH-i omega
    conjG from stage48; use separate shifted weights and an unshifted center
    weight. All initial physical data remain in the stage48 envelope once.
    Budgets are conditional inputs, not verified by finite path samples.
    """
    w,phi,_,_=_basis(analysis,frequencies,modes);R=_data(observable)
    content_readout_dual_norms(analysis.geometry,R)
    a=_data(curvatures);b=_data(linear_rates)
    if a.ndim!=1 or not len(a) or b.shape!=a.shape or np.any(a==0):raise ValueError('matched nonempty curvature/rate vectors with nonzero curvature required')
    F=_data(source_phasors,(len(a),7),complex_data=True);groups=_partition(modulation_groups,len(a))
    K=_data(weighted_sideband_variation_caps,(len(groups),2,2));K0=_data(weighted_center_variation_caps,(len(groups),))
    if np.any(K<0) or np.any(K0<0):raise ValueError('nonnegative all-future weighted variation budgets required')
    ag=[];bg=[];fg=[]
    for ids in groups:
        j=ids[0]
        if any(a[i]!=a[j] or b[i]!=b[j] for i in ids):raise ValueError('exact same quadratic carrier required within a shared modulation group')
        ag.append(a[j]);bg.append(b[j])
        fg.append([complex(math.fsum(float(F[i,k].real) for i in ids),
                           math.fsum(float(F[i,k].imag) for i in ids)) for k in range(7)])
    ag=real(ag);bg=real(bg);fg=_complex_array(fg);centers,_,D=_source_maps(analysis,w,phi)
    positive=_complex_array(fg@D.T);negative=_complex_array(fg.conjugate()@D.T)
    base=real([[[quadratic_primitive_cap(x,y-wj),quadratic_primitive_cap(x,y+wj)] for wj in w] for x,y in zip(ag,bg)])
    modulated=real(base+K)
    by_group=real(.5*(np.abs(positive)*modulated[:,:,0]+np.abs(negative)*modulated[:,:,1]))
    B=real(np.sum(by_group,axis=0));C0=real([quadratic_primitive_cap(x,y) for x,y in zip(ag,bg)])
    modulated0=real(C0+K0);center_phasors=_complex_array(fg@centers.T@R.T)
    center_by_group=real(np.abs(center_phasors)*modulated0[:,None]);H=real(np.sum(center_by_group,axis=0))
    envelope=sealed_rotating_source_bound(analysis,w,phi,B,-H,H,R,observable_name)
    return SealedWeightedModulationBound(envelope,a,b,F,groups,ag,bg,fg,K,K0,positive,negative,
        base,modulated,by_group,C0,modulated0,center_by_group)
