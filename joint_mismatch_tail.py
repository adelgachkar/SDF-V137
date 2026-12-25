"""Joint source-error dose plus bounded SIGNED content primitive.

Unlike stage45, no per-member absolute-integrability contract is needed.
For the ordinary locally integrable real 7-port error e=actual-nominal,
require integral beta(e) <= D and lo <= R center(integral Su e) <= hi
for EVERY time t>=0. These are independently justified INPUT contracts,
not fitted output bounds, nor estimates inferred from a finite trajectory.
They permit persistent null-seminorm inputs with bounded content primitives.
No impulses, damping, phase law or reset of actual initial fields is added.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import content_readout_dual_norms
from shared_phasor_multitone_tail import SharedPhasorMultitoneTail,shared_phasor_multitone_tail


def _budget(value,shape,name):
    try:
        raw=np.asarray(value,dtype=object)
        if any(isinstance(x,(bool,np.bool_,str,bytes)) for x in raw.flat):raise ValueError()
        return real(value,shape)
    except (TypeError,ValueError,OverflowError):
        raise ValueError('finite real '+name+' with required shape '+str(shape)+' required') from None


@dataclass(frozen=True)
class JointMismatchTail:
    nominal: SharedPhasorMultitoneTail
    joint_dose_cap: float
    center_primitive_lower: np.ndarray
    center_primitive_upper: np.ndarray
    center_primitive_radius: np.ndarray
    error_energy_readout_radius: np.ndarray
    error_readout_allowance: np.ndarray
    residual_norm_cap: float
    residual_excess_energy_cap: float
    after_profile_absolute_cap: np.ndarray
    all_time_absolute_cap: np.ndarray


def joint_mismatch_tail(bound,modulation_groups,durations,residual_vertices,
                        tail_vertices,tail_mass_cap,group_variation_caps,
                        joint_dose_cap,center_primitive_lower,center_primitive_upper,
                        observable,observable_name):
    """Apply a dose/primitive contract to the ZERO-INITIAL error response.

    beta uses the SUM of real 7-port errors, BEFORE norms. Content primitive
    is integral_0^t Su e(s)ds, not integral |Su e|, not harmonic content,
    not just its final value. Bounds lo/hi must include zero (t=0), and cover
    all prefixes. Signed supports are rowwise, not jointly attainable corners.
    Only DECLARED rows of R are certified; an unobserved content center can
    still drift without contradicting this readout-specific statement.

    Excess-energy seminorm of error <=D by the stage34 power identity;
    known actual full initial histories remain in the nominal44 bound. Thus amplitude
    <=A44+D, energy <=.5*(A44+D)^2 and readout44+max(-lo,hi)+dualnorm*D.
    Content-zero errors may still resonate if integral beta is infinite;
    zero dose alone does not bound content. No frequency averaging is used.
    Budgets are accepted as CONDITIONAL data, not verified against a path.
    Floats are not interval/outward-rounded or all-time numeric certificates.
    """
    nominal=shared_phasor_multitone_tail(bound,modulation_groups,durations,residual_vertices,
        tail_vertices,tail_mass_cap,group_variation_caps,observable,observable_name)
    g=bound.initial_analysis.geometry;R=real(observable)
    norms=content_readout_dual_norms(g,R)
    D=float(_budget(joint_dose_cap,(),'nonnegative joint source-error dose'))
    if D<0:raise ValueError('nonnegative joint source-error dose required')
    lo=_budget(center_primitive_lower,(len(norms),),'lower signed primitive support')
    hi=_budget(center_primitive_upper,(len(norms),),'upper signed primitive support')
    if np.any(lo>0) or np.any(hi<0) or np.any(lo>hi):
        raise ValueError('all-prefix primitive interval must contain zero in every readout row')
    H=real(np.maximum(-lo,hi));radius=real(D*norms);allowance=real(H+radius)
    amplitude=nominal.envelope.residual_norm_cap+D;energy=.5*amplitude*amplitude
    if not all(math.isfinite(v) for v in (amplitude,energy)):
        raise FloatingPointError('joint mismatch energy scale unresolved')
    return JointMismatchTail(nominal,D,lo,hi,H,radius,allowance,float(amplitude),float(energy),
        real(nominal.envelope.after_profile_absolute_cap+allowance),
        real(nominal.envelope.all_time_absolute_cap+allowance))
