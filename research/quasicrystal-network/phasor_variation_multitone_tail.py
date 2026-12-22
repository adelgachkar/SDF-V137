"""Unit complex modulation of bounded variation, including genuine jumps.

Pattern j: Re{s_hat_j*exp(i*omega_j*t)*c_j(t)}, |c_j|=1. Each c is right
continuous with left limits and supplied TOTAL complex variation <=U_j on
[0,infinity). This is variation of the MODULATOR, not the carrier. It
includes absolutely continuous, jump and singular-continuous parts. No
sampling of commands certifies unseen path variation or future budgets.
Same fixed positive local tangent, initial full histories and stage41
physical residual contract. No actual state reset/impulse/damping is added.
Floating formulas and unit checks are NOT interval certificates.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import content_readout_dual_norms
from integrable_multitone_tail import IntegrableMultitoneTail,integrable_multitone_tail


def unit_phasor_jump_cost(before,after):
    """Chord |after-before| for two supplied unit complex scalars.

    No angle unwrapping, normalization or clipping. This is a comparison
    transport allowance, NOT energy of a physical rotation/phase cycle.
    Floating unit-modulus validation only (8192 machine eps absolute).
    """
    values=[]
    for v in (before,after):
        if isinstance(v,(bool,np.bool_,str,bytes)) or np.ndim(v)!=0:
            raise ValueError('two finite unit complex scalars required')
        try:z=complex(v)
        except (TypeError,ValueError,OverflowError):
            raise ValueError('two finite unit complex scalars required') from None
        if not (math.isfinite(z.real) and math.isfinite(z.imag)) or abs(abs(z)-1)>8192*np.finfo(float).eps:
            raise ValueError('supplied phasor must have unit modulus; no normalization')
        values.append(z)
    return float(abs(values[1]-values[0]))


@dataclass(frozen=True)
class PhasorVariationMultitoneTail:
    baseline: IntegrableMultitoneTail
    phasor_variation_caps: np.ndarray
    reference_energy_ceilings: np.ndarray
    reference_norm_caps: np.ndarray
    phasor_transport_norm_budget: float
    phasor_center_radius: np.ndarray
    phasor_energy_readout_radius: np.ndarray
    phasor_readout_allowance: np.ndarray
    residual_norm_cap: float
    residual_excess_energy_cap: float
    after_profile_absolute_cap: np.ndarray
    all_time_absolute_cap: np.ndarray


def phasor_variation_multitone_tail(bound,durations,residual_vertices,tail_vertices,
                                   tail_mass_cap,phasor_variation_caps,observable,
                                   observable_name):
    """Bound full-state reference transport by a finite Stieltjes measure.

    Y_j=Re{Xhat_j exp(i*omega_j*t)c_j(t)}, including ALL analytic histories.
    In addition to the stage41 initial/residual terms, the comparison has
      -sum integral_(0,t] S(t-s) Re{Xhat_j exp(i*omega_j*s) dc_j(s)}.
    Its norm <=sum rho_j Var(c_j), rho_j=sqrt(2*B_j), and center readout
    <=sum |R center(kappa_hat_j)| Var(c_j). At a jump tau the comparison
    residual jumps by -DeltaY, so the ACTUAL physical state stays continuous.
    A command jump is not a Dirac physical force or a reset of occupied waves.

    Thus the numeric cap formulas coincide with stage42 on its AC subclass,
    but the input contract/proof here is BV phasors, not an AC angle relabel.
    Jump cost=|c_plus-c_minus|=2|sin(Delta_theta/2)|, continuous full turn costs
    2pi, unchanged command costs zero. Endpoint distance alone is NOT TV.
    Complete variation includes any singular-continuous measure, not merely
    integral of an a.e. derivative plus jumps. Caps are sufficient, marginal
    readout bounds; no independence, optimality, physical stress or phase law.
    """
    R=real(observable)
    base=integrable_multitone_tail(bound,durations,residual_vertices,tail_vertices,
        tail_mass_cap,R,observable_name)
    raw=np.asarray(phasor_variation_caps,dtype=object)
    if any(isinstance(x,(bool,np.bool_,str,bytes)) for x in raw.flat):
        raise ValueError('finite nonnegative unit-phasor total-variation caps required')
    U=real(phasor_variation_caps,(len(bound.references),))
    if np.any(U<0):raise ValueError('nonnegative unit-phasor total-variation caps required')
    own=np.empty(len(bound.references))
    for ids,family in zip(bound.frequency_groups,bound.group_families):
        for local,j in enumerate(ids):own[j]=family.self_energy_ceilings[local]
    own=real(own);rho=real(np.sqrt(2)*np.sqrt(own))
    transport=math.fsum(float(u)*float(r) for u,r in zip(U,rho))
    amplitude=base.residual_norm_cap+transport;energy=.5*amplitude*amplitude
    if not all(math.isfinite(v) for v in (transport,amplitude,energy)):
        raise FloatingPointError('phasor variation scale unresolved')
    center=real(U@base.profile.baseline.pattern_content_amplitudes)
    norms=content_readout_dual_norms(bound.initial_analysis.geometry,R)
    radius=real(transport*norms);allowance=real(center+radius)
    return PhasorVariationMultitoneTail(base,U,own,rho,float(transport),center,radius,
        allowance,float(amplitude),float(energy),real(base.after_profile_absolute_cap+allowance),
        real(base.all_time_absolute_cap+allowance))
