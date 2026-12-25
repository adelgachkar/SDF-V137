"""Integrably imperfect shared modulation, not assumed exact phase locking.

Actual unit measurable c_j(t) may differ from nominal group unit BV c_G(t),
with supplied integral_0^infinity |c_j-c_G| dt <= L_j < infinity. Individual
modulators need NOT have finite total variation. L has units of time, not
phase variation. Neither proximity nor a finite observation implies this
future contract. All sources are ordinary measurable functions, not impulses.
Fixed positive stationary tangent; actual initial full histories remain.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from forced_content_budget import forcing_dual_norm,content_center
from constrained_delay_energy import content_readout_dual_norms
from shared_phasor_multitone_tail import SharedPhasorMultitoneTail,shared_phasor_multitone_tail


@dataclass(frozen=True)
class ApproxSharedPhasorTail:
    nominal: SharedPhasorMultitoneTail
    mismatch_mass_caps: np.ndarray
    source_dual_rate_caps: np.ndarray
    source_center_rate_amplitudes: np.ndarray
    mismatch_dose_cap: float
    mismatch_center_radius: np.ndarray
    mismatch_readout_allowance: np.ndarray
    residual_norm_cap: float
    residual_excess_energy_cap: float
    after_profile_absolute_cap: np.ndarray
    all_time_absolute_cap: np.ndarray


def approx_shared_phasor_tail(bound,modulation_groups,durations,residual_vertices,
                              tail_vertices,tail_mass_cap,group_variation_caps,
                              mismatch_mass_caps,observable,observable_name):
    """Add the ZERO-INITIAL physical error response to the stage44 nominal.

    e(t)=sum Re{s_hat_j exp(i*omega_j*t)(c_j-c_G)} is an ordinary 7-port
    source error, NOT the auxiliary full-state Stieltjes measure of stage43.
    beta(Re{s*z}) <= b|z| with b=hypot(beta(Re{s}),beta(Im{s})). This is a
    sufficient Frobenius bound, not the exact complex operator norm.
    Content rate uses Su_hat_j=sum_component u_hat_j, NOT the harmonic
    content itself or a reference-history jump: kappa_hat_j=Su_hat_j/(i*omega_j).
    H_l=sum L_j*abs(R_l center(Su_hat_j)); D=sum L_j*b_j.
    New residual norm <=A44+D; square AFTER adding (retain cross term).
    Readout caps44+H+dualnorm*D include all elapsed and future mismatch mass.
    Actual initial state is unchanged and counted once. L=0 recovers44
    (ordinary forcing equality a.e. suffices). No state relaxation follows.
    All returned bounds are floating, not interval/outward-rounded proofs.
    """
    nominal=shared_phasor_multitone_tail(bound,modulation_groups,durations,residual_vertices,
        tail_vertices,tail_mass_cap,group_variation_caps,observable,observable_name)
    refs=bound.references;g=bound.initial_analysis.geometry;R=real(observable)
    try:
        raw=np.asarray(mismatch_mass_caps,dtype=object)
        if any(isinstance(x,(bool,np.bool_,str,bytes)) for x in raw.flat):raise ValueError()
        L=real(mismatch_mass_caps,(len(refs),))
    except (TypeError,ValueError,OverflowError):
        raise ValueError('one finite nonnegative mismatch integral cap per original pattern required') from None
    if np.any(L<0):raise ValueError('nonnegative mismatch integral caps required')
    betas=[];centers=[]
    for ref in refs:
        s=ref.source_phasor
        betas.append(math.hypot(forcing_dual_norm(g,s[:5].real,s[5:].real),
                               forcing_dual_norm(g,s[:5].imag,s[5:].imag)))
        rate=np.array([np.sum(s[list(c.nodes)]) for c in g.components])
        z=content_center(g,rate.real)+1j*content_center(g,rate.imag)
        centers.append(np.abs(R@z))
    betas=real(betas);centers=real(centers)
    dose=math.fsum(float(l)*float(b) for l,b in zip(L,betas))
    amplitude=nominal.envelope.residual_norm_cap+dose;energy=.5*amplitude*amplitude
    if not all(math.isfinite(v) for v in (dose,amplitude,energy)):
        raise FloatingPointError('mismatch budget scale unresolved')
    H=real(L@centers);norms=content_readout_dual_norms(g,R)
    allowance=real(H+dose*norms)
    return ApproxSharedPhasorTail(nominal,L,betas,centers,float(dose),H,allowance,
        float(amplitude),float(energy),real(nominal.envelope.after_profile_absolute_cap+allowance),
        real(nominal.envelope.all_time_absolute_cap+allowance))
