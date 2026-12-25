"""Time-varying coherent phases with supplied finite total variation.

Input pattern j is Re{s_hat_j exp(i*(omega_j*t+theta_j(t)))}. Each REAL,
unwrapped theta_j is absolutely continuous with integral_0^infinity
abs(theta'_j)<=V_j, given in radians. This is NOT a phase-excursion bound,
net endpoint difference, modulo-2pi difference, clock law or noise model.
Keep the full instantaneous reference field INCLUDING occupied analytic
histories. Its phase derivative creates a mathematical full-state Duhamel
term, not an extra physical seven-component node force. No history reset.
Same fixed positive stationary tangent, supplied carrier frequencies and
known actual initial state. Stage41 additive residual contract is retained.
Floating formulas are NOT interval/outward-rounded certificates.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import content_readout_dual_norms
from integrable_multitone_tail import IntegrableMultitoneTail,integrable_multitone_tail


@dataclass(frozen=True)
class PhaseVariationMultitoneTail:
    baseline: IntegrableMultitoneTail
    phase_variation_caps: np.ndarray
    reference_energy_ceilings: np.ndarray
    reference_norm_caps: np.ndarray
    phase_transport_norm_budget: float
    phase_center_radius: np.ndarray
    phase_energy_readout_radius: np.ndarray
    phase_readout_allowance: np.ndarray
    residual_norm_cap: float
    residual_excess_energy_cap: float
    after_profile_absolute_cap: np.ndarray
    all_time_absolute_cap: np.ndarray


def phase_variation_multitone_tail(bound,durations,residual_vertices,tail_vertices,
                                  tail_mass_cap,phase_variation_caps,observable,
                                  observable_name):
    """Add finite phase-transport variation to the stage41 all-future bounds.

    For the free full-field propagator S, content is preserved and the
    completed excess-energy seminorm is isometric. Put
    Y_j(t)=Re{X_hat_j exp(i*(omega_j*t+theta_j(t)))}. Exactly,
      X(t)=sum Y_j(t)+S(t)*(X0-sum Y_j(0))+physical_residual_response
           -sum integral S(t-s)*theta'_j(s)*partial_theta Y_j(s) ds.
    This identity uses FULL histories in Y_j and its derivative. The
    instantaneous reference need not itself solve the variable-phase input.
    rho_j=sqrt(2*B_j), B_j=max_phase reference excess energy, hence its
    Duhamel norm budget <=sum V_j*rho_j. Center correction per readout row
    <=sum V_j*abs(R center(kappa_hat_j)). Reference particular amplitudes
    remain unchanged because abs(exp(i*theta))=1.

    Add the center allowance and dual_norm*phase_norm_budget to both stage41
    caps. Residual energy is .5*(baseline_norm+phase_norm_budget)^2, NOT a
    sum of energies. It concerns X-sum Y(t), not newly injected energy.
    Initial phase uncertainty and reference cross terms remain in stage38;
    separate dynamic terms use triangle bounds, not statistical independence.
    V=0 recovers stage41. No jumps, arbitrary frequency uncertainty, persistent
    phase wandering, damping, stress law or physical budget extraction.
    """
    R=real(observable)
    base=integrable_multitone_tail(bound,durations,residual_vertices,tail_vertices,
        tail_mass_cap,R,observable_name)
    raw=np.asarray(phase_variation_caps,dtype=object)
    if any(isinstance(x,(bool,np.bool_,str,bytes)) for x in raw.flat):
        raise ValueError('finite nonnegative phase total-variation caps in radians required')
    V=real(phase_variation_caps,(len(bound.references),))
    if np.any(V<0):raise ValueError('nonnegative phase total-variation caps required')
    own=np.empty(len(bound.references))
    for ids,family in zip(bound.frequency_groups,bound.group_families):
        for local,j in enumerate(ids):own[j]=family.self_energy_ceilings[local]
    own=real(own);rho=real(np.sqrt(2)*np.sqrt(own))
    transport=math.fsum(float(v)*float(r) for v,r in zip(V,rho))
    amplitude=base.residual_norm_cap+transport;energy=.5*amplitude*amplitude
    if not all(math.isfinite(x) for x in (transport,amplitude,energy)):
        raise FloatingPointError('phase variation scale unresolved')
    C=base.profile.baseline.pattern_content_amplitudes
    center=real(V@C)
    norms=content_readout_dual_norms(bound.initial_analysis.geometry,R)
    radius=real(transport*norms);allowance=real(center+radius)
    return PhaseVariationMultitoneTail(base,V,own,rho,float(transport),center,radius,
        allowance,float(amplitude),float(energy),real(base.after_profile_absolute_cap+allowance),
        real(base.all_time_absolute_cap+allowance))
