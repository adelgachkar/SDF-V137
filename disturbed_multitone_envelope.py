"""Finite-tone reference PLUS declared nonharmonic additive input residuals.

The actual initial state/history is unchanged. Subtract only the complete
multitone particular field; its remaining state is FORCED by the residual
input, not homogeneous. Combine stage38 initial energy with stage34 signed
content/dose accounting. This is a bound, not a trajectory or a stochastic
noise model. Geometry, modes and input coupling remain fixed as supplied.
All results are floating evaluations, NOT interval/outward-rounded proofs.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import content_readout_dual_norms
from forced_content_budget import piecewise_forcing_envelope
from multitone_content_bound import (MultitoneBound,MultitoneReadoutBound,
    multitone_readout_bound)


@dataclass(frozen=True)
class DisturbedMultitoneEnvelope:
    baseline: MultitoneReadoutBound
    times: np.ndarray
    drifted_initial_contents: np.ndarray
    drifted_center_states: np.ndarray
    disturbance_dose: np.ndarray
    residual_norm_caps: np.ndarray
    residual_excess_energy_caps: np.ndarray
    drifted_readout_centers: np.ndarray
    tone_absolute_allowance: np.ndarray
    readout_radii: np.ndarray
    endpoint_absolute_caps: np.ndarray
    prefix_absolute_caps: np.ndarray
    zero_residual_after_declared: bool
    after_profile_absolute_cap: object
    all_time_absolute_cap: object


def disturbed_multitone_envelope(bound,durations,volume_residuals,force_residuals,
                                 observable,observable_name,*,zero_residual_after=False):
    """Known piecewise-CONSTANT residuals added to the continuing supplied tones.

    Residual r=[du,df] has beta(r)=dual norm of (p-p_center).du+v.df.
    If Ebar bounds initial actual-minus-multitone excess energy, then
        sqrt(2 E_res(t)) <= sqrt(2 Ebar) + integral beta(r).
    This includes the positive cross term; adding two energy ceilings alone
    is generally invalid. Signed residual volume sources also shift content.

    drifted_initial_contents=k_actual(0)+integral sum_component du is NOT
    the full forced physical content: unknown-phase tonal content is handled
    separately by the baseline content amplitudes. Likewise its centers are
    mathematical content-class centers, NOT simulated positions/velocities.
    Stage34 is reused ONLY for these signed content/drift and dose primitives;
    its energy/radii for a different input decomposition are NOT reused.

    On each segment, drifted center and dose are affine. The absolute cap is
    convex, so endpoint maxima cover the entire segment without time sampling.
    AFTER-profile and ALL-time caps require an explicit ZERO RESIDUAL after
    the profile; the baseline tones KEEP RUNNING. Without that declaration
    only the finite supplied horizon is covered, even if the last row is zero.
    Cutting off a residual does not erase its retained state, waves or energy.
    """
    if not isinstance(bound,MultitoneBound):raise ValueError('supplied multitone bound required')
    base=multitone_readout_bound(bound,observable,observable_name)
    p=piecewise_forcing_envelope(bound.initial_analysis,durations,volume_residuals,
        force_residuals,observable,observable_name,zero_after=zero_residual_after)
    norms=content_readout_dual_norms(bound.initial_analysis.geometry,observable)
    amplitude=real(math.sqrt(2)*math.sqrt(bound.uniform_excess_ceiling)+p.forcing_dose)
    energies=real(.5*amplitude*amplitude)
    tones=real(np.sum(base.pattern_content_amplitudes+base.pattern_particular_amplitudes,axis=0))
    radii=real(amplitude[:,None]*norms[None,:])
    endpoints=real(np.abs(p.readout_centers)+tones[None,:]+radii)
    prefix=real(np.maximum.accumulate(endpoints,axis=0));zero=p.zero_after_declared
    return DisturbedMultitoneEnvelope(base,p.times,p.contents,p.center_states,p.forcing_dose,
        amplitude,energies,p.readout_centers,tones,radii,endpoints,prefix,zero,
        real(endpoints[-1]) if zero else None,real(prefix[-1]) if zero else None)
