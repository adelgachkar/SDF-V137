"""Finite supplied tones: deterministic all-phase, all-future readout bounds.

Different frequencies do NOT share the centered cos/sin history basis of
stage37. Never concatenate their numeric feature columns. Retain stage37
Gram blocks WITHIN exact-frequency groups and bound inter-group overlaps
in the common physical energy Hilbert space by Cauchy--Schwarz. This is a
conservative allowance, not a measured cross-frequency coupling or a claim
that frequencies are orthogonal. No time/ensemble averaging, damping,
initial-history reset, frequency fitting or nonlinear SDF law is used.
Floating formulas are NOT interval/outward-rounded certificates.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import ContentEnergy,content_readout_dual_norms
from periodic_content_certificate import PeriodicReference
from coherent_phase_family import coherent_phase_family
from forced_content_budget import content_center


@dataclass(frozen=True)
class MultitoneBound:
    initial_analysis: ContentEnergy
    references: tuple
    frequency_groups: tuple
    group_families: tuple
    initial_excess_energy: float
    initial_cross_bounds: np.ndarray
    reference_group_energy_ceilings: np.ndarray
    cross_frequency_allowance: float
    uniform_excess_ceiling: float


def multitone_content_bound(analysis,references):
    """Cover every constant input phase at every future time of this reference.

    Let L be the SAME physical content-completed energy map, y_g the sum of
    reference fields in frequency group g and z0=L X_initial. Stage37 gives
    .5||y_g||²<=B_g and |<z0,Z_j v_j>|<=||g_j||. Consequently
      E_res <= E0 + sum_j||g_j|| + sum_g B_g
                       + 2 sum_{g<h} sqrt(B_g)*sqrt(B_h).
    The initial state is counted ONCE. B_g uses reference-only blocks of a
    group Gram, never subtraction of nearly equal total energies. Groups
    are exact float-frequency equivalence classes, NOT resolution bins.
    This is generally loose; inter-group phase energy is NOT computed.
    """
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:
        raise ValueError('positive supplied initial analysis required')
    try:refs=tuple(references)
    except TypeError:raise ValueError('finite nonempty supplied reference sequence required') from None
    if not refs or any(not isinstance(r,PeriodicReference) for r in refs):
        raise ValueError('one or more supplied resolved periodic references required')
    if any(r.geometry is not analysis.geometry for r in refs):
        raise ValueError('all references and initial state require SAME geometry object')
    grouped={}
    for j,r in enumerate(refs):grouped.setdefault(r.frequency,[]).append(j)
    groups=tuple(tuple(ids) for ids in grouped.values())
    families=tuple(coherent_phase_family(analysis,[refs[j] for j in ids]) for ids in groups)
    E0=families[0].initial_excess_energy;cross=np.empty(len(refs));budgets=[]
    for ids,fam in zip(groups,families):
        if fam.initial_excess_energy!=E0:
            raise FloatingPointError('common physical initial energy unresolved; no averaging')
        for local,j in enumerate(ids):cross[j]=fam.initial_cross_bounds[local]
        n=len(ids)
        budgets.append(math.fsum([*fam.self_energy_ceilings,
            *[fam.pair_interaction_bounds[j,k] for j in range(n) for k in range(j+1,n)]]))
    allowance=math.fsum(2*math.sqrt(budgets[j])*math.sqrt(budgets[k])
        for j in range(len(groups)) for k in range(j+1,len(groups)))
    ceiling=math.fsum([E0,*cross,*budgets,allowance])
    if not math.isfinite(ceiling):raise FloatingPointError('multitone energy scale unresolved')
    return MultitoneBound(analysis,refs,groups,families,E0,real(cross),real(budgets),
        float(allowance),float(ceiling))


def multitone_residual_content(bound,phases):
    """Initial homogeneous content after subtracting all analytic histories.

    No common period is assumed. Initial time is zero; each phase is the
    supplied source offset at that time, not an independently evolving noise.
    """
    if not isinstance(bound,MultitoneBound):raise ValueError('multitone bound required')
    if np.iscomplexobj(phases):raise ValueError('one finite real phase per pattern required')
    theta=real(phases,(len(bound.references),))
    shift=sum((np.real(r.content_phasor*np.exp(1j*p)) for r,p in zip(bound.references,theta)),
        np.zeros_like(bound.initial_analysis.content))
    return real(bound.initial_analysis.content-shift)


@dataclass(frozen=True)
class MultitoneReadoutBound:
    energy_bound: MultitoneBound
    observable_name: str
    constant_center: np.ndarray
    pattern_content_amplitudes: np.ndarray
    pattern_particular_amplitudes: np.ndarray
    residual_radius: np.ndarray
    uniform_absolute_cap: np.ndarray


def multitone_readout_bound(bound,observable,observable_name):
    """Triangle readout bound for finite tones, not a trajectory/decay law.

    Subtract the SUM of full reference fields/histories. Its homogeneous
    residual conserves content/excess energy. Its center, periodic content
    amplitudes, particular amplitudes and dual radius are all retained.
    Outputs are node perturbations p5/v2/q2, not inferred material stress.
    """
    if not isinstance(bound,MultitoneBound):raise ValueError('multitone bound required')
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    a=bound.initial_analysis;g=a.geometry;R=real(observable);norms=content_readout_dual_norms(g,R)
    content=[];particular=[]
    for r in bound.references:
        center_hat=content_center(g,r.content_phasor.real)+1j*content_center(g,r.content_phasor.imag)
        content.append(np.abs(R@center_hat));particular.append(np.abs(R@r.physical_phasor))
    content=real(content);particular=real(particular);center=real(R@a.center_state)
    radius=real(math.sqrt(2)*math.sqrt(bound.uniform_excess_ceiling)*norms)
    cap=real(np.abs(center)+np.sum(content+particular,axis=0)+radius)
    return MultitoneReadoutBound(bound,observable_name,center,content,particular,radius,cap)
