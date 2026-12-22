"""Declared shared modulators: sum full coherent patterns BEFORE taking norms.

This is an additional supplied relation, not inferred phase locking. Members
of each explicit partition group have EXACTLY the same carrier and the same
unit BV modulator; known relative offsets belong in their source phasors.
Different groups need not be independent. Original references and actual
initial fields remain available; no material identity/history is erased.
Floating sums/resolves/bounds are not interval certificates.
"""
from dataclasses import dataclass
import math
import numpy as np
from multitone_content_bound import MultitoneBound,multitone_content_bound
from periodic_content_certificate import periodic_reference
from phasor_variation_multitone_tail import PhasorVariationMultitoneTail,phasor_variation_multitone_tail


def _partition(groups,n):
    try:raw=tuple(groups)
    except TypeError:raise ValueError('explicit nonempty partition of reference indices required') from None
    if not raw:raise ValueError('nonempty partition required')
    result=[];seen=set()
    for group in raw:
        if isinstance(group,(str,bytes)):raise ValueError('index groups required')
        try:ids=tuple(group)
        except TypeError:raise ValueError('index groups required') from None
        if not ids:raise ValueError('empty modulation group not allowed')
        if any(isinstance(j,(bool,np.bool_)) or not isinstance(j,(int,np.integer)) for j in ids):
            raise ValueError('integer reference indices, not Boolean/float, required')
        ids=tuple(int(j) for j in ids)
        if any(j<0 or j>=n for j in ids) or len(set(ids))!=len(ids) or seen.intersection(ids):
            raise ValueError('disjoint in-range modulation groups required')
        seen.update(ids);result.append(ids)
    if seen!=set(range(n)):raise ValueError('every reference must occur exactly once')
    return tuple(result)


def _source_sum(refs):
    # Sum signed complex sources, with no magnitude threshold/normalization.
    # A near cancellation stays nonzero. Re-solving the linear reference from
    # this sum includes ALL outgoing histories/content, not only a node output.
    source=np.array([complex(math.fsum(float(r.source_phasor[k].real) for r in refs),
                             math.fsum(float(r.source_phasor[k].imag) for r in refs))
                     for k in range(7)])
    if not np.all(np.isfinite(source)):
        raise FloatingPointError('shared source sum unresolved; no clipping')
    return source


@dataclass(frozen=True)
class SharedPhasorMultitoneTail:
    original_bound: MultitoneBound
    modulation_groups: tuple
    member_to_group: tuple
    grouped_bound: MultitoneBound
    envelope: PhasorVariationMultitoneTail


def shared_phasor_multitone_tail(bound,modulation_groups,durations,residual_vertices,
                                 tail_vertices,tail_mass_cap,group_variation_caps,
                                 observable,observable_name):
    """Bound the RESTRICTED input class c_j(t)=c_G(t), j in G.

    Each group must be same-carrier, and groups partition the original refs.
    s_hat_G=sum s_hat_j; unique linear response Xhat_G=sum Xhat_j includes
    every wave/history and content component. Thus the stage43 Stieltjes
    measure is Xhat_G dc_G, not separate norm budgets for each member.
    Rebuild the initial phase bound/readout/center as well as the transport
    budget: merely reducing the old transport term misses correlations at t0.
    The actual initial state is used ONCE and is NEVER replaced by the sum of
    particular fields. Opposite occupied traveling waves therefore persist
    even if the aggregate future forcing is zero. A shared scalar modulation
    relation is NOT implied by same frequency, sector coupling or geometry.
    """
    if not isinstance(bound,MultitoneBound):raise ValueError('supplied multitone bound required')
    groups=_partition(modulation_groups,len(bound.references));refs=[];mapping=[None]*len(bound.references)
    for k,ids in enumerate(groups):
        members=[bound.references[j] for j in ids];w=members[0].frequency
        if any(r.frequency!=w for r in members):
            raise ValueError('exact same carrier required within each shared group; no frequency binning')
        if len(members)==1:r=members[0]
        else:
            s=_source_sum(members)
            r=periodic_reference(bound.initial_analysis.geometry,w,s[:5],s[5:])
        refs.append(r)
        for j in ids:mapping[j]=k
    grouped=multitone_content_bound(bound.initial_analysis,refs)
    envelope=phasor_variation_multitone_tail(grouped,durations,residual_vertices,tail_vertices,
        tail_mass_cap,group_variation_caps,observable,observable_name)
    return SharedPhasorMultitoneTail(bound,groups,tuple(mapping),grouped,envelope)
