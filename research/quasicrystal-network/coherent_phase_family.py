"""Several same-frequency source patterns with separately unknown phases.

All relative phases are retained deterministically. They are NOT assumed
statistically independent or averaged. A joint positive energy Gram includes
cross-pattern terms, real initial fields and complete occupied histories.
Fixed positive stationary local tangent only; no SDF source/stress/contact
law, dissipation or phase-locking mechanism is inferred. Floating evaluations
of conditional analytic bounds are NOT interval/outward-rounded proofs.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import ContentEnergy,content_readout_dual_norms
from forced_content_budget import content_center
from periodic_content_certificate import PeriodicReference
from phase_robust_content import phase_energy_model


@dataclass(frozen=True)
class CoherentPhaseFamily:
    references: tuple
    initial_content: np.ndarray
    initial_center_state: np.ndarray
    factor: np.ndarray
    gram: np.ndarray
    initial_excess_energy: float
    initial_cross_bounds: np.ndarray
    self_energy_ceilings: np.ndarray
    pair_interaction_bounds: np.ndarray
    uniform_excess_ceiling: float


def coherent_phase_family(analysis,references):
    """Build [z0,Z1,...,ZN] in the SAME orthogonal history feature basis.

    Every reference must use exactly the same supplied angular frequency and
    geometry object. Near frequencies are NOT merged. The common basis is
    the actual initial history partition and the centered cos/sin functions
    on each interval, hence cross terms retain full-wave interference.
    Eceil=E0+sum||g_j||+.5 sum lambda_max(H_jj)+sum_{j<k}||H_jk||_2.
    This is generally sufficient/conservative, NOT an exact torus maximum.
    Pair entries bound overlaps in the EXISTING energy metric, not new
    material interactions. Initial energy/content is counted only once.
    """
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:
        raise ValueError('positive supplied initial analysis required')
    refs=tuple(references)
    if not refs or any(not isinstance(r,PeriodicReference) for r in refs):
        raise ValueError('one or more supplied periodic references required')
    if any(r.geometry is not analysis.geometry for r in refs):
        raise ValueError('all references and initial state must use the SAME geometry object')
    if any(r.frequency!=refs[0].frequency for r in refs):
        raise ValueError('exactly the SAME supplied frequency required; no near-frequency merging')
    models=tuple(phase_energy_model(analysis,r) for r in refs);base=models[0].factor
    for m in models[1:]:
        if m.factor.shape!=base.shape or not np.array_equal(m.factor[:,0],base[:,0]):
            raise FloatingPointError('shared initial history basis unresolved; no replacement')
    factor=real(np.column_stack([base[:,0]]+[m.factor[:,1:] for m in models]))
    G=real(factor.T@factor);N=len(refs);cross=[];own=[];pairs=np.zeros((N,N))
    for j in range(N):
        J=slice(1+2*j,3+2*j);cross.append(np.linalg.norm(G[J,0]))
        eigen=np.linalg.eigvalsh(G[J,J])
        if eigen[-1]<0:raise FloatingPointError('positive diagonal energy block unresolved')
        own.append(float(eigen[-1])/2)
        for k in range(j+1,N):
            K=slice(1+2*k,3+2*k);pairs[j,k]=pairs[k,j]=np.linalg.norm(G[J,K],2)
    # Reduce the shared initial column directly: Gram GEMM rounding can
    # depend on family width, even when that column is bitwise identical.
    E0=.5*math.fsum(float(v)*float(v) for v in factor[:,0])
    ceiling=math.fsum([E0,*cross,*own,*[pairs[j,k] for j in range(N) for k in range(j+1,N)]])
    if not math.isfinite(ceiling):raise FloatingPointError('joint phase energy scale unresolved')
    return CoherentPhaseFamily(refs,models[0].initial_content,models[0].initial_center_state,
        factor,G,E0,real(cross),real(own),real(pairs),float(ceiling))


def _phases(family,phases):
    if not isinstance(family,CoherentPhaseFamily):raise ValueError('coherent phase family required')
    if np.iscomplexobj(phases):raise ValueError('one real phase per supplied pattern required')
    return real(phases,(len(family.references),))


def coherent_residual_energy(family,phases):
    """Exact joint quadratic phase expression, evaluated via a positive factor."""
    theta=_phases(family,phases);weights=np.empty(1+2*len(theta));weights[0]=1.
    weights[1::2]=-np.cos(theta);weights[2::2]=-np.sin(theta)
    z=family.factor@weights;E=float(.5*(z@z))
    if not math.isfinite(E):raise FloatingPointError('joint residual energy unresolved')
    return E


def coherent_residual_content(family,phases):
    """Content of actual initial field minus ALL coherent particular fields."""
    theta=_phases(family,phases)
    shift=sum((np.real(r.content_phasor*np.exp(1j*p)) for r,p in zip(family.references,theta)),
        np.zeros_like(family.initial_content))
    return real(family.initial_content-shift)


@dataclass(frozen=True)
class CoherentReadoutBound:
    family: CoherentPhaseFamily
    observable_name: str
    constant_center: np.ndarray
    pattern_content_amplitudes: np.ndarray
    pattern_periodic_amplitudes: np.ndarray
    residual_radius: np.ndarray
    uniform_absolute_cap: np.ndarray


def coherent_phase_readout_bound(family,observable,observable_name):
    """Uniform over time and all supplied pattern phases, NOT random averaging.

    Initial center + sum content-center amplitudes + sum periodic amplitudes
    + constrained dual radius. Triangle/spectral estimates may be loose; no
    exact worst phase or phase locking is claimed. Node perturbations only;
    no stress map or pointwise peak-wave bound is inferred.
    """
    if not isinstance(family,CoherentPhaseFamily):raise ValueError('coherent phase family required')
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    R=real(observable);g=family.references[0].geometry;norms=content_readout_dual_norms(g,R)
    content=[];periodic=[]
    for r in family.references:
        center_hat=content_center(g,r.content_phasor.real)+1j*content_center(g,r.content_phasor.imag)
        content.append(np.abs(R@center_hat));periodic.append(np.abs(R@r.physical_phasor))
    content=real(content);periodic=real(periodic);center=real(R@family.initial_center_state)
    radius=real(math.sqrt(2)*math.sqrt(family.uniform_excess_ceiling)*norms)
    cap=real(np.abs(center)+np.sum(content+periodic,axis=0)+radius)
    return CoherentReadoutBound(family,observable_name,center,content,periodic,radius,cap)
