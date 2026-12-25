"""All-common-phase bounds for one supplied coherent harmonic source pattern.

Unknown arrival phase is NOT replaced by independent random port phases,
a chosen favorable phase, or a phase-grid maximum. A positive Gram factor
keeps real initial histories and both analytic reference quadratures. Bounds
are conditional analytic formulas evaluated in floats, NOT interval/outward-
rounded certificates. Same local positive fixed tangent and sustained drive
as stage35; no damping, sampling law or material stress map is introduced.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import ContentEnergy,content_readout_dual_norms
from forced_content_budget import content_center
from periodic_content_certificate import (PeriodicReference,harmonic_window_statistics,
    _scalar)


@dataclass(frozen=True)
class PhaseEnergyModel:
    reference: PeriodicReference
    initial_content: np.ndarray
    initial_center_state: np.ndarray
    factor: np.ndarray
    gram: np.ndarray
    initial_excess_energy: float
    cross_norm: float
    reference_gram_eigenvalues: np.ndarray
    reference_energy_peak_phase: float
    uniform_excess_ceiling: float


def phase_energy_model(analysis,reference):
    """2E_res(theta)=||factor @ [1,-cos(theta),-sin(theta)]||².

    Columns represent actual initial field, Re(reference), Re(i*reference).
    Square completion, including center/content, is linear before taking the
    norm. Wave features use constant, centered-cosine and sine orthogonal
    components on EACH real history interval. No differencing of energies,
    history reset, fictitious initial wave or sampled maximum is used.
    """
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:
        raise ValueError('positive supplied initial content analysis required')
    if not isinstance(reference,PeriodicReference) or reference.geometry is not analysis.geometry:
        raise ValueError('initial analysis/reference must use the SAME declared geometry object')
    g=analysis.geometry;t=g.tangent
    X=np.column_stack((analysis.physical_state,reference.physical_phasor.real,-reference.physical_phasor.imag))
    contents=[];rows=[]
    for c in g.components:
        ids=list(c.nodes);ell=t.C[ids]@X[ids];intervals=[]
        for j in c.edges:
            h=analysis.histories[j];start=0.
            for duration,right,left in zip(h.durations,h.right,h.left):
                sinc,vc,vs=harmonic_window_statistics(reference.frequency,duration)
                angle=reference.frequency*(start+duration/2)
                if not math.isfinite(angle):raise FloatingPointError('history quadrature phase unresolved')
                for index,value in ((2*j,right),(2*j+1,left)):
                    B=reference.outgoing_phasor[index]*np.exp(-1j*angle)
                    mean=np.array([value,B.real*sinc,-B.imag*sinc])
                    cosine=np.array([0.,B.real,-B.imag]);sine=np.array([0.,B.imag,B.real])
                    ell+=duration*mean/math.sqrt(t.Z[2*j])
                    intervals.append((duration,t.Z[2*j],mean,cosine,sine,vc,vs))
                start+=duration
        mean=ell/c.compliance;contents.append(ell+c.volume_gradient@X[7:])
        rows.extend(np.sqrt(t.C[ids,None])*(X[ids]-mean[None,:]))
        for duration,Z,average,cosine,sine,vc,vs in intervals:
            rows.append(math.sqrt(2*duration)*(average-mean/(2*math.sqrt(Z))))
            rows.append(math.sqrt(2*duration*vc)*cosine)
            rows.append(math.sqrt(2*duration*vs)*sine)
    contents=real(contents)
    centers=np.column_stack([content_center(g,contents[:,j]) for j in range(3)])
    rows.extend(np.linalg.cholesky(t.M).T@X[5:7])
    rows.extend(np.linalg.cholesky(g.stiffness).T@(X[7:]-centers[7:]))
    factor=real(rows);G=real(factor.T@factor);e,v=np.linalg.eigh(G[1:,1:])
    if e[-1]<0:raise FloatingPointError('positive reference Gram unresolved; no clipping')
    E0=float(G[0,0]/2);cross=float(np.linalg.norm(G[1:,0]))
    ceiling=E0+cross+float(e[-1])/2
    if not math.isfinite(ceiling):raise FloatingPointError('phase-uniform energy scale unresolved')
    phase=float(math.atan2(v[1,-1],v[0,-1])%(2*math.pi))
    return PhaseEnergyModel(reference,real(contents[:,0]),real(centers[:,0]),factor,G,
        E0,cross,real(e),phase,float(ceiling))


def phase_residual_energy(model,phase):
    """Evaluate the exact quadratic phase formula stably; no Gram cancellation."""
    if not isinstance(model,PhaseEnergyModel):raise ValueError('phase energy model required')
    theta=_scalar(phase,'common phase');v=np.array([1.,-math.cos(theta),-math.sin(theta)])
    z=model.factor@v;E=float(.5*(z@z))
    if not math.isfinite(E):raise FloatingPointError('phase residual energy unresolved')
    return E


@dataclass(frozen=True)
class PhaseRobustReadoutBound:
    energy_model: PhaseEnergyModel
    observable_name: str
    constant_center: np.ndarray
    content_phase_amplitude: np.ndarray
    periodic_amplitude: np.ndarray
    residual_radius: np.ndarray
    uniform_absolute_cap: np.ndarray


def phase_robust_readout_bound(model,observable,observable_name):
    """Uniform in time AND a single unknown common arrival phase.

    E_res<=E_initial+||g||+.5 lambda_max(H), where g=Gram[1:,0],
    H=Gram[1:,1:]. Exact energy maximum when initial EXCESS is zero;
    otherwise a sufficient, generally conservative ceiling. Output sums
    separately maximize content-center and energy effects, hence need not be
    tight. Correlated quadratures and initial histories are not randomized.
    Readouts are supplied node perturbations, not inferred physical stress.
    """
    if not isinstance(model,PhaseEnergyModel):raise ValueError('phase energy model required')
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    R=real(observable);r=model.reference;g=r.geometry
    norms=content_readout_dual_norms(g,R)
    center_hat=content_center(g,r.content_phasor.real)+1j*content_center(g,r.content_phasor.imag)
    center=real(R@model.initial_center_state)
    center_amp=real(np.abs(R@center_hat));periodic_amp=real(np.abs(R@r.physical_phasor))
    radius=real(math.sqrt(2)*math.sqrt(model.uniform_excess_ceiling)*norms)
    cap=real(np.abs(center)+center_amp+periodic_amp+radius)
    return PhaseRobustReadoutBound(model,observable_name,center,center_amp,periodic_amp,radius,cap)
