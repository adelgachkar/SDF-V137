"""Content-class energy completion for the supplied LOCAL delay tangent.

No damping, new stiffness, topology or physical SDF mode is chosen. Histories
below are PERTURBATIONS of power-normalized traveling waves, not absolute
background queues. Integration is exact for supplied piecewise-constant
profiles; this is a read-only identity/bound, not a time integrator. In exact
arithmetic positive restricted stiffness gives a homogeneous linear energy
stability theorem. Floating diagnoses are NOT validated interval proofs.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from prestressed_delay_network import PrestressedTangent,low_rate_tangent


@dataclass(frozen=True)
class ComponentStorage:
    nodes: tuple
    edges: tuple
    compliance: float
    volume_gradient: np.ndarray


@dataclass(frozen=True)
class ContentGeometry:
    tangent: PrestressedTangent
    components: tuple
    stiffness: np.ndarray
    eigenvalues: np.ndarray
    numerical_cutoff: float
    status: str


def content_geometry(tangent):
    """Classify S(0+) on component-conserved content, not on free p/v/q."""
    if not isinstance(tangent,PrestressedTangent):raise ValueError('declared equilibrium tangent required')
    parent=list(range(5))
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    for a,b in tangent.edges:parent[find(a)]=find(b)
    components=[];scale=float(np.linalg.norm(tangent.geometric_tangent))
    for root in sorted({find(i) for i in range(5)}):
        nodes=tuple(i for i in range(5) if find(i)==root)
        edges=tuple(j for j,(a,b) in enumerate(tangent.edges) if find(a)==root)
        C=float(np.sum(tangent.C[list(nodes)]))+sum(tangent.delays[j]/tangent.Z[2*j] for j in edges)
        g=real(np.sum(tangent.G[list(nodes)],axis=0))
        components.append(ComponentStorage(nodes,edges,float(C),g))
        scale+=float(np.linalg.norm(np.outer(g,g)/C))
    K=low_rate_tangent(tangent);e=np.linalg.eigvalsh(K)
    cutoff=8192*np.finfo(float).eps*scale
    if e[0]>cutoff:status='positive_on_content_class'
    elif e[0]<-cutoff:status='negative_direction'
    else:status='marginal_or_unresolved'
    return ContentGeometry(tangent,tuple(components),K,real(e),float(cutoff),status)


@dataclass(frozen=True)
class WaveHistory:
    durations: np.ndarray
    right: np.ndarray
    left: np.ndarray


def wave_history(tangent,index,durations,right,left):
    """Power-normalized perturbations on lookback intervals summing to tau."""
    if not isinstance(index,(int,np.integer)) or isinstance(index,(bool,np.bool_)) or not 0<=index<len(tangent.edges):
        raise ValueError('declared path index required')
    d=real(durations)
    if d.ndim!=1 or not len(d) or np.any(d<=0):raise ValueError('positive finite history intervals required')
    total=math.fsum(d);tau=tangent.delays[index]
    if abs(total-tau)>8192*np.finfo(float).eps*max(total,tau):raise ValueError('history must cover the full supplied one-way delay')
    return WaveHistory(d,real(right,d.shape),real(left,d.shape))


@dataclass(frozen=True)
class ContentEnergy:
    geometry: ContentGeometry
    physical_state: np.ndarray
    histories: tuple
    content: np.ndarray
    mean_pressures: np.ndarray
    deviation_energy: float
    direct_energy: float
    completed_energy: float
    completion_residual: float
    center_state: object
    excess_energy: object


def content_energy(geometry,pressure_perturbation,velocity_perturbation,coordinate_perturbation,histories):
    """Complete squares without setting content to zero or resetting any wave.

    k_A=sum C dp+g_A dq+sum integral(wR+wL)/sqrtZ is conserved only
    without component volume sources. For positive S(0+), center_state is a
    MATHEMATICAL stationary perturbation in this content class, not a changed
    input/network state. Excess energy is about that center, not base energy.
    """
    if not isinstance(geometry,ContentGeometry):raise ValueError('declared content geometry required')
    t=geometry.tangent;p=real(pressure_perturbation,(5,));v=real(velocity_perturbation,(2,));q=real(coordinate_perturbation,(2,))
    histories=tuple(histories)
    if len(histories)!=len(t.edges):raise ValueError('every occupied perturbation history is required')
    checked=[]
    for j,h in enumerate(histories):
        if not isinstance(h,WaveHistory):raise ValueError('declared wave history required')
        checked.append(wave_history(t,j,h.durations,h.right,h.left))
    checked=tuple(checked);k=[];means=[];deviation=0.;minimum=0.;wave=0.
    for c in geometry.components:
        ids=list(c.nodes);ell=float(t.C[ids]@p[ids])
        for j in c.edges:
            h=checked[j];ell+=float(h.durations@(h.right+h.left))/math.sqrt(t.Z[2*j])
        value=ell+float(c.volume_gradient@q);mean=ell/c.compliance
        k.append(value);means.append(mean);minimum+=.5*ell*ell/c.compliance
        deviation+=.5*float(t.C[ids]@((p[ids]-mean)**2))
        for j in c.edges:
            h=checked[j];offset=mean/(2*math.sqrt(t.Z[2*j]))
            deviation+=float(h.durations@((h.right-offset)**2+(h.left-offset)**2))
            wave+=float(h.durations@(h.right*h.right+h.left*h.left))
    kinetic=.5*float(v@t.M@v);geometric=.5*float(q@t.geometric_tangent@q)
    pressure=.5*float(p@(t.C*p))
    direct=kinetic+geometric+pressure+wave;completed=kinetic+geometric+minimum+deviation
    scale=abs(kinetic)+abs(geometric)+abs(pressure)+abs(wave)+abs(minimum)+abs(deviation)
    if not all(math.isfinite(z) for z in (direct,completed,scale)):raise FloatingPointError('incremental energy scale unresolved')
    residual=direct-completed
    if abs(residual)>8192*np.finfo(float).eps*scale:raise FloatingPointError('content energy completion unresolved; no energy repair')
    center=None;excess=None
    if geometry.status=='positive_on_content_class':
        rhs=sum((c.volume_gradient*k[a]/c.compliance for a,c in enumerate(geometry.components)),np.zeros(2))
        qe=np.linalg.solve(geometry.stiffness,rhs);pe=np.zeros(5)
        for a,c in enumerate(geometry.components):pe[list(c.nodes)]=(k[a]-c.volume_gradient@qe)/c.compliance
        center=real(np.concatenate((pe,np.zeros(2),qe)))
        excess=.5*float((q-qe)@geometry.stiffness@(q-qe))+.5*float(v@t.M@v)+deviation
        if not math.isfinite(excess) or excess<0:raise FloatingPointError('positive excess energy unresolved')
    return ContentEnergy(geometry,real(np.concatenate((p,v,q))),checked,real(k),real(means),float(deviation),
        float(direct),float(completed),float(residual),center,None if excess is None else float(excess))


@dataclass(frozen=True)
class ContentReadoutBound:
    observable_name: str
    center: np.ndarray
    current: np.ndarray
    radius: np.ndarray
    energy_budget: float


def content_readout_bounds(analysis,observable,observable_name,*,energy_budget=None):
    """Bounds on supplied linear NODE p5/v2/q2 outputs around class equilibrium.

    Positive S(0+) only. Uses the dual norm after projecting fluid deviations
    onto zero-content fields. No pointwise wave trace/peak bound is implied;
    histories have L2 control only. Homogeneous dynamics conserve this excess
    energy AND component contents. Future forcing needs independently justified
    bounds on excess energy AND any changing component content/center. A raw
    total-energy/work budget alone is not enough when volume sources move the
    content class. Passing energy_budget does not establish a future budget.
    No stress/constitutive map is inferred from a supplied matrix's name.
    """
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:
        raise ValueError('positive content-class energy is required; no marginal/negative bound')
    R=real(observable)
    if R.ndim!=2 or R.shape[1]!=9 or not len(R):raise ValueError('nonempty supplied readout of p5/v2/q2 required')
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    budget=analysis.excess_energy if energy_budget is None else energy_budget
    if isinstance(budget,(bool,np.bool_)) or np.iscomplexobj(budget) or not math.isfinite(budget) or budget<analysis.excess_energy:
        raise ValueError('finite nonnegative energy budget must cover current excess energy')
    norms=content_readout_dual_norms(analysis.geometry,R)
    radius=math.sqrt(2)*math.sqrt(budget)*norms
    return ContentReadoutBound(observable_name,real(R@analysis.center_state),
        real(R@analysis.physical_state),real(radius),float(budget))


def content_readout_dual_norms(geometry,observable):
    """State-independent constrained dual norms; no fictitious energy budget.

    Shared by state readout bounds and source-power inequalities. Positive
    content-class stiffness is required; no material/stress map is inferred.
    """
    if not isinstance(geometry,ContentGeometry) or geometry.status!='positive_on_content_class':
        raise ValueError('positive content-class geometry required')
    R=real(observable)
    if R.ndim!=2 or R.shape[1]!=9 or not len(R):raise ValueError('nonempty supplied readout of p5/v2/q2 required')
    t=geometry.tangent;rp=R[:,:5];rv=R[:,5:7];rq=R[:,7:].copy()
    fluid_dual=np.zeros(len(R))
    for c in geometry.components:
        ids=list(c.nodes);mu=np.sum(rp[:,ids],axis=1)/c.compliance
        rq-=np.outer(mu,c.volume_gradient)
        # Positive sum-of-squares form, not subtraction/clipping of roundoff.
        fluid_dual+=np.sum((rp[:,ids]-mu[:,None]*t.C[ids])**2/t.C[ids],axis=1)
        for j in c.edges:fluid_dual+=mu*mu*t.delays[j]/t.Z[2*j]
    qdual=np.linalg.solve(np.linalg.cholesky(geometry.stiffness),rq.T)
    vdual=np.linalg.solve(np.linalg.cholesky(t.M),rv.T)
    dual=fluid_dual+np.sum(qdual*qdual,axis=0)+np.sum(vdual*vdual,axis=0)
    return real(np.sqrt(dual))
