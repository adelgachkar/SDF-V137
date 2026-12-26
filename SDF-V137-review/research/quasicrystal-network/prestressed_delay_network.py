"""Rest-equilibrium tangent of a DECLARED prestressed, connected delay network.

Fixed supplied ports/impedances/one-way delays; five pressure and two supplied
mechanical modes. Includes geometric prestress, NOT a new material spring.
All existing background wave queues must match an explicit stationary state;
no memory is erased to manufacture one. Only constant generalized dead loads,
no steady through-flow, contact switching, variable port geometry or damping.
Growing roots are numerical candidates, NOT interval/global stability proofs.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import brentq
from whole_crystal_compatibility import real
from finite_volume_exchange import coupling_at
from sealed_pressure_stability import volume_hessians
from five_cavity_wave_network import FiveCavityWaveNetwork
from delayed_resonance_diagnostic import HarmonicDelayBranch,_complex_array


@dataclass(frozen=True)
class PrestressedTangent:
    C: np.ndarray
    M: np.ndarray
    G: np.ndarray
    geometric_tangent: np.ndarray
    P: np.ndarray
    Z: np.ndarray
    delays: np.ndarray
    edges: tuple
    transform: np.ndarray
    physical_map: np.ndarray
    D: np.ndarray
    B: np.ndarray
    source_map: np.ndarray
    energy_metric: np.ndarray
    equilibrium_residual: float
    background_wave_energy: float


def prestressed_tangent(model,network,*,dead_force=None,equilibrium_tolerance=1e-10):
    """Linearize about REST. q is retained; Cp+V is NOT sealed per cavity.

    Absolute equilibrium tolerance has caller-dependent units and is purely
    numerical. Background p must agree across each supplied connection, with
    a=b=p/2 at both ends. Every occupied sample is checked, not reset.
    """
    if type(network) is not FiveCavityWaveNetwork:raise ValueError('five-cavity reference network required')
    if isinstance(equilibrium_tolerance,(bool,np.bool_)) or np.iscomplexobj(equilibrium_tolerance) or not math.isfinite(equilibrium_tolerance) or equilibrium_tolerance<0:
        raise ValueError('finite nonnegative absolute equilibrium tolerance required')
    current=coupling_at(model,network.q)
    if current.G.shape!=(5,2):raise ValueError('five declared cells and two supplied modes required')
    # Revalidate supplied data; never rely on a cached/frozen original G or A.
    prototype=FiveCavityWaveNetwork(network.C,network.M,current.G,network.connections,
        network.dt,network.p,network.v,network.q)
    f=real(np.zeros(2) if dead_force is None else dead_force,(2,))
    mechanical=float(np.linalg.norm(current.G.T@prototype.p+f))
    if mechanical>equilibrium_tolerance or np.linalg.norm(prototype.v)>equilibrium_tolerance:
        raise ValueError('supplied state is not a stationary mechanical equilibrium; no balancing repair')
    if len(network.lines)!=len(prototype.connections):raise ValueError('all supplied wave histories required')
    delays=[];background=0.
    for edge,line in zip(prototype.connections,network.lines):
        if line.dt!=prototype.dt or len(line.right)!=edge.delay_steps or len(line.left)!=edge.delay_steps:
            raise ValueError('occupied delay history/timestep mismatch')
        pl,pr=prototype.p[edge.left],prototype.p[edge.right]
        if abs(pl-pr)>equilibrium_tolerance:raise ValueError('stationary no-through-flow pressure mismatch')
        expected=pl/(2*math.sqrt(edge.impedance))
        for values in (line.right,line.left):
            samples=real(list(values),(edge.delay_steps,))
            if np.max(np.abs(samples-expected))>equilibrium_tolerance:
                raise ValueError('background occupied waves are not stationary; history retained and rejected')
            background+=prototype.dt*float(samples@samples)
        delays.append(edge.delay_steps*prototype.dt)
    C=prototype.C;M=prototype.M;G=current.G;P=prototype.P;Z=prototype.Z
    K=-np.einsum('c,cab->ab',prototype.p,volume_hessians(model,prototype.q))
    R=block_diag(np.diag(np.sqrt(C)),np.linalg.cholesky(M).T,np.eye(2))
    inv=np.linalg.solve(R,np.eye(9));W=(P/Z[None,:])@P.T
    physical_D=np.zeros((9,9));physical_D[:5,:5]=-W/C[:,None]
    physical_D[:5,5:7]=-G/C[:,None];physical_D[5:7,:5]=np.linalg.solve(M,G.T)
    physical_D[5:7,7:]=-np.linalg.solve(M,K);physical_D[7:,5:7]=np.eye(2)
    physical_B=np.zeros((9,len(Z)));physical_B[:5]=(P/np.sqrt(Z)[None,:])/C[:,None]
    sources=np.zeros((9,7));sources[:5,:5]=np.diag(1/C);sources[5:7,5:]=np.linalg.solve(M,np.eye(2))
    metric=inv.T@block_diag(np.diag(C),M,K)@inv
    return PrestressedTangent(real(C),real(M),G,real(K),real(P),real(Z),real(delays),
        tuple((e.left,e.right) for e in prototype.connections),real(R),real(inv),
        real(R@physical_D@inv),real(R@physical_B),real(R@sources),real(metric),mechanical,float(background))


def exponential_operator(tangent,exponent):
    """Exact delay exp(-s*tau), NOT the packet-step rational frequency map."""
    if not isinstance(tangent,PrestressedTangent):raise ValueError('prestressed reference tangent required')
    if isinstance(exponent,(bool,np.bool_)) or not np.isscalar(exponent) or not np.isfinite(exponent):
        raise ValueError('finite complex exponential rate required')
    n=9;m=len(tangent.Z);returning=np.zeros((m,m),dtype=complex)
    for j,tau in enumerate(tangent.delays):
        phase=np.exp(-exponent*tau)
        returning[2*j,2*j+1]=phase;returning[2*j+1,2*j]=phase
    F=np.block([[exponent*np.eye(n)-tangent.D,-2*tangent.B],
        [-returning@tangent.B.T,np.eye(m)+returning]])
    if not np.all(np.isfinite(F)):raise FloatingPointError('delay exponential scale unresolved')
    return _complex_array(F),_complex_array(returning)


def prestressed_harmonic_branch(tangent,frequency):
    """Reuse stage24 rank/forcing/readout diagnostic, on THIS local tangent.

    Energy whitening of p/v is retained, q is explicit. The full storage
    metric can be indefinite; Euclidean y-norm is NOT its energy. Frequency
    power balance remains valid, but imaginary-axis testing is NOT a proof
    that there are no growing positive-real roots.
    """
    if isinstance(frequency,(bool,np.bool_)) or np.iscomplexobj(frequency) or not math.isfinite(frequency) or frequency<=0:
        raise ValueError('positive supplied angular frequency required')
    F,returning=exponential_operator(tangent,1j*frequency)
    return HarmonicDelayBranch(float(frequency),tangent.D,tangent.B,returning,
        tangent.source_map,_complex_array(tangent.physical_map),F)


def low_rate_tangent(tangent):
    """s->0+ mechanical tangent of connected pressure-equilibrating components.

    Each supplied lossless line contributes tau/Z to common-pressure storage;
    this is derived from BOTH traveling-wave energies, not fitted damping.
    Per-component conserved content is fixed for the nonzero-rate limit.
    This is NOT the unconstrained s=0 full operator, which retains DC freedoms.
    """
    parent=list(range(5))
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    for a,b in tangent.edges:parent[find(a)]=find(b)
    K=tangent.geometric_tangent.copy()
    for root in {find(i) for i in range(5)}:
        nodes=[i for i in range(5) if find(i)==root]
        compliance=float(np.sum(tangent.C[nodes]))
        for j,(a,b) in enumerate(tangent.edges):
            if find(a)==root:compliance+=tangent.delays[j]/tangent.Z[2*j]
        g=np.sum(tangent.G[nodes],axis=0)
        K+=np.outer(g,g)/compliance
    return real(K)


def _rate_fluid(tangent,rate):
    if isinstance(rate,(bool,np.bool_)) or np.iscomplexobj(rate) or not math.isfinite(rate) or rate<=0:
        raise ValueError('positive finite real exponential rate required')
    L=np.zeros((5,5))
    for j,(a,b) in enumerate(tangent.edges):
        x=rate*tangent.delays[j];r=math.exp(-x);den=-math.expm1(-2*x)
        if den==0:raise FloatingPointError('small delay-rate product unresolved')
        # Common/difference form avoids cancellation in coth-csch.
        one_minus_r=-math.expm1(-x)
        common=one_minus_r/(1+r)/tangent.Z[2*j]
        difference=(1+r)/one_minus_r/tangent.Z[2*j]
        plus=np.zeros(5);minus=np.zeros(5);plus[a]+=1;plus[b]+=1;minus[a]+=1;minus[b]-=1
        L+=common*np.outer(plus,plus)/2+difference*np.outer(minus,minus)/2
    return rate*np.diag(tangent.C)+L


def positive_rate_stiffness(tangent,rate):
    """Schur complement, valid for REAL rate>0 with passive supplied lines.

    s²M+Kgeom+s G.T(s C+L(s))^-1 G. The pressure storage stays in
    pressure/waves; adding sealed G.T C^-1 G AGAIN would double count it.
    """
    A=_rate_fluid(tangent,rate)
    return real(rate*rate*tangent.M+tangent.geometric_tangent+
        rate*tangent.G.T@np.linalg.solve(A,tangent.G))


@dataclass(frozen=True)
class GrowingCandidate:
    rate: float
    physical_state: np.ndarray
    full_state: np.ndarray
    relative_operator_residual: float
    bracket: tuple


def bracketed_growth_candidate(tangent,lower,upper):
    """Bracketed zero of the smallest symmetric mechanical eigenvalue only.

    Caller supplies a finite positive bracket. No parameter fitting, complete
    root count, claim of uniqueness or interval certification. No sign change
    means this diagnostic refuses the bracket, NOT that the network is stable.
    """
    for s in (lower,upper):_rate_fluid(tangent,s)
    if lower>=upper:raise ValueError('increasing supplied positive rate bracket required')
    fun=lambda s:np.linalg.eigvalsh(positive_rate_stiffness(tangent,s))[0]
    rate=float(brentq(fun,lower,upper,xtol=1e-13,rtol=1e-13))
    K=positive_rate_stiffness(tangent,rate);_,modes=np.linalg.eigh(K);q=modes[:,0]
    p=-rate*np.linalg.solve(_rate_fluid(tangent,rate),tangent.G@q)
    x=np.concatenate((p,rate*q,q));y=tangent.transform@x
    F,R=exponential_operator(tangent,rate)
    waves=np.linalg.solve(np.eye(len(tangent.Z))+R,R@tangent.B.T@y)
    full=np.concatenate((y,waves));res=float(np.linalg.norm(F@full)/(np.linalg.norm(F)*np.linalg.norm(full)))
    if not math.isfinite(res) or res>1e-9:raise FloatingPointError('growing candidate residual unresolved')
    return GrowingCandidate(rate,real(x),_complex_array(full),res,(float(lower),float(upper)))
