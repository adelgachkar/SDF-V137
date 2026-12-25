"""Conditional sealed-cell potential and prestress tangent, NOT material data.

Fixed positive compliances, affine Cartesian surface modes and optionally a
CONSTANT GENERALIZED dead force are supplied. No ports/sources/wave queues
are eliminated by this API: its reference is sealed from the outset. Basis
restrictions describe affine coordinate subspaces, NOT curved constraints,
contact cones, follower loads or actual SDF modes. Local energy stability is
not absence of forced stress resonance, damping, or physical fabric failure.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.linalg import eigh
from whole_crystal_compatibility import real
from pressure_volume_coupling import PressureVolumeCoupling
from finite_volume_exchange import coupling_at


def volume_hessians(model,coordinates):
    """Analytic second derivatives of oriented triangular determinant volumes.

    Six product-rule terms are evaluated for each unordered mode pair. Both
    positions and modes are centered per cell to reduce translation-related
    cancellation; moving the centroid is differentiated too. No finite
    differences, fitted volume law, or Hessian symmetrizing projection.
    """
    current=coupling_at(model,coordinates);x=current.mesh.vertices
    n=len(model.modes);H=np.zeros((len(model.mesh.cells),n,n))
    for cell,faces in enumerate(model.mesh.cells):
        used=sorted({node for face in faces for node in face})
        r=x-np.mean(x[used],axis=0)
        phi=model.modes-np.mean(model.modes[:,used,:],axis=1)[:,None,:]
        for i in range(n):
            for j in range(i,n):
                terms=[]
                for a,b,c in faces:
                    u,v=phi[i],phi[j]
                    value=(u[a]@(np.cross(v[b],r[c])+np.cross(r[b],v[c]))
                          +v[a]@(np.cross(u[b],r[c])+np.cross(r[b],u[c]))
                          +r[a]@(np.cross(u[b],v[c])+np.cross(v[b],u[c])))/6
                    terms.append(float(value))
                H[cell,i,j]=H[cell,j,i]=math.fsum(terms)
    return real(H)


@dataclass(frozen=True)
class SealedReference:
    model: PressureVolumeCoupling
    compliances: np.ndarray
    content: np.ndarray
    reference_coordinates: np.ndarray
    dead_force: np.ndarray


def sealed_reference(model,coordinates,pressures,compliances,*,dead_force=None):
    """kappa=C*p_ref+V(q_ref); Cp+V is a model invariant, not a full EOS.

    The force is supplied, never automatically balanced to invent equilibrium.
    No wall elasticity or pressure-dependent compliance is added here.
    """
    current=coupling_at(model,coordinates);n=len(model.modes);c=len(model.mesh.cells)
    C=real(compliances,(c,));p=real(pressures,(c,));q=real(coordinates,(n,))
    if np.any(C<=0):raise ValueError('positive supplied cell compliances required')
    f=real(np.zeros(n) if dead_force is None else dead_force,(n,))
    return SealedReference(model,C,real(C*p+current.mesh.volumes),q,f)


@dataclass(frozen=True)
class SealedResponse:
    coordinates: np.ndarray
    pressures: np.ndarray
    volumes: np.ndarray
    G: np.ndarray
    volume_hessians: np.ndarray
    force: np.ndarray
    gradient: np.ndarray
    material_tangent: np.ndarray
    geometric_tangent: np.ndarray
    total_tangent: np.ndarray
    compression_energy: float
    dead_load_potential: float
    total_potential: float


def sealed_response(reference,coordinates):
    """U=.5*(kappa-V).T C^-1 (kappa-V) - f.(q-q_ref).

    grad U=-G.T p-f; Hess U=G.T C^-1 G-sum_c p_c Hess(V_c).
    The second term is prestress/geometry, NOT an additional fitted spring.
    The first term alone is the frozen-geometry pressure tangent of stage29.
    """
    if not isinstance(reference,SealedReference):raise ValueError('declared sealed reference required')
    model=reference.model;q=real(coordinates,(len(model.modes),))
    current=coupling_at(model,q);V=current.mesh.volumes;G=current.G
    p=real((reference.content-V)/reference.compliances)
    H=volume_hessians(model,q)
    material=(G.T/reference.compliances)@G
    geometric=-np.einsum('c,cab->ab',p,H)
    force=real(G.T@p+reference.dead_force)
    compression=float(.5*np.sum(reference.compliances*p*p))
    dead=float(-reference.dead_force@(q-reference.reference_coordinates))
    if not all(math.isfinite(v) for v in (compression,dead,compression+dead)):
        raise FloatingPointError('potential scale unresolved')
    return SealedResponse(q,p,V,G,H,force,real(-force),real(material),
        real(geometric),real(material+geometric),compression,dead,compression+dead)


@dataclass(frozen=True)
class SealedModes:
    response: SealedResponse
    basis: np.ndarray
    restricted_force: np.ndarray
    equilibrium_residual: float
    equilibrium_tolerance: float
    eigenvalues: np.ndarray
    physical_modes: np.ndarray
    eigenvalue_tolerance: float
    classification: str


def sealed_linear_modes(reference,coordinates,mass,*,basis=None,equilibrium_tolerance=1e-10):
    """M*rddot + K*r=0 only at equilibrium on a supplied AFFINE subspace.

    Force tolerance is ABSOLUTE in the caller's restricted-coordinate units;
    it is numerical, not a physical threshold. Near-zero eigenvalues remain
    inconclusive. A nonstationary point reports 'not_equilibrium', never a
    stability verdict. Generalized eigenvalues use the supplied SPD mass.
    Do not reuse this for nonlinear contact constraints: their curvature and
    reactions add terms not present in an affine basis restriction.
    """
    response=sealed_response(reference,coordinates);n=len(response.force)
    if isinstance(equilibrium_tolerance,(bool,np.bool_)) or np.iscomplexobj(equilibrium_tolerance) or not math.isfinite(equilibrium_tolerance) or equilibrium_tolerance<0:
        raise ValueError('finite nonnegative absolute equilibrium tolerance required')
    M=real(mass,(n,n))
    if not np.array_equal(M,M.T):raise ValueError('explicitly symmetric supplied mass required; no repair')
    e=np.linalg.eigvalsh(M)
    if e[0]<=0:raise ValueError('positive definite supplied mass required')
    if e[0]<=1024*np.finfo(float).eps*n*e[-1]:raise FloatingPointError('mass conditioning unresolved')
    N=real(np.eye(n) if basis is None else basis)
    if N.ndim!=2 or N.shape[0]!=n or not 1<=N.shape[1]<=n:
        raise ValueError('nonempty declared affine-subspace basis required')
    s=np.linalg.svd(N,compute_uv=False)
    if s[-1]<=1024*np.finfo(float).eps*max(N.shape)*s[0]:raise ValueError('independent resolved basis columns required')
    Mr=N.T@M@N;K=N.T@response.total_tangent@N
    # eigh uses a symmetric triangle; test the unsymmetrized operator first.
    scale=float(np.linalg.norm(N.T@response.material_tangent@N)+np.linalg.norm(N.T@response.geometric_tangent@N))
    if np.linalg.norm(K-K.T)>4096*np.finfo(float).eps*scale:
        raise FloatingPointError('tangent symmetry unresolved')
    values,vectors=eigh(K,Mr)
    positive=eigh(N.T@response.material_tangent@N,Mr,eigvals_only=True)
    prestress=eigh(N.T@response.geometric_tangent@N,Mr,eigvals_only=True)
    cutoff=4096*np.finfo(float).eps*N.shape[1]*(np.max(np.abs(positive))+np.max(np.abs(prestress)))
    if not math.isfinite(float(cutoff)):raise FloatingPointError('eigenvalue scale unresolved')
    restricted=real(N.T@response.force);residual=float(np.linalg.norm(restricted))
    if residual>equilibrium_tolerance:label='not_equilibrium'
    elif values[0]<-cutoff:label='linearly_unstable'
    elif values[0]>cutoff:label='strict_local_minimum'
    else:label='marginal_or_unresolved'
    return SealedModes(response,N,restricted,residual,float(equilibrium_tolerance),
        real(values),real(N@vectors),float(cutoff),label)
