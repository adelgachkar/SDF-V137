"""Geometric pressure/volume virtual-work bridge on DECLARED closed meshes.

Uniform INTERNAL pressure perturbation acts outward on its wall; p is signed
relative to a declared common reference pressure. These control meshes
are not identified as the actual SDF cavities. Supplied surface modes are
kinematic witnesses, not selected material responses or admissible finite
contact trajectories. No stiffness, mass, damping, Berry force, wall opening
or inter-crystal placement is inferred. Volume positivity and mesh incidence
checks do NOT certify global self-avoidance or a physical cavity topology.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np
from whole_crystal_compatibility import real
from tetrahedral_pair_geometry import OpenFan


def _index(i,n):
    return isinstance(i,(int,np.integer)) and not isinstance(i,(bool,np.bool_)) and 0<=i<n


def _orientation(face):
    return (-1)**sum(face[i]>face[j] for i in range(3) for j in range(i+1,3))


@dataclass(frozen=True)
class ClosedPressureMesh:
    vertices: np.ndarray
    cells: tuple
    volumes: np.ndarray
    volume_gradients: np.ndarray
    shared_triangles: int
    boundary_triangles: int


def closed_pressure_mesh(vertices,cells):
    """Check supplied closed, coherently OUTWARD oriented triangular surfaces.

    Each cell boundary edge must occur twice with opposite directions. Shared
    triangles have at most two opposite owners. Negative/unresolved volume is
    rejected, not made positive by abs(), and no face is auto-reoriented here.
    Disconnected shells, overlaps without shared vertex labels, finite-motion
    clearance and actual SDF cavity anatomy require separate geometry checks.
    """
    x=real(vertices)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<4:raise ValueError('at least four declared 3D vertices required')
    cells=tuple(tuple(tuple(face) for face in cell) for cell in cells)
    if not cells:raise ValueError('at least one closed cell required')
    gradients=np.zeros((len(cells),len(x),3));volumes=[];owners={}
    for c,faces in enumerate(cells):
        if len(faces)<4:raise ValueError('closed cell needs at least four triangular faces')
        seen=set();edges=Counter();undirected=Counter();used=set()
        for face in faces:
            if len(face)!=3 or any(not _index(i,len(x)) for i in face) or len(set(face))!=3:
                raise ValueError('three distinct in-range integer face indices required')
            key=tuple(sorted(face))
            if key in seen:raise ValueError('duplicate face in one cell')
            seen.add(key);used.update(face);owners.setdefault(key,[]).append(_orientation(face))
            for i,j in zip(face,face[1:]+face[:1]):
                edges[(i,j)]+=1;undirected[tuple(sorted((i,j)))]+=1
        if any(count!=2 for count in undirected.values()) or any(edges[(i,j)]!=edges[(j,i)] for i,j in edges):
            raise ValueError('cell surface is not closed and coherently oriented')
        origin=np.mean(x[list(used)],axis=0);r=x-origin
        length=float(np.max(np.linalg.norm(r[list(used)],axis=1)))
        if not math.isfinite(length) or length==0:raise ValueError('finite nonzero geometric scale required')
        volume_terms=[]
        for a,b,d in faces:
            area_vector=np.cross(x[b]-x[a],x[d]-x[a])/2
            area=float(np.linalg.norm(area_vector))
            if not math.isfinite(area) or area==0:raise ValueError('nondegenerate triangular faces required')
            if area<=128*np.finfo(float).eps*length**2:
                raise FloatingPointError('face area unresolved at supplied geometry scale')
            for node in (a,b,d):gradients[c,node]+=area_vector/3
            volume_terms.append(float(r[a]@np.cross(r[b],r[d]))/6)
        volume=math.fsum(volume_terms)
        if not math.isfinite(volume) or volume<=0:raise ValueError('positive outward-oriented cell volume required')
        if volume<=128*np.finfo(float).eps*length**3:
            raise FloatingPointError('cell volume unresolved at supplied geometry scale')
        volumes.append(volume)
    for signs in owners.values():
        if len(signs)>2 or (len(signs)==2 and signs[0]==signs[1]):
            raise ValueError('shared face must have at most two opposite owners')
    return ClosedPressureMesh(x,cells,real(volumes),real(gradients),
        sum(len(v)==2 for v in owners.values()),sum(len(v)==1 for v in owners.values()))


@dataclass(frozen=True)
class PressureVolumeCoupling:
    mesh: ClosedPressureMesh
    modes: np.ndarray
    G: np.ndarray
    constraint_rows: np.ndarray
    constraint_residual: float
    constraint_allowance: float


def pressure_volume_coupling(mesh,modes,*,constraint_rows=None):
    """G[c,a]=sum_n grad(V_c)[n] dot mode[a,n], with caller-supplied modes.

    Optional rows test ONLY declared homogeneous tangent equalities. They do
    not select a contact branch or establish finite admissibility. Zero rows
    of constraints mean no constraints assumed, not free physical rotation.
    Units of G depend on mode coordinates: length modes give area, angular
    modes give volume. A mass/inertia with matching units is still required.
    """
    if not isinstance(mesh,ClosedPressureMesh):raise ValueError('declared closed pressure mesh required')
    modes=real(modes);n=len(mesh.vertices)
    if modes.ndim!=3 or modes.shape[1:]!=(n,3) or len(modes)==0:
        raise ValueError('one or more declared modes with shape (modes,nodes,3) required')
    rows=real(np.empty((0,3*n)) if constraint_rows is None else constraint_rows)
    if rows.ndim!=2 or rows.shape[1]!=3*n:raise ValueError('constraint rows must act on all Cartesian node velocities')
    residual=float(np.linalg.norm(rows@modes.reshape((len(modes),-1)).T))
    scale=float(np.linalg.norm(rows)*np.linalg.norm(modes))
    allowance=1024*np.finfo(float).eps*max(1,*rows.shape,len(modes))*scale
    if not math.isfinite(residual) or not math.isfinite(allowance):raise FloatingPointError('mode compatibility unresolved')
    if residual>allowance:raise ValueError('supplied modes violate declared tangent equalities; no projection')
    G=np.einsum('cnd,and->ca',mesh.volume_gradients,modes)
    return PressureVolumeCoupling(mesh,modes,real(G),rows,residual,allowance)


@dataclass(frozen=True)
class PressureWork:
    volume_rates: np.ndarray
    generalized_forces: np.ndarray
    nodal_forces: np.ndarray
    nodal_velocities: np.ndarray
    fluid_compression_power: float
    mechanical_power: float
    surface_power: float
    reciprocal_residual: float
    surface_residual: float


def pressure_work(coupling,pressures,rates):
    """Uniform internal pressure: F=G.T p and dV/dt=G qdot.

    Fluid compression power from wall motion is -p.G.qdot, mechanical power
    is its opposite. Through-port flows belong to separate existing accounts.
    Forces on each affine triangle use the exact area/3 nodal load weights.
    This is a work identity, not a prediction of motion from pressure alone.
    """
    p=real(pressures,(len(coupling.mesh.cells),));v=real(rates,(len(coupling.modes),))
    volume_rates=real(coupling.G@v);force=real(coupling.G.T@p)
    nodal=real(np.einsum('c,cnd->nd',p,coupling.mesh.volume_gradients))
    velocity=real(np.einsum('a,and->nd',v,coupling.modes))
    mechanical=float(force@v);fluid=-float(p@volume_rates);surface=float(np.sum(nodal*velocity))
    if not all(math.isfinite(z) for z in (mechanical,fluid,surface)):raise FloatingPointError('pressure work scale unresolved')
    return PressureWork(volume_rates,force,nodal,velocity,fluid,mechanical,surface,
        mechanical+fluid,surface-mechanical)


def displaced_vertices(coupling,coordinates):
    """A supplied affine-mode snapshot, not an integrated/admissible trajectory."""
    q=real(coordinates,(len(coupling.modes),))
    return real(coupling.mesh.vertices+np.einsum('a,and->nd',q,coupling.modes))


@dataclass(frozen=True)
class FanInterfaceControl:
    mesh: ClosedPressureMesh
    coupling: PressureVolumeCoupling
    original_vertex_count: int
    interface_indices: tuple
    modal_area_coefficient: float


def fan_interface_control(edge=1.,interfaces=(1,4)):
    """Explicit geometry witness, NOT the SDF cavity or its two actual flaps.

    Start with the existing regular five-tetrahedron open fan. Subdivide two
    selected internal AB-C_j faces about their centroids. A mode moves ONLY
    that centroid along the left cell's outward unit normal, with rim fixed
    relative to the common body frame. This is a flexible internal tent, not
    a rigid face rotating independently and not an anchor to external space.
    The eight original vertices supply relative-frame rim constraints only.
    """
    if isinstance(edge,(bool,np.bool_)) or np.iscomplexobj(edge) or not math.isfinite(edge) or edge<=0:
        raise ValueError('positive finite real edge required')
    interfaces=tuple(interfaces)
    if len(interfaces)!=2 or len(set(interfaces))!=2 or any(not _index(j,5) or j==0 for j in interfaces):
        raise ValueError('two distinct internal interfaces j in 1..4 required')
    fan=OpenFan(edge);lookup=fan.vertices();names=('A','B')+tuple(f'C{j}' for j in range(6))
    original=np.array([lookup[k] for k in names]);vertices=list(original)
    tetrahedra=[(0,1,2+j,3+j) for j in range(5)];refinements={};normals=[]
    for j in interfaces:
        face=(0,1,2+j);center=np.mean(original[list(face)],axis=0)
        normal=np.cross(original[1]-original[0],original[2+j]-original[0])
        normal/=np.linalg.norm(normal)
        if normal@(center-np.mean(original[list(tetrahedra[j-1])],axis=0))<0:normal=-normal
        refinements[tuple(sorted(face))]=len(vertices);vertices.append(center);normals.append(normal)
    cells=[]
    for tet in tetrahedra:
        center=np.mean(original[list(tet)],axis=0);faces=[]
        for face in combinations(tet,3):
            a,b,c=face
            if np.cross(original[b]-original[a],original[c]-original[a])@(np.mean(original[list(face)],axis=0)-center)<0:
                b,c=c,b
            key=tuple(sorted(face))
            if key in refinements:
                m=refinements[key];faces.extend(((a,b,m),(b,c,m),(c,a,m)))
            else:faces.append((a,b,c))
        cells.append(tuple(faces))
    mesh=closed_pressure_mesh(vertices,cells);modes=np.zeros((2,len(vertices),3))
    for a,normal in enumerate(normals):modes[a,8+a]=normal
    rows=np.zeros((24,3*len(vertices)));rows[:,:24]=np.eye(24)
    coupling=pressure_volume_coupling(mesh,modes,constraint_rows=rows)
    return FanInterfaceControl(mesh,coupling,8,interfaces,fan.area/3)
