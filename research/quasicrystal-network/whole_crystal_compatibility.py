"""Read-only whole-crystal compatibility layer; NOT a new SDF dynamics law.

Point constraints, mass samples, pressure tractions and memory energies must be
supplied. No crystal placement, friction, adhesion, flexoelectric coefficient,
Berry connection, gravity-from-substrate law or successful motion is inferred.
Rigid contact geometry is tested infinitesimally and, separately, at finite
registered-anchor poses. A tangent mode is not a finite-motion certificate.
"""
from dataclasses import dataclass
import math
import numpy as np


def real(value,shape=None):
    if np.iscomplexobj(value):raise ValueError('real mechanical data required')
    a=np.array(value,dtype=float,copy=True)
    if not np.all(np.isfinite(a)) or (shape is not None and a.shape!=shape):
        raise ValueError('finite real data of the declared shape required')
    a.setflags(write=False)
    return a


def skew(v):
    x,y,z=real(v,(3,))
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def _index(i,size):
    return isinstance(i,(int,np.integer)) and not isinstance(i,(bool,np.bool_)) and 0<=i<size


def _rank(a):
    U,s,Vh=np.linalg.svd(a,full_matrices=True)
    cutoff=128*np.finfo(float).eps*max(a.shape)*(s[0] if len(s) else 0.)
    if np.any((s>cutoff/8)&(s<8*cutoff)):
        raise FloatingPointError('constraint rank unresolved at supplied scales')
    return int(np.sum(s>cutoff)),float(cutoff),Vh


@dataclass(frozen=True)
class PointConstraint:
    left: int
    right: object
    point: object
    directions: object
    # directions are explicit world-coordinate rows. I3 means registered
    # vertex coincidence, one normal means a maintained normal-only branch.
    # Neither is an automatic choice of friction/contact/release law.


@dataclass(frozen=True)
class MotionSpace:
    centers: np.ndarray
    length_scale: float
    constraints: tuple
    matrix: np.ndarray
    basis: np.ndarray
    rank: int
    rank_cutoff: float
    def scaled_twist(self,twist):
        x=real(twist,(len(self.centers),6)).copy()
        x[:,:3]/=self.length_scale
        return x.ravel()
    def constraint_rates(self,twist):
        """Dimensionless J times (V/L,omega); result has units 1/time."""
        return real(self.matrix@self.scaled_twist(twist))


def build_motion_space(centers,constraints=(),*,hold_centers=False,length_scale=1.):
    """Given instantaneous point constraints, not a physical packing solver.

    No equality constraint means no assumed contact. A one-normal equality
    only studies an explicitly maintained branch; unilateral opening/sliding
    and actual surfaces are NOT certified here. L is a declared conditioning
    length, not stiffness; the basis is in coordinates (V/L,omega).
    """
    centers=real(centers)
    if centers.ndim!=2 or centers.shape[1]!=3 or len(centers)==0:raise ValueError('nonempty n-by-3 centers required')
    if np.iscomplexobj(length_scale) or not math.isfinite(length_scale) or length_scale<=0:raise ValueError('positive real conditioning length required')
    if not isinstance(hold_centers,(bool,np.bool_)):raise ValueError('explicit Boolean hold_centers required')
    n=len(centers);rows=[];copied=[]
    for c in constraints:
        if not isinstance(c,PointConstraint) or not _index(c.left,n) or (c.right is not None and (not _index(c.right,n) or c.right==c.left)):
            raise ValueError('distinct declared bodies or a fixed world anchor required')
        p=real(c.point,(3,));P=real(c.directions)
        if P.ndim!=2 or P.shape[1]!=3 or not 1<=len(P)<=3:raise ValueError('one to three explicit constraint directions required')
        norms=np.linalg.norm(P,axis=1)
        if np.any(norms==0) or not np.all(np.isfinite(norms)):raise ValueError('nonzero direction rows required')
        P=real(P/norms[:,None])
        if _rank(P)[0]!=len(P):raise ValueError('dependent directions do not define a declared point constraint')
        row=np.zeros((len(P),6*n));i=c.left
        row[:,6*i:6*i+3]=P
        row[:,6*i+3:6*i+6]=-P@skew((p-centers[i])/length_scale)
        if c.right is not None:
            j=c.right;row[:,6*j:6*j+3]=-P
            row[:,6*j+3:6*j+6]=P@skew((p-centers[j])/length_scale)
        rows.append(row);copied.append(PointConstraint(i,c.right,p,P))
    if hold_centers:
        fixed=np.zeros((3*n,6*n))
        for i in range(n):fixed[3*i:3*i+3,6*i:6*i+3]=np.eye(3)
        rows.append(fixed)
    J=np.vstack(rows) if rows else np.empty((0,6*n))
    rank,cutoff,Vh=_rank(J)
    return MotionSpace(centers,float(length_scale),tuple(copied),real(J),real(Vh[rank:].T),rank,cutoff)


def anchor_separations(space,rotations,*,new_centers=None):
    """Exact finite material-anchor differences for supplied proper rotations.

    Useful for registered points. Nonzero tangential material separation is
    NOT automatically a failure of a slipping normal-only surface contact.
    Does not test edge tangency, cavity clearance or deformed contact normals.
    """
    n=len(space.centers);R=real(rotations,(n,3,3))
    for r in R:
        if not np.allclose(r.T@r,np.eye(3),atol=512*np.finfo(float).eps,rtol=0.) or not math.isclose(np.linalg.det(r),1.,abs_tol=512*np.finfo(float).eps,rel_tol=0.):
            raise ValueError('supplied rotations must be proper orthogonal matrices')
    centers=space.centers if new_centers is None else real(new_centers,(n,3))
    differences=[]
    for c in space.constraints:
        left=centers[c.left]+R[c.left]@(c.point-space.centers[c.left])
        right=c.point if c.right is None else centers[c.right]+R[c.right]@(c.point-space.centers[c.right])
        differences.append(left-right)
    return real(np.array(differences).reshape((-1,3)))


def direction_rates(angular_velocities,axes,gaps):
    w=real(angular_velocities);a=real(axes);g=real(gaps)
    if w.ndim!=2 or w.shape[1]!=3 or a.shape!=w.shape or g.shape!=w.shape:raise ValueError('matching n-by-3 direction/rate arrays required')
    if not np.allclose(np.linalg.norm(a,axis=1),1.,atol=128*np.finfo(float).eps,rtol=0.) or not np.allclose(np.linalg.norm(g,axis=1),1.,atol=128*np.finfo(float).eps,rtol=0.):
        raise ValueError('explicit unit directions required; no gap/axis mapping is inferred')
    return real(np.cross(w,a)),real(np.cross(w,g))


@dataclass(frozen=True)
class Wrench:
    force: np.ndarray
    torque: np.ndarray
    potential_energy: object=None
    @property
    def vector(self):return real(np.concatenate((self.force,self.torque)))


def point_force_wrench(offsets,forces):
    """Net force and moment about the same declared origin as offsets."""
    r=real(offsets);f=real(forces)
    if r.ndim!=2 or r.shape[1]!=3 or len(r)==0 or f.shape!=r.shape:raise ValueError('matching nonempty n-by-3 force samples required')
    return Wrench(real(np.sum(f,axis=0)),real(np.sum(np.cross(r,f),axis=0)))


def pressure_wrench(offsets,normals,areas,pressures):
    """Supplied quadrature only: positive differential p acts inward, -p*n.

    Not a prediction of pressure, momentum-flux traction or actual wall shape.
    Rigidly rotating a closed cavity does not supply a new p*dV coupling.
    """
    r=real(offsets);N=real(normals)
    if r.ndim!=2 or r.shape[1]!=3 or len(r)==0 or N.shape!=r.shape:raise ValueError('matching surface sample positions and normals required')
    a=real(areas,(len(r),));p=real(pressures,(len(r),))
    if np.any(a<=0) or not np.allclose(np.linalg.norm(N,axis=1),1.,atol=128*np.finfo(float).eps,rtol=0.):raise ValueError('positive area weights and unit outward normals required')
    return point_force_wrench(r,-(a*p)[:,None]*N)


def affine_gravity_wrench(offsets,masses,acceleration,gradient):
    """Supplied local Newtonian background g(r)=g0+T*r, not emergent gravity.

    T must be symmetric for this conservative affine-field potential. Uniform
    g has zero intrinsic torque about the COM, but support constraints can
    turn its force into an admissible orienting moment about a different pivot.
    Curvature-induced polarization and relativistic spacetime are not modeled.
    """
    r=real(offsets)
    if r.ndim!=2 or r.shape[1]!=3 or len(r)==0:raise ValueError('nonempty n-by-3 mass offsets required')
    m=real(masses,(len(r),));g=real(acceleration,(3,));T=real(gradient,(3,3))
    if np.any(m<=0) or not np.array_equal(T,T.T):raise ValueError('positive masses and symmetric conservative tidal tensor required')
    f=m[:,None]*(g[None,:]+r@T.T);load=point_force_wrench(r,f)
    U=-float(np.sum(m*(r@g+.5*np.einsum('ni,ij,nj->n',r,T,r))))
    if not math.isfinite(U):raise FloatingPointError('background potential unresolved')
    return Wrench(load.force,load.torque,U)


def motion_work(space,twist,wrenches):
    """Instantaneous power on a supplied tangent-admissible physical motion.

    No Euclidean force projection is interpreted as acceleration or dominance.
    Compare load powers on the SAME motion; inertia/constitutive dynamics are
    still needed to predict that motion. Incompatible motions are not repaired.
    """
    twist=real(twist,(len(space.centers),6));load=real(wrenches,twist.shape)
    scaled=space.scaled_twist(twist);rates=space.matrix@scaled
    scale=np.linalg.norm(space.matrix)*np.linalg.norm(scaled)
    tolerance=1024*np.finfo(float).eps*max(space.matrix.shape)*scale
    if not np.all(np.isfinite(rates)) or not math.isfinite(tolerance):raise FloatingPointError('motion compatibility unresolved')
    if np.linalg.norm(rates)>tolerance:raise ValueError('motion is not tangent-admissible; no projection performed')
    power=float(np.sum(twist*load))
    if not math.isfinite(power):raise FloatingPointError('virtual work unresolved')
    return power


@dataclass(frozen=True)
class MemoryBudget:
    residual: float
    roundoff_allowance: float
    balanced: bool
    memory_changed: bool
    # Bookkeeping only: no existence, stability, state evolution or zero-cost
    # writing is established by an energy equality.


def audit_memory_budget(front_before,front_after,*,delta_body_motion,delta_background,
                        delta_memory,escaped_energy,external_work,memory_changed):
    """Retain residual memory instead of resetting it or assigning a fixed toll.

    All deltas are signed changes in disjoint accounts; body motion includes
    translation as well as rotation if centers move. Escaped energy includes
    supplied outgoing waves/radiation/heat, counted once. Changed memory can
    have zero endpoint energy difference; this does NOT prove cost-free writing.
    """
    values=real([front_before,front_after,delta_body_motion,delta_background,delta_memory,escaped_energy,external_work],(7,))
    if values[0]<0 or values[1]<0 or values[5]<0:raise ValueError('front and escaped energies must be nonnegative')
    if not isinstance(memory_changed,(bool,np.bool_)):raise ValueError('explicit memory-change flag required')
    residual=math.fsum([float(values[0]),float(values[6]),-float(values[1]),-float(values[2]),-float(values[3]),-float(values[4]),-float(values[5])])
    scale=math.fsum(abs(float(v)) for v in values)
    allowance=128*np.finfo(float).eps*scale
    if not all(math.isfinite(v) for v in (residual,scale,allowance)):raise FloatingPointError('memory energy audit unresolved')
    return MemoryBudget(residual,allowance,abs(residual)<=allowance,bool(memory_changed))
