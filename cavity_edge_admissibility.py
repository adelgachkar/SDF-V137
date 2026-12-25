"""Admissible edge-motion diagnostics, not a prescribed flap deformation.

The reference envelope is the optional full T5 tetrahedron from stage 7,
NOT an identification of the actual cavity. Plane gradients may be used at
any supplied point. Local cone checks alone do not certify a nonlinear path,
portal opening, strain compatibility, self-avoidance or a physical phase law.
"""
from dataclasses import dataclass
import math
import numpy as np


class ReferenceEnvelope:
    def __init__(self,fan):
        self.fan=fan
        points=fan.vertices()
        self.vertices=np.array([points[k] for k in ('A','B','C4','C5')])
        self.inverse=np.linalg.inv(np.vstack([self.vertices.T,np.ones(4)]))
        self.gradients=self.inverse[:,:3]
        self.gradient_norms=np.linalg.norm(self.gradients,axis=1)
        self.inward_normals=self.gradients/self.gradient_norms[:,None]

    def barycentrics(self,points):
        x=np.asarray(points,dtype=float)
        if x.shape[-1:]!=(3,) or not np.all(np.isfinite(x)):
            raise ValueError('finite Cartesian three-vectors required')
        return x@self.gradients.T+self.inverse[:,3]

    def signed_distances(self,points):
        return self.barycentrics(points)/self.gradient_norms

    def relative_distance_rates(self,velocity,wall_outward_speeds=None):
        """Fixed plane normals; outward normal wall speeds increase clearance.

        The same linear operation applies to accelerations if position is on
        the plane, relative normal speed is zero and no rotating-normal terms
        are omitted. It is not a full finite rotating-wall model.
        """
        v=np.asarray(velocity,dtype=float)
        c=np.zeros(4) if wall_outward_speeds is None else np.asarray(wall_outward_speeds,dtype=float)
        if v.shape!=(3,) or c.shape!=(4,) or not np.all(np.isfinite(np.r_[v,c])):
            raise ValueError('one finite velocity and four signed outward wall speeds required')
        return self.inward_normals@v+c

    def straight_path_horizon(self,position,velocity,tolerance=1e-12):
        """Analytic forward duration of a STRAIGHT path, to numerical tolerance.

        Tolerance is numerical classification only, not a physical gap/cutoff.
        A zero derivative on an active plane does not certify a curved path.
        """
        mu=self.barycentrics(position)
        if mu.shape!=(4,) or np.any(mu < -tolerance):
            raise ValueError('one initial position inside the reference envelope required')
        v=np.asarray(velocity,dtype=float)
        if v.shape!=(3,) or not np.all(np.isfinite(v)):raise ValueError('finite velocity required')
        dmu=self.gradients@v
        rate_scale=float(np.linalg.norm(dmu,ord=np.inf))
        times=[max(float(mu[i]),0.)/(-dmu[i]) for i in range(4) if dmu[i]<-tolerance*rate_scale]
        return min(times) if times else math.inf

    def piecewise_linear_surface_inside(self,nodes,tolerance=1e-12):
        """All nodes inside a convex envelope => every affine facet is inside.

        No conclusion about self-intersection, seals, interpolation other than
        affine facets, or a physical deformation law is made.
        """
        mu=self.barycentrics(nodes)
        if mu.ndim!=2 or len(mu)<3:raise ValueError('at least three surface nodes in an N by 3 array required')
        return bool(np.all(mu>=-tolerance))


def tip_velocity(fan,radial_inward_speed,face_inward_speed,axial_speed=0.):
    """Components at undeformed C5. Positive face speed points into T5."""
    er,et,ez=fan.basis(2)
    values=(radial_inward_speed,face_inward_speed,axial_speed)
    if not all(math.isfinite(x) for x in values):raise ValueError('finite components required')
    return -radial_inward_speed*er-face_inward_speed*et+axial_speed*ez


def tip_sidewall_relative_rates(radial_inward_speed,face_inward_speed,axial_speed=0.,
                                wall_outward_speeds=(0.,0.)):
    """Exact first derivatives at reference tip C5, walls opposite A and B.

    Outward wall speeds are actual signed geometric velocities if supplied;
    neither they nor radial retreat are chosen as a material response.
    """
    u,v,w=radial_inward_speed,face_inward_speed,axial_speed
    c=np.asarray(wall_outward_speeds,dtype=float)
    if c.shape!=(2,) or not np.all(np.isfinite(np.r_[u,v,w,c])):
        raise ValueError('finite components and two wall speeds required')
    base=(math.sqrt(2)*u-v)/3
    return np.array([base+math.sqrt(2/3)*w,base-math.sqrt(2/3)*w])+c


def minimum_nonnegative_radial_speed(face_inward_speed,axial_speed=0.,wall_outward_speeds=(0.,0.)):
    """Minimum u>=0 satisfying both reference-tip lateral inequalities.

    A local geometric bound only. It does not produce an actual trajectory or
    guarantee the other two halfspaces, later-time clearance or port opening.
    """
    c=np.asarray(wall_outward_speeds,dtype=float)
    v,w=face_inward_speed,axial_speed
    if c.shape!=(2,) or not np.all(np.isfinite(np.r_[v,w,c])):
        raise ValueError('finite components and two wall speeds required')
    return max(0.,(v-math.sqrt(6)*w-3*c[0])/math.sqrt(2),
                  (v+math.sqrt(6)*w-3*c[1])/math.sqrt(2))


def sealed_bubble_amplitude_limit(fan):
    """Exact full-family containment limit for the pre-existing rim-zero witness.

    w=-b*lambda_A*lambda_B*lambda_C along the F2 outward normal. This is not
    a physical mode/amplitude selection and does not open a sealed perimeter.
    """
    return 8*math.sqrt(2)*fan.rho


def sealed_bubble_barycentrics(fan,face_barycentrics,inward_amplitude):
    """Exact T5 coordinates of a rim-zero normal-graph deformation.

    Returned negative values diagnose escape for excessive amplitude; no
    projection or clipping is used to make a deformation succeed.
    """
    lam=np.asarray(face_barycentrics,dtype=float)
    b=inward_amplitude
    if lam.shape!=(3,) or not np.all(np.isfinite(lam)) or np.any(lam<0) or not np.isclose(lam.sum(),1.):
        raise ValueError('face barycentrics required')
    if not math.isfinite(b) or b<0:raise ValueError('nonnegative inward amplitude required')
    A,B,C=lam;k=b/(2*math.sqrt(2)*fan.rho)
    return np.array([A*(1-k*B*C),B*(1-k*A*C),3*k*A*B*C,C*(1-k*A*B)])


@dataclass(frozen=True)
class ContactPower:
    flap_power: float
    wall_power: float
    total_power: float


def reciprocal_normal_power(normal_reaction,inward_normal,flap_velocity,wall_velocity):
    """Power bookkeeping of an explicitly supplied equal/opposite force pair.

    Maintained frictionless contact has zero relative normal velocity and zero
    summed power, though each subsystem may exchange nonzero power. This does
    not determine the contact force or the wall response.
    """
    n=np.asarray(inward_normal,dtype=float)
    v=np.asarray(flap_velocity,dtype=float);u=np.asarray(wall_velocity,dtype=float)
    if normal_reaction<0 or not math.isfinite(normal_reaction):raise ValueError('nonnegative normal reaction required')
    if n.shape!=(3,) or v.shape!=(3,) or u.shape!=(3,) or not np.all(np.isfinite(np.r_[n,v,u])) or not np.isclose(n@n,1.):
        raise ValueError('unit normal and finite three-vector velocities required')
    p=float(normal_reaction*(n@v));q=float(-normal_reaction*(n@u))
    return ContactPower(p,q,p+q)
