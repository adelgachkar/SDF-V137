"""Exact contact geometry for the conditional rigid common-AB branch.

This is not a selection of the author's actual hinge, cavity shape, phase law,
or deformation. A separate fixed full-tetrahedron envelope diagnostic is
explicitly conditional and must not be identified with the physical cavity.
"""
from dataclasses import dataclass
import math
import numpy as np
from valve_pair_impact import contact_jacobian


def _face_coordinates(fan,r,z):
    if not math.isfinite(r) or not math.isfinite(z):
        raise ValueError('finite face coordinates required')
    c=r/fan.rho
    a=(1-c)/2+z/fan.ell;b=(1-c)/2-z/fan.ell
    if min(a,b,c)<-1e-13:raise ValueError('point must belong to the reference triangular face')
    return np.array([a,b,c])


def angular_separation(fan,outlet_opening,inlet_opening):
    if not all(math.isfinite(x) for x in (outlet_opening,inlet_opening)):
        raise ValueError('finite mechanical angles required')
    return fan.delta-outlet_opening+inlet_opening


def both_open_contact_outlet_angle(fan,inlet_opening):
    """Required a1 for coincident face interiors, on the small-gap branch."""
    if not math.isfinite(inlet_opening) or inlet_opening<=0:
        raise ValueError('positive inlet opening required for the both-open state')
    return fan.delta+inlet_opening


@dataclass(frozen=True)
class FacePairSample:
    point_outlet: np.ndarray
    point_inlet: np.ndarray
    normal_outlet_to_inlet: np.ndarray
    angular_separation: float
    signed_normal_gap: float
    matched_point_distance: float
    gap_gradient: np.ndarray


def face_pair_sample(fan,r,z,outlet_opening,inlet_opening):
    """Acute-gap point/plane clearance; not a global minimum distance.

    On the nonpenetrating side the point's perpendicular projection is inside
    the other equal triangular panel. AB itself has zero separation always.
    """
    _face_coordinates(fan,r,z)
    angle=angular_separation(fan,outlet_opening,inlet_opening)
    if abs(angle)>=math.pi/2:raise ValueError('local acute-gap branch required')
    p1=fan.point(1,r,z,q=-outlet_opening)
    p2=fan.point(2,r,z,q=-inlet_opening)
    nu=-fan.basis(2,q=-inlet_opening)[1]
    gradient=r*math.cos(angle)*np.array([-1.,1.])
    return FacePairSample(p1,p2,nu,angle,r*math.sin(angle),
                          2*r*abs(math.sin(angle/2)),gradient)


def rigid_contact_jacobian(fan,r,z,inlet_opening):
    """Extract the lever from Cartesian point tangents at actual coincidence.

    No contact radius is selected: callers may inspect any allowed material
    point. Radius zero is the permanent hinge, not a new off-axis strike.
    """
    a1=both_open_contact_outlet_angle(fan,inlet_opening)
    sample=face_pair_sample(fan,r,z,a1,inlet_opening)
    ez=np.array([0.,0.,1.])
    t1=-np.cross(ez,sample.point_outlet)
    t2=-np.cross(ez,sample.point_inlet)
    return contact_jacobian(sample.normal_outlet_to_inlet,t1,t2)


def normal_gap_acceleration(radius,angle,relative_angular_speed,relative_angular_acceleration):
    """Exact r*sin(angle) second derivative for a fixed material radius."""
    return radius*(math.cos(angle)*relative_angular_acceleration
                   -math.sin(angle)*relative_angular_speed**2)


def inlet_sheet_tetra_barycentrics(fan,inward_angle,face_barycentrics):
    """Rotated F2 point in fixed reference [A,B,C4,C5] coordinates.

    Diagnostic hypothesis only: other tetrahedral planes are fixed impermeable
    walls. No equality of actual cavity and tetrahedral volumes is asserted.
    """
    t=float(inward_angle)
    if not math.isfinite(t) or not 0<=t<=fan.theta:
        raise ValueError('angle must lie between the two reference radial faces')
    lam=np.asarray(face_barycentrics,dtype=float)
    if lam.shape!=(3,) or not np.all(np.isfinite(lam)) or np.min(lam)<0 or not np.isclose(lam.sum(),1.):
        raise ValueError('three nonnegative face barycentrics summing to one required')
    alpha=math.sin(t)/math.sin(fan.theta)
    beta=math.sin(fan.theta-t)/math.sin(fan.theta)
    correction=(1-alpha-beta)*lam[2]/2
    return np.array([lam[0]+correction,lam[1]+correction,alpha*lam[2],beta*lam[2]])


@dataclass(frozen=True)
class FixedEnvelopeDiagnostic:
    radial_sum: float
    tip_barycentrics: np.ndarray
    tip_wall_signed_distances: np.ndarray
    panel_area_fraction_inside: float
    maximum_radial_scale: float
    tip_radial_retreat_required: float


def fixed_tetra_envelope(fan,inward_angle):
    """Exact rigid-panel clipping by a fixed tetrahedron, not a cavity model.

    Area is the portion of the rotated zero-thickness panel inside the closed
    reference tetrahedron. Required radial retreat is a geometric constraint
    within a radial-retreat family, NOT a chosen deformation or material law.
    """
    bary=inlet_sheet_tetra_barycentrics(fan,inward_angle,[0.,0.,1.])
    S=float(bary[2]+bary[3])
    altitude=math.sqrt(2/3)*fan.ell
    c=1/S
    return FixedEnvelopeDiagnostic(S,bary,altitude*bary[:2],c,c,fan.rho*(1-c))
