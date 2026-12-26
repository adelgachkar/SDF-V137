"""Distributed load/kinematics readouts, NOT an SDF fabric constitutive law.

Samples and pairs are declared controls, not inferred crystal neighbors or
springs. Velocities are supplied, never predicted from forces. An affine fit
is a descriptive readout with an explicit nonaffine residual, not a replacement
state. Symmetric force moments are NOT Cauchy stresses without further data.
These instantaneous Euclidean tests are not a relativistic material solver.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real,point_force_wrench


@dataclass(frozen=True)
class AffineRateProbe:
    center: np.ndarray
    center_velocity: np.ndarray
    gradient: np.ndarray
    symmetric_rate: np.ndarray
    spin: np.ndarray
    angular_velocity: np.ndarray
    fitted_velocities: np.ndarray
    nonaffine_residual: np.ndarray
    singular_values: np.ndarray
    rank_cutoff: float
    # center is the geometric sample centroid, NOT an inferred center of mass.


def _points(value):
    p=real(value)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p):
        raise ValueError('nonempty n-by-3 positions required')
    return p


def affine_rate_probe(points,velocities,*,length_scale=1.):
    """Read u_i=V+(D+Omega)(x_i-center)+rho_i, retaining rho_i.

    Noncoplanar sampling is required to identify a full 3D affine gradient.
    Unresolved rank is rejected; missing transverse information is not filled.
    The conditioning length is not a material or response parameter. D=0 is
    not zero stress, and does not exclude nonaffine deformation when rho!=0.
    """
    x=_points(points);u=real(velocities,x.shape)
    if np.iscomplexobj(length_scale) or not math.isfinite(length_scale) or length_scale<=0:
        raise ValueError('positive real conditioning length required')
    center=real(np.mean(x,axis=0));r=real(x-center)
    A=real(np.column_stack((np.ones(len(x)),r/length_scale)))
    U,s,Vh=np.linalg.svd(A,full_matrices=False)
    cutoff=128*np.finfo(float).eps*max(A.shape)*s[0]
    if np.any((s>cutoff/8)&(s<8*cutoff)):
        raise FloatingPointError('3D affine rank unresolved at supplied scales')
    if len(s)!=4 or np.sum(s>cutoff)!=4:
        raise ValueError('full 3D affine gradient unidentified; use declared pair readouts instead')
    coef=real(Vh.T@((U.T@u)/s[:,None]))
    gradient=real(coef[1:].T/length_scale)
    D=real((gradient+gradient.T)/2);Omega=real((gradient-gradient.T)/2)
    omega=real([Omega[2,1],Omega[0,2],Omega[1,0]])
    fit=real(A@coef);rho=real(u-fit)
    return AffineRateProbe(center,real(coef[0]),gradient,D,Omega,omega,fit,rho,real(s),float(cutoff))


def _pair_data(points,pairs):
    x=_points(points);out=[];seen=set()
    for p in pairs:
        if len(p)!=2:raise ValueError('declared pairs must have two indices')
        i,j=p
        if any(not isinstance(k,(int,np.integer)) or isinstance(k,(bool,np.bool_)) or not 0<=k<len(x) for k in (i,j)) or i==j:
            raise ValueError('distinct in-range integer indices required')
        key=tuple(sorted((int(i),int(j))))
        if key in seen:raise ValueError('duplicate or reversed diagnostic pair')
        seen.add(key);out.append((int(i),int(j)))
    d=np.array([x[j]-x[i] for i,j in out]).reshape((-1,3))
    lengths=np.linalg.norm(d,axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths<=0):
        raise ValueError('finite positive reference pair lengths required')
    return x,tuple(out),real(d),real(lengths)


def pair_length_rates(points,velocities,pairs):
    """Instantaneous length rates of ONLY the supplied diagnostic pairs.

    Zero rates on an incomplete pair set are not a global rigidity certificate.
    No stiffness, strain-energy, edge force or physical bonding is assigned.
    """
    x,p,d,lengths=_pair_data(points,pairs);u=real(velocities,x.shape)
    du=np.array([u[j]-u[i] for i,j in p]).reshape((-1,3))
    return real(np.einsum('ni,ni->n',d/lengths[:,None],du))


def finite_pair_changes(reference,current,pairs):
    """Finite changes in the declared pair lengths; no time integration."""
    x,p,d,lengths=_pair_data(reference,pairs);y=real(current,x.shape)
    new=np.linalg.norm(np.array([y[j]-y[i] for i,j in p]).reshape((-1,3)),axis=1)
    return real(new-lengths)


@dataclass(frozen=True)
class DistributedWorkProbe:
    kinematics: AffineRateProbe
    force: np.ndarray
    torque: np.ndarray
    symmetric_force_moment: np.ndarray
    total_power: float
    translation_power: float
    rotation_power: float
    affine_deformation_power: float
    nonaffine_power: float
    reconstruction_residual: float
    roundoff_allowance: float
    # Force moment has units force*length, not force/area. No volume assumed.


def distributed_work_probe(points,forces,velocities,*,length_scale=1.):
    """Account for all supplied force-velocity work, including internal modes.

    P = F.V + tau.omega + sym(sum(f outer r)):D + sum(f.rho).
    Signed deformation power is NOT assigned to dissipation; it can be stored,
    recovered or exchanged. No forced response is solved or state projected.
    """
    x=_points(points);f=real(forces,x.shape);u=real(velocities,x.shape)
    k=affine_rate_probe(x,u,length_scale=length_scale);r=real(x-k.center)
    wrench=point_force_wrench(r,f);moment=real(f.T@r)
    symmetric=real((moment+moment.T)/2)
    total=float(np.sum(f*u));translation=float(wrench.force@k.center_velocity)
    rotation=float(wrench.torque@k.angular_velocity)
    deformation=float(np.sum(symmetric*k.symmetric_rate))
    nonaffine=float(np.sum(f*k.nonaffine_residual))
    residual=total-math.fsum((translation,rotation,deformation,nonaffine))
    scale=math.fsum((float(np.sum(np.abs(f*u))),abs(translation),abs(rotation),abs(deformation),abs(nonaffine)))
    allowance=2048*np.finfo(float).eps*scale
    if not all(math.isfinite(v) for v in (total,translation,rotation,deformation,nonaffine,residual,allowance)):
        raise FloatingPointError('distributed work accounting unresolved')
    if abs(residual)>allowance:
        raise FloatingPointError('distributed work reconstruction exceeds roundoff allowance')
    return DistributedWorkProbe(k,wrench.force,wrench.torque,symmetric,total,translation,rotation,deformation,nonaffine,residual,allowance)
