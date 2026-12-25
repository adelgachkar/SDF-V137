"""Forced excess-energy accounting for a supplied positive LOCAL tangent.

Tracks moving component content AND its mathematical equilibrium. No state,
background wave, force or frequency is selected/repaired to claim physical
SDF neutrality. Envelopes are conditional bounds for declared input profiles,
NOT simulated trajectories or material stress. No damping is introduced.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import (ContentGeometry,ContentEnergy,
    content_readout_dual_norms)


def _positive(geometry):
    if not isinstance(geometry,ContentGeometry) or geometry.status!='positive_on_content_class':
        raise ValueError('positive supplied content-class geometry required')


def content_center(geometry,content):
    """Stationary perturbation in the specified content class; NOT a reset."""
    _positive(geometry);k=real(content,(len(geometry.components),))
    rhs=sum((c.volume_gradient*k[i]/c.compliance for i,c in enumerate(geometry.components)),np.zeros(2))
    q=np.linalg.solve(geometry.stiffness,rhs);p=np.zeros(5)
    for i,c in enumerate(geometry.components):p[list(c.nodes)]=(k[i]-c.volume_gradient@q)/c.compliance
    return real(np.concatenate((p,np.zeros(2),q)))


def forcing_dual_norm(geometry,volume_sources,forces):
    """beta(u,f)=dual norm of (p-p_center).u+v.f on excess-energy space."""
    _positive(geometry);u=real(volume_sources,(5,));f=real(forces,(2,))
    row=np.concatenate((u,f,np.zeros(2)))[None,:]
    return float(content_readout_dual_norms(geometry,row)[0])


@dataclass(frozen=True)
class ForcedPower:
    content_rate: np.ndarray
    center_parameter_rate: np.ndarray
    raw_power: float
    center_content_power: float
    excess_power: float
    identity_residual: float
    forcing_dual_norm: float
    absolute_excess_power_bound: float


def forced_power_balance(analysis,volume_sources,forces):
    """kdot_A=sum_A u; Edot_excess=(p-p_center).u+v.f.

    center_parameter_rate is the derivative of a mathematical equilibrium
    family, NOT an actual velocity obeying qdot=v. Baseline pressure work and
    perturbed pressure-geometric feedback are not counted as new forcing.
    """
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:
        raise ValueError('positive supplied excess-energy analysis required')
    u=real(volume_sources,(5,));f=real(forces,(2,));x=analysis.physical_state
    rate=real([np.sum(u[list(c.nodes)]) for c in analysis.geometry.components])
    raw=float(x[:5]@u+x[5:7]@f);center=float(analysis.center_state[:5]@u)
    excess=float((x[:5]-analysis.center_state[:5])@u+x[5:7]@f)
    beta=forcing_dual_norm(analysis.geometry,u,f)
    bound=math.sqrt(2)*math.sqrt(analysis.excess_energy)*beta
    if not all(math.isfinite(z) for z in (raw,center,excess,beta,bound)):
        raise FloatingPointError('forced power scale unresolved')
    return ForcedPower(rate,content_center(analysis.geometry,rate),raw,center,excess,
        float(raw-center-excess),beta,float(bound))


@dataclass(frozen=True)
class ForcingEnvelope:
    times: np.ndarray
    contents: np.ndarray
    center_states: np.ndarray
    forcing_dose: np.ndarray
    excess_energy_caps: np.ndarray
    observable_name: str
    readout_centers: np.ndarray
    readout_radii: np.ndarray
    prefix_absolute_caps: np.ndarray
    zero_after_declared: bool
    all_time_absolute_cap: object


def piecewise_forcing_envelope(analysis,durations,volume_sources,forces,observable,
                              observable_name,*,zero_after=False):
    """Bound declared piecewise-CONSTANT perturbation inputs, not a time solver.

    sqrt(2E(t)) <= sqrt(2E(0))+integral beta(u,f). Component contents are
    integrated with SIGNED sources, while the forcing dose is nonnegative.
    Center and bound-radius are affine on each segment, so the convex absolute
    readout cap is controlled by segment endpoints, not time sampling.
    A finite all-time bound is returned ONLY if caller explicitly declares
    BOTH inputs zero after the profile. It proves nothing about other future
    inputs, actual contact/geometry validity, nonlinear response or wave peaks.
    """
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:
        raise ValueError('positive supplied excess-energy analysis required')
    if not isinstance(zero_after,(bool,np.bool_)):raise ValueError('explicit Boolean zero-after declaration required')
    d=real(durations)
    if d.ndim!=1 or not len(d) or np.any(d<=0):raise ValueError('positive declared forcing durations required')
    u=real(volume_sources,(len(d),5));f=real(forces,(len(d),2));R=real(observable)
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    geometry=analysis.geometry;norms=content_readout_dual_norms(geometry,R)
    k=[analysis.content.copy()];dose=[0.];times=[0.]
    for h,source,force in zip(d,u,f):
        rate=np.array([np.sum(source[list(c.nodes)]) for c in geometry.components])
        k.append(k[-1]+h*rate)
        dose.append(dose[-1]+h*forcing_dual_norm(geometry,source,force))
        times.append(times[-1]+h)
    k=real(k);dose=real(dose);centers=real([content_center(geometry,value) for value in k])
    amplitude=math.sqrt(2)*math.sqrt(analysis.excess_energy)+dose
    energies=real(.5*amplitude*amplitude)
    offsets=real(centers@R.T);radii=real(amplitude[:,None]*norms[None,:])
    caps=real(np.maximum.accumulate(np.abs(offsets)+radii,axis=0))
    return ForcingEnvelope(real(times),k,centers,dose,energies,observable_name,offsets,radii,
        caps,bool(zero_after),real(caps[-1]) if zero_after else None)


@dataclass(frozen=True)
class ResonantSealedControl:
    times: np.ndarray
    pressures: np.ndarray
    velocities: np.ndarray
    coordinates: np.ndarray
    accelerations: np.ndarray
    forces: np.ndarray
    excess_energy: np.ndarray
    input_power: np.ndarray
    frequency: float
    amplitude: float


def resonant_sealed_control(geometry,frequency,mode,amplitude,times):
    """Analytic witness ONLY for a supplied sealed linear normal mode.

    Caller supplies omega>0 and M-normalized phi satisfying K0 phi=omega²Mphi;
    code rejects mismatch, never searches/fits a physical frequency. Starting
    at zero content/state with f=A Mphi cos(omega*t), modal displacement is
    A*t*sin(omega*t)/(2*omega). Positive free energy does NOT prevent forced
    resonance. Not a resonant SDF-network simulation or physical speed limit.
    """
    _positive(geometry);tangent=geometry.tangent
    if tangent.edges:raise ValueError('analytic control requires a supplied sealed no-port reference')
    for value in (frequency,amplitude):
        if isinstance(value,(bool,np.bool_)) or np.iscomplexobj(value) or not math.isfinite(value):raise ValueError('finite supplied real frequency/amplitude required')
    if frequency<=0:raise ValueError('positive supplied angular frequency required')
    phi=real(mode,(2,));M=tangent.M;K=geometry.stiffness
    norm=float(phi@M@phi)
    if abs(norm-1)>8192*np.finfo(float).eps*max(1.,abs(norm)):raise ValueError('supplied mode must be M-normalized; no repair')
    residual=K@phi-frequency*frequency*(M@phi)
    scale=np.linalg.norm(K)*np.linalg.norm(phi)+frequency*frequency*np.linalg.norm(M@phi)
    if np.linalg.norm(residual)>8192*np.finfo(float).eps*scale:raise ValueError('supplied frequency/mode is not a resolved eigenpair')
    t=real(times)
    if t.ndim!=1 or not len(t) or np.any(t<0):raise ValueError('nonempty nonnegative supplied sample times required')
    angle=frequency*t;position=amplitude*t*np.sin(angle)/(2*frequency)
    speed=amplitude*np.sin(angle)/(2*frequency)+amplitude*t*np.cos(angle)/2
    acceleration=amplitude*np.cos(angle)-frequency*frequency*position
    q=position[:,None]*phi;v=speed[:,None]*phi
    p=-(q@tangent.G.T)/tangent.C[None,:]
    force=amplitude*np.cos(angle)[:,None]*(M@phi)[None,:]
    E=.5*np.einsum('ia,ab,ib->i',v,M,v)+.5*np.einsum('ia,ab,ib->i',q,K,q)
    power=np.sum(v*force,axis=1)
    return ResonantSealedControl(t,real(p),real(v),real(q),real(acceleration[:,None]*phi),
        real(force),real(E),real(power),float(frequency),float(amplitude))
