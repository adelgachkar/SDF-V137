"""Uniform bounds for a DECLARED sustained harmonic drive of a positive tangent.

Subtract an exact-delay particular solution WITHOUT resetting any real initial
history. Its full analytic wave histories are subtracted by exact moments, not
sampled into packets. The remaining homogeneous content/excess energy is
conserved. No damping, settling, SDF forcing/stress law or frequency is fitted.
Numerical rank/residual checks are not interval certificates. Returned arrays
are floating evaluations of conditional analytic bounds, not outward-rounded
guarantees. All states/inputs perturb the declared stationary background.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import ContentGeometry,ContentEnergy,content_readout_dual_norms
from forced_content_budget import content_center
from prestressed_delay_network import prestressed_harmonic_branch
from delayed_resonance_diagnostic import diagnose_harmonic_response,_complex_array


def _scalar(value,name,positive=False):
    if isinstance(value,(bool,np.bool_)) or not np.isscalar(value) or np.iscomplexobj(value) or not math.isfinite(value):
        raise ValueError('finite real '+name+' required')
    if positive and value<=0:raise ValueError('positive '+name+' required')
    return float(value)


def _positive(g):
    if not isinstance(g,ContentGeometry) or g.status!='positive_on_content_class':
        raise ValueError('positive content-class geometry required')


def harmonic_window_statistics(frequency,duration):
    """Centered-window sinc, cosine variance and sine variance.

    Shared positive basis for scalar moments and multi-quadrature energy
    factors. No phase sampling or clipping. Series evaluate small windows.
    """
    w=_scalar(frequency,'angular frequency',True);h=_scalar(duration,'duration',True)
    z=w*h/2
    if not math.isfinite(z):raise FloatingPointError('harmonic window scale unresolved')
    sinc=float(np.sinc(z/np.pi))
    if z<.25:
        zz=z*z
        cos_coeff=(1/45,-1/315,1/4725,-4/467775,2/8513505,-1/212837625,1/13956067125)
        sin_coeff=(1/3,-1/15,2/315,-1/2835,2/155925,-2/6081075,4/638512875,-1/10854718875)
        vc=zz*zz*np.polynomial.polynomial.polyval(zz,cos_coeff)
        vs=zz*np.polynomial.polynomial.polyval(zz,sin_coeff)
    else:
        sinc2=float(np.sinc(2*z/np.pi));vc=(1+sinc2)/2-sinc*sinc;vs=(1-sinc2)/2
    if not all(math.isfinite(value) and value>=0 for value in (vc,vs)):
        raise FloatingPointError('harmonic window variance unresolved; no clipping')
    return sinc,float(vc),float(vs)


def harmonic_interval_moments(phasor,frequency,start,duration):
    """Analytic mean/variance on a lookback interval, evaluated stably in floats."""
    b=_complex_array(phasor)
    if b.shape!=():raise ValueError('scalar harmonic amplitude required')
    w=_scalar(frequency,'angular frequency',True);s=_scalar(start,'lookback start');h=_scalar(duration,'duration',True)
    if s<0:raise ValueError('nonnegative lookback start required')
    angle=w*(s+h/2)
    if not math.isfinite(angle):raise FloatingPointError('harmonic phase scale unresolved')
    B=complex(b)*np.exp(-1j*angle);sinc,vc,vs=harmonic_window_statistics(w,h)
    mean=float(B.real*sinc);variance=float(B.real*B.real*vc+B.imag*B.imag*vs)
    if not math.isfinite(variance):raise FloatingPointError('harmonic variance unresolved')
    return mean,variance


@dataclass(frozen=True)
class PeriodicReference:
    geometry: ContentGeometry
    frequency: float
    source_phasor: np.ndarray
    physical_phasor: np.ndarray
    outgoing_phasor: np.ndarray
    content_phasor: np.ndarray
    relative_equation_residual: float
    relative_content_residual: float


def periodic_reference(geometry,frequency,volume_sources,forces):
    """Only accept a numerically resolved UNIQUE full exact-delay response.

    Refusal of singular/ambiguous rank is not a complete resonance verdict;
    compatible singular problems can have bounded particular solutions, but
    are outside this routine's conservative admission policy. omega is given,
    not selected by searching for a favorable response.
    """
    _positive(geometry);w=_scalar(frequency,'angular frequency',True)
    u=_complex_array(volume_sources);f=_complex_array(forces)
    if u.shape!=(5,) or f.shape!=(2,):raise ValueError('supplied complex volume5/force2 phasors required')
    branch=prestressed_harmonic_branch(geometry.tangent,w)
    d=diagnose_harmonic_response(branch,u,f)
    if d.status!='unique_harmonic_response':raise ValueError('resolved unique particular required: '+d.status)
    if d.relative_equation_residual>1e-10:raise FloatingPointError('harmonic equation residual unresolved')
    y=d.particular_response[:9];incoming=d.particular_response[9:]
    x=branch.physical_map@y;out=branch.B.T@y-incoming;t=geometry.tangent;k=[];scale=0.
    for c in geometry.components:
        ids=list(c.nodes);v=t.C[ids]@x[ids]+c.volume_gradient@x[7:]
        scale+=float(np.sum(np.abs(t.C[ids]*x[ids]))+np.sum(np.abs(c.volume_gradient*x[7:])))
        for j in c.edges:
            tau=t.delays[j];moment=tau*np.exp(-1j*w*tau/2)*np.sinc(w*tau/(2*np.pi))
            v+=moment*(out[2*j]+out[2*j+1])/math.sqrt(t.Z[2*j])
            scale+=tau*(abs(out[2*j])+abs(out[2*j+1]))/math.sqrt(t.Z[2*j])
        k.append(v)
    k=_complex_array(k);expected=np.array([np.sum(u[list(c.nodes)])/(1j*w) for c in geometry.components])
    scale+=float(np.sum(np.abs(expected)))
    residual=float(np.linalg.norm(k-expected)/scale) if scale else 0.
    if residual>1e-9:raise FloatingPointError('full-history harmonic content identity unresolved')
    return PeriodicReference(geometry,w,_complex_array(np.r_[u,f]),_complex_array(x),
        _complex_array(out),k,float(d.relative_equation_residual),residual)


@dataclass(frozen=True)
class PeriodicReadoutCertificate:
    reference: PeriodicReference
    initial_time: float
    residual_content: np.ndarray
    residual_center_state: np.ndarray
    residual_excess_energy: float
    observable_name: str
    current_output: np.ndarray
    homogeneous_output_center: np.ndarray
    periodic_output_phasor: np.ndarray
    residual_radius: np.ndarray
    uniform_absolute_cap: np.ndarray


def periodic_readout_certificate(analysis,reference,observable,observable_name,*,initial_time=0.):
    """Conditional all-future readout bound for the SAME harmonic input.

    Real initial piecewise-constant histories remain fully present. Analytic
    reference histories use outgoing(t-sigma), including their phase, on the
    entire occupied delay. The difference is integrated in a positive
    mean/variance form; it is never projected to the old packet representation.
    The reference's extension into the past is an algebraic subtraction, NOT
    an assumption that actual initial waves were periodic or initially zero.
    """
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:raise ValueError('positive supplied initial analysis required')
    if not isinstance(reference,PeriodicReference) or reference.geometry is not analysis.geometry:
        raise ValueError('initial analysis and reference must use the SAME declared geometry object')
    t0=_scalar(initial_time,'initial phase time');R=real(observable)
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    g=analysis.geometry;t=g.tangent;norms=content_readout_dual_norms(g,R)
    phase=reference.frequency*t0
    if not math.isfinite(phase):raise FloatingPointError('initial harmonic phase unresolved')
    factor=np.exp(1j*phase);x=analysis.physical_state-np.real(reference.physical_phasor*factor)
    p=x[:5];v=x[5:7];q=x[7:];contents=[];deviation=0.
    for c in g.components:
        ids=list(c.nodes);ell=float(t.C[ids]@p[ids]);intervals=[]
        for j in c.edges:
            h=analysis.histories[j];start=0.
            for duration,right,left in zip(h.durations,h.right,h.left):
                mr,vr=harmonic_interval_moments(reference.outgoing_phasor[2*j]*factor,reference.frequency,start,duration)
                ml,vl=harmonic_interval_moments(reference.outgoing_phasor[2*j+1]*factor,reference.frequency,start,duration)
                ar=right-mr;al=left-ml
                ell+=duration*(ar+al)/math.sqrt(t.Z[2*j])
                intervals.append((duration,ar,al,vr,vl,t.Z[2*j]));start+=duration
        mean=ell/c.compliance;contents.append(ell+float(c.volume_gradient@q))
        deviation+=.5*float(t.C[ids]@((p[ids]-mean)**2))
        for duration,ar,al,vr,vl,Z in intervals:
            offset=mean/(2*math.sqrt(Z))
            deviation+=duration*((ar-offset)**2+(al-offset)**2+vr+vl)
    k=real(contents);center=content_center(g,k);dq=q-center[7:]
    E=.5*float(v@t.M@v)+.5*float(dq@g.stiffness@dq)+deviation
    if not math.isfinite(E) or E<0:raise FloatingPointError('residual excess energy unresolved')
    radius=real(math.sqrt(2)*math.sqrt(E)*norms)
    output_center=real(R@center);phasor=_complex_array(R@reference.physical_phasor)
    cap=real(np.abs(output_center)+np.abs(phasor)+radius)
    return PeriodicReadoutCertificate(reference,t0,k,center,float(E),observable_name,
        real(R@analysis.physical_state),output_center,phasor,radius,cap)


@dataclass(frozen=True)
class PeriodicTube:
    times: np.ndarray
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def periodic_readout_tube(certificate,times):
    """Conditional analytic tube, evaluated in floats; NOT a trajectory/settling."""
    if not isinstance(certificate,PeriodicReadoutCertificate):raise ValueError('periodic readout certificate required')
    ts=real(times)
    if ts.ndim!=1 or not len(ts) or np.any(ts<certificate.initial_time):raise ValueError('future supplied sample times required')
    angles=certificate.reference.frequency*ts
    if not np.all(np.isfinite(angles)):raise FloatingPointError('future harmonic phase unresolved')
    center=real(certificate.homogeneous_output_center[None,:]+
        np.real(np.exp(1j*angles)[:,None]*certificate.periodic_output_phasor[None,:]))
    return PeriodicTube(ts,center,real(center-certificate.residual_radius),real(center+certificate.residual_radius))
