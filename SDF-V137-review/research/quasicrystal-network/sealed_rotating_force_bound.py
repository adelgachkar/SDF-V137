"""Auxiliary SEALED control: bounded rotating force primitives, not L1 dose.

No delay network is silently sealed and no eigenmode/frequency is searched.
Caller supplies a COMPLETE M-orthonormal two-mode basis of the given positive
sealed tangent. Volume perturbation sources MUST be zero. Bounds concern the
same linear reference, not physical SDF modes, stress or nonlinear stability.
A quadratic-phase force gives explicit all-future primitive bounds even when
integral beta(force) is infinite. No rotating-wave approximation is used.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from constrained_delay_energy import ContentEnergy,content_readout_dual_norms
from delayed_resonance_diagnostic import _complex_array


def _data(value,shape=None,*,complex_data=False):
    try:
        raw=np.asarray(value,dtype=object)
        if any(isinstance(x,(bool,np.bool_,str,bytes)) for x in raw.flat):raise ValueError()
        a=_complex_array(value) if complex_data else real(value)
        if shape is not None and a.shape!=shape:raise ValueError()
        return a
    except (TypeError,ValueError,OverflowError):
        raise ValueError('finite declared numeric data with required shape '+str(shape)+' required') from None


def _basis(analysis,frequencies,modes):
    if not isinstance(analysis,ContentEnergy) or analysis.excess_energy is None:
        raise ValueError('positive supplied initial content-energy analysis required')
    g=analysis.geometry;t=g.tangent
    if g.status!='positive_on_content_class' or t.edges or analysis.histories:
        raise ValueError('SEALED positive reference only; connected histories cannot be dropped')
    w=_data(frequencies,(2,));phi=_data(modes,(2,2))
    if np.any(w<=0):raise ValueError('two positive supplied natural frequencies required')
    metric=phi.T@t.M@phi;orth=float(np.linalg.norm(metric-np.eye(2)))
    if orth>8192*np.finfo(float).eps*max(1.,float(np.linalg.norm(metric))):
        raise ValueError('complete M-orthonormal supplied basis required; no normalization repair')
    residuals=[]
    for j in range(2):
        p=phi[:,j];rhs=w[j]*w[j]*(t.M@p)
        scale=np.linalg.norm(g.stiffness)*np.linalg.norm(p)+np.linalg.norm(rhs)
        if not math.isfinite(scale) or scale<=0:raise FloatingPointError('mode scale unresolved')
        residual=float(np.linalg.norm(g.stiffness@p-rhs)/scale)
        if residual>8192*np.finfo(float).eps:raise ValueError('supplied frequency/mode is not a resolved eigenpair')
        residuals.append(residual)
    return w,phi,real(residuals),orth


@dataclass(frozen=True)
class SealedRotatingForceBound:
    initial_analysis: ContentEnergy
    frequencies: np.ndarray
    modes: np.ndarray
    relative_mode_residuals: np.ndarray
    mass_orthogonality_residual: float
    primitive_caps: np.ndarray
    initial_modal_coordinates: np.ndarray
    initial_modal_velocities: np.ndarray
    initial_modal_radii: np.ndarray
    modal_radius_caps: np.ndarray
    excess_energy_cap: float
    observable_name: str
    readout_centers: np.ndarray
    modal_readout_norms: np.ndarray
    uniform_absolute_cap: np.ndarray


def sealed_rotating_force_bound(analysis,frequencies,modes,primitive_caps,
                                 observable,observable_name,*,zero_volume_sources):
    """Conditional bounds from |I_j(t)|<=B_j for EVERY prefix t>=0.

    I_j(t)=integral_0^t exp(-i omega_j s) phi_j.T f(s) ds.
    B is justified from the source, not assumed from response/finite samples.
    Pure forces conserve component content; the original center stays put.
    With z=phi.T M(q-qcenter), W=vmodal+i omega*z, exactly
    W_j(t)=exp(i omega_j t)*(W_j(0)+I_j(t)). No averaging or phase erasure.
    Thus rho_j=|W_j(0)|+B_j and E_excess<=.5 sum rho_j^2.
    R-row radius<=sum_j rho_j*hypot(R V_j,R P_j/omega_j), with
    P_j=(-C^-1 G phi_j,0,phi_j), V_j=(0,phi_j,0).
    Complete known initial data are retained, not replaced by a particular.
    Floats/residual tolerances are NOT interval or all-time error proofs.
    """
    if not isinstance(zero_volume_sources,(bool,np.bool_)) or not zero_volume_sources:
        raise ValueError('explicit ZERO volume-source declaration required for this force-only control')
    w,phi,residuals,orth=_basis(analysis,frequencies,modes)
    B=_data(primitive_caps,(2,))
    if np.any(B<0):raise ValueError('nonnegative all-prefix rotating primitive caps required')
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    R=_data(observable);g=analysis.geometry;t=g.tangent
    content_readout_dual_norms(g,R) # Keep the existing declared-readout validation.
    z=real(phi.T@t.M@(analysis.physical_state[7:]-analysis.center_state[7:]))
    v=real(phi.T@t.M@analysis.physical_state[5:7]);r0=real(np.hypot(v,w*z));rho=real(r0+B)
    P=np.vstack((-(t.G@phi)/t.C[:,None],np.zeros((2,2)),phi))
    V=np.vstack((np.zeros((5,2)),phi,np.zeros((2,2))))
    weights=real(np.hypot(R@V,(R@P)/w[None,:]))
    center=real(R@analysis.center_state);cap=real(np.abs(center)+weights@rho)
    E=.5*float(rho@rho)
    if not math.isfinite(E):raise FloatingPointError('modal energy cap unresolved')
    return SealedRotatingForceBound(analysis,w,phi,residuals,orth,B,z,v,r0,rho,E,
        observable_name,center,weights,cap)


def quadratic_primitive_cap(curvature,linear_rate):
    """All-prefix |integral_0^t exp(i(a*s^2+b*s))ds|, a!=0.

    Completing the square reduces to an interval of exp(i x^2). Primitive
    from 0 has modulus<=2 for ANY real endpoint; any interval therefore<=4.
    Scale gives 4/sqrt(|a|). If a and b have the same nonzero sign, phase
    derivative moves AWAY from zero and integration by parts also gives
    2/|b|. Take the smaller proven cap, not a sampled Fresnel maximum.
    a=0 is OUTSIDE this routine, not a declaration of instability.
    """
    a=float(_data(curvature,()));b=float(_data(linear_rate,()))
    if a==0:raise ValueError('nonzero declared quadratic curvature required')
    cap=4/math.sqrt(abs(a))
    if (a>0 and b>0) or (a<0 and b<0):
        if abs(b)>2/cap:cap=2/abs(b)
    return float(cap)


@dataclass(frozen=True)
class SealedChirpForceBound:
    envelope: SealedRotatingForceBound
    original_curvatures: np.ndarray
    original_linear_rates: np.ndarray
    original_force_phasors: np.ndarray
    coherent_groups: tuple
    grouped_curvatures: np.ndarray
    grouped_linear_rates: np.ndarray
    grouped_force_phasors: np.ndarray
    modal_force_phasors: np.ndarray
    sideband_integral_caps: np.ndarray
    primitive_caps_by_group: np.ndarray


def sealed_chirp_force_bound(analysis,frequencies,modes,curvatures,linear_rates,
                             force_phasors,observable,observable_name):
    """Force f=Re sum Fhat_r exp(i(a_r*t^2+b_r*t)), zero volume sources.

    All a_r are supplied, real, NONZERO; b_r may have either sign or be zero.
    Known constant phase offsets belong in complex Fhat. Exact equal (a,b)
    terms are coherently SUMMED BEFORE projection/norms; no phase locking is
    inferred and no near-equal curvatures/rates are binned. Original terms stay
    available. For modal amplitude h_j, BOTH sidebands are retained:
    I_j=.5*(h_j J(a,b-omega_j)+conj(h_j)*conj(J(a,b+omega_j))).
    Their proven caps give B_j<=sum_r .5|h_rj|*(C_minus+C_plus).
    This permits passage through instantaneous resonance without claiming
    that a sustained resonant sinusoid, arbitrary noise or delay network is
    bounded. The forcing phase is a mathematical control, not a clock law.
    """
    w,phi,_,_=_basis(analysis,frequencies,modes)
    a=_data(curvatures);b=_data(linear_rates)
    if a.ndim!=1 or not len(a) or b.shape!=a.shape or np.any(a==0):
        raise ValueError('nonempty matched curvature/rate vectors with nonzero curvatures required')
    F=_data(force_phasors,(len(a),2),complex_data=True)
    groups={}
    for i,key in enumerate(zip(a,b)):groups.setdefault(key,[]).append(i)
    ids=tuple(tuple(v) for v in groups.values());ag=[];bg=[];fg=[]
    for group in ids:
        ag.append(a[group[0]]);bg.append(b[group[0]])
        fg.append([complex(math.fsum(float(F[i,k].real) for i in group),
                           math.fsum(float(F[i,k].imag) for i in group)) for k in range(2)])
    ag=real(ag);bg=real(bg);fg=_complex_array(fg);h=_complex_array(fg@phi)
    side=real([[[quadratic_primitive_cap(x,y-wj),quadratic_primitive_cap(x,y+wj)]
                 for wj in w] for x,y in zip(ag,bg)])
    by_group=real(.5*np.abs(h)*np.sum(side,axis=2));B=real(np.sum(by_group,axis=0))
    envelope=sealed_rotating_force_bound(analysis,w,phi,B,observable,observable_name,zero_volume_sources=True)
    return SealedChirpForceBound(envelope,a,b,F,ids,ag,bg,fg,h,side,by_group)
