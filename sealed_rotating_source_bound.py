"""SEALED moving-content extension: ordinary volume5/force2 sources together.

Uses physical modal velocity, NOT the derivative of the centered coordinate.
No derivative of the volume source, fictitious force, reset, damping or delay
truncation is introduced. A complete supplied positive sealed modal basis is
still essential. This is NOT an extension to an occupied delay network.
"""
from dataclasses import dataclass
import math
import numpy as np
from whole_crystal_compatibility import real
from delayed_resonance_diagnostic import _complex_array
from constrained_delay_energy import ContentEnergy,content_readout_dual_norms
from forced_content_budget import content_center
from sealed_rotating_force_bound import _basis,_data,quadratic_primitive_cap


def _source_maps(analysis,w,phi):
    """Linear maps only; unit columns are not prescribed physical forcing."""
    g=analysis.geometry;t=g.tangent;Su=np.zeros((len(g.components),7))
    for j,c in enumerate(g.components):Su[j,list(c.nodes)]=1.
    centers=real(np.column_stack([content_center(g,Su[:,k]) for k in range(7)]))
    h=np.zeros((2,7));h[:,5:]=phi.T
    gamma=real(phi.T@t.M@centers[7:])
    D=_complex_array(h-1j*w[:,None]*gamma)
    return centers,gamma,D


@dataclass(frozen=True)
class SealedRotatingSourceBound:
    initial_analysis: ContentEnergy
    frequencies: np.ndarray
    modes: np.ndarray
    relative_mode_residuals: np.ndarray
    mass_orthogonality_residual: float
    center_rate_map: np.ndarray
    modal_center_rate_map: np.ndarray
    rotating_source_map: np.ndarray
    primitive_caps: np.ndarray
    center_increment_lower: np.ndarray
    center_increment_upper: np.ndarray
    initial_modal_coordinates: np.ndarray
    initial_modal_velocities: np.ndarray
    initial_modal_radii: np.ndarray
    modal_radius_caps: np.ndarray
    excess_energy_cap: float
    observable_name: str
    initial_readout_centers: np.ndarray
    center_readout_lower: np.ndarray
    center_readout_upper: np.ndarray
    center_absolute_caps: np.ndarray
    modal_readout_norms: np.ndarray
    uniform_absolute_cap: np.ndarray


def sealed_rotating_source_bound(analysis,frequencies,modes,primitive_caps,
                                  center_increment_lower,center_increment_upper,
                                  observable,observable_name):
    """All-prefix INPUT contracts for locally integrable real s=(u5,f2).

    Let kdot=Su*u, gamma=Phi.T M qcenter(kdot), h=Phi.T f. Define
    z=Phi.T M(q-qcenter(k)), y=Phi.T M v (PHYSICAL velocity), W=y+i omega*z.
    Then zdot=y-gamma, ydot=-omega^2*z+h and EXACTLY
    W(t)=exp(i omega*t)*(W(0)+integral exp(-i omega*s)*(h-i omega*gamma)ds).
    Neither udot nor a replacement physical force is needed.

    primitive_caps bound the modulus of EACH rotating integral for ALL t>=0.
    lo/hi bound R center(integral Su*u) for ALL prefixes, include zero and
    are increments relative to the retained actual initial center. They are
    not final values, nor integral absolute rates, nor fitted response caps.
    Only declared R rows of the center are certified. Supplied contracts are
    conditional; no finite trajectory proves their future validity.
    """
    w,phi,residuals,orth=_basis(analysis,frequencies,modes)
    if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('explicit readout name required')
    R=_data(observable);g=analysis.geometry;t=g.tangent
    norms=content_readout_dual_norms(g,R)
    B=_data(primitive_caps,(2,));lo=_data(center_increment_lower,(len(norms),));hi=_data(center_increment_upper,(len(norms),))
    if np.any(B<0):raise ValueError('nonnegative all-prefix rotating source primitive caps required')
    if np.any(lo>0) or np.any(hi<0) or np.any(lo>hi):raise ValueError('center increment intervals must contain zero in every row')
    centers,gamma,D=_source_maps(analysis,w,phi)
    z=real(phi.T@t.M@(analysis.physical_state[7:]-analysis.center_state[7:]))
    y=real(phi.T@t.M@analysis.physical_state[5:7]);r0=real(np.hypot(y,w*z));rho=real(r0+B)
    P=np.vstack((-(t.G@phi)/t.C[:,None],np.zeros((2,2)),phi))
    V=np.vstack((np.zeros((5,2)),phi,np.zeros((2,2))))
    weights=real(np.hypot(R@V,(R@P)/w[None,:]))
    center0=real(R@analysis.center_state);lower=real(center0+lo);upper=real(center0+hi)
    center_cap=real(np.maximum(np.abs(lower),np.abs(upper)))
    cap=real(center_cap+weights@rho);E=.5*float(rho@rho)
    if not math.isfinite(E):raise FloatingPointError('moving-content modal energy cap unresolved')
    return SealedRotatingSourceBound(analysis,w,phi,residuals,orth,centers,gamma,D,B,lo,hi,
        z,y,r0,rho,E,observable_name,center0,lower,upper,center_cap,weights,cap)


@dataclass(frozen=True)
class SealedChirpSourceBound:
    envelope: SealedRotatingSourceBound
    original_curvatures: np.ndarray
    original_linear_rates: np.ndarray
    original_source_phasors: np.ndarray
    coherent_groups: tuple
    grouped_curvatures: np.ndarray
    grouped_linear_rates: np.ndarray
    grouped_source_phasors: np.ndarray
    positive_sideband_phasors: np.ndarray
    negative_sideband_phasors: np.ndarray
    sideband_integral_caps: np.ndarray
    primitive_caps_by_group: np.ndarray
    center_rate_readout_phasors: np.ndarray
    center_increment_caps_by_group: np.ndarray


def sealed_chirp_source_bound(analysis,frequencies,modes,curvatures,linear_rates,
                              source_phasors,observable,observable_name):
    """s(t)=Re sum shat_r exp(i(a_r*t^2+b_r*t)), shat=(u5,f2).

    Exact equal (a,b) commands are summed in signed complex SEVEN-space before
    maps/norms. a!=0. For modal H=Phi.T fhat and G=Phi.T M qcenter(Su*uhat),
    the TWO coefficients are H-i omega G and conj(H)-i omega conj(G).
    The latter is NOT generally the conjugate of the former. Preserve the
    joint volume/force quadratures before absolute values.
    Source-center increments use unshifted J(a,b), not J(a,b+-omega).
    All-time analytic caps follow the stage47 quadratic integral inequality;
    neither an input derivative nor physical timing/noise law is invented.
    """
    w,phi,_,_=_basis(analysis,frequencies,modes);R=_data(observable)
    content_readout_dual_norms(analysis.geometry,R)
    a=_data(curvatures);b=_data(linear_rates)
    if a.ndim!=1 or not len(a) or b.shape!=a.shape or np.any(a==0):raise ValueError('matched nonempty curvature/rate vectors with nonzero curvature required')
    F=_data(source_phasors,(len(a),7),complex_data=True)
    groups={}
    for i,key in enumerate(zip(a,b)):groups.setdefault(key,[]).append(i)
    ids=tuple(tuple(v) for v in groups.values());ag=[];bg=[];fg=[]
    for group in ids:
        ag.append(a[group[0]]);bg.append(b[group[0]])
        fg.append([complex(math.fsum(float(F[i,k].real) for i in group),
                           math.fsum(float(F[i,k].imag) for i in group)) for k in range(7)])
    ag=real(ag);bg=real(bg);fg=_complex_array(fg)
    centers,_,D=_source_maps(analysis,w,phi)
    positive=_complex_array(fg@D.T);negative=_complex_array(fg.conjugate()@D.T)
    side=real([[[quadratic_primitive_cap(x,y-wj),quadratic_primitive_cap(x,y+wj)]
        for wj in w] for x,y in zip(ag,bg)])
    by_group=real(.5*(np.abs(positive)*side[:,:,0]+np.abs(negative)*side[:,:,1]))
    B=real(np.sum(by_group,axis=0));center_phasors=_complex_array(fg@centers.T@R.T)
    center_C=real([quadratic_primitive_cap(x,y) for x,y in zip(ag,bg)])
    center_by_group=real(np.abs(center_phasors)*center_C[:,None]);H=real(np.sum(center_by_group,axis=0))
    envelope=sealed_rotating_source_bound(analysis,w,phi,B,-H,H,R,observable_name)
    return SealedChirpSourceBound(envelope,a,b,F,ids,ag,bg,fg,positive,negative,side,
        by_group,center_phasors,center_by_group)
