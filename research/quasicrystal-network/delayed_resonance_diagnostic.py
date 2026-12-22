"""Frequency-local resonance diagnostics of the supplied fixed delay branch.

No fitted damping, phase shifter, Berry connection, valve schedule or geometry.
A harmonic phasor here is NOT a real time-domain packet. Rank is numerical,
not interval-certified: singular candidates are not proofs of exact poles.
Physical stress needs a supplied constitutive readout; pressure is not stress.
"""
from dataclasses import dataclass
import math
import numpy as np
from analytic_wave_continuation import _frame
from quadratic_release_path import _ContinuousBranch
from continuous_wave_handoff import _real_array


def _complex_array(value):
    out=np.array(value,dtype=complex,copy=True)
    if not np.all(np.isfinite(out)):raise ValueError('finite harmonic data required')
    out.setflags(write=False)
    return out


def _phasor(value,size,name):
    out=_complex_array(value)
    if out.shape!=(size,):raise ValueError(f'{name}: harmonic vector of length {size} required')
    return out


def _readout(value):
    out=_real_array(value)
    if out.ndim!=2 or out.shape[1]!=9 or out.shape[0]==0:
        raise ValueError('explicit nonempty real readout of p5,v2,q2 required')
    return out


def energy_readout_bounds(state,observable,*,energy_budget=None):
    """Instantaneous component bounds from an independently justified total E.

    Node p/v energy <= total node+wave energy. Coordinate-dependent stress is
    NOT bounded by that quadratic form without its missing strain-energy law.
    A future uniform bound requires proving Htotal(t)<=budget, not just setting
    this argument; external work can increase Htotal. No stress map is inferred.
    """
    frame=_frame(state);readout=_readout(observable)
    if np.any(readout[:,7:]!=0):raise ValueError('coordinate-dependent readout needs its constitutive strain-energy bound')
    actual=state.stored_energy
    energy=actual if energy_budget is None else energy_budget
    if np.iscomplexobj(energy) or not math.isfinite(energy) or energy<0 or not math.isfinite(actual) or energy<actual:
        raise ValueError('finite nonnegative energy budget must cover current total energy')
    E=np.zeros((7,7));E[:5,:5]=np.diag(frame.C);E[5:,5:]=frame.M
    R=np.linalg.cholesky(E).T;weighted=readout[:,:7]@np.linalg.solve(R,np.eye(7))
    bounds=math.sqrt(2)*math.sqrt(energy)*np.linalg.norm(weighted,axis=1)
    if not np.all(np.isfinite(bounds)):raise FloatingPointError('readout energy bound unresolved')
    return _real_array(bounds)


@dataclass(frozen=True)
class HarmonicDelayBranch:
    frequency: float
    D: np.ndarray
    B: np.ndarray
    returning: np.ndarray
    source_map: np.ndarray
    physical_map: np.ndarray
    matrix: np.ndarray
    def node_scattering(self):
        """Lossless node scattering when its local resolvent is nonsingular.

        Local decay into ports is NOT material loss. Returning ports are
        included in matrix, not replaced by anechoic boundaries.
        """
        n=len(self.D)
        inverse_inputs=np.linalg.solve(1j*self.frequency*np.eye(n)-self.D,2*self.B)
        return self.B.T@inverse_inputs-np.eye(self.B.shape[1])


@dataclass(frozen=True)
class HarmonicResonanceDiagnostic:
    status: str
    numerical_rank: int
    singular_values: np.ndarray
    rank_cutoff: float
    rank_margin_unresolved: bool
    left_forcing_projection: np.ndarray
    relative_forcing_obstruction: float
    right_null_candidates: np.ndarray
    left_null_residual: float
    right_null_residual: float
    particular_response: object
    relative_equation_residual: object
    observable_name: object
    particular_observable: object
    observable_mode_coupling: object
    harmonic_power_balance_residual: object


def build_harmonic_branch(state,frequency,normals=(),held_indices=()):
    """Exact-delay frequency operator of the given linear fixed-contact branch.

    Coefficients and active constraints are supplied, not derived or switched.
    Not a Floquet test of periodic valve switching, not an initial-value solver,
    and not a realization of the proposed shared-sector Berry-phase coupling.
    Frequency is supplied, never searched to make the physical model succeed.
    """
    frame=_frame(state)
    if np.iscomplexobj(frequency) or not math.isfinite(frequency) or frequency<=0:
        raise ValueError('positive real angular frequency required; static/DC excluded')
    J=_real_array(normals)
    if J.shape==(0,):J=J.reshape((0,2))
    if J.ndim!=2 or J.shape[1]!=2:raise ValueError('finite n-by-2 normals required')
    scale=np.linalg.norm(J,axis=1)
    if np.any(scale==0) or not np.all(np.isfinite(scale)):raise ValueError('nonzero finite normals required')
    held=tuple(held_indices)
    if len(held)>2 or len(set(held))!=len(held) or any(not isinstance(k,(int,np.integer)) or isinstance(k,(bool,np.bool_)) or not 0<=k<len(J) for k in held):
        raise ValueError('up to two distinct constraint indices required')
    branch=_ContinuousBranch(frame,J/scale[:,None],held,np.zeros(5),np.zeros(2),np.zeros((3,len(frame.Z))))
    n=len(branch.D);m=len(frame.Z)
    B=np.zeros((n,m));B[:5]=frame.P/frame.sqrtZ[None,:];B=branch.Rinv.T@B
    returning=np.zeros((m,m),dtype=complex)
    for j,line in enumerate(state.lines):
        argument=frequency*float(line.delay)
        if not math.isfinite(argument):raise FloatingPointError('delay phase argument unresolved')
        phase=np.exp(-1j*argument)
        returning[2*j,2*j+1]=phase;returning[2*j+1,2*j]=phase
    source_map=np.zeros((n,7));source_map[:5,:5]=np.eye(5);source_map[5:,5:]=branch.T.T
    source_map=branch.Rinv.T@source_map
    # Explicit physical readout order: p[0:5], v[0:2], q[0:2].
    # At nonzero angular frequency q_hat=v_hat/(i*omega); static q is excluded.
    physical=np.zeros((9,n),dtype=complex);physical[:5,:5]=np.eye(5)
    physical[5:7,5:]=branch.T;physical[7:9,5:]=branch.T/(1j*frequency)
    physical=physical@branch.Rinv
    matrix=np.block([[1j*frequency*np.eye(n)-branch.D,-2*B],
                     [-returning@B.T,np.eye(m)+returning]])
    if not np.all(np.isfinite(matrix)):raise FloatingPointError('harmonic operator unresolved')
    return HarmonicDelayBranch(float(frequency),_real_array(branch.D),_real_array(B),_complex_array(returning),
        _real_array(source_map),_complex_array(physical),_complex_array(matrix))


def diagnose_harmonic_response(model,volume_sources=None,other_forces=None,*,observable=None,observable_name=None):
    """Numerical rank, forcing compatibility and supplied-output visibility.

    Candidate pole != forced growth != stress-visible growth. Incompatible or
    rank-ambiguous systems do NOT receive a least-squares 'bounded response'.
    A singular compatible case has only a diagnostic particular response,
    with all homogeneous-mode ambiguity retained and reported separately.
    """
    if not isinstance(model,HarmonicDelayBranch):raise ValueError('harmonic branch required')
    u=np.zeros(5,dtype=complex) if volume_sources is None else _phasor(volume_sources,5,'volume source')
    f=np.zeros(2,dtype=complex) if other_forces is None else _phasor(other_forces,2,'independent force')
    physical_source=np.concatenate((u,f));source=model.source_map@physical_source
    n=len(model.D);m=model.B.shape[1];F=model.matrix
    rhs=np.concatenate((source,np.zeros(m,dtype=complex)))
    U,s,Vh=np.linalg.svd(F,full_matrices=True)
    cutoff=128*np.finfo(float).eps*len(F)*s[0]
    rank=int(np.sum(s>cutoff));unresolved=bool(np.any((s>cutoff/8)&(s<8*cutoff)))
    left=U[:,rank:];right=Vh[rank:].conj().T
    projection=left.conj().T@rhs
    rhsnorm=float(np.linalg.norm(rhs));obstruction=float(np.linalg.norm(projection))/rhsnorm if rhsnorm else 0.
    fnorm=float(s[0]);ln=float(np.linalg.norm(left.conj().T@F))/fnorm
    rn=float(np.linalg.norm(F@right))/fnorm
    particular=None;residual=None
    if unresolved:status='numerical_rank_unresolved'
    elif rank==len(F):
        status='unique_harmonic_response';particular=np.linalg.solve(F,rhs)
    elif obstruction>1024*np.finfo(float).eps*len(F):status='singular_driven_candidate'
    else:
        status='singular_compatible_candidate'
        particular=Vh[:rank].conj().T@((U[:,:rank].conj().T@rhs)/s[:rank])
    if particular is not None:
        denominator=fnorm*np.linalg.norm(particular)+rhsnorm
        residual=float(np.linalg.norm(F@particular-rhs)/denominator) if denominator else 0.
        particular=_complex_array(particular)
    response=None;coupling=None;power=None
    if observable is None:
        if observable_name is not None:raise ValueError('named observable requires an explicit readout')
    else:
        readout=_readout(observable)
        if not isinstance(observable_name,str) or not observable_name.strip():raise ValueError('observable must have an explicit name, not inferred stress')
        output=np.zeros((len(readout),len(F)),dtype=complex);output[:,:n]=readout@model.physical_map
        coupling=float(np.linalg.norm(output@right))
        if particular is not None:response=_complex_array(output@particular)
    if particular is not None:
        y=particular[:n];w=particular[n:];b=model.B.T@y-w
        # 1/2 factors convert complex peak phasors to time-averaged powers.
        power=.5*float(np.vdot(w,w).real-np.vdot(b,b).real+np.vdot(y,source).real)
    return HarmonicResonanceDiagnostic(status,rank,_real_array(s),float(cutoff),unresolved,
        _complex_array(projection),obstruction,_complex_array(right),ln,rn,particular,residual,
        observable_name,response,coupling,power)
