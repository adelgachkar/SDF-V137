"""Finite-displacement pressure/volume diagnostics for DECLARED affine modes.

X(q)=X_ref+sum(phi_a*q_a); enclosed volumes are cubic polynomials. A two-node
Gauss integral gives an exact algebraic discrete volume gradient. A positive
Bernstein bound is SUFFICIENT for positive signed cell volumes along the
straight segment, not for surface nonintersection/contact/material validity.
Floating checks are not outward-rounded interval certificates. Compliance,
mass, ports and fixed delays remain supplied reference data. No SDF cavity,
actual orientation, damping, Berry coupling or continuous phase law is inferred.
"""
from dataclasses import dataclass,replace
import math
import numpy as np
from scipy.optimize import root
from whole_crystal_compatibility import real
from pressure_volume_coupling import (PressureVolumeCoupling,closed_pressure_mesh,
    pressure_volume_coupling,displaced_vertices)
from five_cavity_wave_network import FiveCavityWaveNetwork,NetworkStep


def coupling_at(model,coordinates):
    """Retain configuration explicitly; do not reuse a fixed linear propagator."""
    if not isinstance(model,PressureVolumeCoupling):raise ValueError('declared surface-mode model required')
    q=real(coordinates,(len(model.modes),))
    mesh=closed_pressure_mesh(displaced_vertices(model,q),model.mesh.cells)
    return pressure_volume_coupling(mesh,model.modes,constraint_rows=model.constraint_rows)


@dataclass(frozen=True)
class SegmentVolumes:
    start_volumes: np.ndarray
    end_volumes: np.ndarray
    power_coefficients: np.ndarray
    bernstein_coefficients: np.ndarray
    lower_bounds: np.ndarray
    roundoff_margins: np.ndarray
    resolved_positive: bool


def segment_volumes(model,start,end):
    """Cubic Hermite identity from endpoint volumes and their EXACT derivatives.

    This is algebraic reconstruction of a known cubic, not a fitted physical
    volume law. If a Bernstein coefficient is nonpositive, positivity is NOT
    certified; that alone does not prove inversion. No subdivision/repair or
    endpoint-only acceptance is silently substituted.
    """
    first=coupling_at(model,start);last=coupling_at(model,end)
    dq=real(np.asarray(end)-np.asarray(start),(len(model.modes),))
    V0=first.mesh.volumes;V1=last.mesh.volumes;d0=first.G@dq;d1=last.G@dq
    delta=V1-V0
    coefficients=np.column_stack((V0,d0,3*delta-2*d0-d1,-2*delta+d0+d1))
    a,b,c,d=coefficients.T
    bernstein=np.column_stack((a,a+b/3,a+2*b/3+c/3,a+b+c+d))
    scale=np.sum(np.abs(coefficients),axis=1)
    margins=8192*np.finfo(float).eps*scale
    lower=np.min(bernstein,axis=1)
    return SegmentVolumes(real(V0),real(V1),real(coefficients),real(bernstein),
        real(lower),real(margins),bool(np.all(lower>margins)))


@dataclass(frozen=True)
class FiniteVolumeCoupling:
    G: np.ndarray
    segment: SegmentVolumes
    volume_chain_residual: np.ndarray
    roundoff_allowance: np.ndarray


def finite_volume_coupling(model,start,end):
    """Gbar=integral_0^1 G(q0+s*dq) ds; delta V=Gbar*dq.

    G is quadratic for affine Cartesian modes, so two Gauss points integrate
    it exactly in exact arithmetic. No energy/geometry state is projected.
    Only segments with the sufficient positive-volume check are accepted.
    """
    if not isinstance(model,PressureVolumeCoupling):raise ValueError('declared surface-mode model required')
    q0=real(start,(len(model.modes),));q1=real(end,q0.shape);dq=q1-q0
    probe=segment_volumes(model,q0,q1)
    if not probe.resolved_positive:
        raise ValueError('straight segment lacks sufficient positive-volume certificate; no repair')
    s0=.5-.5/math.sqrt(3);s1=.5+.5/math.sqrt(3)
    G=(coupling_at(model,q0+s0*dq).G+coupling_at(model,q0+s1*dq).G)/2
    delta=probe.end_volumes-probe.start_volumes;residual=delta-G@dq
    scale=np.abs(probe.start_volumes)+np.abs(probe.end_volumes)+np.abs(G)@np.abs(dq)
    allowance=8192*np.finfo(float).eps*scale
    if np.any(np.abs(residual)>allowance):raise FloatingPointError('discrete volume chain rule unresolved')
    return FiniteVolumeCoupling(real(G),probe,real(residual),real(allowance))


@dataclass(frozen=True)
class FinitePressureWork:
    generalized_force: np.ndarray
    volume_change: np.ndarray
    mechanical_work: float
    compression_work: float
    residual: float


def finite_pressure_work(model,start,end,pressure):
    """Constant/test midpoint pressure on a finite virtual displacement.

    This does not assert that the actual pressure remained constant along a
    continuous motion. In the integrator it is a discrete-gradient identity.
    """
    secant=finite_volume_coupling(model,start,end)
    p=real(pressure,(len(model.mesh.cells),));dq=real(end,(len(model.modes),))-real(start,(len(model.modes),))
    force=secant.G.T@p;delta=secant.segment.end_volumes-secant.segment.start_volumes
    mechanical=float(force@dq);compression=-float(p@delta)
    if not all(math.isfinite(v) for v in (mechanical,compression)):raise FloatingPointError('finite work scale unresolved')
    return FinitePressureWork(real(force),real(delta),mechanical,compression,mechanical+compression)


@dataclass(frozen=True)
class GeometricNetworkStep:
    network: FiveCavityWaveNetwork
    midpoint_step: NetworkStep
    finite_coupling: FiniteVolumeCoupling
    nonlinear_residual: np.ndarray
    compression_balance_residual: np.ndarray
    momentum_balance_residual: np.ndarray
    energy_residual: float
    function_evaluations: int


def geometric_network_step(model,network,*,volume_sources=None,other_forces=None,
                           solve_tolerance=1e-11,max_evaluations=100):
    """Implicit average-volume-gradient step; original state is never modified.

    Uses the UNCHANGED midpoint/wave step on independent trial copies, with the
    SAME averaged G in pressure and force. The accepted q is the midpoint
    update itself, not a projected root candidate. Geometry/volume residuals
    are rechecked for that actual endpoint. Root/geometry failure aborts; no
    adaptive time, clipping, contact outcome or pressure reset is invented.

    Returned network.G is the LAST STEP AVERAGE, not an instantaneous G(q).
    Continue with THIS wrapper, not raw network.step(), for varying geometry.
    Existing stage27/28 fixed-U unitary/memory tools must NOT be interpreted as
    a global linear representation of this configuration-dependent system.
    """
    if not isinstance(model,PressureVolumeCoupling) or type(network) is not FiveCavityWaveNetwork or len(model.mesh.cells)!=5 or len(model.modes)!=2:
        raise ValueError('reference wrapper requires five cells and two supplied modes')
    if isinstance(solve_tolerance,(bool,np.bool_)) or np.iscomplexobj(solve_tolerance) or not math.isfinite(solve_tolerance) or solve_tolerance<=0:
        raise ValueError('positive finite nonlinear solve tolerance required')
    if not isinstance(max_evaluations,(int,np.integer)) or isinstance(max_evaluations,(bool,np.bool_)) or max_evaluations<1:
        raise ValueError('positive integer solve budget required')
    q0=real(network.q,(2,));p0=real(network.p,(5,));v0=real(network.v,(2,))
    u=real(np.zeros(5) if volume_sources is None else volume_sources,(5,))
    f=real(np.zeros(2) if other_forces is None else other_forces,(2,))
    initial=coupling_at(model,q0);h=network.dt
    if len(network.lines)!=len(network.connections):raise ValueError('one occupied path per connection required')
    connections=[]
    for edge,line in zip(network.connections,network.lines):
        if len(line.right)!=edge.delay_steps or len(line.left)!=edge.delay_steps or line.dt!=h:
            raise ValueError('occupied path size/timestep mismatch')
        connections.append(replace(edge,initial_right=tuple(line.right),initial_left=tuple(line.left)))

    def trial(endpoint):
        secant=finite_volume_coupling(model,q0,endpoint)
        candidate=FiveCavityWaveNetwork(network.C,network.M,secant.G,connections,h,p0,v0,q0)
        diagnostic=candidate.step(volume_sources=u,other_forces=f)
        return candidate,diagnostic,secant

    guess=q0+h*v0+h*h*np.linalg.solve(network.M,initial.G.T@p0+f)/2
    solution=root(lambda endpoint:trial(endpoint)[0].q-endpoint,guess,
                  method='hybr',options={'xtol':solve_tolerance,'maxfev':int(max_evaluations)})
    if not solution.success:raise RuntimeError('nonlinear geometry step unresolved: '+str(solution.message))
    accepted,diagnostic,used=trial(solution.x)
    residual=real(accepted.q-real(solution.x,(2,)))
    tolerance=solve_tolerance*max(1.,float(np.linalg.norm(q0)),float(np.linalg.norm(accepted.q)))
    if np.linalg.norm(residual,ord=np.inf)>tolerance:raise FloatingPointError('nonlinear endpoint residual too large')
    # Check the actual midpoint endpoint, not just the nonlinear root guess.
    actual=finite_volume_coupling(model,q0,accepted.q)
    delta=actual.segment.end_volumes-actual.segment.start_volumes
    port_in=network.P@((diagnostic.incoming-diagnostic.outgoing)/network.Z)
    balance=real(network.C*(accepted.p-p0)+delta-h*(port_in+u))
    momentum=real(network.M@(accepted.v-v0)-h*(used.G.T@diagnostic.midpoint_pressures+f))
    bound=actual.roundoff_allowance+10*tolerance*np.sum(np.abs(used.G),axis=1)
    if np.any(np.abs(balance)>bound):raise FloatingPointError('actual geometry/compression balance unresolved')
    energy=accepted.stored_energy-network.stored_energy-diagnostic.external_work
    momentum_scale=np.abs(network.M)@np.abs(accepted.v-v0)+h*(np.abs(used.G.T)@np.abs(diagnostic.midpoint_pressures)+np.abs(f))
    energy_scale=accepted.stored_energy+network.stored_energy+abs(diagnostic.external_work)
    if not math.isfinite(energy) or not math.isfinite(energy_scale):raise FloatingPointError('step energy scale unresolved')
    if np.any(np.abs(momentum)>8192*np.finfo(float).eps*momentum_scale):
        raise FloatingPointError('discrete momentum balance unresolved')
    if abs(energy)>8192*np.finfo(float).eps*energy_scale:
        raise FloatingPointError('discrete energy balance unresolved; no rescaling')
    return GeometricNetworkStep(accepted,diagnostic,actual,residual,balance,momentum,
        float(energy),int(solution.nfev))
