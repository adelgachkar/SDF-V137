"""Directional-work diagnostics for the proposed coupled F1/F2 handoff.

No trajectory q(phase), Berry curvature, field normalization or valve schedule
is selected. Pressure formulas use the previously declared rigid reference
branch. General Jacobian/gyroscopic identities are conditional, not a Berry
curvature derivation or a proof of hydraulic sealing.
"""
import math
import numpy as np


def pressure_torques(fan,d1,d5):
    """d1,d5 are separate local inside-minus-other-side pressure traces."""
    return np.array([fan.torque(1,d1),fan.torque(2,d5)])


def handoff_tangent(outlet_closing,inlet_opening):
    """Local q tangent only: q1'>0 closes F1, q2'<0 opens F2 inward.

    Positive magnitudes are supplied derivative witnesses, not fitted gains.
    This does not specify a complete path or hydraulic aperture function.
    """
    if outlet_closing<=0 or inlet_opening<=0:
        raise ValueError('positive local closing and opening magnitudes required')
    return np.array([outlet_closing,-inlet_opening],dtype=float)


def pressure_work_components(fan,d1,d5,outlet_closing,inlet_opening):
    return pressure_torques(fan,d1,d5)*handoff_tangent(outlet_closing,inlet_opening)


def pullback_force(force,jacobian):
    force=np.asarray(force,dtype=float);J=np.asarray(jacobian,dtype=float)
    if force.ndim!=1 or J.ndim!=2 or J.shape[0]!=len(force):
        raise ValueError('Jacobian rows must match physical force coordinates')
    return J.T@force


def pullback_inertia(inertia,jacobian):
    """Mechanical kinetic metric only; no mass for the phase carrier is invented."""
    M=np.asarray(inertia,dtype=float);J=np.asarray(jacobian,dtype=float)
    if M.ndim!=2 or M.shape[0]!=M.shape[1] or J.ndim!=2 or J.shape[0]!=M.shape[0]:
        raise ValueError('compatible square inertia and Jacobian required')
    if not np.allclose(M,M.T) or np.any(np.linalg.eigvalsh(M)<=0):
        raise ValueError('positive symmetric inertia required')
    return J.T@M@J


def gyroscopic_matrix(g12,g1phase,g2phase):
    """Antisymmetric force-law witness, NOT a computed Berry curvature."""
    return np.array([[0.,g12,g1phase],[-g12,0.,g2phase],[-g1phase,-g2phase,0.]])


def gyroscopic_budget(rates,matrix):
    rates=np.asarray(rates,dtype=float);G=np.asarray(matrix,dtype=float)
    if G.shape!=(len(rates),len(rates)) or not np.allclose(G,-G.T):
        raise ValueError('matching antisymmetric matrix required')
    forces=G@rates
    return forces,rates*forces


def isochronous_carrier_action_change(energy_given_to_mechanics,omega):
    """H_carrier=omega*J, frequency fixed, but carrier energy/action changes.

    This is a bookkeeping example, not the substrate Hamiltonian. Internal
    carrier energy is not an extra energy stored by Berry phase itself.
    """
    if not math.isfinite(omega) or omega<=0:
        raise ValueError('positive finite angular frequency required')
    return -energy_given_to_mechanics/omega


def rigid_gap_rate(q1dot,q2dot):
    return q1dot-q2dot
