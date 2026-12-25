"""Conditional virtual-work and flow-tail identities, NOT a substrate solver.

No Casimir force, metal boundary condition, physical compliance/inertance,
valve schedule, Berry coupling, or pressure waveform is selected here.
Normalized tail time s=t/sqrt(L*C) is NOT the Berry phase.
"""
import math
import numpy as np


def modal_energy(actions, frequencies):
    """Averaged linear-mode energy, conditional on an action description."""
    actions = np.asarray(actions, dtype=float)
    frequencies = np.asarray(frequencies, dtype=float)
    if actions.ndim != 1 or actions.shape != frequencies.shape:
        raise ValueError('actions and frequencies must be matching vectors')
    if np.any(actions < 0) or np.any(frequencies <= 0):
        raise ValueError('nonnegative actions and positive frequencies required')
    return float(actions @ frequencies)


def modal_torques(actions, frequency_gradients):
    """tau_i = -sum_k J_k partial_i(omega_k), at fixed modal actions.

    gradients[k,i] is a frequency derivative, NOT a chosen coupling gain.
    Both frequencies and their derivatives must come from the physical operator.
    """
    actions = np.asarray(actions, dtype=float)
    gradients = np.asarray(frequency_gradients, dtype=float)
    if actions.ndim != 1 or gradients.ndim != 2 or len(actions) != gradients.shape[0]:
        raise ValueError('gradients must have shape (number_of_modes, number_of_angles)')
    return -actions @ gradients


def equivalent_pressure(fan, side, torque):
    """Uniform-pressure equivalent of a torque; not the actual pressure field."""
    return fan.sign(side)*torque/fan.pressure_moment


def swept_volume_coordinate(fan, side, q):
    """Signed virtual swept volume; not automatically a cavity volume law."""
    return fan.sign(side)*fan.pressure_moment*q


def outward_port_rhs(fan, side, pressure, flow, flap_momentum, inertia,
                     transport_energy_q=0.0, hinge_energy_q=0.0):
    """Canonical local open-interval reduction (x,Pi,q,Pq).

    H=U(x-nu(q))+T(Pi,q)+Pq^2/(2I)+W(q), nu'=s*ell^3/8.
    p=U', Q=T_Pi. Orientation: Q>0 removes loading from this cavity.
    The required U,T,W and their constitutive validity are NOT supplied here.
    Inlet reversal, changing topology, contacts and distributed waves are absent.
    """
    if inertia <= 0:
        raise ValueError('inertia must be positive')
    qdot = flap_momentum/inertia
    generalized_force = (fan.sign(side)*fan.pressure_moment*pressure
                         - transport_energy_q - hinge_energy_q)
    return np.array([-flow, pressure, qdot, generalized_force], dtype=float)


def outward_port_gradient(fan, side, pressure, flow, flap_momentum, inertia,
                          transport_energy_q=0.0, hinge_energy_q=0.0):
    if inertia <= 0:
        raise ValueError('inertia must be positive')
    hq = (-fan.sign(side)*fan.pressure_moment*pressure
          + transport_energy_q + hinge_energy_q)
    return np.array([pressure, flow, hq, flap_momentum/inertia], dtype=float)


def advance_normalized_tail(P, F, s):
    """Exact solution of P'=-F, F'=P over a still-connected, fixed-wall interval.

    P=sqrt(C)*delta_p, F=sqrt(L)*Q; s is elapsed normalized time, not a
    prescribed phase gate. This is a local quadratic lossless reduction only.
    """
    c, sn = math.cos(s), math.sin(s)
    return P*c-F*sn, P*sn+F*c


def normalized_tail_energy(P, F):
    return (P*P+F*F)/2


def tail_energy_rhs(delta_p, flow, compliance, inertance):
    """p_dot=-Q/C, Q_dot=p/L at a fixed external pressure reference."""
    if compliance <= 0 or inertance <= 0:
        raise ValueError('positive local compliance and inertance required')
    return -flow/compliance, delta_p/inertance


def residual_transport_energy(flow, inertance):
    if inertance <= 0:
        raise ValueError('inertance must be positive')
    return .5*inertance*flow*flow
